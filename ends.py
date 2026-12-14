# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "huggingface-hub",
#     "jiwer",
#     "numpy",
#     "onnx",
#     "onnxruntime",
#     "pyarrow",
#     "scipy",
#     "soundfile",
#     "soxr",
#     "torch==2.6.0",
#     "torchaudio==2.6.0",
#     "whisper-normalizer",
# ]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# torchaudio = { index = "pytorch-cpu" }
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
import argparse
import os
import time

import numpy as np
import onnxruntime as ort

import align
import eval as E
import quality as Q
from synth import HOP, last_consonants, lifted

MEASURES = (("end", "Last consonant at the clip end, dB against the speech of the clip"),
            ("end half", "Its second half, dB"),
            ("inner", "Last consonant before a pause in the clip, dB"),
            ("inner half", "Its second half, dB"),
            ("after", "The 3 frames after the last consonant of the clip, dB"),
            ("step", "Largest sample step after it, share of the largest step of the clip"),
            ("UTMOS", "UTMOS"))


def model_clips(session, rows):
    one = np.array([1.0], np.float32)
    for row in rows:
        tokens = np.array([row["tokens"]], np.int64)
        audio, frames = session.run(["audio", "durations"], {
            "tokens": tokens, "stress": np.array([row["stress"]], np.int64), "voice": np.array([0], np.int64),
            "speed": one, "pitch_shift": one * 0, "pitch_range": one})
        yield audio[0].astype(np.float64), tokens[0], frames[0]


def measure(audio, frames, places, level):
    ends, power = np.cumsum(frames), (audio[:sum(frames) * HOP].reshape(-1, HOP) ** 2).mean(axis=1)
    found = {}
    for sound, last in places:
        start, end = ends[sound] - frames[sound], ends[sound]
        if end - start < 2:
            continue
        place = "end" if last else "inner"
        found.setdefault(place, []).append(Q.db(power[start:end].mean()) - level)
        found.setdefault(place + " half", []).append(Q.db(power[(start + end) // 2:end].mean()) - level)
        if last and len(power) - end >= 3:
            found["after"] = [Q.db(power[end:end + 3].mean()) - level]
            found["step"] = [np.abs(np.diff(audio[end * HOP:])).max() / np.abs(np.diff(audio)).max()]
    return {key: float(np.mean(values)) for key, values in found.items()}


def main():
    parser = argparse.ArgumentParser(description="The last consonant before a pause: the reader against the model, with and without --lift-ends.")
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--lift", type=float, nargs="+", default=[6.0, 8.0], metavar="DB")
    parser.add_argument("--name", default="ends", help="name of the results file")
    parser.add_argument("--limit", type=int, help="first N clips only, to test the script")
    args = parser.parse_args()
    rows = align.jsonl(align.PASS2 / "test.jsonl")[:args.limit]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    ort.set_seed(0)
    session = ort.InferenceSession(args.onnx, options, providers=["CPUExecutionProvider"])
    scorers, lifts = [Q.utmos()], [0.0] + args.lift
    results = {name: [] for name in ["reader"] + [f"model, lift {lift:g} dB" for lift in lifts]}
    for row, (wave, symbols, reader), (audio, tokens, frames) in zip(rows, Q.reader_clips(rows), model_clips(session, rows)):
        places = [(sound, end + pause == frames.sum()) for sound, end, pause in last_consonants(tokens, frames)]
        gains = [np.interp(np.arange(len(audio)), np.arange(frames.sum() + 1) * HOP, lifted(tokens, frames, lift)) for lift in lifts]
        cases = [(wave, reader)] + [(audio * gain, frames.tolist()) for gain in gains]
        for found, (sound, durations) in zip(results.values(), cases):
            scored = Q.measure([(sound, symbols, durations)], scorers)[0]
            found.append(measure(sound, durations, places, scored["level"]) | {"UTMOS": scored["UTMOS"]})
    base, counts = results["model, lift 0 dB"], {key: sum(key in row for row in results["reader"]) for key in ("end", "inner")}
    report = [
        "# The last consonant before a pause",
        "",
        f"The {len(rows)} ClArTTS test clips that the data step accepted. Mean ± 95% interval over the clips. The places are those that",
        "`synth.py --lift-ends` changes: `b`, `d` or a voiceless consonant but `s`, `ʃ`, `sˤ`, that the model follows with a pause of 4 frames or more.",
        f"{counts['end']} clips have such a consonant at the clip end, {counts['inner']} have one before a pause in the clip.",
        "",
        "| Measure | " + " | ".join(results) + " |",
        "| --- |" + " ---: |" * len(results),
        *(f"| {title} | " + " | ".join(Q.cell(found, key) for found in results.values()) + " |" for key, title in MEASURES),
        "",
        *(f"- UTMOS, {name} minus lift 0 dB, same clips: {np.mean(change):+.3f} ± {1.96 * np.std(change, ddof=1) / np.sqrt(len(change)):.3f}."
          for name, change in ((name, [row["UTMOS"] for row in Q.difference(found, base, "UTMOS")]) for name, found in list(results.items())[2:])),
        f"- Reader: the audio of `{align.T7.name}` with the frames of its alignment. Model: its own frames. The levels are on the 24 kHz",
        "  audio; UTMOS is on 16 kHz audio with the speech at -23 dBFS, as in `quality.py`.",
        f"- Date: {time.strftime('%Y-%m-%d')}. Command: `uv run ends.py --onnx {os.path.basename(args.onnx)} --lift "
        + " ".join(f"{lift:g}" for lift in args.lift) + f" --name {args.name}`. CPU, 2 threads.",
        "",
    ]
    (E.ROOT / "results" / f"{args.name}.md").write_text("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    main()
