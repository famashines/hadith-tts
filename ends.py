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
import synth
from synth import HOP, PAUSES, STOPS, last_consonants

MEASURES = (("end", "Last consonant at the clip end, dB against the speech of the clip"),
            ("end half", "Its second half, dB"),
            ("inner", "Last consonant before a pause in the clip, dB"),
            ("inner half", "Its second half, dB"),
            ("after", "The 3 frames after the last consonant of the clip, dB"),
            ("step", "Largest sample step after it, share of the largest step of the clip"),
            ("stop frames", "Frames of the last sound of the clip, any sound"),
            ("stop fade", "Its fade: last time at -6 dB to first time at -20 dB, ms"),
            ("stop after", "The 3 frames after it, dB"),
            ("UTMOS", "UTMOS"))


def model_clips(session, rows, lift, stretch, tail, voice=0):
    for row in rows:
        audio, frames = synth.shaped(session, row["tokens"], row["stress"], 1.0, 0.0, lift, stretch, voice)
        yield synth.room(audio, tail).astype(np.float64), np.array(row["tokens"]), frames


def stop(audio, frames, tokens, level):
    last = [i for i, (sound, following) in enumerate(zip(tokens, tokens[1:])) if sound not in PAUSES and following in STOPS][-1]
    end = int(np.sum(frames[:last + 1]))
    power = Q.db(np.convolve(audio ** 2, np.ones(120) / 120, "same")) - level
    after = power[(end - frames[last]) * HOP:]
    loud = np.flatnonzero(after >= -6)
    below = np.flatnonzero(after[loud[-1] if len(loud) else 0:] < -20)
    found = {"stop frames": float(frames[last])}
    if len(below):
        found["stop fade"] = below[0] / (synth.RATE / 1000)
    if len(audio) >= (end + 3) * HOP:
        found["stop after"] = float(Q.db((audio[end * HOP:(end + 3) * HOP] ** 2).mean()) - level)
    return found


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
    parser = argparse.ArgumentParser(description="The last sound before a stop: the reader against the model with the stop processing of synth.py.")
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--case", type=float, nargs=3, action="append", metavar=("LIFT", "STRETCH", "TAIL"),
                        help="--lift-ends, --stretch-ends and --tail of synth.py; more than one is allowed (default: 8 1 0, 8 1.12 0 and 8 1.12 44)")
    parser.add_argument("--name", default="ends", help="name of the results file")
    parser.add_argument("--limit", type=int, help="first N clips only, to test the script")
    parser.add_argument("--voice", type=int, default=0, help="the number of the voice in the model (default 0)")
    args = parser.parse_args()
    args.name += f"-voice{args.voice}" if args.voice else ""
    cases = [(0.0, 1.0, 0.0)] + (args.case or [(8.0, 1.0, 0.0), (8.0, 1.12, 0.0), (8.0, 1.12, 44.0)])
    rows = align.jsonl(align.PASS2 / "test.jsonl")[:args.limit]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    ort.set_seed(0)
    session = synth.open_model(args.onnx, options)
    scorers = [Q.utmos()]
    names = ["model, none"] + [f"model, lift {lift:g}, x{stretch:g}, tail {tail:g}" for lift, stretch, tail in cases[1:]]
    results = {name: [] for name in ["reader", *names]}
    for row, (wave, symbols, reader), *made in zip(rows, Q.reader_clips(rows), *(model_clips(session, rows, *case, args.voice) for case in cases)):
        tokens, frames = made[0][1], made[0][2]
        places = [(sound, end + pause == frames.sum()) for sound, end, pause in last_consonants(tokens, frames)]
        for found, (sound, durations) in zip(results.values(), [(wave, reader)] + [(audio, own.tolist()) for audio, _, own in made]):
            scored = Q.measure([(sound, symbols, durations)], scorers)[0]
            found.append(measure(sound, durations, places, scored["level"]) | stop(sound, np.array(durations), tokens, scored["level"])
                         | {"UTMOS": scored["UTMOS"]})
    base = results["model, none"]
    report = [
        "# The last sound before a stop",
        "",
        f"The {len(rows)} ClArTTS test clips that the data step accepted. Mean ± 95% interval over the clips. The lift is for `b`, `d` or a voiceless",
        "consonant but `s`, `ʃ`, `sˤ`, that the model follows with a pause of 4 frames or more"
        f" ({sum('end' in row for row in results['reader'])} clips at the clip end, {sum('inner' in row for row in results['reader'])} before a pause in the clip).",
        "The last three rows are for the last sound of the clip, of any class. Each case is `synth.py --lift-ends LIFT --stretch-ends X --tail DB`.",
        "",
        "| Measure | " + " | ".join(results) + " |",
        "| --- |" + " ---: |" * len(results),
        *(f"| {title} | " + " | ".join(Q.cell(found, key) for found in results.values()) + " |" for key, title in MEASURES),
        "",
        *(f"- UTMOS, {name} minus model with none, same clips: {np.mean(change):+.3f} ± {1.96 * np.std(change, ddof=1) / np.sqrt(len(change)):.3f}."
          for name, change in ((name, [row["UTMOS"] for row in Q.difference(found, base, "UTMOS")]) for name, found in list(results.items())[2:])),
        f"- Reader: the audio of `{align.T7.name}` with the frames of its alignment. Model: its own frames. The levels are on the 24 kHz",
        "  audio; UTMOS is on 16 kHz audio with the speech at -23 dBFS, as in `quality.py`.",
        f"- Date: {time.strftime('%Y-%m-%d')}. Command: `uv run ends.py --onnx {os.path.basename(args.onnx)}"
        + "".join(" --case " + " ".join(f"{value:g}" for value in case) for case in args.case or []) + (f" --voice {args.voice}" if args.voice else "") + f" --name {args.name}`. CPU, 2 threads.",
        "",
    ]
    (E.ROOT / "results" / f"{args.name}.md").write_text("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    main()
