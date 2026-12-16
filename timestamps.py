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
#     "soxr",
#     "tiny-voca @ git+https://github.com/n4ze3m/tiny-voca@8ecb8f250ef9a7fea00a885662b80053e9de81ed",
#     "torch==2.6.0",
#     "torchaudio==2.6.0",
#     "transformers==4.*",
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
import json
import os
import platform
import shlex
import sys
import time
import types
from importlib.metadata import version

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import onnxruntime as ort
import torch

import eval as E
import model as M
from hadith_tts import phones as P

THREADS = 2
HOP, RATE = 256, 24000
FRAME_MS = 1000 * HOP / RATE


def judge_symbols(symbols):
    return tuple(s[:-1] if s.endswith("ː") and s[:-1] in P.ARABIC_PHONES and s not in P.ARABIC_PHONES else s for s in symbols)


def words(symbols, durations):
    ends = np.cumsum(durations)
    found, current = [], None
    for symbol, start, end in zip(symbols, ends - durations, ends):
        if symbol in P.ARABIC_PHONES:
            current = current or [int(start), 0]
            current[1] = int(end)
        elif current:
            found.append(current)
            current = None
    if current:
        found.append(current)
    return found


assert judge_symbols(("mː", "aː", "a")) == ("m", "aː", "a")
assert words(("<bos>", "b", "a", "<sp>", "m", "."), np.array([3, 1, 2, 0, 4, 5])) == [[3, 6], [6, 10]]


def recognizer():
    from huggingface_hub import hf_hub_download
    from tiny_voca import align
    from transformers import Wav2Vec2ForCTC

    repo, revision = M.ALIGNER
    found = object.__new__(align.PhoneRecognizer)
    found.torch, found.device = torch, torch.device("cpu")
    found.model = Wav2Vec2ForCTC.from_pretrained(repo, revision=revision).eval()
    with open(hf_hub_download(repo, "vocab.json", revision=revision), encoding="utf-8") as file:
        found.vocabulary = json.load(file)
    found.blank = int(found.model.config.pad_token_id)
    return found


def our_rows():
    names = {number: symbol for symbol, number in P.SYMBOL_TO_ID.items()}
    return [{**part, "symbols": tuple(names[number] for number in part["tokens"])}
            for row in E.clartts()[0] for part in E.front_row(row["text"])["parts"]]


def measure(onnx=None, name=None, first=0):
    M.install()
    from tiny_voca import align

    if onnx:
        path, rows, voices = onnx, our_rows(), (name,)
    else:
        path, rows, _ = E.arabic_rows()
        voices = E.AR_VOICES
    options = ort.SessionOptions()
    options.intra_op_num_threads = THREADS
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
    ort.set_seed(0)
    judge, settings = recognizer(), align.AlignmentSettings()
    config = types.SimpleNamespace(hop=HOP, sample_rate=RATE)
    one = np.array([1.0], np.float32)
    found, failed = [], []
    for voice, name in enumerate(voices, first):
        for clip, row in enumerate(rows):
            audio, durations = session.run(["audio", "durations"], {
                "tokens": np.array([row["tokens"]], np.int64), "stress": np.array([row["stress"]], np.int64),
                "voice": np.array([voice], np.int64), "speed": one, "pitch_shift": one * 0, "pitch_range": one})
            audio, durations = audio[0], durations[0]
            frames = int(durations.sum())
            assert len(audio) == frames * HOP
            symbols = judge_symbols(row["symbols"])
            try:
                judged, _ = align.align_utterance(judge, types.SimpleNamespace(symbols=symbols), audio,
                                                  np.zeros(frames, bool), config, settings)
            except ValueError as error:
                failed.append(f"{name} clip {clip}: {error}")
                continue
            ours, theirs = words(symbols, durations), words(symbols, np.array(judged))
            assert len(ours) == len(theirs)
            for index, (a, b) in enumerate(zip(ours, theirs)):
                pause_before = a[0] > 0 and (index == 0 or a[0] - ours[index - 1][1] >= settings.min_pause_frames)
                pause_after = index == len(ours) - 1 or ours[index + 1][0] - a[1] >= settings.min_pause_frames
                found.append({"voice": name, "clip": clip, "word": index,
                              "model_ms": [round(f * FRAME_MS, 1) for f in a], "judge_ms": [round(f * FRAME_MS, 1) for f in b],
                              "pause_before": bool(pause_before), "pause_after": bool(pause_after)})
            if clip % 25 == 0:
                print(f"{name} {clip}/{len(rows)} load {os.getloadavg()[0]:.1f}", file=sys.stderr)
    return found, failed


def line(label, signed):
    error = np.abs(signed)
    shares = " | ".join(f"{(error <= limit + 0.05).mean():.1%}" for limit in (20, 40, 80))
    return f"| {label} | {len(error)} | {np.median(signed):+.0f} | {np.median(error):.0f} | {np.percentile(error, 95):.0f} | {shares} |"


def report(found, failed, title, model):
    difference = np.array([np.subtract(w["judge_ms"], w["model_ms"]) for w in found])
    voices = np.array([w["voice"] for w in found])
    paused = np.array([[w["pause_before"], w["pause_after"]] for w in found])
    head = ["| Boundary | Words | Bias ms | Median ms | 95th ms | <= 20 ms | <= 40 ms | <= 80 ms |",
            "| -------- | ----: | ------: | --------: | ------: | -------: | -------: | -------: |"]
    main = [line(f"{voice}, word {edge}", difference[voices == voice, i]) for voice in dict.fromkeys(voices) for i, edge in enumerate(("start", "end"))]
    context = [line(f"word {edge}, {label}", difference[paused[:, i] == flag, i])
               for i, edge in enumerate(("start", "end")) for flag, label in ((True, "at a pause"), (False, "no pause"))]
    bias = np.median(difference, axis=0)
    corrected = [line(f"word {edge}, bias {bias[i]:+.0f} ms removed", difference[:, i] - bias[i]) for i, edge in enumerate(("start", "end"))]
    both = np.abs(difference).max(axis=1)
    packages = ", ".join(f"{p} {version(p)}" for p in ("torch", "transformers", "onnxruntime", "tiny-voca"))
    return "\n".join([
        f"# {title}: the judge against the times of the model",
        "",
        "Difference = forced alignment minus the model. A minus bias: the judge is early.",
        "",
        "## By voice", "", *head, *main,
        "", "## By context", "", *head, *context,
        "", "## After one constant correction", "", *head, *corrected,
        "",
        f"- Words with start and end both within 20 / 40 / 80 ms: "
        + " / ".join(f"{(both <= limit + 0.05).mean():.1%}" for limit in (20, 40, 80)) + ".",
        f"- Clips that the judge could not align: {len(failed) or 'none'}.",
        *(f"  - {entry}" for entry in failed),
        f"- Date: {time.strftime('%Y-%m-%d')}. Command: `{shlex.join(['uv', 'run', 'timestamps.py', *sys.argv[1:]])}`.",
        f"- Model: {model}, seed 0. Judge: `{M.ALIGNER[0]}` at `{M.ALIGNER[1][:8]}`, "
        "labels of `model.py`, boundaries of `tiny_voca.align.align_utterance` with its default settings.",
        f"- {THREADS} CPU threads, no GPU. Python {platform.python_version()}, {packages}.",
        "",
    ])


def main():
    parser = argparse.ArgumentParser(description="Word times of the model against a forced alignment. No --onnx: tiny-voca-ar.")
    parser.add_argument("--onnx", help="our model, on the 205 ClArTTS test texts, one call for each part of the front end")
    parser.add_argument("--name", default="model", help="row name and results file name for --onnx")
    parser.add_argument("--voice", type=int, default=0, help="the number of the voice in --onnx (default 0)")
    args = parser.parse_args()
    if args.voice and not args.onnx:
        parser.error("--voice goes with --onnx")
    torch.set_num_threads(THREADS)
    found, failed = measure(args.onnx, args.name, args.voice)
    out = E.ROOT / "results"
    stem = f"timestamps-{args.name}" if args.onnx else "timestamps"
    (out / f"{stem}-words.jsonl").write_text("".join(json.dumps(w) + "\n" for w in found))
    model = (f"`{os.path.basename(args.onnx)}`, SHA-256 `{E.sha256(args.onnx)}`" if args.onnx
             else f"`{E.TINY_VOCA_AR[0]}` at `{E.TINY_VOCA_AR[1][:8]}`, `onnx/model.onnx`")
    text = report(found, failed, stem, model)
    (out / f"{stem}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
