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
import time

import align
import clips as T7
import eval as E
import model
import quality as Q
import rare_pairs as R
import vowels as V

import numpy as np
import torch


def reader_scores(rows):
    for row in rows:
        wave = torch.load(align.FEATURES / row["path"], weights_only=True)["wave"].numpy()
        table = model.sum_labels(np.load(align.TABLES / f"{align.wave_key(wave)}.npy").astype(np.float32), V.vocabulary())
        yield from R.sound_scores(table, row["symbols"].split())


def main():
    parser = argparse.ArgumentParser(description="Aligner doubtful rate by sound class, reader against models.")
    parser.add_argument("models", nargs="+", metavar="NAME=FILE.onnx")
    parser.add_argument("--split", default="test", choices=("test", "validation"))
    parser.add_argument("--name", default="classes", help="name of the results file")
    args = parser.parse_args()
    torch.set_num_threads(2)
    rows = T7.rows(split=args.split)
    found = {"reader": list(reader_scores(rows))}
    table = V.recogniser()
    for name, path in T7.sources(args.models):
        found[name] = [score for audio, symbols, _ in Q.model_clips(path, rows) for score in R.sound_scores(table(audio.astype(np.float32)), symbols)]
        print(f"{name} done", flush=True)
    report = [
        "# Aligner doubtful rate by sound class",
        "",
        f"The {len(rows)} ClArTTS {args.split} clips. Doubtful: the aligner label of the sound is never within {-R.DOUBTFUL} (log) of",
        "the best label in its frames. Lower is better. Number of sounds in brackets for the reader.",
        "",
        "| Sounds | " + " | ".join(found) + " |",
        "| --- |" + " ---: |" * len(found),
        *(f"| {title} | {R.by_class(found['reader'], sounds)} | "
          + " | ".join(R.by_class(scores, sounds).split()[0] for name, scores in found.items() if name != "reader") + " |"
          for title, sounds in R.CLASSES + tuple((f"`{sound}` alone", (sound,)) for sound in R.CLASSES[0][1])),
        "",
        f"- Date: {time.strftime('%Y-%m-%d')}. Command: `uv run classes.py --split {args.split} NAME=model.onnx ...`. CPU, 2 threads.",
        "",
    ]
    (E.ROOT / "results" / f"{args.name}.md").write_text("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    main()
