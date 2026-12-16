# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy",
#     "onnxruntime",
# ]
# ///
import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

import durations as D
from hadith_tts import frontend, hadith, phones

TEXTS = (("Tirmidhi 441", "tirmidhi", 441), ("Bukhari 1", "bukhari", 1), ("Tirmidhi 3149", "tirmidhi", 3149),
         ("Tirmidhi 3180", "tirmidhi", 3180))


def reader_means(rows):
    cells = defaultdict(list)
    for row in rows:
        symbols, frames = row["symbols"].split(), row["durations"]
        for place, kind, indexes, symbol in D.units(symbols, frames):
            total = sum(frames[index] for index in indexes)
            cells[symbol, kind, place].append(total)
            cells[kind, place].append(total)

    def mean(symbol, kind, place):
        found = cells[symbol, kind, place]
        return np.mean(found if len(found) >= 5 else cells[kind, place])

    return mean


def main():
    parser = argparse.ArgumentParser(description="Length of the speech sounds of a model on hadith text, against the reader.")
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--speed", type=float, nargs="+", default=[1.0, 0.95, 0.93, 0.92, 0.91, 0.9])
    parser.add_argument("--voice", type=int, default=0, help="the number of the voice in the model (default 0)")
    args = parser.parse_args()
    import onnxruntime as ort

    folder = Path(os.environ.get("HADITH_TTS_T7") or Path.home() / ".cache/hadith-tts/t7-clartts-24k-hp70")
    rows = [json.loads(line) for line in (folder / "pass2" / "test.jsonl").read_text(encoding="utf-8").splitlines()]
    mean = reader_means(rows)
    names = {number: symbol for symbol, number in phones.SYMBOL_TO_ID.items()}
    wanted = {(book, number): label for label, book, number in TEXTS}
    texts = {wanted[book, number]: text for book, number, text in hadith.rows() if (book, number) in wanted}
    sets = [("The test clips", [(row["symbols"].split(), row["tokens"], row["stress"]) for row in rows])]
    for label, _, _ in TEXTS:
        sets.append((label, [([names[token] for token in part.sounds.ids], list(part.sounds.ids), [0] * len(part.sounds.ids))
                             for part in frontend.cut(texts[label])]))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(args.onnx, options, providers=["CPUExecutionProvider"])
    one = np.array([1.0], np.float32)
    print(f"Model `{Path(args.onnx).name}`: speech sounds, model / reader mean for the same sounds.\n")
    print("| Text | Parts | " + " | ".join(f"speed {speed}" for speed in args.speed) + " |")
    print("| --- |" + " ---: |" * (len(args.speed) + 1))
    for label, parts in sets:
        ratios = []
        for speed in args.speed:
            made_sum, reader_sum = 0, 0.0
            for symbols, tokens, stress in parts:
                made = session.run(["durations"], {
                    "tokens": np.array([tokens], np.int64), "stress": np.array([stress], np.int64),
                    "voice": np.array([args.voice], np.int64), "speed": one * speed, "pitch_shift": one * 0, "pitch_range": one})[0][0]
                for place, kind, indexes, symbol in D.units(symbols, made):
                    made_sum += sum(made[index] for index in indexes)
                    reader_sum += mean(symbol, kind, place)
            ratios.append(made_sum / reader_sum)
        print(f"| {label} | {len(parts)} | " + " | ".join(f"{ratio:.3f}" for ratio in ratios) + " |")


if __name__ == "__main__":
    main()
