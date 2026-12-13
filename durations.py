# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy",
#     "onnxruntime",
# ]
# ///
import argparse
import json
from collections import defaultdict

import numpy as np

from hadith_tts.phones import ARABIC

KIND = {phone.symbol: "long vowel" if phone.symbol.endswith("ː") else "short vowel" if phone.kind == "vowel" else "consonant"
        for phone in ARABIC}
PLACES = ("first", "middle", "last, no pause after", "last, before a pause at `,`", "last, before a pause at `<sp>`",
          "last, at the clip end")


def units(symbols, reader):
    words, word = [], []
    for index, symbol in enumerate(symbols):
        if symbol in KIND:
            if word and KIND[symbol] == "consonant" and symbols[index - 1] == symbol and len(word[-1][1]) == 1:
                word[-1] = ("doubled consonant", word[-1][1] + [index], symbol)
            else:
                word.append((KIND[symbol], [index], symbol))
        elif word:
            follow = index
            while symbols[follow] in ("<sp>", ",") and not reader[follow] and symbols[follow + 1] not in KIND:
                follow += 1
            after = ("last, at the clip end" if symbols[follow] in (".", "<eos>") else
                     "last, no pause after" if not reader[follow] else f"last, before a pause at `{symbols[follow]}`")
            words.append((word, after))
            word = []
    for word, after in words:
        for place, (kind, indexes, symbol) in enumerate(word):
            yield (after if place == len(word) - 1 else "first" if place == 0 else "middle"), kind, indexes, symbol


def line(name, reader, model):
    reader, model = np.array(reader, float), np.array(model, float)
    difference = np.log1p(model) - np.log1p(reader)
    return (f"| {name} | {len(reader)} | {reader.mean():.2f} | {model.mean():.2f} | {model.sum() / reader.sum():.3f} | "
            f"{difference.mean():+.3f} | {np.exp(-difference.var() / 2):.3f} | {100 * (reader <= 1).mean():.1f}% | {100 * (model <= 1).mean():.1f}% |")


def test_units():
    symbols = "<bos> w a <sp> q aː l a , ʔ a l l aː h u <sp> r a b b . <eos>".split()
    reader = [5, 1, 6, 0, 4, 9, 5, 7, 20, 3, 6, 4, 5, 9, 4, 8, 12, 5, 7, 6, 8, 0, 9]
    found = [(place, kind, sum(reader[index] for index in indexes)) for place, kind, indexes, symbol in units(symbols, reader)]
    assert found == [
        ("first", "consonant", 1), ("last, no pause after", "short vowel", 6),
        ("first", "consonant", 4), ("middle", "long vowel", 9), ("middle", "consonant", 5), ("last, before a pause at `,`", "short vowel", 7),
        ("first", "consonant", 3), ("middle", "short vowel", 6), ("middle", "doubled consonant", 9), ("middle", "long vowel", 9),
        ("middle", "consonant", 4), ("last, before a pause at `<sp>`", "short vowel", 8),
        ("first", "consonant", 5), ("middle", "short vowel", 7), ("last, at the clip end", "doubled consonant", 14)], found


test_units()

HEAD = ("| {} | Count | Reader, mean frames | Model, mean frames | Model / reader, sum | Mean log difference | exp(-variance / 2) | "
        "Reader, 1 frame | Model, 1 frame |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")


def main():
    parser = argparse.ArgumentParser(description="Compare the durations of a model with the durations of the reader.")
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--clips", required=True, help="a JSON-lines file of the data step with symbols, tokens, stress and durations")
    parser.add_argument("--speed", type=float, nargs="+", default=[1.0])
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    import onnxruntime as ort

    rows = [json.loads(text) for text in open(args.clips, encoding="utf-8")]
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    session = ort.InferenceSession(args.onnx, options, providers=["CPUExecutionProvider"])
    one = np.array([1.0], np.float32)

    def model(row, speed):
        return session.run(["durations"], {
            "tokens": np.array([row["tokens"]], np.int64), "stress": np.array([row["stress"]], np.int64),
            "voice": np.array([0], np.int64), "speed": one * speed, "pitch_shift": one * 0, "pitch_range": one})[0][0]

    print(f"{len(rows)} clips of {args.clips}, model {args.onnx}\n")
    print("| Speed | Speech frames, model / reader | Pause frames, model / reader | All frames | Mean of the clip ratios |")
    print("| ---: | ---: | ---: | ---: | ---: |")
    for speed in args.speed:
        sums, ratios = np.zeros((2, 2)), []
        for row in rows:
            pair = np.array([row["durations"], model(row, speed)])
            phone = np.array([symbol in KIND for symbol in row["symbols"].split()])
            sums += [pair[:, phone].sum(axis=1), pair[:, ~phone].sum(axis=1)]
            ratios.append(pair[1].sum() / pair[0].sum())
        print(f"| {speed} | {sums[0, 1] / sums[0, 0]:.3f} | {sums[1, 1] / sums[1, 0]:.3f} | "
              f"{sums[:, 1].sum() / sums[:, 0].sum():.3f} | {np.mean(ratios):.3f} |")

    cells, pauses, short = defaultdict(lambda: ([], [])), defaultdict(lambda: np.zeros(6)), defaultdict(list)
    for row in rows:
        reader, made, symbols = row["durations"], model(row, 1.0), row["symbols"].split()
        for symbol, r, m in zip(symbols, reader, made):
            if symbol not in KIND:
                pauses[symbol] += [1, r > 0, m > 0, r > 0 and m > 0, r * (r > 0 and m > 0), m * (r > 0 and m > 0)]
        for place, kind, indexes, symbol in units(symbols, reader):
            r, m = sum(reader[index] for index in indexes), sum(made[index] for index in indexes)
            for key in ((place, kind), (place, "all"), ("all", kind), ("all", "all")):
                cells[key][0].append(r)
                cells[key][1].append(m)
            if kind == "short vowel":
                short[place].append(r)
                short[place, symbol].append(r)

    print("\nSpeed 1.0. A doubled consonant is one unit with the frames of its two symbols.\n")
    print(HEAD.format("Place in the word, class"))
    for place in PLACES + ("all",):
        for kind in ("short vowel", "long vowel", "consonant", "doubled consonant", "all"):
            if (place, kind) in cells:
                print(line(f"{place}: {kind}", *cells[place, kind]))

    print("\n| Pause token | Count | Reader has frames | Model has frames | Both | Both: reader, mean frames | Both: model, mean frames |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for symbol, (count, r, m, both, reader_frames, model_frames) in sorted(pauses.items()):
        print(f"| `{symbol}` | {count:.0f} | {r:.0f} | {m:.0f} | {both:.0f} | {reader_frames / max(both, 1):.1f} | {model_frames / max(both, 1):.1f} |")

    print("\nThe reader only: frames of a short vowel.\n")
    print("| Place in the word | Count | Mean | 10% have this or less | Median | 1 frame | 1 or 2 frames | 3 frames |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for key in sorted(short, key=str):
        frames = np.array(short[key])
        print(f"| {key if isinstance(key, str) else key[0] + ': ' + key[1]} | {len(frames)} | {frames.mean():.2f} | {np.percentile(frames, 10):.0f} | "
              f"{np.median(frames):.0f} | {100 * (frames == 1).mean():.1f}% | {100 * (frames <= 2).mean():.1f}% | {100 * (frames == 3).mean():.1f}% |")


if __name__ == "__main__":
    main()
