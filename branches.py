# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy",
#     "onnxruntime",
# ]
# ///
import argparse
import json

import numpy as np

from hadith_tts.phones import ARABIC

HOP, RATE = 256, 24000
FRICATIVES = ("s", "ʃ", "f", "θ", "x", "ħ", "sˤ")
SHARED = "s ʃ f θ"
CLASSES = ("vowel", "voiced consonant", "voiceless consonant", "voiceless fricative", SHARED, "h")
KIND = {phone.symbol: "vowel" if phone.kind == "vowel" else "voiceless fricative" if phone.symbol in FRICATIVES else
        "voiceless consonant" if phone.voiceless else "voiced consonant" for phone in ARABIC}
BANDS = {"all": (0, RATE), "below 1 kHz": (0, 1000), "above 3 kHz": (3000, RATE)}


def split(first, second):
    window = np.hanning(HOP)
    noise = np.abs(np.fft.rfft((first - second).reshape(-1, HOP) * window)) ** 2 / 2
    return noise, np.abs(np.fft.rfft((first + second).reshape(-1, HOP) / 2 * window)) ** 2 - noise / 2


def test_split():
    generator = np.random.default_rng(0)
    tone = np.sin(2 * np.pi * 750 * np.arange(200 * HOP) / RATE)
    noise, harmonic = split(*(tone + 0.1 * generator.standard_normal((2, len(tone)))))
    assert abs(10 * np.log10(harmonic.sum() / noise.sum()) - 10 * np.log10(0.5 / 0.01)) < 0.5


test_split()


def main():
    parser = argparse.ArgumentParser(description="Measure the harmonic branch against the noise branch of the decoder, by sound class.")
    parser.add_argument("--onnx", required=True, nargs="+")
    parser.add_argument("--clips", required=True, help="a JSON-lines file of the data step with symbols, tokens and stress")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    import onnxruntime as ort

    rows = [json.loads(text) for text in open(args.clips, encoding="utf-8")]
    frequency, one = np.fft.rfftfreq(HOP, 1 / RATE), np.array([1.0], np.float32)
    cells = [(kind, band) for kind in CLASSES for band in BANDS if band == "all" or (kind, band) in
             (("vowel", "below 1 kHz"), ("voiceless fricative", "above 3 kHz"), (SHARED, "above 3 kHz"), ("h", "above 3 kHz"))]
    print("Harmonic branch above the noise branch, dB, in the frames that have a frame of the same class on each side; -60.0 is no pulses\n")
    print("| State | " + " | ".join(kind if band == "all" else f"{kind}, {band}" for kind, band in cells) + f" | {SHARED}, above 3 kHz, power of the two branches |")
    print("| --- |" + " ---: |" * (len(cells) + 1))
    for path in args.onnx:
        ort.set_seed(0)
        options = ort.SessionOptions()
        options.intra_op_num_threads = args.threads
        session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        sums = {cell: np.zeros(2) for cell in cells}
        for row in rows:
            feeds = {"tokens": np.array([row["tokens"]], np.int64), "stress": np.array([row["stress"]], np.int64),
                     "voice": np.array([0], np.int64), "speed": one, "pitch_shift": one * 0, "pitch_range": one}
            (first, frames), (second, same) = (session.run(["audio", "durations"], feeds) for call in range(2))
            assert (frames == same).all() and not np.array_equal(first, second), "two calls must give the same durations and a different noise"
            noise, harmonic = split(first[0].astype(np.float64), second[0].astype(np.float64))
            symbols = np.repeat(row["symbols"].split(), frames[0])
            kinds = np.array([KIND.get(symbol, "") for symbol in symbols])
            for kind, band in cells:
                low, high = BANDS[band]
                frame = (np.isin(symbols, SHARED.split()) if kind == SHARED else symbols == "h" if kind == "h" else
                         (kinds == kind) | (kind == "voiceless consonant") & (kinds == "voiceless fricative"))
                frame &= np.roll(frame, 1) & np.roll(frame, -1)
                bins = (frequency >= low) & (frequency < high)
                sums[kind, band] += [harmonic[frame][:, bins].sum(), noise[frame][:, bins].sum()]
        print(f"| {path.rsplit('/', 1)[-1]} | " + " | ".join(f"{10 * np.log10(max(h, n * 1e-6) / n):.1f}" for h, n in sums.values())
              + f" | {10 * np.log10(sums[SHARED, 'above 3 kHz'].sum()):.1f} |")


if __name__ == "__main__":
    main()
