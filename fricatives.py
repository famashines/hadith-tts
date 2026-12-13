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
import time

import clips as T7
import eval as E
import quality as Q

import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt

RATE, HOP = Q.RATE, Q.HOP
SHORT, LONG = 768, 2048
CLASSES = (("Voiceless fricatives `s ʃ f θ`", frozenset(("s", "ʃ", "f", "θ"))),
           ("Voiceless fricatives `x ħ sˤ`", frozenset(("x", "ħ", "sˤ"))),
           ("`h` (the reader says it mostly with voice)", frozenset(("h",))),
           ("Voiceless stops `t tˤ k q`", frozenset(("t", "tˤ", "k", "q"))))
LAGS = slice(RATE // 400, RATE // 70 + 1)
HIGHPASS = butter(6, 1000, "highpass", fs=RATE, output="sos")
HARMONIC_BANDS = ((70, 1000), (1000, 3000), (3000, 6000))


def autocorrelation(frame):
    x = frame - frame.mean()
    r = np.fft.irfft(np.abs(np.fft.rfft(x, 2 * len(x))) ** 2)[: LAGS.stop]
    r = r / (r[0] + 1e-12) * len(x) / (len(x) - np.arange(len(r)))
    lag = LAGS.start + r[LAGS].argmax()
    return r[lag], RATE / lag


rng = np.random.default_rng(0)
assert autocorrelation(np.tile(np.eye(1, 160)[0], 5)[:SHORT])[0] > 0.9 and autocorrelation(rng.standard_normal(SHORT))[0] < 0.25


def segments(symbols, durations, wanted):
    start = 0
    for symbol, frames in zip(symbols, durations):
        if symbol in wanted:
            yield start * HOP, (start + frames) * HOP
        start += frames


def fricatives(clips, wanted):
    periodic, prominence, high = [], [], []
    hertz = np.fft.rfftfreq(SHORT, 1 / RATE)
    for audio, symbols, durations in clips:
        speech = np.repeat([symbol not in Q.PAUSES for symbol in symbols], durations)
        level = np.mean([(audio[i * HOP : (i + 1) * HOP] ** 2).mean() for i in np.flatnonzero(speech)])
        audio = audio / np.sqrt(level + 1e-12)
        filtered = sosfiltfilt(HIGHPASS, audio)
        for first, last in segments(symbols, durations, wanted):
            starts = range(first, last - SHORT + 1, HOP) if last - first >= SHORT else [max((first + last - SHORT) // 2, 0)]
            for start in starts:
                if start + SHORT > len(audio):
                    continue
                periodic.append(autocorrelation(filtered[start : start + SHORT])[0])
                power = np.abs(np.fft.rfft(audio[start : start + SHORT] * np.hanning(SHORT))) ** 2
                prominence.append(Q.peak_prominence(power[None])[0])
                high.append(10 * np.log10(power[hertz >= 3000].sum() / (np.hanning(SHORT) ** 2).sum() / SHORT * 2 + 1e-12))
    return np.median(periodic), np.mean(np.array(periodic) > 0.3), np.median(prominence), np.median(high), len(periodic)


def harmonics(clips):
    hertz = np.fft.rfftfreq(LONG, 1 / RATE)
    top, between, step = {b: [] for b in HARMONIC_BANDS}, {b: [] for b in HARMONIC_BANDS}, []
    for audio, symbols, durations in clips:
        vowel = np.repeat([symbol in Q.VOWELS for symbol in symbols], durations)
        if not vowel.any():
            continue
        audio = audio / np.sqrt(np.mean([(audio[i * HOP : (i + 1) * HOP] ** 2).mean() for i in np.flatnonzero(vowel)]) + 1e-12)
        padded = np.pad(audio, (LONG // 2, LONG // 2 + HOP))
        previous = None
        for i, is_vowel in enumerate(vowel):
            middle = i * HOP + HOP // 2 + LONG // 2
            strength, f0 = autocorrelation(padded[middle - LONG // 4 : middle + LONG // 4]) if is_vowel else (0, 0)
            if strength < 0.3:
                previous = None
                continue
            if previous and 0.8 < f0 / previous < 1.25:
                step.append(abs(1200 * np.log2(f0 / previous)))
            previous = f0
            power = np.abs(np.fft.rfft(padded[middle - LONG // 2 : middle + LONG // 2] * np.hanning(LONG))) ** 2
            fine = np.arange(0.9, 1.11, 0.01) * f0
            f0 = fine[np.argmax([np.interp(np.arange(1, 11) * f, hertz, power).sum() for f in fine])]
            k = np.arange(1, int(6000 / f0) + 1)
            peaks, gaps = np.interp(k * f0, hertz, power), np.interp((k + 0.5) * f0, hertz, power)
            for low, high in HARMONIC_BANDS:
                inside = (k * f0 >= low) & (k * f0 < high)
                if inside.any():
                    top[low, high].append(10 * np.log10(peaks[inside].mean() + 1e-12))
                    between[low, high].append(10 * np.log10(gaps[inside].mean() + 1e-12))
    return [(np.median(top[b]), np.median(between[b])) for b in HARMONIC_BANDS], np.median(step)


def main():
    parser = argparse.ArgumentParser(description="Periodicity of the voiceless fricatives and vowel harmonics, reader against models.")
    parser.add_argument("models", nargs="*", metavar="NAME=FILE.onnx")
    parser.add_argument("--split", default="test", choices=("test", "validation"))
    parser.add_argument("--name", default="fricatives", help="name of the results file")
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = T7.rows(split=args.split)
    sources = [("reader", lambda: Q.reader_clips(rows))]
    if args.split == "test":
        other_path, other_rows, _ = E.arabic_rows()
        by_text = {row["text"]: row for row in other_rows}
        sources.append(("tiny-voca-ar 7001", lambda: Q.model_clips(other_path, [by_text[row["text"]] for row in rows])))
    sources += [(name, lambda path=path: Q.model_clips(path, rows)) for name, path in T7.sources(args.models)]
    found, vowels = {}, {}
    for name, clips in sources:
        made = list(clips())
        found[name] = [fricatives(made, wanted) for _, wanted in CLASSES]
        vowels[name] = harmonics(made)
        print(f"{name} done", flush=True)
    report = [
        "# Consonant periodicity and vowel harmonics",
        "",
        f"The {len(rows)} ClArTTS {args.split} clips. Reader: alignment frames. Models: their own durations. Level of each clip: its speech.",
    ]
    for k, (title, _) in enumerate(CLASSES):
        report += [
            "",
            f"## {title}",
            "",
            "Periodicity: highest autocorrelation in the pitch range, after a high-pass at 1 kHz. Noise is near 0, pulses near 1.",
            "",
            "| Source | Periodicity, median | Frames over 0.3 | Cepstral peak prominence, dB | Level above 3 kHz, dB | Frames |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
            *(f"| {name} | {v[k][0]:.2f} | {v[k][1]:.0%} | {v[k][2]:.1f} | {v[k][3]:.1f} | {v[k][4]} |" for name, v in found.items()),
        ]
    report += [
        "",
        "## Vowel harmonics",
        "",
        "Median level of the harmonics and of the middle between two harmonics, in dB; the difference in brackets.",
        "",
        "| Source | below 1 kHz | 1 to 3 kHz | 3 to 6 kHz | pitch step per frame, cents |",
        "| --- | ---: | ---: | ---: | ---: |",
        *(f"| {name} | " + " | ".join(f"{a:.1f} / {b:.1f} ({a - b:.1f})" for a, b in bands) + f" | {step:.1f} |"
          for name, (bands, step) in vowels.items()),
        "",
        f"- Date: {time.strftime('%Y-%m-%d')}. Command: `uv run fricatives.py --split {args.split} NAME=model.onnx ...`. CPU, 1 thread.",
        "",
    ]
    (E.ROOT / "results" / f"{args.name}.md").write_text("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    main()
