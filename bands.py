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
import wave
from pathlib import Path

import numpy as np

from hadith_tts.phones import ARABIC

T7 = Path(os.environ.get("HADITH_TTS_T7") or Path.home() / ".cache" / "hadith-tts" / "t7-clartts-24k-hp70")
HOP, RATE = 256, 24000
EDGES = (0, 1000, 2000, 3000, 4000, 6000, 8000, 12001)
TITLES = ("0-1", "1-2", "2-3", "3-4", "4-6", "6-8", "8-12")
MUTED = ("s", "ʃ", "f", "θ")
TOP = {"s": "4-6", "ʃ": "3-4"}
GROUPS = {**{sound: (sound,) for sound in MUTED}, "x ħ sˤ": ("x", "ħ", "sˤ"), "h": ("h",), "t tˤ k q": ("t", "tˤ", "k", "q"),
          "vowels": tuple(phone.symbol for phone in ARABIC if phone.kind == "vowel")}
SPEECH = frozenset(phone.symbol for phone in ARABIC)
PAUSE = "pauses"
LIMIT, HARM = 3.0, 2.0
WINDOW = np.hanning(HOP)
HERTZ = np.fft.rfftfreq(HOP, 1 / RATE)
BINS = [(HERTZ >= low) & (HERTZ < high) for low, high in zip(EDGES, EDGES[1:])]
MIDDLE = [TITLES.index(title) for title in ("1-2", "2-3", "3-4")]


def power(audio, count):
    audio = np.pad(audio, (0, max(count * HOP - len(audio), 0)))[: count * HOP]
    return np.abs(np.fft.rfft(audio.reshape(-1, HOP) * WINDOW)) ** 2


def bands(spectrum):
    return np.stack([spectrum[:, chosen].sum(1) for chosen in BINS], 1)


def split(first, second, count):
    noise = power(first - second, count) / 2
    return power((first + second) / 2, count) - noise / 2, noise


def inside(symbols, durations, sounds):
    chosen, start = np.zeros(int(np.sum(durations)), bool), 0
    for symbol, length in zip(symbols, durations):
        if symbol in sounds:
            chosen[start + 1 : start + length - 1] = True
        start += length
    return chosen


def db(value):
    return 10 * np.log10(np.maximum(value, 1e-12))


def gate(found, reference):
    lines = []
    for group in GROUPS:
        level, base = db(found[group]), db(reference[group])
        total, all_bands = db(found[group].sum()) - db(reference[group].sum()), f"all bands {db(found[group].sum()) - db(reference[group].sum()):+.1f} dB"
        if group in MUTED:
            middle = db(found[group][MIDDLE].sum()) - db(reference[group][MIDDLE].sum())
            top = TITLES[int(level.argmax())]
            passed = middle >= -LIMIT and abs(total) <= LIMIT and top == TOP.get(group, top)
            lines.append(f"{'PASS' if passed else 'FAIL'} `{group}`: 1 to 4 kHz {middle:+.1f} dB (limit -{LIMIT:.0f}), {all_bands} (limit ±{LIMIT:.0f}), "
                         f"top band {top} kHz" + (f" (must be {TOP[group]})" if group in TOP else ""))
        else:
            worst = np.abs(level - base)[:-2].max()
            passed = abs(total) <= HARM and worst <= HARM
            lines.append(f"{'PASS' if passed else 'FAIL'} `{group}`, no harm: {all_bands}, largest band difference below 6 kHz {worst:.1f} dB (limit ±{HARM:.0f} for the two)")
    return lines


def test():
    tone = np.sin(2 * np.pi * 750 * np.arange(200 * HOP) / RATE)
    harmonic, noise = split(*(tone + 0.1 * np.random.default_rng(0).standard_normal((2, len(tone)))), 200)
    assert abs(db(harmonic.sum() / noise.sum()) - db(0.5 / 0.01)) < 0.5
    assert bands(power(tone, 200)).sum(0).argmax() == 0 and inside(["a", "s", "a"], [2, 4, 2], ("s",)).tolist() == [0, 0, 0, 1, 1, 0, 0, 0]
    same = {group: np.array([1.0, 2, 3, 9 if group == "ʃ" else 4, 5 if group == "ʃ" else 9, 1, 1]) for group in GROUPS}
    assert all(line.startswith("PASS") for line in gate(same, same))
    quiet = {**same, "ʃ": same["ʃ"] * np.array([1, 0.1, 0.1, 0.1, 1, 1, 1]), "h": same["h"] * 2}
    assert [line[:4] for line in gate(quiet, same)] == ["PASS", "FAIL", "PASS", "PASS", "PASS", "FAIL", "PASS", "PASS"]


test()


def main():
    parser = argparse.ArgumentParser(description="Band levels of s, ʃ, f, θ and of the sounds that must not change, by decoder branch, against the reader.")
    parser.add_argument("sources", nargs="*", metavar="NAME=PATH", help="an ONNX file, or a folder with the audio of the ClArTTS clips")
    parser.add_argument("--reference", metavar="NAME=FILE.onnx", help="the gate: each other ONNX file against this one")
    parser.add_argument("--split", default="validation", choices=("test", "validation"))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    rows = [json.loads(line) for line in (T7 / "pass2" / f"{args.split}.jsonl").read_text(encoding="utf-8").splitlines()]
    reader = T7.parent / T7.name.removeprefix("t7-")
    given = [item.split("=", 1) for item in ([args.reference] if args.reference else []) + args.sources]
    names = [("reader", str(reader)), *((name, os.path.expanduser(path)) for name, path in given)]
    one = np.array([1.0], np.float32)
    found = {}

    def add(name, spectrum, symbols, durations, level):
        for group, sounds in {**GROUPS, PAUSE: set(symbols) - SPEECH}.items():
            found.setdefault(name, {}).setdefault(group, []).append(bands(spectrum[inside(symbols, durations, sounds)]) / level)

    def speech(spectrum, symbols, durations):
        return spectrum[np.repeat([symbol in SPEECH for symbol in symbols], durations)].sum(1).mean()

    for name, path in names:
        if path.endswith(".onnx"):
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = args.threads
            ort.set_seed(0)
            session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        else:
            listing = Path(path) / f"{args.split}.jsonl"
            audio = {row["id"]: row["audio"] for row in map(json.loads, listing.read_text(encoding="utf-8").splitlines())} if listing.exists() else {}
        for row in rows:
            symbols = row["symbols"].split()
            if path.endswith(".onnx"):
                feeds = {"tokens": np.array([row["tokens"]], np.int64), "stress": np.array([row["stress"]], np.int64),
                         "voice": np.array([0], np.int64), "speed": one, "pitch_shift": one * 0, "pitch_range": one}
                (first, durations), (second, same) = (session.run(["audio", "durations"], feeds) for call in range(2))
                assert (durations == same).all() and not np.array_equal(first, second), "two calls must give the same durations and a different noise"
                durations, count = durations[0], int(durations.sum())
                first, second = first[0].astype(np.float64), second[0].astype(np.float64)
                level = speech(power(first, count), symbols, durations)
                add(name, power(first, count), symbols, durations, level)
                for branch, spectrum in zip(("harmonic branch", "noise branch"), split(first, second, count)):
                    add(f"{name}: {branch}", spectrum, symbols, durations, level)
            else:
                with wave.open(str(Path(path) / audio.get(row["id"], f"{args.split}/{row['id']}.wav"))) as file:
                    assert file.getframerate() == RATE and file.getsampwidth() == 2 and file.getnchannels() == 1
                    samples = np.frombuffer(file.readframes(file.getnframes()), np.int16) / 32768
                spectrum = power(samples, row["frames"])
                add(name, spectrum, symbols, row["durations"], speech(spectrum, symbols, row["durations"]))
    count = {name: {group: sum(map(len, values)) for group, values in groups.items()} for name, groups in found.items()}
    mean = {name: {group: np.concatenate(values).mean(0) for group, values in groups.items()} for name, groups in found.items()}
    print(f"The {len(rows)} ClArTTS {args.split} clips. Frames of {HOP} samples, Hann window, no overlap; the first and the last frame of each sound are not used.")
    print("Level: mean power of the frames, dB against the mean frame power of the speech of the clip (branch rows: of the full export).")
    print("Reader and audio folders: alignment frames. Models: their own durations; the branches from two calls with new noise.\n")
    for group in (*GROUPS, PAUSE):
        print(f"## `{group}`\n")
        print("| Source | Frames | All bands | " + " | ".join(f"{title} kHz" for title in TITLES) + " |")
        print("| --- |" + " ---: |" * (len(TITLES) + 2))
        for name in found:
            print(f"| {name} | {count[name][group]} | {db(mean[name][group].sum()):.1f} | " + " | ".join(f"{v:.1f}" for v in db(mean[name][group])) + " |")
        print()
    if args.reference:
        reference = args.reference.split("=", 1)[0]
        for name, path in names:
            if path.endswith(".onnx") and name != reference:
                print(f"## Gate: {name} against {reference}\n")
                lines = gate(mean[name], mean[reference])
                print("\n".join(f"- {line}" for line in lines))
                print(f"- {'PASS' if all(line.startswith('PASS') for line in lines) else 'FAIL'}: {name}\n")


if __name__ == "__main__":
    main()
