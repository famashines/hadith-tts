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
import json
import os
import time
import urllib.request
import zipfile

import align
import clips as T7
import eval as E

import numpy as np
import onnxruntime as ort
import torch
from scipy.signal import resample_poly

DNSMOS_URL = "https://raw.githubusercontent.com/microsoft/DNS-Challenge/785ab12275d5cf9341c5e946b0eee9f8825ece3b/DNSMOS/DNSMOS/sig_bak_ovr.onnx"
DNSMOS_SHA256 = "269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd"
UTMOS_CODE = "ed25eacbfa42b99156c36ebec67a733b5dbb9b79"
UTMOS_CODE_URL = f"https://codeload.github.com/tarepan/SpeechMOS/zip/{UTMOS_CODE}"
UTMOS_CODE_SHA256 = "2c948956d7b07b4f7eed11e249fed5a1b617802749f5a55a200c11dcbd271ed6"
UTMOS_SHA256 = "38aa51ab79e2a4e09a1449758a4b37e9cbb2e8235a49662a732d33a9ba1e9bff"
STORE = align.CACHE / "quality"
RATE, HOP, WINDOW, SCORE_RATE, DNSMOS_SECONDS = 24000, 256, 1024, 16000, 9.01
LEVEL_DB = -23.0
PAUSES = frozenset((",", ".", "?", "!", ";", ":", "<bos>", "<eos>", "<sp>"))
MEASURES = (("SIG", "DNSMOS speech (SIG)"), ("BAK", "DNSMOS background (BAK)"), ("OVRL", "DNSMOS overall (OVRL)"),
            ("UTMOS", "UTMOS naturalness"), ("floor", "Pauses below speech, dB"), ("high_speech", "Above 8 kHz in speech, dB"),
            ("high_pause", "Above 8 kHz in pauses, dB"),
            ("cpp", "Cepstral peak prominence in vowels, dB"), ("flat", "Spectral flatness 1 to 4 kHz in vowels, dB"))
VOWELS = frozenset(("a", "i", "u", "aː", "iː", "uː"))
EDGES = (0, 300, 1000, 2000, 4000, 8000, 12001)
BANDS = ("below 300 Hz", "300 to 1,000 Hz", "1,000 to 2,000 Hz", "2,000 to 4,000 Hz", "4,000 to 8,000 Hz", "above 8,000 Hz")
PERIODS = slice(RATE // 400, RATE // 70 + 1)
TIMBRE = tuple((f"band{k}", f"{title}, dB") for k, title in enumerate(BANDS))


def check(path, pin):
    digest = E.sha256(path)
    assert digest == pin, f"{path} has SHA-256 {digest}, the pin is {pin}"
    return str(path)


def download(url, name, pin):
    path = STORE / name
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    return check(path, pin)


def dnsmos():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(download(DNSMOS_URL, "sig_bak_ovr.onnx", DNSMOS_SHA256), options, providers=["CPUExecutionProvider"])
    fits = ([-0.08397278, 1.22083953, 0.0052439], [-0.13166888, 1.60915514, -0.39604546], [-0.06766283, 1.11546468, 0.04602535])

    def score(audio):
        size = int(DNSMOS_SECONDS * SCORE_RATE)
        while len(audio) < size:
            audio = np.append(audio, audio)
        hops = int(np.floor(len(audio) / SCORE_RATE) - DNSMOS_SECONDS) + 1
        parts = [audio[k * SCORE_RATE:k * SCORE_RATE + size] for k in range(hops)]
        raw = [session.run(None, {"input_1": part[None].astype(np.float32)})[0][0] for part in parts if len(part) == size]
        return {name: float(np.mean([np.polyval(fit, row[k]) for row in raw])) for k, (name, fit) in enumerate(zip(("SIG", "BAK", "OVRL"), fits))}

    return score


def utmos():
    torch.hub.set_dir(str(STORE / "torch-hub"))
    with zipfile.ZipFile(download(UTMOS_CODE_URL, "speechmos.zip", UTMOS_CODE_SHA256)) as archive:
        archive.extractall(STORE)
    predictor = torch.hub.load(str(STORE / f"SpeechMOS-{UTMOS_CODE}"), "utmos22_strong", source="local")
    check(STORE / "torch-hub" / "checkpoints" / "utmos22_strong_step7459_v1.pt", UTMOS_SHA256)

    def score(audio):
        with torch.inference_mode():
            return {"UTMOS": float(predictor(torch.from_numpy(audio.astype(np.float32))[None], SCORE_RATE)[0])}

    return score


def db(power):
    return 10 * np.log10(power + 1e-12)


def peak_prominence(spectrum):
    cepstrum = 20 * np.log10(np.abs(np.fft.irfft(10 * np.log10(spectrum + 1e-12))) + 1e-12)[:, PERIODS]
    quefrency = np.arange(cepstrum.shape[1])
    slope, start = np.polyfit(quefrency, cepstrum.T, 1)
    peak = cepstrum.argmax(axis=1)
    return cepstrum.max(axis=1) - (slope * peak + start)


def facts(audio, symbols, durations):
    pause = np.repeat([symbol in PAUSES for symbol in symbols], durations)
    assert len(pause) * HOP == len(audio), "the durations do not give the audio length"
    padded = np.pad(audio, (WINDOW // 2 - HOP // 2, WINDOW // 2 + HOP // 2))
    frames = np.lib.stride_tricks.sliding_window_view(padded, WINDOW)[::HOP][:len(pause)]
    spectrum = np.abs(np.fft.rfft(frames * np.hanning(WINDOW))) ** 2
    total = spectrum.sum(axis=1)
    high = spectrum[:, np.fft.rfftfreq(WINDOW, 1 / RATE) >= 8000].sum(axis=1)
    power = (audio.reshape(-1, HOP) ** 2).mean(axis=1)
    inner = pause & np.roll(pause, 1) & np.roll(pause, -1)
    speech = ~pause
    hertz = np.fft.rfftfreq(WINDOW, 1 / RATE)
    found = {"level": db(power[speech].mean()), "high_speech": db(high[speech].sum() / total[speech].sum())}
    for k, (low, top) in enumerate(zip(EDGES, EDGES[1:])):
        found[f"band{k}"] = db(spectrum[speech][:, (hertz >= low) & (hertz < top)].sum() / total[speech].sum())
    vowel = np.repeat([symbol in VOWELS for symbol in symbols], durations)
    if vowel.any():
        middle = spectrum[vowel][:, (hertz >= 1000) & (hertz < 4000)] + 1e-12
        found["cpp"] = np.median(peak_prominence(spectrum[vowel]))
        found["flat"] = np.median(10 * np.log10(np.exp(np.log(middle).mean(axis=1)) / middle.mean(axis=1)))
    if inner.any():
        found["floor"] = db(power[speech].mean()) - db(np.median(power[inner]))
        found["high_pause"] = db(high[inner].sum() / total[inner].sum())
    return found


def test_facts():
    tone = np.sin(2 * np.pi * 440 * np.arange(20 * HOP) / RATE)
    tone[:10 * HOP] *= 0.01
    found = facts(tone, [".", "a"], [10, 10])
    assert abs(found["floor"] - 40) < 1 and found["high_speech"] < -30
    assert found["band1"] > -0.1 and found["band3"] < -30
    buzz = np.tile(np.eye(1, 200)[0], 26)[:20 * HOP]
    noise = np.random.default_rng(0).standard_normal(20 * HOP)
    assert facts(buzz + 1e-3 * noise, ["a"], [20])["cpp"] > facts(noise, ["a"], [20])["cpp"] + 6


test_facts()


def reader_clips(rows):
    for row in rows:
        wave = torch.load(align.FEATURES / row["path"], weights_only=True)["wave"].numpy()
        yield wave.astype(np.float64), row["symbols"].split(), row["durations"]


def folder_clips(folder, rows):
    for row in rows:
        yield T7.read(folder, row), row["symbols"].split(), row["durations"]


def model_clips(path, rows, voice=0):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    ort.set_seed(0)
    session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
    one = np.array([1.0], np.float32)
    for row in rows:
        audio, durations = session.run(["audio", "durations"], {
            "tokens": np.array([row["tokens"]], np.int64), "stress": np.array([row["stress"]], np.int64),
            "voice": np.array([voice], np.int64), "speed": one, "pitch_shift": one * 0, "pitch_range": one})
        symbols = row["symbols"].split() if isinstance(row["symbols"], str) else row["symbols"]
        yield audio[0].astype(np.float64), symbols, durations[0]


def measure(clips, scorers):
    found = []
    for audio, symbols, durations in clips:
        row = facts(audio, symbols, durations)
        scaled = resample_poly(audio, 2, 3) * 10 ** ((LEVEL_DB - row["level"]) / 20)
        scaled = np.clip(scaled, -1, 1)
        for scorer in scorers:
            row |= scorer(scaled)
        found.append(row)
    return found


def cell(rows, key):
    values = np.array([row[key] for row in rows if key in row])
    if not len(values):
        return "-"
    return f"{values.mean():.2f} ± {1.96 * values.std(ddof=1) / np.sqrt(len(values)):.2f}" if len(values) > 1 else f"{values[0]:.2f}"


def difference(found, reader, key):
    return [{key: ours[key] - theirs[key]} for ours, theirs in zip(found, reader, strict=True) if key in ours and key in theirs]


def main():
    parser = argparse.ArgumentParser(description="Voice quality and noise: the reader, tiny-voca-ar and our models on the same texts.")
    parser.add_argument("--model", action="append", default=[], metavar="NAME=FILE.onnx")
    parser.add_argument("--clips", action="append", default=[], metavar="NAME=FOLDER",
                        help="wav files with the names of the test clips, for example a denoised copy")
    parser.add_argument("--name", default="quality", help="name of the results file")
    parser.add_argument("--limit", type=int, help="first N clips only, to test the script")
    parser.add_argument("--split", default="test", choices=("test", "validation"), help="ClArTTS clips to measure")
    parser.add_argument("--voice", type=int, default=0, help="the number of the voice in each --model (default 0)")
    args = parser.parse_args()
    torch.set_num_threads(2)
    STORE.mkdir(parents=True, exist_ok=True)
    rows = align.jsonl(align.PASS2 / f"{args.split}.jsonl")[:args.limit]
    sources = [("reader", lambda: reader_clips(rows))]
    if args.split == "test":
        other_path, other_rows, _ = E.arabic_rows()
        by_text = {row["text"]: row for row in other_rows}
        sources.append(("tiny-voca-ar 7001", lambda: model_clips(other_path, [by_text[row["text"]] for row in rows])))
    sources += [(name, lambda folder=folder: folder_clips(folder, rows)) for name, folder in T7.sources(args.clips)]
    sources += [(name, lambda path=path: model_clips(path, rows, args.voice)) for name, path in T7.sources(args.model)]
    scorers = [dnsmos(), utmos()]
    results = {}
    for name, clips in sources:
        started = time.time()
        results[name] = measure(clips(), scorers)
        print(f"{name}: {len(results[name])} clips, {(time.time() - started) / 60:.0f} min", flush=True)
    (STORE / "clips.json").write_text(json.dumps({name: [{k: float(v) for k, v in row.items()} for row in found] for name, found in results.items()}))
    others = [name for name in results if name != "reader"]
    timbre = [
        "",
        "## Timbre",
        "",
        "The long-term spectrum of the speech frames (pauses out): the share of each band in the speech energy of the clip.",
        "`reader` gives the share in dB. The other columns give the difference from the reader on the same text, in dB:",
        "plus is more energy than the reader has in that band.",
        "",
        "| Measure | reader | " + " | ".join(f"{name} minus reader" for name in others) + " |",
        "| --- |" + " ---: |" * len(results),
        *(f"| {title} | {cell(results['reader'], key)} | "
          + " | ".join(cell(difference(results[name], results["reader"], key), key) for name in others) + " |" for key, title in TIMBRE),
        "",
        "`tiny-voca-ar` is another voice, so its bands do not compare with this reader.",
    ]
    report = [
        "# Voice quality and noise",
        "",
        f"The {len(rows)} ClArTTS {args.split} clips that the data step accepted. Mean ± 95% interval over the clips. A higher score is better; for",
        "`Pauses below speech` a higher value is less noise in the pauses. For the peak prominence (clear harmonics) and the",
        "flatness (near 0 dB is like noise) in vowels, a value nearer to the reader is better.",
        "",
        "| Measure | " + " | ".join(results) + " |",
        "| --- |" + " ---: |" * len(results),
        *(f"| {title} | " + " | ".join(cell(found, key) for found in results.values()) + " |" for key, title in MEASURES),
        *timbre,
        "",
        "- Reader: the training signal (24 kHz, high-pass 70 Hz). Models: the same texts and sounds. `tiny-voca-ar`: the same",
        "  model design, trained by others on clean synthetic audio; its own front end.",
        f"- Scores are on 16 kHz audio with the speech at {LEVEL_DB:.0f} dBFS. Signal facts are on the 24 kHz audio, with the",
        "  pause and speech frames of the alignment (reader) or of the model's durations.",
        f"- Date: {time.strftime('%Y-%m-%d')}. Command: `uv run quality.py --split {args.split} --voice {args.voice} --name {args.name} "
        + " ".join([f"--model {name}={os.path.basename(path)}" for name, path in T7.sources(args.model)]
                   + [f"--clips '{name}={os.path.basename(path.rstrip('/'))}'" for name, path in T7.sources(args.clips)]) + "`. CPU, 2 threads.",
        "",
    ]
    (E.ROOT / "results" / f"{args.name}.md").write_text("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    main()
