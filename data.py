# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "huggingface-hub",
#     "numpy",
#     "pyarrow",
#     "scipy",
#     "soxr",
# ]
# ///
import collections
import hashlib
import json
import os
import re
import subprocess
import sys
import unicodedata
import wave
from pathlib import Path

CACHE = Path.home() / ".cache" / "hadith-tts"
os.environ["HF_HOME"] = str(CACHE / "huggingface")

import numpy as np
import pyarrow.parquet as pq
import soxr
from huggingface_hub import hf_hub_download
from scipy.signal import butter, correlate, sosfiltfilt

from hadith_tts.frontend import phonemize
from hadith_tts.phones import ARABIC_PHONES, MARKS, char_class

CLARTTS = ("MBZUAI/ClArTTS", "2f6e820abba8b5168b346c43479a324d8d37e35a")
RATE = 24000
HIGH_PASS_HZ, HIGH_PASS_ORDER = 70, 4
DENOISE = os.environ.get("HADITH_TTS_DENOISE", "")
NOISE_PROFILE_S, FILTER_DELAY = 0.1, 600
ALIGNED = CACHE / f"t7-clartts-24k-hp{HIGH_PASS_HZ}" / "pass2"
HOP, PROFILE_FRAMES = 256, 10
LOW_TAPS = 241
LOW_BAND = int(os.environ.get("HADITH_TTS_DENOISE_BELOW") or 0) if DENOISE else 0
OUT = CACHE / (f"clartts-24k-hp{HIGH_PASS_HZ}" + (f"-afftdn{DENOISE}" if DENOISE else "") + (f"-low{LOW_BAND}" if LOW_BAND else ""))
ROWS = {"test": 205, "train": 9500}
SPEAKER = "clartts"
REMOVED = Path(__file__).resolve().parent / "results" / "clartts-removed.tsv"
VALIDATION_ONE_IN = 50
SPLIT_PINS = {"train": (9010, "7bc1eb74fcb33d120aefea14def120ee174a2a8e6ecfce4e3eb13426ddcec86c"),
              "validation": (179, "3d9991be8f3f350d3e0b650582d1fdfd912f4a4a5d858a122ff7ee9609ccd348"),
              "test": (205, "7260d5a277352094e7acaab60cc021f2081172af2e2214be3321c284155903f7")}
MARK = re.compile(f"[{''.join(MARKS)}]")
ANNOUNCEMENT = {
    "LibriVox announcement, start": re.compile("ليبر|ليفر|لربري|بوكس|تسجيل|تسحيل|المجال العام|للمشارك|الموقع|نقطة أو?ر|^أرك "),
    "LibriVox announcement, end": re.compile("نهاية المقطع"),
}
FILES = ["data/test-00000-of-00001.parquet"] + [f"data/train-{i:05d}-of-00026.parquet" for i in range(26)]
SHA256 = """
544164c6a4d48d6f2aff2c88419d7dcd453db93ff17948d7612f0099f238cd88
acd3529ab9d71fe6e4f950d80ba7e9770b9f54cce13a4df42f361ccb28009711
5617ff7d584df18135cd236cdef0ec9a81f5abcd82e5d6f0e42db56a69bdc268
55c3372277afdae3386f394d6017e06b46e11e385ecad65eefc6a0ca5dfd1227
ce6b892439e7310f16c5211f452f5e2234fea3b3c7e04240d411c5a814dde022
0807fa8615786cc890661f410abef5bdb400827a268cb1954258f10fb1a66250
24937054cb76ecd5a3e90a275e862e354a1714bc95e654065910922fc020250f
23d5e4b416d2ab9718454357d0f055fb9bbd3960b64cee6d0faa34f58b6f8e72
6828cb6b21d2d4d848132af5f53c8d6d8217957634ca4329a4bfb55dea0f3948
b5972cd26c30f320a21480e79ec31a799b6b6841c444b5e5fe87d117b3ecb200
f92938b02e811190c7ca73906baefdd78093848a295141ba42fb7f925688d7a5
6f3ab1f918137b6ee0ad869424d1a52143f8abb4bef4f18d6e5292429e2d64c1
853959e05ba5a86b383f5f2d48980d72dbd434036884a69713755bed82d45414
95d1584382ece0aa7ba39073a47b26bb2f6c9f7ef9dce315bda66b392d1de6bb
32b8f95f29024300c7a495a1c430feb7bc7a05d83408fd02ed1e857d8856c3ef
797e37889a757f75d058e4afd06f89be295ee11be19a0ff63ecf8e329bbfd80c
a640fcd58b46fc6491324383ceaa88a858ef000a0e7e5f169f406fac6fbbcd7a
af5623f37e171d3d8bd08ee3d39d1a57e3c612c1191c9149fd64dd238cf576e9
1ed9e203f18f4bb5776fdddaa9d5a3a35722846c9d6b3912305ff92e45b5c036
a7725aa3bec62da7dcf6612f6a9f9007c460a4c957fa42d966676dc564575586
e0c9021530577de89c62be8146ea326ea54d977c270d554d06fda35915f26717
3ec4105bb24ce76a6785310e82e233c3a53110496d30f5e9fc4a618e8868907b
38062f52f34d1e954ad7b32135dbf16701e2bbdf6375efedb835549097007ac2
ec2ca615c2ef0a9f28dfc2cbf6cce72e5433cc7ecbf1065b0261de42d28c17d1
f488675fa6eae3a56db41d0ef061405422a153bd8c41b644025bc89f14107d41
ec392eaa0e616695ca59e65df68fda26da43cf0d6d592c43515429eb4f4cdc4f
97688fbd00d8559bbe8a8586960e95a7d914ed369410ddaf66c045a24e77851b
""".split()


def parquets():
    for name in FILES:
        path = hf_hub_download(CLARTTS[0], name, revision=CLARTTS[1], repo_type="dataset")
        yield name.split("/")[1].split("-")[0], name, path


def download():
    rows, size = collections.Counter(), 0
    for (split, name, path), pin in zip(parquets(), SHA256, strict=True):
        with open(path, "rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if digest != pin:
            sys.exit(f"FAIL: {name} has SHA-256 {digest}, pin {pin}")
        rows[split] += pq.ParquetFile(path).metadata.num_rows
        size += os.path.getsize(path)
    print(f"files {len(FILES)}  bytes {size}  train {rows['train']}  test {rows['test']}")
    if rows != ROWS:
        sys.exit(f"FAIL: row counts {dict(rows)}, pins {ROWS}")
    print(f"PASS: {len(FILES)} files at {CLARTTS[1]}, hashes and row counts agree with the pins")


def clips():
    seen = set()
    for split, name, path in parquets():
        for row in pq.read_table(path, columns=["file", "text", "duration"]).to_pylist():
            file = row["file"]
            if Path(file).name != file or not file.endswith(".wav") or file in seen:
                sys.exit(f"FAIL: file name {file!r} in {name} is not safe or not unique")
            seen.add(file)
            yield split, row


def chars():
    counts, in_clips, example = collections.Counter(), collections.Counter(), {}
    total = 0
    for _, row in clips():
        total += len(row["text"])
        counts.update(row["text"])
        in_clips.update(set(row["text"]))
        for word in row["text"].split():
            for char in word:
                example.setdefault(char, word)
    classes, kinds = collections.Counter(), collections.Counter()
    for char, count in counts.items():
        classes[char_class(char)] += count
        kinds[char_class(char)] += 1
    for name in ("letter", "mark", "pause", "space", "dropped", "damaged", None):
        print(f"{name or 'no class':8} {kinds[name]:3} code points {classes[name]:9} characters")
    assert sum(classes.values()) == total
    if not kinds[None]:
        return print(f"PASS: each of the {total} characters has a class")
    for char, count in counts.most_common():
        if char_class(char) is None:
            print(f"U+{ord(char):04X} {unicodedata.name(char, '?')}: {count} characters, "
                  f"{in_clips[char]} clips, example {example.get(char, repr(char))}")
    sys.exit(f"FAIL: {kinds[None]} code points have no class in hadith_tts/phones.py")


def delay(before, after, reach=RATE // 5):
    middle = len(before) - 1
    match = correlate(after.astype(np.float64), before.astype(np.float64), "full", "fft")
    return int(np.argmax(match[middle - reach:middle + reach + 1])) - reach


def quiet_pause(symbols, durations, pcm):
    pause = np.repeat([symbol not in ARABIC_PHONES for symbol in symbols], durations)
    power = (np.pad(pcm.astype(np.float64), (0, len(pause) * HOP - len(pcm))).reshape(-1, HOP) ** 2).sum(axis=1)
    inner = pause & np.roll(pause, 1) & np.roll(pause, -1)
    inner[len(pcm) // HOP:] = False
    window = np.ones(PROFILE_FRAMES)
    runs = np.convolve(inner, window, "valid") == PROFILE_FRAMES
    if not runs.any():
        return pcm[:0]
    start = int(np.argmin(np.where(runs, np.convolve(power, window, "valid"), np.inf))) * HOP
    return pcm[start:start + PROFILE_FRAMES * HOP]


def denoise(pcm, reduction, alignment=None):
    noise = quiet_pause(*alignment, pcm) if alignment else pcm[:0]
    chain = (f"apad=pad_len={FILTER_DELAY},asendcmd=c='0.0 afftdn sn start;{len(noise) / RATE or NOISE_PROFILE_S} afftdn sn stop',"
             f"afftdn=nr={reduction}:nf=-50,atrim=start_sample={FILTER_DELAY + len(noise)}")
    done = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-threads", "1", "-f", "s16le", "-ar", str(RATE), "-ac", "1", "-i", "-",
                           "-af", chain, "-f", "s16le", "-"], input=np.concatenate([noise, pcm]).tobytes(), capture_output=True, check=True)
    clean = np.frombuffer(done.stdout, "<i2")
    assert len(clean) == len(pcm), f"the filter changed the length from {len(pcm)} to {len(clean)} samples"
    assert not delay(pcm, clean), f"the filter moved the signal by {delay(pcm, clean)} samples"
    return clean


def low_band(pcm, clean, cutoff):
    taps = np.arange(LOW_TAPS) - LOW_TAPS // 2
    kernel = np.sinc(2 * cutoff / RATE * taps) * np.blackman(LOW_TAPS)
    change = np.convolve(clean.astype(np.float64) - pcm, kernel / kernel.sum(), "same")
    return np.clip(np.round(pcm + change), -32768, 32767).astype("<i2")


def alignments():
    return {row["id"]: (row["symbols"].split(), row["durations"]) for path in sorted(ALIGNED.glob("*.jsonl"))
            if "rejected" not in path.name and path.name != "phonemes.jsonl"
            for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def convert():
    done = 0
    high_pass = butter(HIGH_PASS_ORDER, HIGH_PASS_HZ, "highpass", fs=RATE, output="sos")
    aligned = alignments() if DENOISE else {}
    for split, _, path in parquets():
        (OUT / split).mkdir(parents=True, exist_ok=True)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8, columns=["file", "audio", "sampling_rate"]):
            for file, samples, rate in zip(batch["file"].to_pylist(), batch["audio"], batch["sampling_rate"].to_pylist()):
                target = OUT / split / file
                if target.exists():
                    continue
                source = samples.values.to_numpy()
                clean = sosfiltfilt(high_pass, soxr.resample(source, rate, RATE))
                pcm = np.clip(np.round(clean * 32768), -32768, 32767).astype("<i2")
                if DENOISE:
                    cleaned = denoise(pcm, DENOISE, aligned.get(Path(file).stem))
                    pcm = low_band(pcm, cleaned, LOW_BAND) if LOW_BAND else cleaned
                assert abs(len(pcm) - len(source) * RATE / rate) <= 1, file
                part = target.with_suffix(".part")
                with wave.open(str(part), "wb") as out:
                    out.setnchannels(1)
                    out.setsampwidth(2)
                    out.setframerate(RATE)
                    out.writeframes(pcm.tobytes())
                part.replace(target)
                done += 1
    return done


def audio():
    print(f"converted {convert()} clips in this run")
    rows, seconds, full_scale, manifest = collections.Counter(), collections.Counter(), 0, []
    for split, row in clips():
        with wave.open(str(OUT / split / row["file"]), "rb") as clip:
            if (clip.getframerate(), clip.getnchannels(), clip.getsampwidth()) != (RATE, 1, 2):
                sys.exit(f"FAIL: {row['file']} is not {RATE} Hz, mono, 16 bit")
            pcm = np.frombuffer(clip.readframes(clip.getnframes()), "<i2")
        length = len(pcm) / RATE
        if abs(length - row["duration"]) > 0.05:
            sys.exit(f"FAIL: {row['file']} is {length:.3f} s, the dataset says {row['duration']} s")
        full_scale += int(np.count_nonzero((pcm == 32767) | (pcm == -32768)))
        rows[split] += 1
        seconds[split] += length
        manifest.append({"split": split, "file": row["file"], "text": row["text"], "seconds": round(length, 4)})
    files = sum(1 for _ in OUT.glob("*/*.wav"))
    if rows != ROWS or files != sum(ROWS.values()):
        sys.exit(f"FAIL: {dict(rows)} clips and {files} files, pins {ROWS}")
    part = OUT / "manifest.part"
    part.write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in manifest), encoding="utf-8")
    part.replace(OUT / "manifest.jsonl")
    for split in ("train", "test"):
        print(f"{split:5} {rows[split]:5} clips {seconds[split] / 3600:6.2f} hours")
    print(f"samples at full scale {full_scale}")
    print(f"PASS: {files} clips at {RATE} Hz, mono, 16 bit, high-pass {HIGH_PASS_HZ} Hz"
          + (f", noise reduction {DENOISE} dB" if DENOISE else "") + (f" below {LOW_BAND} Hz" if LOW_BAND else "") + f" in {OUT}")


def removal(text, test_texts):
    bare = MARK.sub("", text)
    for reason, rule in ANNOUNCEMENT.items():
        if rule.search(bare):
            return reason
    problems = phonemize(text).problems
    if problems:
        return "front end: " + ", ".join(dict.fromkeys(problem for _, problem in problems))
    return "text is in the test split" if text in test_texts else None


def split():
    rows = [json.loads(line) for line in (OUT / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    test_texts = {row["text"].strip() for row in rows if row["split"] == "test"}
    out, removed, reasons = {"train": [], "validation": [], "test": []}, [], collections.Counter()
    for row in rows:
        text = row["text"].strip()
        reason = removal(text, test_texts - {text} if row["split"] == "test" else test_texts)
        name = row["split"]
        if name == "train":
            if reason:
                removed.append((row["file"], reason))
                reasons[reason.split(":")[0]] += 1
                continue
            if int(hashlib.sha256(text.encode()).hexdigest(), 16) % VALIDATION_ONE_IN == 0:
                name = "validation"
        elif reason:
            reasons["test clips with a reason, kept: " + reason.split(":")[0]] += 1
        out[name].append({"id": row["file"].removesuffix(".wav"), "text": text, "voice_id": SPEAKER, "split": name,
                          "audio": f"{row['split']}/{row['file']}", "source_id": row["file"], "origin": "@".join(CLARTTS)})
    texts = {name: {row["text"] for row in group} for name, group in out.items()}
    shared = sum(len(texts[a] & texts[b]) for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")))
    if shared or len(out["test"]) != ROWS["test"] or len(out["train"]) + len(out["validation"]) + len(removed) != ROWS["train"]:
        sys.exit(f"FAIL: {shared} texts are in two splits, or the counts do not add up")
    pins = {name: (len(group), hashlib.sha256("\n".join(sorted(row["id"] for row in group)).encode()).hexdigest()) for name, group in out.items()}
    moved = [name for name in out if pins[name] != SPLIT_PINS[name]]
    if moved:
        sys.exit(f"FAIL: the clip ids of {', '.join(moved)} are not those of the run t7-clartts-24k-hp70: {[pins[name] for name in moved]}")
    for name, group in out.items():
        part = OUT / f"{name}.part"
        part.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in group), encoding="utf-8")
        part.replace(OUT / f"{name}.jsonl")
    REMOVED.write_text("file\treason\n" + "".join("\t".join(line) + "\n" for line in sorted(removed)), encoding="utf-8")
    for name, group in out.items():
        print(f"{name:10} {len(group):5} clips {len(texts[name]):5} different texts")
    print(f"removed    {len(removed):5} train clips")
    for reason, count in sorted(reasons.items()):
        print(f"  {count:5} {reason}")
    print(f"PASS: no text is in two splits, and each split has the clip ids of the run t7-clartts-24k-hp70; "
          f"inputs for tiny_voca.prepare in {OUT}, removed clips in results/{REMOVED.name}")


if __name__ == "__main__":
    steps = {"download": download, "chars": chars, "audio": audio, "split": split}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        sys.exit("usage: uv run data.py download|chars|audio|split")
    steps[sys.argv[1]]()
