import json
import os
from pathlib import Path

import numpy as np
import soundfile
import soxr

T7 = Path(os.environ.get("HADITH_TTS_T7") or Path.home() / ".cache" / "hadith-tts" / "t7-clartts-24k-hp70")
RATE, HOP = 24000, 256


def rows(limit=None, split="test"):
    return [json.loads(line) for line in (T7 / "pass2" / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()][:limit]


def fit(audio, size):
    assert abs(len(audio) - size) <= 4 * HOP, f"{len(audio)} samples, the clip has {size}"
    return np.pad(audio[:size], (0, max(size - len(audio), 0)))


assert list(fit(np.ones(3), 5)) == [1, 1, 1, 0, 0] and len(fit(np.ones(7), 5)) == 5


def read(folder, row):
    audio, rate = soundfile.read(Path(folder).expanduser() / f"{row['id']}.wav", dtype="float64", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != RATE:
        audio = soxr.resample(audio, rate, RATE)
    return fit(audio, row["frames"] * HOP)


def sources(items):
    return [item.split("=", 1) for item in items]
