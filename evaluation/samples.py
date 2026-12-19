import json
import subprocess

import numpy as np

from evaluation import corpus, pipeline, qaala, signal
from evaluation.qaala import Settings
from hadith_tts import hadith

PLAYER = corpus.ROOT / "site" / "public" / "player"
PUBLISHED = (("tirmidhi", "441"), ("bukhari", "1"), ("tirmidhi", "3149"))
SHOWN = ("peak", "true peak", "rms", "lufs", "clipped", "f0 median", "f0 low", "f0 high", "seconds", "pause share", "pause ms", "low end", "jitter end", "hnr", "cpp")


def decoded(path):
    found = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(signal.RATE), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(found, np.float32)


def text_of(book, number):
    return next(row["text"] for row in hadith.load(book) if str(row["hadithnumber"]) == number)


def published():
    found = {}
    for book, number in PUBLISHED:
        row = {}
        for voice in (1, 0):
            for label, settings in (("processed", Settings(voice=voice)), ("raw", Settings(voice=voice, lift=0.0, tail=0.0))):
                speech = qaala.read(text_of(book, number), settings, (book, number))
                facts = signal.full(speech)
                facts["raw peak"] = 20 * np.log10(float(np.abs(speech.raw).max()))
                facts["pauses"] = signal.pauses(speech.audio)
                row[f"voice {voice}, {label}"] = facts
            file = PLAYER / f"{book}-{number}{'-voice1' if voice else ''}.m4a"
            if file.exists():
                audio = decoded(file)
                facts = signal.describe(audio)
                facts["pauses"] = signal.pauses(audio)
                row[f"voice {voice}, AAC of the site"] = facts
        found[f"{book} {number}"] = row
    return found


def times_agree(book="tirmidhi", number="441"):
    from hadith_tts import frontend

    page = json.loads((PLAYER / f"{book}-{number}-voice1.json").read_text(encoding="utf-8"))
    source, parts = qaala.parts_of(text_of(book, number), row=(book, number))
    speech = qaala.read(text_of(book, number), Settings(), (book, number))
    durations = [speech.durations[speech.parts == part].tolist() for part in range(len(parts))]
    words = frontend.timeline(source, parts, durations).words
    return len(words), sum((word.start_ms, word.end_ms) == (shown["start_ms"], shown["end_ms"]) for word, shown in zip(words, page["words"], strict=True))


def long_form(rows, settings=Settings()):
    found = []
    for row in rows:
        speech = pipeline.synthesize(pipeline.rows_for(row, settings), settings)
        vowel, part = signal.vowel_frames(speech), np.repeat(speech.parts, speech.durations)
        at, values = 0, []
        for number, gap in enumerate(speech.gaps):
            size = int(speech.durations[speech.parts == number].sum()) * signal.HOP
            piece = speech.audio[at:at + size].astype(np.float64)
            chosen = speech.pitch[(part == number) & vowel]
            sounds = sum(symbol not in signal.SILENT for symbol, own in zip(speech.symbols, speech.parts) if own == number)
            quiet = sum(int(size_) for symbol, size_, own in zip(speech.symbols, speech.durations, speech.parts) if own == number and symbol in signal.SILENT)
            power = (signal.frames(piece)[signal.speech_mask(piece)] ** 2).mean()
            values.append((at / signal.RATE, float(signal.tones(np.median(chosen))), float(signal.db(power)), sounds / ((size / signal.HOP - quiet) * signal.STEP)))
            at += size + int(gap)
        if len(values) > 3:
            table = np.array(values)
            found.append({"id": row["id"], "parts": len(table), "seconds": at / signal.RATE, **{f"{name} per minute": float(60 * np.polyfit(table[:, 0], table[:, k], 1)[0]) for k, name in ((1, "pitch"), (2, "level"), (3, "rate"))},
                          **{f"{name} spread": float(table[:, k].std()) for k, name in ((1, "pitch"), (2, "level"), (3, "rate"))}})
    return found
