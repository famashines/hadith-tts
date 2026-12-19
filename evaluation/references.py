import concurrent.futures
import json

import numpy as np

from evaluation import pipeline, qaala, score, signal
from evaluation.qaala import CACHE, Settings
from hadith_tts import frontend

PILOT = CACHE / "pilot"
SYSTEMS = {
    "VoxCPM2, voice B1 (teacher of voice 1)": ("voxcpm2-vb1s2", "openbmb/VoxCPM2", "Apache-2.0", "teacher: not independent"),
    "VoxCPM2, voice 3": ("voxcpm2", "openbmb/VoxCPM2", "Apache-2.0", "same model as the teacher"),
    "SILMA TTS": ("silma", "silma-ai/silma-tts", "Apache-2.0", "independent"),
    "Chatterbox multilingual v3": ("chatterbox", "ResembleAI/chatterbox", "MIT", "independent"),
}
GATES = {"WER FastConformer": 0.10, "PER phones": 0.06, "vowel doubtful": 0.03, "double doubtful": 0.08, "contrast doubtful": 0.04}
CAPABILITY = {"words": ("WER FastConformer",), "vowels": ("PER phones", "vowel doubtful"), "doubled consonants": ("double doubtful",), "consonant contrasts": ("contrast doubtful",)}


def texts(kinds=("part",)):
    return [row for row in map(json.loads, (PILOT / "texts.jsonl").open(encoding="utf-8")) if row["kind"] in kinds]


def sounds_of(text):
    found = []
    for part in frontend.cut(text):
        found += [*(["|"] if found else []), *pipeline.marked(part.sounds.symbols)]
    return found


def wave(path):
    import soundfile
    import soxr

    audio, rate = soundfile.read(path, dtype="float32")
    return audio if rate == signal.RATE else soxr.resample(audio, rate, signal.RATE)


def own(row, settings):
    parts = frontend.cut(row["text"])
    return qaala.speak([part.sounds.ids for part in parts], frontend.silences(parts), settings).audio


def describe(item):
    audio, sounds = item
    return signal.describe(audio, sounds)


def judge(rows, audios, name=None, about=None, stages=("signal", "whisper", "fast", "phones", "vowels", "quality")):
    from evaluation import evaluators as V

    found = [{"id": row["id"], "tier": row.get("kind", "part"), "cluster": row["id"], "book": "", "topic": row.get("kind"), "seconds": len(audio) / signal.RATE} for row, audio in zip(rows, audios, strict=True)]
    sounds = [sounds_of(row["text"]) for row in rows]
    words = [pipeline.asr_reference(row) for row in rows]
    if "signal" in stages:
        with concurrent.futures.ProcessPoolExecutor(pipeline.WORKERS) as pool:
            for record, facts in zip(found, pool.map(describe, [(audio, sum(sound != "|" for sound in s)) for audio, s in zip(audios, sounds)])):
                record["signal"] = facts
    for stage, run in (("whisper", V.whisper), ("fast", V.fastconformer)):
        if stage in stages:
            for record, text, (reference, parts) in zip(found, run(audios), words, strict=True):
                record[stage] = {**score.word_errors(reference, pipeline.heard_words(text), parts), "heard": text}
    if "phones" in stages:
        for record, expected, heard in zip(found, sounds, V.phones(audios, sounds), strict=True):
            pipeline.add_phones(record, 0, expected, heard)
    pipeline.add_choices(found, rows, audios)
    if "vowels" in stages:
        for record, margins in zip(found, V.vowels(audios, sounds), strict=True):
            record["vowels"] = [{"part": 0, **row} for row in margins]
    if "quality" in stages:
        for record, values in zip(found, V.quality(audios), strict=True):
            record["quality"] = values
    V.release()
    if name:
        pipeline.save(name, found, about or {}, 0)
    return found


def reader(limit=None):
    import eval as E
    import soxr

    rows, clips = E.clartts()
    rows = [{"id": f"clartts-{k}", "text": row["text"], "kind": "reader"} for k, row in enumerate(rows)][:limit]
    return rows, [soxr.resample(audio, rate, signal.RATE) for audio, rate in clips[:limit]]


def qualify(kinds=("part", "name", "h3")):
    rows = texts(kinds)
    found = {}
    for name, (folder, *_) in SYSTEMS.items():
        present = [row for row in rows if (PILOT / folder / f"{row['id']}.wav").exists()]
        pipeline.log(f"{name}: {len(present)} texts")
        found[name] = judge(present, [wave(PILOT / folder / f"{row['id']}.wav") for row in present], f"reference-{folder}", {"system": name})
    for voice in (1, 0):
        pipeline.log(f"Qaala voice {voice}: {len(rows)} texts")
        found[f"Qaala voice {voice}"] = judge(rows, [own(row, Settings(voice=voice)) for row in rows], f"reference-qaala-voice{voice}", {"system": f"Qaala voice {voice}"})
    lines, clips = reader()
    found["Reader (ClArTTS test recordings)"] = judge(lines, clips, "reference-reader", {"system": "reader"})
    return found


def eligible(rows):
    values = {metric: score.summary(rows, metric) for metric in GATES}
    return {name: all(values[metric] and values[metric]["value"] <= GATES[metric] for metric in metrics) for name, metrics in CAPABILITY.items()}, values


def levels(rows):
    return float(np.median([row["signal"]["lufs"] for row in rows]))
