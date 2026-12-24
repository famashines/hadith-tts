import concurrent.futures
import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from importlib.metadata import version

import numpy as np

from evaluation import corpus, qaala, score, signal
from evaluation.qaala import HOME, MODEL, MODEL_SHA256, Settings

RUNS = HOME / "runs"
STAGES = ("signal", "spectrum", "room", "whisper", "fast", "phones", "vowels", "times", "quality")
HEARD = "the recognisers, UTMOS and DNSMOS get each text at the integrated loudness of the released processing of the same text (QE-21)"
PACKAGES = ("numpy", "onnxruntime", "torch", "torchaudio", "transformers", "faster-whisper", "praat-parselmouth", "librosa", "jiwer", "pyloudnorm")
WORKERS = 8


def log(text):
    print(f"{datetime.datetime.now():%H:%M:%S} {text}", file=sys.stderr, flush=True)


def git(*args):
    return subprocess.run(["git", *args], cwd=corpus.ROOT, capture_output=True, text=True).stdout.strip()


def environment():
    from evaluation import evaluators

    card = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip() if evaluators.device() == "cuda" else None
    return {"commit": git("rev-parse", "HEAD"), "changed files": len(git("status", "--porcelain").splitlines()), "python": platform.python_version(), "machine": platform.platform(), "cpu": os.cpu_count(), "gpu": card,
            "packages": {name: version(name) for name in PACKAGES}, "model": {"file": MODEL.name, "path": str(MODEL), "sha256": qaala.digest(MODEL), "released": qaala.digest(MODEL) == MODEL_SHA256},
            "processing": qaala.fingerprint(), "heard": HEARD,
            "evaluators": {"whisper": "Systran/faster-whisper-large-v3@edaa852e", "fastconformer": "@".join(evaluators.FAST), "phones": "@".join(evaluators.PHONES), "times": "@".join(evaluators.TIMES), "quality": "UTMOS22 strong, DNSMOS P.835"},
            "corpus": hashlib.sha256(corpus.MANIFEST.read_bytes()).hexdigest() if corpus.MANIFEST.exists() else None}


def synthesize(row, settings, model=MODEL):
    return qaala.speak(row["parts"], row["gaps"], settings, model)


def rows_for(row, settings):
    if settings.limit == 150 and settings.most == 10 and settings.stop == 220:
        return row
    from hadith_tts import frontend

    parts = frontend.cut(row["text"], limit=settings.limit, most=settings.most)
    return {**row, "parts": [list(part.sounds.ids) for part in parts], "gaps": frontend.silences(parts, stop=settings.stop), "symbols": [list(part.sounds.symbols) for part in parts]}


def marked(symbols):
    found = []
    for symbol in symbols:
        if symbol not in signal.SILENT:
            found.append(symbol)
        elif symbol != "<sp>" and found and found[-1] != "|":
            found.append("|")
    return found[:-1] if found and found[-1] == "|" else found


def spoken(symbols):
    words, current = [], []
    for symbol in symbols:
        if symbol in signal.SILENT:
            if current:
                words.append(current)
            current = []
        else:
            current.append(symbol)
    return words + ([current] if current else [])


def own_times(speech):
    found = []
    for part in range(len(speech.gaps)):
        chosen = speech.parts == part
        symbols, sizes = [s for s, keep in zip(speech.symbols, chosen) if keep], speech.durations[chosen]
        ends = np.cumsum(sizes) * signal.STEP
        words, current = [], None
        for symbol, size, end in zip(symbols, sizes, ends):
            if symbol in signal.SILENT:
                if current:
                    words.append(tuple(current))
                current = None
            else:
                current = [current[0] if current else end - size * signal.STEP, end]
        found.append(words)
    return found


def by_parts(run):
    def heard(speeches):
        split = [pieces(speech) for speech in speeches]
        texts = iter(run([piece for found in split for piece in found]))
        return [" ".join(next(texts) for _ in found) for found in split]

    return heard


def pieces(speech):
    found, at = [], 0
    for part, gap in enumerate(speech.gaps):
        size = int(speech.durations[speech.parts == part].sum()) * signal.HOP
        found.append(speech.audio[at:at + size])
        at += size + int(gap)
    return found


def signal_job(item):
    row, settings = item
    speech = synthesize(rows_for(row, settings), settings)
    return {**signal.full(speech), "raw peak": 20 * np.log10(float(np.abs(speech.raw).max()) + 1e-12)}


def signals(rows, settings):
    name = hashlib.sha256(json.dumps([qaala.VERSION, 6, settings, qaala.synth.LEVEL[settings.voice], qaala.digest(MODEL)]).encode()).hexdigest()[:16]
    folder = HOME / "signals" / name
    folder.mkdir(parents=True, exist_ok=True)
    path = lambda row: folder / f"{row['id']}-{hashlib.sha256(json.dumps([row['parts'], row['gaps']]).encode()).hexdigest()[:12]}.json"
    todo = [row for row in rows if not path(row).exists()]
    with concurrent.futures.ProcessPoolExecutor(WORKERS) as pool:
        for n, (row, found) in enumerate(zip(todo, pool.map(signal_job, [(row, settings) for row in todo], chunksize=2)), 1):
            path(row).write_text(json.dumps(found, default=float))
            if n % 100 == 0:
                log(f"signal: {n}/{len(todo)}")
    return [json.loads(path(row).read_text()) for row in rows]


def spectrum_job(item):
    row, settings = item
    return signal.spectrum(synthesize(rows_for(row, settings), settings))


def room_job(item):
    row, settings = item
    return signal.room(synthesize(rows_for(row, settings), settings))


def spread_out(job, rows, settings):
    with concurrent.futures.ProcessPoolExecutor(WORKERS) as pool:
        return list(pool.map(job, [(row, settings) for row in rows], chunksize=4))


def loudness(audio):
    import pyloudnorm

    audio = np.asarray(audio, np.float64)
    return pyloudnorm.Meter(signal.RATE).integrated_loudness(np.pad(audio, (0, max(0, int(0.45 * signal.RATE) - len(audio)))))


def matched(row, settings, speech):
    reference = settings.released()
    if settings == reference:
        return speech
    gain = 10 ** ((loudness(synthesize(row, reference).audio) - loudness(speech.audio)) / 20)
    return speech._replace(audio=(speech.audio * gain).astype(np.float32))


def asr_reference(row):
    import eval as E

    words = E.spoken_words(row["text"])
    return words, score.regions(words, E.chain_length(words), row.get("comment at"))


def heard_words(text):
    import eval as E

    return E.norm_ar(text).split()


def measure(rows, settings=Settings(), stages=STAGES, name=None):
    from evaluation import evaluators as V

    started = time.time()
    settings.check()
    rows = [rows_for(row, settings) for row in rows]
    log(f"{len(rows)} texts, {settings}")
    found = [{"id": row["id"], "tier": row["tier"], "cluster": row["cluster"] if row["cluster"] is not None else row["id"], "book": row["book"], "topic": row.get("topic")} for row in rows]
    if "signal" in stages:
        for record, measured in zip(found, signals(rows, settings), strict=True):
            record["signal"] = measured
    if "spectrum" in stages:
        for record, measured in zip(found, spread_out(spectrum_job, rows, settings), strict=True):
            record["spectrum"] = measured
    if "room" in stages:
        for record, measured in zip(found, spread_out(room_job, rows, settings), strict=True):
            record["room"] = measured
    if not set(stages) - {"signal", "spectrum", "room"}:
        return finish(found, settings, name, started)
    speeches = [synthesize(row, settings) for row in rows]
    for record, speech in zip(found, speeches):
        record["seconds"] = len(speech.audio) / signal.RATE
    speeches = [matched(row, settings, speech) for row, speech in zip(rows, speeches)]
    references = [asr_reference(row) for row in rows]
    for stage, run in (("whisper", by_parts(V.whisper)), ("fast", lambda said: V.fastconformer([speech.audio for speech in said]))):
        if stage in stages:
            for record, text, (words, parts) in zip(found, run(speeches), references, strict=True):
                record[stage] = {**score.word_errors(words, heard_words(text), parts), "heard": text}
    split = [(n, part, piece, row["symbols"][part]) for n, (row, speech) in enumerate(zip(rows, speeches)) for part, piece in enumerate(pieces(speech))]
    sounds = [marked(symbols) for *_, symbols in split]
    add_choices(found, rows, [speech.audio for speech in speeches])
    if "vowels" in stages:
        for (n, part, *_), margins in zip(split, V.vowels([piece for *_, piece, _ in split], sounds), strict=True):
            found[n].setdefault("vowels", []).extend({"part": part, **row} for row in margins)
    if "phones" in stages:
        for (n, part, *_), said, heard in zip(split, sounds, V.phones([piece for *_, piece, _ in split], sounds), strict=True):
            add_phones(found[n], part, said, heard)
    if "times" in stages:
        own = [own_times(speech) for speech in speeches]
        for (n, part, *_), judged in zip(split, V.word_times([piece for *_, piece, _ in split], [spoken(symbols) for *_, symbols in split]), strict=True):
            found[n].setdefault("times", []).extend(score.time_errors(own[n][part], judged))
    if "quality" in stages:
        add_quality(found, split, V.quality([piece for *_, piece, _ in split]))
    V.release()
    return finish(found, settings, name, started)


def finish(found, settings, name, started):
    log(f"measured in {(time.time() - started) / 60:.1f} min")
    if name:
        save(name, found, settings, time.time() - started)
    return found


def add_choices(found, rows, audios):
    from evaluation import evaluators as V
    from evaluation.references import sounds_of

    chosen = [k for k, row in enumerate(rows) if row.get("rivals")]
    if chosen:
        options = [[sounds_of(text) for text in (rows[k]["text"], *rows[k]["rivals"])] for k in chosen]
        for k, scores in zip(chosen, V.choices([audios[k] for k in chosen], options), strict=True):
            found[k]["choice"] = {"own": max(scores[1:]) < 0, "margin": -max(scores[1:]), "rivals": [score < 0 for score in scores[1:]]}


def add_phones(record, part, sounds, heard):
    errors = score.sound_errors(sounds, heard["heard"].split())
    total = record.setdefault("phones", {"sounds": 0, "errors": 0, "stops": 0, "final errors": 0, "wrong": [], "finals": []})
    for name in ("sounds", "errors", "stops"):
        total[name] += errors[name]
    total["final errors"] += len(errors["finals"])
    total["wrong"] += [[part, *entry] for entry in errors["wrong"]]
    total["finals"] += [[part, *entry] for entry in errors["finals"]]
    flat, _ = score.unmarked(sounds)
    glide = {k for k, sound in enumerate(flat) if sound in ("w", "j")}
    after = lambda k: {k + 1, k + 2} & glide
    record.setdefault("margins", []).extend({"part": part, **row, "context": flat[max(0, row["at"] - 2):row["at"] + 3]} for row in heard["margins"]
                                            if not (row["kind"] == "double" and (row["at"] in glide or flat[row["at"]] == "ɫ") or row["kind"] == "length" and (after(row["at"]) or score.joins(flat, row["at"]))))


def add_quality(found, split, scores):
    for (n, _, piece, _), values in zip(split, scores, strict=True):
        found[n].setdefault("pieces", []).append((len(piece), values))
    for record in found:
        parts = record.pop("pieces")
        record["quality"] = {name: float(np.average([values[name] for _, values in parts], weights=[size for size, _ in parts])) for name in parts[0][1]}


def save(name, found, settings, seconds):
    folder = RUNS / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "rows.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False, default=float) + "\n" for row in found), encoding="utf-8")
    about = {"name": name, "time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "command": " ".join(sys.argv), "settings": settings._asdict() if hasattr(settings, "_asdict") else settings,
             "texts": len(found), "seconds": round(seconds), **environment()}
    (folder / "run.json").write_text(json.dumps(about, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"{folder}")


def load(name):
    return [json.loads(line) for line in (RUNS / name / "rows.jsonl").open(encoding="utf-8")]


def about(name):
    return json.loads((RUNS / name / "run.json").read_text(encoding="utf-8"))
