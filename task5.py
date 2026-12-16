# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "faster-whisper==1.*",
#     "huggingface-hub",
#     "jiwer",
#     "librosa",
#     "numpy",
#     "nvidia-cublas-cu12",
#     "nvidia-cudnn-cu12==9.*",
#     "onnx",
#     "onnxruntime",
#     "praat-parselmouth",
#     "pyarrow",
#     "scipy",
#     "soundfile",
#     "soxr",
#     "torch==2.6.0",
#     "torchaudio==2.6.0",
#     "transformers==4.*",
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
import collections
import functools
import hashlib
import itertools
import json
import math
import os
import random
import subprocess
import sys
import time

import numpy as np

import task4 as T

NAMES, NAME_PARTS = T.RESULTS / "task5-names.tsv", 2
HOME, INPUT = T.CACHE / "task5", T.TASK / "task5-input.jsonl"
SOURCE, CLEAN = T.CACHE / "t7-clartts-24k-hp70-afftdn20-low2000-newplan-input" / "pass2", T.CACHE / "t7-clartts-24k-hp70-afftdn20-low2000"
WAVES, CLEAN_PLAN = T.CACHE / "clartts-24k-hp70-afftdn20-low2000" / "train", "pauses-new.jsonl"
BASE, BASE_STEP = T.CACHE / "t9-full" / "run" / "step-00055000.pt", 55000
BASE_ONNX = T.CACHE / "t9-full" / "early" / "step-00055000.onnx"
START = HOME / "start" / "step-00055000-voices.pt"
VOICES, VALIDATION_ONE_IN, SHARE = ("clartts", T.VOICE_ID), 50, 1 / 3
RECIPE = ("--batch-frames 6000 --max-batch 32 --learning-rate 2e-4 --warmup 200 --lr-half-life 100000 --gan-start 22500 --gan-ramp 5625 "
          "--teacher-hold 7500 --teacher-ramp 15000 --save-every 500 --keep-every 2500 --log-every 50 --validation-size 32 --max-seconds 86400").split()
ACOUSTIC_SETS, HEARD_SETS = ("validation", "b1-validation"), ("test", "hadith", "names")
UTMOS_LIMIT, ALPHA, WER_LIMIT = -0.03, 0.05, 0.5
FIRST, LAST, WATCHED, CHOICE_STEPS, KEPT = 60000, 70000, 57500, (57500, 60000), 2500
LIMITS, WINDOWS, PITCH_LIMIT, STOP = {"grad_norm": 100, "gan_scale": 2}, 10, 2.04, HOME / "runs" / "stop"
CONTROL = {"utmos": 0.061, "loose": 0.076}
ENDS = (("tirmidhi", "441"), ("bukhari", "1"), ("bukhari", "6018"), ("muslim", "2564"))


def names():
    from hadith_tts import hadith
    from hadith_tts.frontend import g2p

    if NAMES.exists():
        sys.exit(f"FAIL: {NAMES.name} is the fixed test set")
    held, test, clartts = T.held()
    by_form = {name.translate(T.FOLD): name for name in held}
    closed = T.indexed([text.translate(T.FOLD) for text in clartts])
    found, seen = collections.defaultdict(list), set()
    for book, number, text in hadith.rows():
        if (book, str(number)) in test:
            continue
        for k, (part, teacher) in enumerate(T.spoken(text)):
            words = T.bare(teacher).split()
            bare = " ".join(words).translate(T.FOLD)
            if len(words) < T.MIN_WORDS or part.sounds.problems or T.unmarked(teacher) or bare in seen or T.inside(bare, *closed):
                continue
            if g2p(teacher) != list(part.sounds.symbols[1:-1]):
                continue
            seen.add(bare)
            for place, word in enumerate(words):
                for form in T.forms(word) & by_form.keys():
                    found[by_form[form]].append((f"{book}-{number}", k, place, teacher))
    pick, lines = random.Random(T.NAME_SEED), ["name\tid\tword place\ttext"]
    for name in sorted(held):
        chosen = {}
        for hadith_id, k, place, teacher in pick.sample(found[name], len(found[name])):
            if len(chosen) < NAME_PARTS:
                chosen.setdefault(hadith_id, (k, place, teacher))
        lines += [f"{name}\t{hadith_id}-{k}\t{place}\t{teacher}" for hadith_id, (k, place, teacher) in chosen.items()]
    NAMES.write_text("\n".join(lines) + "\n", encoding="utf-8")
    counts = collections.Counter(line.split("\t")[0] for line in lines[1:])
    print(f"{NAMES.name}: {len(lines) - 1} rows, {len(counts)} of {len(held)} names, parts for a name: {dict(collections.Counter(counts.values()))}; "
          f"no part: {' '.join(sorted(held - counts.keys())) or 'none'}")


def copies(clartts_frames, b1_frames):
    target = clartts_frames * SHARE / (1 - SHARE) / b1_frames
    share = lambda count: count * b1_frames / (count * b1_frames + clartts_frames)
    return min((max(1, int(target)), int(target) + 1), key=lambda count: abs(share(count) - SHARE))


def in_validation(text):
    return int(hashlib.sha256(text.strip().encode()).hexdigest(), 16) % VALIDATION_ONE_IN == 0


def identity(folder):
    found = json.loads((folder / "annotations.json").read_text())
    return {key: value for key, value in found["identity"].items() if key not in ("pauses", "dataset_revision", "sources")} | {"limits": found["limits"]}


def in_names(text):
    return T.inside(T.bare(text).translate(T.FOLD), *name_parts())


@functools.cache
def name_parts():
    return T.indexed([T.bare(row["text"]).translate(T.FOLD) for row in T.load_tsv(NAMES)])


def b1_rows(path, without):
    from hadith_tts.phones import SYMBOL_TO_ID

    accepted = [row for row in T.load(path) if not any(row["batch"].startswith(stage) for stage in without)]
    if not accepted:
        sys.exit(f"FAIL: no accepted clips in {path}; run `uv run task4.py input`")
    out = [row["id"] for row in accepted if in_names(row["text"])]
    print(f"b1: {len(accepted)} accepted clips; {len(out)} are inside a part of the name set, or have one inside, and go out: {' '.join(out) or 'none'}")
    accepted = [row for row in accepted if row["id"] not in out]
    wanted = identity(SOURCE)
    for batch in sorted({row["batch"] for row in accepted}):
        assert identity(T.TASK / batch / "aligned" / "pass2") == wanted, f"{batch} has other annotate settings than the ClArTTS rows"
    rows = []
    for row in accepted:
        feature, symbols = T.features_of(row["batch"])[row["id"]], row["symbols"].split()
        assert feature["text"] == row["text"] and len(symbols) == len(row["durations"]) and sum(row["durations"]) == feature["frames"], row["id"]
        assert feature["acoustic"] == wanted["acoustic"] and feature["speaker"] == T.VOICE_ID
        rows.append({"id": row["id"], "split": "validation" if in_validation(row["text"]) else "train", "speaker": T.VOICE_ID, "text": row["text"], "text_hash": feature["text_hash"],
                     "path": feature["path"], "frames": feature["frames"], "symbols": row["symbols"], "tokens": [SYMBOL_TO_ID[symbol] for symbol in symbols],
                     "stress": [0] * len(symbols), "durations": row["durations"], "provenance": feature["provenance"] | {"batch": row["batch"]},
                     "acoustic": feature["acoustic"], "frontend": wanted["frontend"], "root": str(T.TASK / row["batch"] / "aligned" / "features")})
    return rows


def leaks(b1, rows):
    held, test, clartts = T.held()
    held = {name.translate(T.FOLD) for name in held}
    parts = collections.defaultdict(list)
    import eval as E

    for row in E.hadith_rows():
        for _, teacher in T.spoken(row["text"]):
            parts[row["book"], str(row["number"])].append(T.norm(teacher))
    assert parts.keys() == test
    closed = [T.indexed([text.translate(T.FOLD) for text in group]) for group in ([" ".join(found) for found in parts.values()], clartts)]
    for row in b1:
        bare = T.bare(row["text"]).translate(T.FOLD)
        assert not in_names(row["text"])
        if any(T.held_name(word, held) for word in bare.split()) or any(T.inside(bare, *group) for group in closed):
            sys.exit(f"FAIL: {row['id']} has held-out text: {row['text']}")
    texts = {split: {T.bare(row["text"]).translate(T.FOLD) for row in rows if row["split"] == split} for split in ("train", "validation")}
    if texts["train"] & texts["validation"]:
        sys.exit(f"FAIL: texts in train and validation: {sorted(texts['train'] & texts['validation'])[:5]}")


def clartts_batch():
    folder = HOME / "clartts"
    (folder / "aligned").mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(T.STEP_CONFIG.read_text())
    for link, target in ((folder / "clips", WAVES), (folder / "aligned" / "features", CLEAN / "features"), (folder / "aligned" / "tables", CLEAN / "tables")):
        if not link.is_symlink():
            link.symlink_to(target)
    return str(folder)


def new_hamzas(m):
    before, now = m["before"]["symbols"].split(), m["symbols"].split()
    old, new = T.groups(before), T.groups(now)
    return sum(now[new[k][-1] + 1] == "," != before[old[k][-1] + 1] and now[new[k + 1][0]] == "ʔ" != before[old[k + 1][0]] for k in range(len(new) - 1))


def unsure(m):
    return new_hamzas(m) > 0 or any(level >= T.QUIET_VOWEL_DB for level in T.cut_vowels(m)) or any(level < T.QUIET_VOWEL_DB for level in T.full_vowels(m))


def repaired(rows):
    batch, uses = clartts_batch(), collections.Counter(row["text"] for row in rows)
    plan = {row["text"]: row["segments"] for row in T.load(CLEAN / CLEAN_PLAN)}
    todo = [{"id": row["id"], "text": row["text"], "segments": plan[row["text"]]} for row in rows if uses[row["text"]] == 1]
    old = {row["id"]: row for row in rows}
    assert all(T.label(row) == old[row["id"]]["symbols"].split() for row in todo), "the pause plan is not the plan of the ClArTTS labels"
    gates, durations = T.repair_pauses(batch, todo, {row["id"]: old[row["id"]]["durations"] for row in todo})
    from hadith_tts.phones import SYMBOL_TO_ID

    new, kept = dict(old), collections.Counter({"repeated text": len(rows) - len(todo)})
    for row in todo:
        key, symbols = row["id"], T.label(row)
        if gates.get(key) or not durations[key]:
            kept["over a limit of annotate"] += 1
        elif unsure({"batch": batch, "id": key, "before": old[key], "symbols": " ".join(symbols), "durations": durations[key], "segments": row["segments"]}):
            kept["the sound does not support a new pause"] += 1
        elif symbols != old[key]["symbols"].split() or durations[key] != old[key]["durations"]:
            assert sum(durations[key]) == old[key]["frames"]
            new[key] = {**old[key], "symbols": " ".join(symbols), "tokens": [SYMBOL_TO_ID[symbol] for symbol in symbols], "stress": [0] * len(symbols), "durations": durations[key]}
    loose = lambda group: sum(bool(T.loose_silences(row["symbols"].split(), row["durations"], T.silences(batch, key))) for key, row in group.items())
    print(f"pause repair of ClArTTS: {sum(new[key] is not old[key] for key in old)} of {len(rows)} clips get a new label, old label stays: {dict(kept)}; "
          f"clips with a silence that is not on a pause: {loose(old)} before, {loose(new)} after")
    return list(new.values())


def link(row, root):
    target, feature = HOME / "data" / "features" / row["speaker"] / T.Path(row["path"]).name, T.Path(row.pop("root", root)) / row["path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if not (target.exists() and target.samefile(feature)):
        target.unlink(missing_ok=True)
        os.link(feature, target)
    return {**row, "path": str(target.relative_to(HOME / "data" / "features"))}


def data(source, without=()):
    clartts = [row for split in ("train", "validation") for row in T.load(SOURCE / f"{split}.jsonl")]
    b1 = b1_rows(source, without)
    leaks(b1, clartts + b1)
    frames = {(voice, split): sum(row["frames"] for row in rows if row["split"] == split) for voice, rows in zip(VOICES, (clartts, b1)) for split in ("train", "validation")}
    count = copies(frames["clartts", "train"], frames[T.VOICE_ID, "train"])
    b1, clartts = ([link(row, CLEAN / "features") for row in rows] for rows in (b1, clartts))
    assert len({row["path"] for row in b1 + clartts}) == len(b1 + clartts)
    more = [{**row, "id": f"{row['id']}-copy{k}"} for k in range(1, count) for row in b1 if row["split"] == "train"]
    hours = lambda number: f"{number * 256 / T.RATE / 3600:.3f} h"
    print("; ".join(f"{voice} {split}: {sum(row['split'] == split for row in rows)} clips, {hours(frames[voice, split])}" for voice, rows in zip(VOICES, (clartts, b1)) for split in ("train", "validation")))
    share = count * frames[T.VOICE_ID, "train"] / (count * frames[T.VOICE_ID, "train"] + frames["clartts", "train"])
    print(f"each b1 training clip is {count} time(s) in the list: {share:.1%} of the audio")
    if not START.exists():
        subprocess.run(["uv", "run", str(T.ROOT / "model.py"), "voices", str(BASE), str(START)], cwd=T.ROOT, check=True)
    config = json.loads(T.STEP_CONFIG.read_text())
    (HOME / "start" / "config.json").write_text(json.dumps({**config, "speakers": VOICES}) + "\n")
    train = [row for row in clartts if row["split"] == "train"]
    for arm, rows in ((1, train), (2, repaired(train))):
        rows = rows + [row for row in b1 + more if row["split"] == "train"]
        groups = {"train": rows, "validation": [row for row in clartts + b1 if row["split"] == "validation"]}
        fingerprint = hashlib.sha256(json.dumps([[{**row, "annotation": None} for row in group] for group in groups.values()], ensure_ascii=False).encode()).hexdigest()
        out = HOME / "data" / f"arm-{arm}"
        for split, group in groups.items():
            T.save(out / f"{split}.jsonl", [{**row, "annotation": fingerprint} for row in group])
        (out / "annotations.json").write_text(json.dumps({"fingerprint": fingerprint, "complete": True, "acoustic_root": str(HOME / "data" / "features"),
                                                          "source": hashlib.sha256(source.read_bytes()).hexdigest(), "without": list(without), "counts": {split: len(group) for split, group in groups.items()}}) + "\n")
        print(f"arm {arm}: {len(groups['train'])} training rows, {len(groups['validation'])} validation rows, fingerprint {fingerprint[:12]}, {out}")


def run_folder(arm):
    return HOME / "runs" / f"arm-{arm}-{json.loads((HOME / 'data' / f'arm-{arm}' / 'annotations.json').read_text())['fingerprint'][:12]}"


def gpu_free():
    if busy := subprocess.run(["nvidia-smi", "--query-compute-apps=pid,name", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip():
        sys.exit(f"FAIL: the GPU has another job: {busy}")


def alarms(records):
    found = []
    for key, limit in LIMITS.items():
        high = [row["step"] for row in records[-WINDOWS:] if row[key] > limit]
        if len(high) == WINDOWS:
            found.append(f"{key} is over {limit:g} in each of the {WINDOWS} lines up to step {high[-1]:,}")
    for row in records:
        if row["step"] == WATCHED and records[-1]["step"] <= WATCHED + 500 and row["validation_pitch_error_semitones"] > PITCH_LIMIT:
            found.append(f"validation_pitch_error_semitones is {row['validation_pitch_error_semitones']:.2f} at step {WATCHED:,}, the limit is {PITCH_LIMIT:g}")
    return found


def train(arm, steps, *more, limits=True):
    inputs, run = HOME / "data" / f"arm-{arm}", run_folder(arm)
    if "cpu" in more:
        run = run.with_name(run.name + "-dry")
    if (run / f"step-{steps:08d}.pt").exists():
        return print(f"arm {arm}: step {steps:,} is there, {run}")
    log = run / "metrics.jsonl"
    read = lambda: alarms([json.loads(line) for line in log.read_text().splitlines(keepends=True) if line.endswith("\n")]) if limits and log.exists() else []
    if found := read():
        sys.exit(f"STOP: arm {arm}: {'; '.join(found)}. Look at {log}; `task5.py train {arm} {steps} --no-limits` goes on")
    if "cpu" not in more:
        gpu_free()
    if STOP.exists():
        sys.exit(f"STOP: {STOP} is there")
    begin = ["--resume", run / "last.pt"] if (run / "last.pt").exists() else ["--init-from", START, "--new-data"]
    job = subprocess.Popen(["uv", "run", str(T.ROOT / "align.py"), "tiny_voca.train", "--train", str(inputs / "train.jsonl"), "--validation", str(inputs / "validation.jsonl"), "--output", str(run),
                            "--config", str(HOME / "start" / "config.json"), "--steps", str(steps), "--stop-file", str(STOP), *RECIPE, *map(str, begin), *more],
                           cwd=T.ROOT, env={**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    try:
        while job.poll() is None:
            time.sleep(5)
            if not STOP.exists() and (found := read()):
                print(f"arm {arm}: {'; '.join(found)}; the training saves its state and stops", flush=True)
                STOP.touch()
    finally:
        if job.poll() is None:
            STOP.touch()
            job.wait()
    if job.returncode:
        sys.exit(f"FAIL: the training of arm {arm} stopped with code {job.returncode}; the same command goes on from the last saved state")
    if not (run / f"step-{steps:08d}.pt").exists():
        sys.exit(f"STOP: arm {arm} stopped before step {steps:,}{': ' + '; '.join(found) if (found := read()) else ''}; state saved in {run}")
    print(f"arm {arm}: {run}")


def lines_of(name):
    import clips
    import eval as E
    from hadith_tts.frontend import g2p
    from hadith_tts.phones import BOS, EOS, SYMBOL_TO_ID

    if name == "validation":
        return [{**row, "unit": row["id"]} for row in clips.rows(split="validation")]
    if name == "b1-validation":
        rows = [row for row in T.load(HOME / "data" / "arm-1" / "validation.jsonl") if row["speaker"] == T.VOICE_ID]
        return [{**row, "unit": row["id"], "feature": str(HOME / "data" / "features" / row["path"])} for row in rows]
    if name == "pilot":
        folder = T.TASK / "pilot-voxcpm2-vb1s3" / "aligned"
        return [{**row, "unit": row["id"], "ref": T.bare(row["text"]), "feature": str(folder / "features" / row["path"])} for row in T.load(folder / "pass2" / "train.jsonl")]
    if name == "names":
        rows = []
        for row in T.load_tsv(NAMES):
            symbols = [BOS, *g2p(row["text"]), EOS]
            rows.append({"id": f"{row['name']} {row['id']}", "unit": row["name"], "text": row["text"], "ref": T.bare(row["text"]), "place": int(row["word place"]),
                         "tokens": [SYMBOL_TO_ID[symbol] for symbol in symbols], "stress": [0] * len(symbols)})
        return rows
    texts = E.hadith_rows() if name == "hadith" else [{**E.front_row(row["text"], most=0), "ref": E.norm_ar(row["text"])} for row in E.clartts()[0]]
    return [{**part, "id": f"{n}-{k}", "unit": str(n), "ref": T.bare(text["ref"]) if k == 0 else ""} for n, text in enumerate(texts) for k, part in enumerate(text["parts"])]


def teacher_clips(rows):
    import torch

    for row in rows:
        yield torch.load(row["feature"], weights_only=True)["wave"].numpy().astype(np.float64), row["symbols"].split(), np.array(row["durations"])


def vowel_gap(symbols, frames):
    import vowels as V

    long, short = ([n for symbol, n in zip(symbols, frames) if symbol in kind] for kind in (V.LONG, V.SHORT))
    return float(np.mean(long) - np.mean(short)) if long and short else None


def long_ends(symbols, frames):
    return [[int([symbols[i] for i in word][-4:] == ["q", "aː", "l", "aː"]), int(frames[word[-1]])] for word in T.groups(symbols) if symbols[word[-1]] == "aː"]


def acoustic(rows, spoken):
    import ends
    import parselmouth
    import quality as Q
    import rare_pairs as R
    import soxr
    import synth
    import teachers
    import vowels as V
    from hadith_tts.phones import SYMBOL_TO_ID

    consonants, scorers, recognise = (*R.CLASSES[0][1], *R.CLASSES[2][1]), [Q.utmos()], V.recogniser()
    for row, (audio, symbols, frames) in zip(rows, spoken, strict=True):
        scored, table, tokens = Q.measure([(audio, symbols, frames)], scorers)[0], recognise(audio.astype(np.float32)), np.array([SYMBOL_TO_ID[symbol] for symbol in symbols])
        places = [(sound, end + pause == sum(frames)) for sound, end, pause in synth.last_consonants(tokens, np.array(frames))]
        tone = teachers.pitch(soxr.resample(audio, T.RATE, 16000))
        yield {"id": row["id"], "unit": row["unit"], "utmos": scored["UTMOS"], "cpp": float(scored["cpp"]), "gap": vowel_gap(symbols, frames),
               "consonants": [[sound, int(flag)] for sound, _, _, flag in R.sound_scores(table, symbols) if sound in consonants],
               "vowels": [[symbols[i], int(margin < V.DOUBTFUL)] for i, (margin, _) in V.heard(table, symbols).items()],
               "loose": len(T.loose_silences(symbols, frames, T.silent_runs(parselmouth.Sound(audio, T.RATE).to_intensity(100.0)))),
               "pitch": tone and tone["robust"], "median": tone and tone["median"], "long ends": long_ends(symbols, frames), "ends": ends.measure(audio, frames, places, scored["level"]) | ends.stop(audio, np.array(frames), tokens, scored["level"])}


def heard(rows, spoken, device):
    import eval as E
    import soxr
    import teachers

    spoken, whisper = list(spoken), functools.cache(lambda: E.load_whisper(device))
    audios = [np.asarray(audio, np.float32) for audio, *_ in spoken]
    key = lambda audio, lead: hashlib.sha256(json.dumps([E.WHISPER[1], device, lead]).encode() + audio.tobytes()).hexdigest()
    low = [(np.concatenate([np.zeros(16 * 300), soxr.resample(audio, T.RATE, 16000)]).astype(np.float32), 16000) for audio in audios]
    plain = E.transcribe(whisper, [(audio, T.RATE) for audio in audios], "ar", [key(audio, 0) for audio in audios])
    timed = teachers.timed(whisper, low, [key(audio, 300) for audio in audios])
    for row, (_, symbols, frames), *hyps in zip(rows, spoken, plain, timed, strict=True):
        found = {"id": row["id"], "unit": row["unit"], "ref": row["ref"], "hyps": hyps, "long ends": long_ends(symbols, frames)}
        if "place" in row:
            right = row["ref"].translate(T.FOLD).split()[row["place"]]
            found["name"] = [int(T.heard_words(row["text"], hyp)[row["place"]] != right) for hyp in hyps]
        yield found


def measured(model, voice, name, device=None):
    import quality as Q
    from hadith_tts.phones import SYMBOLS

    kind = "heard" if device else "sound"
    source = hashlib.sha256(T.Path(model).read_bytes()).hexdigest()[:12] + f"-voice{voice}" if model else "teacher"
    rows = lines_of(name)
    asked = hashlib.sha256(json.dumps([[row["id"], row["tokens"], row.get("durations")] for row in rows]).encode()).hexdigest()[:8]
    store = HOME / "measures" / f"{source}-{name}-{asked}-{kind}{f'-{device}' if device else ''}.jsonl"
    if not store.exists():
        print(f"{kind}: {model or 'teacher'}, voice {voice}, {name}", flush=True)
        spoken = Q.model_clips(str(model), [{**row, "symbols": [SYMBOLS[token] for token in row["tokens"]]} for row in rows], voice) if model else teacher_clips(rows)
        T.save(store, list(heard(rows, spoken, device) if device else acoustic(rows, spoken)))
    return T.load(store)


def interval(values):
    values = np.array(values, float)
    return float(values.mean()), float(1.96 * values.std(ddof=1) / np.sqrt(len(values)))


def counts(base, new):
    worse, better = sum(n > b for b, n in zip(base, new, strict=True)), sum(n < b for b, n in zip(base, new, strict=True))
    return worse, better, min(1.0, 2 * sum(math.comb(worse + better, k) for k in range(min(worse, better) + 1)) / 2 ** (worse + better))


def verdict(worse, better):
    return "FAIL" if worse else "pass, better" if better else "pass"


def flags(records, kind, sounds=None):
    return [flag for record in records for sound, flag in record[kind] if sounds is None or sound in sounds]


def doubtful(base, new, kind, sounds=None):
    old, now = flags(base, kind, sounds), flags(new, kind, sounds)
    worse, better, p = counts(old, now)
    return f"{np.mean(old):.2%} -> {np.mean(now):.2%} of {len(now)}, {worse} worse, {better} better, p={p:.3g}", verdict(worse > better and p < ALPHA, better > worse and p < ALPHA)


def change(base, new, key):
    pairs = [(b[key], n[key]) for b, n in zip(base, new, strict=True) if b.get(key) is not None and n.get(key) is not None]
    return interval([n - b for b, n in pairs]), np.mean(pairs, axis=0)


def sound_gates(base, new, second):
    import rare_pairs as R

    assert [row["id"] for row in base] == [row["id"] for row in new]
    (mean, half), (old, now) = change(base, new, "utmos")
    result = ("pass, better" if mean - half > 0 else "FAIL") if second else verdict(mean + half < UTMOS_LIMIT, mean - half > 0)
    rows = [("UTMOS", f"{old:.3f} -> {now:.3f}, {mean:+.3f} ± {half:.3f}", result)]
    for title, kind, sounds in (("Doubtful `s ʃ f θ`", "consonants", R.CLASSES[0][1]), ("Doubtful `x ħ sˤ`", "consonants", R.CLASSES[2][1]), ("Doubtful vowels", "vowels", None)):
        rows.append((title, *doubtful(base, new, kind, sounds)))
    (mean, half), (old, now) = change(base, new, "gap")
    return rows + [("Long minus short vowels, frames", f"{old:.2f} -> {now:.2f}, {mean:+.2f} ± {half:.2f}", "reported" if second else verdict(mean + half < -0.5, False))]


def label_gate(base, new):
    (mean, half), (old, now) = change(base, new, "gap")
    return [("Long minus short vowels against the teacher labels, frames", f"{old:.2f} -> {now:.2f}, {mean:+.2f} ± {half:.2f} ({label_count(base, new)} clips)", verdict(mean + half < -1, False))]


def label_count(base, new):
    return sum(b["gap"] is not None and n["gap"] is not None for b, n in zip(base, new, strict=True))


def lengths(base, new):
    rows = []
    for title, only in (("Long `a` at a word end, frames", False), ("The last `a` of قالا, frames", True)):
        old, now = ([frames for row in side for qala, frames in row["long ends"] if qala or not only] for side in (base, new))
        if len(old) == len(now) > 1:
            mean, half = interval([n - b for b, n in zip(old, now)])
            rows.append((title, f"{np.mean(old):.2f} -> {np.mean(now):.2f}, {mean:+.2f} ± {half:.2f} ({len(old)} uses)", "reported"))
    return rows


def reports(base, new):
    rows = []
    hertz = [100 * 2 ** (np.median([row["median"] for row in side if row["median"] is not None]) / 12) for side in (base, new)]
    (mean, half), _ = change(base, new, "median")
    rows.append(("Median pitch", f"{hertz[0]:.0f} Hz -> {hertz[1]:.0f} Hz, {mean:+.2f} ± {half:.2f} semitones", "reported"))
    for title, key in (("UTMOS", "utmos"), ("Cepstral peak prominence in vowels, dB", "cpp"), ("Robust spread of the pitch, semitones", "pitch"),
                       ("Silences of 160 ms or more on a sound, a clip", "loose"), ("Long minus short vowels, frames", "gap")):
        (mean, half), (old, now) = change(base, new, key)
        rows.append((title, f"{old:.3f} -> {now:.3f}, {mean:+.3f} ± {half:.3f}", "reported"))
    for title, kind in (("Doubtful consonants", "consonants"), ("Doubtful vowels", "vowels")):
        rows.append((title, doubtful(base, new, kind)[0], "reported"))
    rows += lengths(base, new)
    for title, key in (("Last consonant at the clip end, dB", "end"), ("Its second half, dB", "end half"), ("Last sound, frames", "stop frames"), ("Its fade, ms", "stop fade")):
        left, right = ([row["ends"].get(key) for row in side] for side in (base, new))
        pairs = [(b, n) for b, n in zip(left, right, strict=True) if b is not None and n is not None]
        if len(pairs) > 1:
            mean, half = interval([n - b for b, n in pairs])
            rows.append((title, f"{np.mean([b for b, _ in pairs]):.2f} -> {np.mean([n for _, n in pairs]):.2f}, {mean:+.2f} ± {half:.2f} ({len(pairs)} clips)", "reported"))
    return rows


def unit_errors(records, way):
    import teachers

    joined = {}
    for row in records:
        unit = joined.setdefault(row["unit"], [[], []])
        unit[0].append(row["ref"])
        unit[1].append(T.bare(row["hyps"][way]))
    fold = lambda parts: " ".join(" ".join(parts).split()).translate(str.maketrans("ى", "ي"))
    return [teachers.errors(fold(ref), fold(hyp)) for ref, hyp in joined.values()]


def rate_change(base, new, unit, size):
    difference, total = np.array([n[unit] - b[unit] for b, n in zip(base, new, strict=True)], float), sum(b[size] for b in base)
    return (100 * difference.sum() / total, 196 * difference.std(ddof=1) * np.sqrt(len(difference)) / total,
            100 * sum(b[unit] for b in base) / total, 100 * sum(n[unit] for n in new) / total)


WAYS = ("no timestamps", "timestamps, 300 ms lead")


def both_ways(title, found, limit=math.inf):
    worse, better = ([row[2][k] for row in found] for k in (0, 1))
    together = (verdict(all(worse), all(better)) if any(worse) == all(worse) and (all(worse) or max(row[2][2] for row in found) <= limit)
                else "not clear: worse in one way of reading" if any(worse) else f"not clear: a loss of more than {limit:g} points is possible")
    return [(f"{title}, {way}", value, together) for way, value, _ in found]


def word_gates(base, new, limit=math.inf):
    assert [row["id"] for row in base] == [row["id"] for row in new]
    rows = []
    for title, unit, size in (("WER", "errors", "words"), ("CER", "char errors", "chars")):
        found = []
        for way, name in enumerate(WAYS):
            mean, half, old, now = rate_change(unit_errors(base, way), unit_errors(new, way), unit, size)
            found.append((name, f"{old:.2f}% -> {now:.2f}%, {mean:+.2f} ± {half:.2f} points", (mean - half > 0, mean + half < 0, mean + half)))
        rows += both_ways(title, found, limit if title == "WER" else math.inf)
    return rows


def name_gate(base, new, title="Name words written in another way"):
    found, units = [], sorted({row["unit"] for row in base})
    for way, name in enumerate(WAYS):
        sides = []
        for side in (base, new):
            total = {unit: {"wrong": 0, "places": 0} for unit in units}
            for row in side:
                total[row["unit"]]["wrong"] += row["name"][way]
                total[row["unit"]]["places"] += 1
            sides.append([total[unit] for unit in units])
        mean, half, old, now = rate_change(*sides, "wrong", "places")
        worse, better, p = counts(*([unit["wrong"] for unit in side] for side in sides))
        found.append((name, f"{old:.1f}% -> {now:.1f}% of {len(base)} places, {mean:+.1f} ± {half:.1f} points; {len(units)} names: {worse} worse, {better} better, p={p:.3g}",
                      (worse > better and p < ALPHA, better > worse and p < ALPHA, mean + half)))
    return both_ways(title, found)


def related_names():
    words = {form for row in T.load(SOURCE / "train.jsonl") for word in T.bare(row["text"]).split() for form in T.forms(word)}
    return {name for name in {row["name"] for row in T.load_tsv(NAMES)} if name.translate(T.FOLD) in words}


def lost(base, new, name):
    rows = []
    for way, title in enumerate(WAYS):
        if name == "names":
            found = [(n["name"][way] - b["name"][way], n["unit"], b["ref"], T.bare(b["hyps"][way]), T.bare(n["hyps"][way])) for b, n in zip(base, new)]
        else:
            units = list(dict.fromkeys(row["unit"] for row in base))
            text = lambda side, key: {unit: " ".join(key(row) for row in side if row["unit"] == unit) for unit in units}
            ref, old, now = text(base, lambda row: row["ref"]), text(base, lambda row: T.bare(row["hyps"][way])), text(new, lambda row: T.bare(row["hyps"][way]))
            found = [(n["errors"] - b["errors"], unit, ref[unit], old[unit], now[unit]) for unit, b, n in zip(units, unit_errors(base, way), unit_errors(new, way))]
        rows += [(f"{unit}, {title}: {more:+d}", f"{ref}<br>base: {old}<br>new: {now}", "") for more, unit, ref, old, now in sorted(found, key=lambda row: -row[0])[:15] if more > 0]
    return rows


def table(title, rows):
    return ["", f"## {title}", "", "| Measure | Base -> new | Result |", "| --- | --- | --- |", *("| " + " | ".join(row) + " |" for row in rows)]


def exported(arm, step):
    state = run_folder(arm) / f"step-{step:08d}.pt"
    onnx = state.parent / "onnx" / f"{state.stem}.onnx"
    if not onnx.exists():
        onnx.parent.mkdir(exist_ok=True)
        part = onnx.parent / "part" / onnx.name
        part.parent.mkdir(exist_ok=True)
        subprocess.run(["uv", "run", str(T.ROOT / "model.py"), "check", str(state), str(part)], cwd=T.ROOT, check=True)
        part.with_suffix(".json").replace(onnx.with_suffix(".json"))
        part.replace(onnx)
    return onnx


def validation_tables(onnx):
    first, second, base = measured(onnx, 0, "validation"), measured(onnx, 1, "validation"), measured(BASE_ONNX, 0, "validation")
    labels, own, start = measured(None, 0, "b1-validation"), measured(onnx, 1, "b1-validation"), measured(BASE_ONNX, 0, "b1-validation")
    teacher, now, then = (np.mean([row["utmos"] for row in side]) for side in (labels, own, start))
    share = ("Share of the UTMOS gap to the teacher that voice 1 closes", f"{then:.3f} (step {BASE_STEP:,}) -> {now:.3f}, teacher {teacher:.3f}: {(now - then) / (teacher - then):.0%}", "reported")
    return [("Voice 0 against step 55,000, ClArTTS validation", sound_gates(base, first, False)), ("Voice 1 against voice 0, ClArTTS validation", sound_gates(first, second, True)),
            ("Voice 1 against step 55,000, ClArTTS validation", sound_gates(base, second, True)), ("Voice 1 against its teacher clips, b1 validation", label_gate(labels, own))], [
            ("Voice 0 against step 55,000: reported", reports(base, first)), ("Voice 1 against voice 0: reported", reports(first, second)),
            ("Voice 1 against step 55,000: reported", reports(base, second)), ("Voice 1 against its teacher clips, b1 validation: reported", [share] + reports(labels, own))]


def two_in_a_row(gates, before):
    def result(title, row):
        if not row[2].startswith("FAIL") or not title.endswith("against step 55,000, ClArTTS validation") or (title.startswith("Voice 1") and row[0] == "UTMOS"):
            return row[2]
        return "FAIL, also at the state before" if f"{title}: {row[0]}" in before else "not clear: fails at this state, not at the state before"

    return [(title, [(*row[:2], result(title, row)) for row in rows]) for title, rows in gates]


def state_gates(arm, step):
    gates, more = validation_tables(exported(arm, step))
    before = failures(validation_tables(exported(arm, step - KEPT))[0]) if step - KEPT > BASE_STEP else []
    return two_in_a_row(gates, before), more


def failures(gates, result="FAIL"):
    return [f"{title}: {row[0]}" for title, rows in gates for row in rows if row[2].startswith(result)]


def write(name, head, tables):
    lines = [f"# Task 5: {name}", "", *head, *(line for title, rows in tables for line in table(title, rows)), ""]
    (T.RESULTS / f"task5-{name}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


def clip_doubts(records):
    return [sum(flag for kind in ("consonants", "vowels") for _, flag in row[kind]) for row in records]


def state_choice(found):
    passed = [step for step, (failed, _, _) in sorted(found.items()) if not failed]
    passed = [step for step in passed if not found[step][1]] or passed
    if not passed:
        return None
    better = []
    for step in passed[:-1]:
        worse, fewer, p = counts(found[passed[-1]][2], found[step][2])
        if fewer > worse and p < ALPHA:
            better.append(step)
    return min(better, key=lambda step: sum(found[step][2]), default=passed[-1])


def with_next(found):
    out = {}
    for step, (failed, unclear, doubts) in found.items():
        both = [gate for gate in unclear if gate in found.get(step + KEPT, ([],))[0]]
        out[step] = [*failed, *(f"{gate} (also at the next state)" for gate in both)], [gate for gate in unclear if gate not in both], doubts
    return out


def states(arm):
    lines, found = [], {}
    for step in sorted(int(path.stem.split("-")[1]) for path in run_folder(arm).glob("step-*.pt")):
        gates, more = state_gates(arm, step)
        found[step] = failures(gates), failures(gates, "not clear"), clip_doubts([row for voice in (0, 1) for row in measured(exported(arm, step), voice, "validation")])
        lines += [(f"{step:,}: {title}", rows) for title, rows in gates + more]
    found = with_next(found)
    later = {step: row for step, row in found.items() if step > FIRST}
    step, voice_0 = state_choice(later), any(not any(gate.startswith("Voice 0") for gate in failed) for failed, _, _ in later.values())
    summary = [f"State for the test sets: {f'{step:,}' if step else 'none'} (from the states after {FIRST:,}).", "", "| State | Failed gates | Not clear | Doubtful sounds, both voices |", "| --- | --- | --- | --- |"]
    write(f"arm-{arm}-states", summary + [f"| {step:,} | {'; '.join(failed) or 'none'} | {'; '.join(unclear) or 'none'} | {sum(doubts)} |" for step, (failed, unclear, doubts) in found.items()], lines)
    return step, voice_0


def arm_rows(one, two):
    rows = []
    for title, key, sign in (("UTMOS", "utmos", 1), ("Silences of 160 ms or more on a sound, a clip", "loose", -1)):
        (mean, half), (old, now) = change(one, two, key)
        rows.append((title, f"{old:.3f} -> {now:.3f}, {mean:+.3f} ± {half:.3f}", (sign * mean + half < -CONTROL[key], sign * mean - half > CONTROL[key])))
    old, now = clip_doubts(one), clip_doubts(two)
    worse, better, p = counts(old, now)
    rows.append(("Doubtful sounds", f"{sum(old)} -> {sum(now)} in {len(now)} clips; clips: {worse} worse, {better} better, p={p:.3g}", (worse > better and p < ALPHA, better > worse and p < ALPHA)))
    return [(title, value, "arm 1" if bad else "arm 2" if good else "no clear difference") for title, value, (bad, good) in rows]


def arm_order(tables, failed):
    first = all("arm 1" in (found := [row[2] for row in rows]) and "arm 2" not in found for rows in tables)
    return [arm for arm in ((1, 2) if first else (2, 1)) if not failed[arm]]


def arms():
    tables, more, failed = [], [], {arm: failures(state_gates(arm, FIRST)[0][:1]) for arm in (1, 2)}
    for step in CHOICE_STEPS:
        both = [[], []]
        for voice in (0, 1):
            for name in ACOUSTIC_SETS[:voice + 1]:
                pair = [measured(exported(arm, step), voice, name) for arm in (1, 2)]
                for side, rows in zip(both, pair):
                    side += rows
                more.append((f"{step:,}: voice {voice}, {name}: arm 1 -> arm 2", reports(*pair)))
        tables.append((f"{step:,}: both voices together, arm 1 -> arm 2, and the better arm", arm_rows(*both)))
    order = arm_order([rows for _, rows in tables], failed)
    line = f"The arm that goes on: {order[0]}. Kept at step {FIRST:,}: {order[1] if order[1:] else 'none'}." if order else "Both arms fail a gate of voice 0: no arm goes on."
    write("arms", [line, "", *(f"- Arm {arm}, gates of voice 0 that fail at {CHOICE_STEPS[0]:,} and at {FIRST:,}: {'; '.join(found) or 'none'}." for arm, found in failed.items())], tables + more)
    return order


def control():
    tables, found = [], {step: measured(BASE_ONNX.with_name(f"step-{step:08d}.onnx"), 0, "validation") for step in (BASE_STEP, *CHOICE_STEPS)}
    for old, new in itertools.combinations(found, 2):
        tables.append((f"T8b, step {old:,} (arm 1) -> {new:,} (arm 2)", arm_rows(found[old], found[new]) + sound_gates(found[old], found[new], False)))
    write("control", ["Two states of one run with the same data (T8b, voice 0, 171 validation clips). A difference of this size is not an effect of the labels."], tables)


def final(arm, step, device):
    name = f"final-arm-{arm}-step-{step}"
    if other := [path.name for path in T.RESULTS.glob("task5-final-*.md") if path.name != f"task5-{name}.md"]:
        sys.exit(f"STOP: the test sets were used for another state: {' '.join(other)}")
    if device == "cuda":
        gpu_free()
    write(name, ["Not complete: the test sets are open for this state."], [])
    onnx, (gates, more) = exported(arm, step), state_gates(arm, step)
    more.append(("Voice 0 against step 55,000, test: doubtful sounds", [(*row[:2], "reported") for row in sound_gates(measured(BASE_ONNX, 0, "test"), measured(onnx, 0, "test"), False)[1:4]]))
    texts, aim, related = [], [], related_names()
    for group in HEARD_SETS:
        base, first, second = measured(BASE_ONNX, 0, group, device), measured(onnx, 0, group, device), measured(onnx, 1, group, device)
        for title, old, new in ((f"Voice 0 against step 55,000, {group}", base, first), (f"Voice 1 against voice 0, {group}", first, second), (f"Voice 1 against step 55,000, {group}", base, second)):
            rows = word_gates(old, new, WER_LIMIT if group == "hadith" else math.inf)
            if group == "names":
                rows += name_gate(old, new)
                far = [[row for row in side if row["unit"] not in related] for side in (old, new)]
                more.append((f"{title}: the names with no related form in the training text", [(*row[:2], "reported") for row in name_gate(*far)]))
                if old is base:
                    aim += [f"- {title.split(' against')[0]}, {value[0].split(', ', 1)[1]}: {value[1]}. {'Reached' if value[2] == 'pass, better' else 'Not shown'}." for value in rows[-len(WAYS):]]
            gates.append((title, rows))
            more.append((f"{title}: lengths", lengths(old, new)))
            if any(not row[2].startswith("pass") for row in rows):
                texts.append((f"{title}: the texts with the largest loss", lost(old, new, group)))
    more.append(("Voice 1 against its teacher clips, pilot texts", reports(measured(None, 0, "pilot"), measured(onnx, 1, "pilot"))
                 + [(title, value, "reported") for title, value, _ in word_gates(measured(None, 0, "pilot", device), measured(onnx, 1, "pilot", device))]))
    failed, unclear = failures(gates), failures(gates, "not clear")
    write(name, [f"Result: {'FAIL' if failed else 'not clear, the owner decides' if unclear else 'success: each gate passes, and voice 1 has a higher UTMOS than voice 0 and step 55,000'}.", "",
                 "Names, the aim of version 0.2, against step 55,000:", "", *aim, "", f"Failed gates: {'; '.join(failed) or 'none'}.", "", f"Not clear: {'; '.join(unclear) or 'none'}.", "",
                 "The texts of the pilot were not kept out of the b1 training list, so that set is not unseen for voice 1.", "",
                 f"Whisper on {device}. Model: `{hashlib.sha256(onnx.read_bytes()).hexdigest()}`."], gates + texts + more)


def listen(arm, step):
    import onnxruntime as ort
    import soundfile
    import synth

    ort.set_seed(0)
    texts = [(f"ends-{book}-{number}", synth.find(book, number)[2]) for book, number in ENDS]
    texts.append(("ends-page-compare", synth.find(json.loads((T.ROOT / "site" / "public" / "player" / "compare.json").read_text())["text"])[2]))
    texts += [(f"names-{row['id']}", synth.find(row["text"])[2]) for row in random.Random(T.NAME_SEED).sample(T.load_tsv(NAMES), 5)]
    for folder, model, voice in (("step-55000", BASE_ONNX, 0), (f"arm-{arm}-step-{step}-voice-0", exported(arm, step), 0), (f"arm-{arm}-step-{step}-voice-1", exported(arm, step), 1)):
        session, out = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"]), HOME / "listen" / folder
        out.mkdir(parents=True, exist_ok=True)
        for name, text in texts:
            audio, _, _ = synth.speak(session, text, speed=0.91, lift=8.0, tail=44.0, voice=voice)
            soundfile.write(out / f"{name}.wav", audio, T.RATE, subtype="PCM_16")
        print(f"{len(texts)} texts: {out}", flush=True)
    (HOME / "listen" / "texts.tsv").write_text("".join(f"{name}\t{text.text}\n" for name, text in texts), encoding="utf-8")


def sequence(source, without):
    found = [HOME / "data" / f"arm-{arm}" / "annotations.json" for arm in (1, 2)]
    if not all(path.exists() for path in found) or not any(run_folder(arm).exists() for arm in (1, 2)):
        data(source, without)
    made = json.loads(found[0].read_text())
    if (made["source"], made["without"]) != (hashlib.sha256(source.read_bytes()).hexdigest(), list(without)):
        sys.exit(f"STOP: {source} or --without is not that of the training that started")
    for arm in (1, 2):
        train(arm, FIRST)
    for arm in (1, 2):
        states(arm)
    for arm in arms():
        train(arm, LAST)
        step, voice_0 = states(arm)
        if step:
            final(arm, step, "cuda")
            return listen(arm, step)
        if voice_0:
            sys.exit(f"STOP: no state of arm {arm} passes all gates, but voice 0 passes. Look at the curves: more steps on the same data, or a second run with 2 copies")
        print(f"arm {arm}: each state after {FIRST:,} fails a gate of voice 0", flush=True)
    sys.exit("STOP: no arm passes the gates of voice 0; the result goes to the owner")


def main():
    parser = argparse.ArgumentParser(description="Task 5 of version 0.2: the training with two voices.")
    steps = parser.add_subparsers(dest="step", required=True)
    steps.add_parser("names", help="write the name test set, one time")
    for name, text in (("data", "build the training rows of both arms from all that is there"), ("sequence", "data, both arms, gates, the chosen arm, the test sets, listening files; the same command goes on after a stop")):
        step = steps.add_parser(name, help=text)
        step.add_argument("--input", type=T.Path, default=INPUT, help="the accepted clips of task 4 (`task4.py input`)")
        step.add_argument("--without", nargs="+", default=[], metavar="STAGE", help="leave out the clips of a stage of task 4, for example full-3")
    step = steps.add_parser("train", help="start or continue the training of one arm; more options go to tiny_voca.train")
    step.add_argument("arm", type=int, choices=(1, 2))
    step.add_argument("steps", type=int, help="the last step, for example 60000")
    step.add_argument("--no-limits", action="store_true", help="go on after a stop at a limit, when the curves were examined")
    step = steps.add_parser("states", help="export each kept state of an arm, measure it on the validation texts (CPU), write the gates")
    step.add_argument("arm", type=int, choices=(1, 2))
    steps.add_parser("arms", help=f"compare both arms at the steps {CHOICE_STEPS}, on the validation texts (CPU)")
    steps.add_parser("control", help="the measures of the arms for two states of T8b (CPU)")
    for name, text in (("final", "all gates of the chosen state, with the test sets; one time"), ("listen", "ten texts with step 55,000 and both voices of a state")):
        step = steps.add_parser(name, help=text)
        step.add_argument("arm", type=int, choices=(1, 2))
        step.add_argument("at", type=int)
        if name == "final":
            step.add_argument("--device", default="cuda", choices=("cuda", "cpu"), help="for Whisper")
    args, more = parser.parse_known_args()
    if more and args.step != "train":
        parser.error(f"not known: {' '.join(more)}")
    if args.step in ("train", "sequence"):
        STOP.unlink(missing_ok=True)
    if args.step == "names":
        names()
    elif args.step == "data":
        data(args.input, args.without)
    elif args.step == "sequence":
        sequence(args.input, args.without)
    elif args.step == "train":
        train(args.arm, args.steps, *more, limits=not args.no_limits)
    elif args.step == "states":
        states(args.arm)
    elif args.step == "arms":
        arms()
    elif args.step == "control":
        control()
    elif args.step == "final":
        final(args.arm, args.at, args.device)
    elif args.step == "listen":
        listen(args.arm, args.at)


if __name__ == "__main__":
    main()
