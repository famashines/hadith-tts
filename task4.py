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
import csv
import difflib
import functools
import hashlib
import heapq
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import unicodedata
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = Path.home() / ".cache" / "hadith-tts"
TASK = CACHE / "task4"
RAW = TASK / "raw"
PILOT = CACHE / "pilot"
RESULTS = ROOT / "results"
HELDOUT, SELECTION = RESULTS / "task4-heldout.tsv", RESULTS / "task4-selection.tsv"
NEXT_SELECTION, STOCK = RESULTS / "task4-selection-2-not-reviewed.tsv", RESULTS / "task4-stock-runs.tsv"
STEP_CONFIG = CACHE / "t9-full" / "run" / "config.json"
VOICE, VOICE_ID, SEEDS = "voice-b-1", "b1", (2, 3)
TEACHER = ("openbmb/VoxCPM2", "7936080b41163874f38610f46f438e2c0757f9fd")
RATE, FRAME, QUIET_DB, LEAD, TAIL = 24000, 240, 40.0, 0.15, 0.25
NAME_SEED, NAME_STRATA, NAMES_HELD = 20261215, 5, 300
NOT_NAMES = ("حدث", "أخبر")
NOT_NAME_WORDS = frozenset("واللفظ الإسناد مولى زوج امرأة رجل رجلا أصحابه أصحاب أهل أبيه أمه أخيه عمه جده بني ابنة يعني نحوه مثله بمثله".split())
PREFIXES = "وفبلك"
FOLD = str.maketrans("ىأإآٱ", "ياااا")
BEFORE_NAME = frozenset("عن حدثنا حدثني أخبرنا أخبرني سمعت بن ابن ابنة أبو أبي أبى أبا أم بنت عبد".split())
MIN_WORDS, PAIR_NEED, NAME_NEED = 3, 10, 2
COVER_HOURS, LIST_HOURS, SECONDS_A_CHAR, PLAN_HOURS = 3.0, 12.0, 0.068, 6.0
SHARED_RUN, STOCK_HADITH = 5, 50
PLAN, REPAIRED_PLAN, SURE = "pauses.jsonl", "pauses-commas.jsonl", 1.0
QUIET_VOWEL_DB, SILENCE_DB = -20.0, -30.0
SILENCE_PLAN = "pauses-silences.jsonl"
INPUT, CLIPS = TASK / "task5-input.jsonl", RESULTS / "task4-clips.tsv"
DRY_SEED = 4
FILTER_SECONDS = 1.81
LONG_PAUSE, LONG_CLOSURE, SHORT_HAMZA = 15, 0.24, 3
STOPS = frozenset("b t d tˤ dˤ k q ʔ dʒ".split())
LIMITS = {"cer": 0.10, "ms_low": 85, "ms_high": 190, "semitones": 5.0, "doubtful": 1, "doubtful_new": 0}
STAGES = {"full": (1.0, 3.0, 5.0), "try": (0.01, 0.02)}
SALUTATION = "صلى الله عليه وسلم".split()
VOX = ("uv run --no-project --python 3.12 --with voxcpm --with soundfile --with torch==2.6.0 --with torchaudio==2.6.0 "
       "--index https://download.pytorch.org/whl/cu124 --index-strategy unsafe-best-match python").split()
REFERENCE_HZ = 122
TEACHER_TEXT = RESULTS / "task4-teacher-text.tsv"
MARKED_YA = re.compile("ى(?=[\u064e\u064f\u0650\u0652\u0651\u064c\u064d])")
QALA = re.compile("(?<![^ ])(?:[وف]\u064e)?ق\u064eالا\u064e(?=[ ،.]|$)")
DOUBLED_LAM = re.compile("ل(?:\u0651\u064eا|\u064e\u0651ا|ا\u064e\u0651|ا\u0651\u064e)(?=[\u0621-\u064a])")
LATE_MARK = re.compile("(?<=[\u0621-\u064a])ا\u064e(?=[\u0621-\u064a])")
SILENT_WAW = re.compile("(عَمْر[\u064c-\u0650])و(?=[ ،.]|$)")


def norm(text):
    import eval as E

    return E.norm_ar(text)


def spoken(text):
    from hadith_tts import frontend

    tokens = frontend.tokens_of(text)
    full = iter([tokens[i] for i in frontend.render(tokens).tokens])
    for part in frontend.cut(text):
        words = []
        for source, sounds in part.sounds.words:
            token = None if (source, sounds) in frontend.ADDED else next(full)
            assert token is None or token[1] == source, (source, token)
            words.append({",": "،", ".": "."}.get(sounds[0]) or token[2])
        yield part, unicodedata.normalize("NFKC", " ".join(words)).replace(" ،", "،").replace(" .", ".")
    assert next(full, None) is None


def unmarked(teacher):
    from hadith_tts.phones import MARKS

    return [word for word in teacher.replace("،", " ").replace(".", " ").split() if not set(word) & set(MARKS)]


def marks_first(text, pattern):
    return pattern.sub(lambda found: found[0].replace("ا\u064e", "\u064eا"), text)


def for_teacher(text):
    return marks_first(SILENT_WAW.sub(r"\1", MARKED_YA.sub("ي", text)), QALA)


def teacher_text():
    import align

    rows, first = selection(), {row["id"]: row for row in load_tsv(TEACHER_TEXT)} if TEACHER_TEXT.exists() else {}
    sounds = lambda text: align.clip_sounds(plain(text))
    made = {row["part"] for k in range(1, len(STAGES["full"]) + 1) if (TASK / f"full-{k}" / "rows.jsonl").exists() for row in batch_rows(f"full-{k}")}
    for row in rows:
        old, new = row["teacher text"], for_teacher(row["teacher text"])
        if row["id"] not in made:
            new = marks_first(new, LATE_MARK)
        if new != old:
            assert sounds(new) == sounds(old), row["id"]
            first.setdefault(row["id"], {"id": row["id"], "book text": old})
            row["teacher text"] = new
    for path, table in ((SELECTION, rows), (TEACHER_TEXT, [{**first[row["id"]], "teacher text": row["teacher text"]} for row in rows if row["id"] in first])):
        path.write_text("".join("\t".join(line) + "\n" for line in (table[0], *(row.values() for row in table))), encoding="utf-8")
    print(f"{len(first)} parts with another text for the teacher")


@functools.cache
def book_texts():
    return {plain(row["teacher text"]): plain(row["book text"]) for row in load_tsv(TEACHER_TEXT)}


def book_words(text):
    return [norm(word) for word in book_texts().get(plain(text), plain(text)).split()]


def forms(word):
    word = word.translate(FOLD)
    found = {word}
    for _ in range(2):
        found |= {w[1:] for w in found if w[:1] in PREFIXES and len(w) > 3}
    found |= {"ال" + w[2:] for w in found if w.startswith("لل")}
    return found | {w[:-1] for w in found if w.endswith("ا") and len(w) > 3}


def held_name(word, names):
    return not names.isdisjoint(forms(word))


def inside(text, index, big):
    padded = f" {text} "
    return padded in big or any(f" {other} " in padded for word in set(text.split()) for other in index.get(word, ()))


def indexed(texts):
    index = collections.defaultdict(list)
    for text in texts:
        index[text.split()[0]].append(text)
    return index, "|" + "|".join(f" {text} " for text in texts) + "|"


assert inside("قال حدثنا", *indexed(["ثم قال حدثنا مالك"])) and inside("ثم قال حدثنا مالك عن", *indexed(["قال حدثنا مالك"]))
assert not inside("قال حدثنا", *indexed(["قال حدثناه"]))


def content(text):
    from rare_pairs import NOT_NAMES as FORMULA

    skip = {word.translate(FOLD) for word in FORMULA}
    return [word for word in text.translate(FOLD).split() if word not in skip]


def runs(words):
    return {tuple(words[i:i + SHARED_RUN]) for i in range(len(words) - SHARED_RUN + 1)}


def stock_runs(held_runs, hadith_words):
    counts = collections.Counter(run for words in hadith_words for run in runs(words) & held_runs)
    return collections.Counter({run: count for run, count in counts.items() if count >= STOCK_HADITH})


def name_rows():
    import eval as E

    table = list(csv.DictReader((RESULTS / "rare-names.tsv").open(encoding="utf-8"), delimiter="\t"))
    counts, context = collections.Counter(), set()
    for _, _, text in E.hadith.rows():
        words = E.norm_ar(text).split()
        counts.update(words)
        context.update(b for a, b in zip(words, words[1:]) if a in BEFORE_NAME or (a[:1] in "وف" and a[1:] in BEFORE_NAME))
        context.update(a for a, b in zip(words, words[1:]) if b in ("بن", "بنت"))
    kept = [row for row in table if row["in the training text"] == "no"
            and not any(stop in row["word"] for stop in NOT_NAMES) and row["word"] not in NOT_NAME_WORDS
            and not (row["word"][:1] in ("و", "ف") and counts[row["word"][1:]] > counts[row["word"]])
            and (row["word"] in context or (row["word"].startswith("ال") and row["word"].endswith("ي")))]
    return len(table), sum(row["in the training text"] == "no" for row in table), kept


def heldout():
    import eval as E

    total, unseen, names = name_rows()
    names.sort(key=lambda row: (int(row["uses in chains"]), row["word"]))
    size = -(-len(names) // NAME_STRATA)
    pick, lines = random.Random(NAME_SEED), ["kind\tkey\tstratum\tuses in chains\tbare text"]
    for k in range(NAME_STRATA):
        stratum = names[k * size:(k + 1) * size]
        chosen = sorted(pick.sample(stratum, NAMES_HELD // NAME_STRATA), key=lambda row: -int(row["uses in chains"]))
        lines += [f"name\t{row['word']}\t{k + 1} ({stratum[0]['uses in chains']} to {stratum[-1]['uses in chains']} uses)\t{row['uses in chains']}\t{row['word']}"
                  for row in chosen]
    test = list(csv.DictReader((RESULTS / "hadith-test.tsv").open(encoding="utf-8"), delimiter="\t"))
    assert len(test) == 204 and {(r["book"], r["number"]) for r in test} == {(r["book"], str(r["number"])) for r in E.hadith_rows()}
    lines += [f"hadith\t{row['book']} {row['number']}\t\t\t" for row in test]
    out = CACHE / "clartts-24k-hp70"
    for split in ("validation", "test"):
        for row in map(json.loads, (out / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()):
            lines.append(f"clartts {split}\t{row['id']}\t\t\t{norm(row['text'])}")
    HELDOUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    kinds = collections.Counter(line.split("\t")[0] for line in lines[1:])
    print(f"name rows {total}, not in the training text {unseen}, names after the machine rules {len(names)}, strata of {size} kinds")
    print(f"{HELDOUT.name}: {dict(kinds)}")


def held():
    rows = list(csv.DictReader(HELDOUT.open(encoding="utf-8"), delimiter="\t"))
    names = {row["key"] for row in rows if row["kind"] == "name"}
    hadith = {tuple(row["key"].split()) for row in rows if row["kind"] == "hadith"}
    return names, hadith, [row["bare text"] for row in rows if row["kind"].startswith("clartts")]


def new_names():
    return {row["word"] for row in name_rows()[2]} - held()[0]


def unseen_pairs():
    lines = (RESULTS / "rare-names.md").read_text(encoding="utf-8").split("## The unseen pairs")[1].split("##")[0].splitlines()
    pairs = {tuple(line.split("`")[1].split()) for line in lines if line.startswith("| `")}
    assert len(pairs) == 98
    return pairs


def select():
    if SELECTION.exists():
        sys.exit(f"FAIL: {SELECTION.name} is the approved list; this step makes another list with the text of the books")
    import align
    import eval as E
    import rare_pairs
    from hadith_tts import hadith

    names, test, clartts = held()
    targets, pairs = new_names(), unseen_pairs()
    names = {name.translate(FOLD) for name in names}
    removed, seen, items = collections.Counter(), set(), []
    every = [(book, str(number), k, part, teacher) for book, number, text in hadith.rows() for k, (part, teacher) in enumerate(spoken(text))]
    held_texts = collections.defaultdict(list)
    for book, number, _, _, teacher in every:
        if (book, number) in test:
            held_texts[book, number].append(norm(teacher))
    whole = [" ".join(parts) for parts in held_texts.values()]
    bodies = [" ".join(words[E.chain_length(words) or 0:]) for words in map(str.split, whole)]
    held_runs = set().union(*(runs(content(body)) for body in bodies))
    stock = stock_runs(held_runs, (content(norm(text)) for book, number, text in hadith.rows() if (book, str(number)) not in test))
    STOCK.write_text("run of content words\thadith that are not held out\n" + "".join(f"{' '.join(run)}\t{count}\n" for run, count in sorted(stock.items(), key=lambda item: (-item[1], item[0]))), encoding="utf-8")
    held_runs -= set(stock)
    made = {}
    for name in ("full-1", "dry2"):
        for row in csv.DictReader((RESULTS / f"task4-{name}.tsv").open(encoding="utf-8"), delimiter="\t"):
            made.setdefault(row["id"], row)
    made_texts = {norm(row["teacher text"]).translate(FOLD): key for key, row in made.items()}
    hadith_index, clartts_index = (indexed([text.translate(FOLD) for text in group]) for group in (whole, clartts))
    pool_pairs, pool_names = collections.Counter(), collections.Counter()
    for book, number, k, part, teacher in every:
        words = norm(teacher).split()
        bare = " ".join(words).translate(FOLD)
        units = collections.Counter(("pair", " ".join(pair)) for _, pair in rare_pairs.word_pairs(part.sounds.words) if pair in pairs)
        units.update(("name", word) for word in set(words) if word in targets)
        reason = ("part of a held-out hadith" if (book, number) in test
                  else f"fewer than {MIN_WORDS} words" if len(words) < MIN_WORDS
                  else "front-end problem" if part.sounds.problems
                  else "a word with no vowel marks" if unmarked(teacher)
                  else "teacher text gives other sounds" if align.clip_sounds(teacher[:-1]) != list(part.sounds.symbols[1:-1])
                  else "inside a held-out hadith" if inside(bare, *hadith_index)
                  else "shares a sentence with ClArTTS validation or test" if inside(bare, *clartts_index)
                  else f"shares {SHARED_RUN} content words in a row with a held-out body" if not held_runs.isdisjoint(runs(content(bare)))
                  else "has a held-out name" if any(held_name(word, names) for word in words)
                  else "same text as an earlier part" if bare in seen or made_texts.get(bare, f"{book}-{number}-{k}") != f"{book}-{number}-{k}" else None)
        if reason:
            removed[reason] += 1
            continue
        seen.add(bare)
        pool_pairs.update(u[1] for u in units if u[0] == "pair")
        pool_names.update(u[1] for u in units if u[0] == "name")
        items.append({"id": f"{book}-{number}-{k}", "teacher": teacher, "words": len(words), "seconds": len(teacher) * SECONDS_A_CHAR, "units": units})
    need = {("pair", " ".join(pair)): PAIR_NEED for pair in pairs} | {("name", word): NAME_NEED for word in targets}
    places = {item["id"]: n for n, item in enumerate(items)}
    left_out = [key for key in made if key not in places]
    print(f"made parts {len(made)}, not in the new list: {left_out}")
    first, taken = [(made[key]["stream"], items[places[key]]) for key in made if key in places], {places[key] for key in made if key in places}
    assert all(item["teacher"] == made[item["id"]]["teacher text"] for _, item in first)
    for _, item in first:
        if made[item["id"]]["status"].startswith("kept"):
            for unit, count in item["units"].items():
                need[unit] = max(0, need[unit] - count)
    cover, seconds = [], sum(item["seconds"] for stream, item in first if stream == "cover")
    first_seconds, first_cover = sum(item["seconds"] for _, item in first), seconds
    for kinds in (("pair",), ("pair", "name")):
        gain = lambda item: sum(min(count, need[unit]) for unit, count in item["units"].items() if unit[0] in kinds)
        heap = [(-gain(item) / item["words"], n) for n, item in enumerate(items) if item["units"] and n not in taken]
        heapq.heapify(heap)
        while heap and seconds < COVER_HOURS * 3600:
            score, n = heapq.heappop(heap)
            real = gain(items[n]) / items[n]["words"]
            if not real:
                continue
            if -score > real + 1e-12:
                heapq.heappush(heap, (-real, n))
                continue
            for unit, count in items[n]["units"].items():
                need[unit] = max(0, need[unit] - count)
            cover.append(items[n])
            taken.add(n)
            seconds += items[n]["seconds"]
        if kinds == ("pair",):
            print(f"pairs first: {len(cover)} parts, {seconds / 3600:.2f} h")
    rest = [item for n, item in enumerate(items) if n not in taken]
    random.Random(NAME_SEED).shuffle(rest)
    fill, total = [], first_seconds + seconds - first_cover
    for item in rest:
        if total >= LIST_HOURS * 3600:
            break
        fill.append(item)
        total += item["seconds"]
    streams, order = {"cover": cover, "fill": fill}, list(first)
    sums, places = {"cover": seconds - first_cover, "fill": PLAN_HOURS * 3600 - first_seconds - (seconds - first_cover)}, {s: [0, 0.0] for s in streams}
    while any(places[s][0] < len(v) for s, v in streams.items()):
        s = min((s for s, v in streams.items() if places[s][0] < len(v)), key=lambda s: places[s][1] / sums[s])
        item = streams[s][places[s][0]]
        places[s] = [places[s][0] + 1, places[s][1] + item["seconds"]]
        order.append((s, item))
    assert len({item["id"] for _, item in order}) == len({norm(item["teacher"]) for _, item in order}) == len(order)
    assert not any(unmarked(item["teacher"]) for _, item in order)
    lines, hours = ["order\tid\tstream\testimated seconds\testimated hours so far\tunseen pairs\tnew names\tteacher text"], 0.0
    for n, (stream, item) in enumerate(order, 1):
        hours += item["seconds"] / 3600
        lines.append(f"{n}\t{item['id']}\t{stream}\t{item['seconds']:.1f}\t{hours:.3f}\t"
                     f"{sum(c for u, c in item['units'].items() if u[0] == 'pair')}\t{sum(u[0] == 'name' for u in item['units'])}\t{item['teacher']}")
    NEXT_SELECTION.write_text("\n".join(lines) + "\n", encoding="utf-8")
    covered = lambda kind, list_: {u[1] for item in list_ for u in item["units"] if u[0] == kind}
    print(f"parts {len(every)}, removed: {dict(removed)}, candidates {len(items)}")
    print("pairs not in the pool:", sorted(" ".join(pair) for pair in pairs if " ".join(pair) not in pool_pairs))
    print(f"pool: unseen pairs {len(pool_pairs)} of 98 kinds ({sum(pool_pairs.values())} uses), target names {len(pool_names)} of {len(targets)} kinds")
    cover, fill = ([item for s, item in order if s == stream] for stream in ("cover", "fill"))
    print(f"cover: {len(cover)} parts, {sum(i['seconds'] for i in cover) / 3600:.2f} h, pairs {len(covered('pair', cover))} kinds, names {len(covered('name', cover))} kinds")
    print(f"fill: {len(fill)} parts, {sum(i['seconds'] for i in fill) / 3600:.2f} h; list {len(order)} parts, {hours:.2f} h estimated")
    return removed


def load_tsv(path):
    return list(csv.DictReader(path.open(encoding="utf-8"), delimiter="\t"))


def selection():
    return load_tsv(SELECTION)


def load(path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else ():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            print(f"{path.name}: one broken line left out")
    return rows


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    part.replace(path)


def raw_name(part, seed, teacher):
    return f"{part}-s{seed}-{hashlib.sha256(teacher.encode()).hexdigest()[:8]}"


def new_row(part, stream, teacher, seed):
    return {"id": f"{part}-s{seed}", "part": part, "stream": stream, "teacher": teacher, "seed": seed, "raw": f"{raw_name(part, seed, teacher)}.wav"}


def make(batch):
    os.environ["HF_HOME"] = str(CACHE / "huggingface")
    rows = [row for row in batch_rows(batch) if not (RAW / row["raw"]).exists()]
    bad = {row["id"]: words for row in rows if (words := unmarked(row["teacher"]))}
    if bad:
        sys.exit(f"FAIL: words with no vowel marks: {bad}")
    if bad := [row["id"] for row in rows if for_teacher(row["teacher"]) != row["teacher"]]:
        sys.exit(f"FAIL: the teacher does not read this text right, run `task4.py teacher_text`: {bad}")
    if not rows:
        print(f"{batch}: each teacher clip exists")
        return
    import soundfile
    from huggingface_hub import snapshot_download
    import torch
    from voxcpm import VoxCPM

    from teachers import VOICE_TEXT_B

    if not torch.cuda.is_available():
        sys.exit("FAIL: no CUDA device")
    RAW.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    model = VoxCPM.from_pretrained(snapshot_download(TEACHER[0], revision=TEACHER[1], local_files_only=True), load_denoiser=False, optimize=False)
    torch.cuda.synchronize()
    print(f"model load {time.perf_counter() - started:.1f} s; {len(rows)} clips to make", flush=True)
    voice = str(PILOT / f"{VOICE}.wav")
    save(TASK / "make.jsonl", load(TASK / "make.jsonl"))
    with (TASK / "make.jsonl").open("a") as log:
        for n, row in enumerate(rows, 1):
            torch.manual_seed(row["seed"])
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            audio = model.generate(text=row["teacher"], prompt_wav_path=voice, prompt_text=VOICE_TEXT_B, reference_wav_path=voice,
                                   cfg_value=2.0, inference_timesteps=10)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            rate = model.tts_model.sample_rate
            part = (RAW / row["raw"]).with_suffix(".part.wav")
            soundfile.write(part, np.asarray(audio, np.float32).squeeze(), rate)
            log.write(json.dumps({"raw": row["raw"], "gpu_seconds": round(seconds, 3), "audio_seconds": round(len(audio) / rate, 3),
                                  "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "time": time.time()}) + "\n")
            log.flush()
            part.replace(RAW / row["raw"])
            if n % 10 == 0:
                print(f"  {n}/{len(rows)}", flush=True)


def speech(x):
    frames = x[:len(x) // FRAME * FRAME].reshape(-1, FRAME)
    level = 10 * np.log10((frames ** 2).mean(axis=1) + 1e-12)
    active = np.flatnonzero(level > level.max() - QUIET_DB)
    return int(active[0]) * FRAME, (int(active[-1]) + 1) * FRAME


assert speech(np.concatenate([np.zeros(2400), np.ones(4800), np.zeros(2400)])) == (2400, 7200)


def shape(audio, rate):
    import soxr
    from scipy.signal import butter, sosfiltfilt

    from data import HIGH_PASS_HZ, HIGH_PASS_ORDER

    x = soxr.resample(audio.astype(np.float64), rate, RATE) if rate != RATE else audio.astype(np.float64)
    x = sosfiltfilt(butter(HIGH_PASS_ORDER, HIGH_PASS_HZ, "highpass", fs=RATE, output="sos"), x)
    first, last = speech(x)
    start = max(first - int(LEAD * RATE), 0)
    x = x[start:last + int(TAIL * RATE)]
    return np.clip(np.round(x * 32768), -32768, 32767).astype("<i2")


def write(path, pcm):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    with wave.open(str(part), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(pcm.tobytes())
    part.replace(path)


def read(path):
    with wave.open(str(path), "rb") as clip:
        assert (clip.getframerate(), clip.getnchannels(), clip.getsampwidth()) == (RATE, 1, 2), path
        return np.frombuffer(clip.readframes(clip.getnframes()), "<i2") / 32768


def pilot_rows(run):
    texts = [row for row in load(PILOT / "texts.jsonl") if row["kind"] in ("name", "part")]
    return [{"id": f"{run}-{row['id']}", "part": row["id"], "stream": row["kind"], "teacher": row["text"], "seed": 0,
             "raw": str(PILOT / run / f"{row['id']}.wav")} for row in texts]


def dry_rows(old_audio):
    from hadith_tts import hadith

    old = [row for row in load(TASK / "dry" / "rows.jsonl") if row["seed"] == SEEDS[0]]
    wanted = {row["source"].rsplit("-", 1)[0] for row in old}
    said = {f"{book}-{number}-{k}": teacher for book, number, text in hadith.rows() if f"{book}-{number}" in wanted
            for k, (_, teacher) in enumerate(spoken(text))}
    rows = [new_row(row["source"], row["set"], said[row["source"]], SEEDS[0]) for row in old]
    if old_audio:
        rows = [{**row, "raw": f"{raw_name(was['source'], SEEDS[0], was['teacher'])}.wav"} for row, was in zip(rows, old)]
    return rows


def stage_rows(batch):
    kind, number = batch.rsplit("-", 1)
    target, earlier = STAGES[kind][int(number) - 1] * 3600, [f"{kind}-{k}" for k in range(1, int(number))]
    done = [row for name in earlier for row in settled(name)]
    basis = done or settled("dry2")
    share = sum(row["kept seconds"] for row in basis) / sum(row["planned seconds"] for row in basis)
    used, seconds, rows = {row["part"] for row in done}, sum(row["kept seconds"] for row in done), []
    for row in selection():
        if seconds >= target:
            break
        if row["id"] not in used:
            rows.append(new_row(row["id"], row["stream"], row["teacher text"], SEEDS[0]))
            seconds += planned(row["teacher text"]) * share
    if seconds < target:
        sys.exit(f"FAIL: the list ends before {target / 3600:g} hours of kept audio")
    return rows


def batch_rows(batch):
    path = TASK / batch / "rows.jsonl"
    if path.exists():
        return load(path)
    if batch.startswith("pilot-"):
        rows = pilot_rows(batch.removeprefix("pilot-"))
    elif batch in ("dry-before", "dry2"):
        rows = dry_rows(batch == "dry-before")
    elif batch.endswith("r") and (TASK / batch[:-1] / "rows.jsonl").exists():
        found = measures(batch[:-1])
        rows = [new_row(row["part"], row["stream"], row["teacher"], SEEDS[1]) for row in batch_rows(batch[:-1]) if retry_helps(found[row["id"]])]
    elif batch == "marks":
        rows = mark_rows()
    elif batch.rpartition("-")[0] in STAGES:
        rows = stage_rows(batch)
    elif found := re.fullmatch("(.+)-text(2?)", batch):
        texts = {row["id"]: row["teacher text"] for row in selection()}
        last = {row["part"]: row for name in (found[1], f"{found[1]}-text")[:1 + bool(found[2])] for row in batch_rows(name)}
        rows = [new_row(row["part"], row["stream"], texts[row["part"]], SEEDS[0]) for row in last.values() if texts.get(row["part"], row["teacher"]) != row["teacher"]]
    else:
        sys.exit(f"FAIL: no batch {batch}")
    assert len({row["id"] for row in rows}) == len({plain(row["teacher"]) for row in rows}) == len(rows)
    save(path, rows)
    return rows


def planned(teacher):
    return len(teacher) * SECONDS_A_CHAR


def plain(teacher):
    return " ".join(teacher.replace("،", " ").rstrip(".").split())


def clips(batch):
    import soundfile

    folder = TASK / batch
    inputs, done = [], 0
    for row in batch_rows(batch):
        target = folder / "clips" / f"{row['id']}.wav"
        if not target.exists():
            audio, rate = soundfile.read(RAW / row["raw"], dtype="float64")
            write(target, shape(audio.mean(axis=1) if audio.ndim > 1 else audio, rate))
            done += 1
        inputs.append({"id": row["id"], "text": plain(row["teacher"]), "voice_id": VOICE_ID, "split": "train", "audio": str(target),
                       "teacher_model": TEACHER[0], "reference_audio": VOICE, "source_id": row["part"], "origin": f"seed {row['seed']}"})
    save(folder / "align-input.jsonl", inputs)
    config = json.loads(STEP_CONFIG.read_text())
    (folder / "config.json").write_text(json.dumps({**config, "speakers": [config["speakers"][0], VOICE_ID]}) + "\n")
    print(f"{batch}: {done} clips made now, {len(inputs)} clips in align-input.jsonl")


def run_align(batch):
    folder = TASK / batch
    out = folder / "t7" / hashlib.sha256((folder / "align-input.jsonl").read_bytes()).hexdigest()[:12]
    features, config = out / "features", ["--config", folder / "config.json"]
    prepared = features / "train.preparation.json"
    annotate = ["tiny_voca.annotate", "--features", features, "--dataset-revision", f"task4-{batch}", "--splits", "train", *config]
    jobs = ((["tiny_voca.prepare", "--inputs", folder / "align-input.jsonl", "--output", features, "--split", "train", *config], prepared,
             prepared.exists() and json.loads(prepared.read_text())["complete"], {}),
            ([*annotate, "--output", out / "pass1"], out / "pass1" / "annotations.json", (out / "pass1" / "summary.json").exists(), {}),
            (["pauses"], None, (out / PLAN).exists(), {}),
            ([*annotate, "--output", out / "pass2"], out / "pass2" / "annotations.json", (out / "pass2" / "summary.json").exists(), {"HADITH_TTS_PLAN": PLAN}))
    for arguments, state, complete, env in jobs:
        if not complete:
            subprocess.run(["uv", "run", str(ROOT / "align.py"), *map(str, arguments), *(["--resume"] if state and state.exists() else [])], cwd=ROOT,
                           env={**os.environ, "HADITH_TTS_T7": str(out), "HADITH_TTS_SPLITS": "train", **env}, check=True)
    (folder / "aligned").unlink(missing_ok=True)
    (folder / "aligned").symlink_to(out)
    print(f"{batch}: alignment in {out}")


def groups(symbols):
    from hadith_tts import phones

    found, new = [], True
    for i, symbol in enumerate(symbols):
        if symbol not in phones.ARABIC_PHONES:
            new = True
        else:
            if new:
                found.append([])
            found[-1].append(i)
            new = False
    return found


def case_vowels(table, symbols, places, words):
    import align
    import vowels as V

    score = functools.partial(align.ctc_score, table, vocabulary=V.vocabulary())
    base, found = score(symbols), []
    for k in range(len(words) - 3):
        if words[k:k + 4] == SALUTATION:
            for word, at, ending in (("الله", k + 1, "u"), ("عليه", k + 2, "i"), ("وسلم", k + 3, "")):
                last = places[at][-1]
                if symbols[last + 1] != "<sp>":
                    continue
                if ending == symbols[last]:
                    found.append([word, round(base - score([*symbols[:last], *symbols[last + 1:]]), 2)])
                elif symbols[last] == "m":
                    found.append([word, round(score([*symbols[:last + 1], "a", *symbols[last + 1:]]) - base, 2)])
    return found


def table_of(batch, row):
    import align
    import model
    import torch
    import vowels as V

    wave_ = torch.load(TASK / batch / "aligned" / "features" / row["path"], weights_only=True)["wave"].numpy()
    return model.sum_labels(np.load(TASK / batch / "aligned" / "tables" / f"{align.wave_key(wave_)}.npy").astype(np.float32), V.vocabulary())


def two_words(bare):
    return " ".join("آل الله" if word == "آلله" else word for word in bare.split())


def helping_vowel(word, sound, is_last, after):
    from hadith_tts.frontend import TANWIN

    return bool(set(word) & set(TANWIN)) and sound == "i" and is_last and after == "<sp>"


def bare(text):
    return norm(unicodedata.normalize("NFKC", text))


def hearing(text, hyp):
    import teachers

    hyp, found = bare(hyp), []
    for ref in dict.fromkeys((bare(text), two_words(bare(text)), " ".join(book_words(text)))):
        found.append({"cer": teachers.errors(ref, hyp)["char errors"] / len(ref), "words": word_counts(ref, hyp)})
    return min(found, key=lambda m: m["cer"])


def vowel_list(table, symbols):
    import vowels as V

    places = groups(symbols)
    of = {i: k for k, place in enumerate(places) for i in place}
    return {i: [of[i], symbols[i], round(margin, 2), 0, int(i == places[of[i]][-1])] for i, (margin, _) in V.heard(table, symbols).items()}


def said_vowels(table, symbols, words, targets, pairs):
    import rare_pairs

    rare = {i for i, _, left, right in rare_pairs.pairs(symbols) if left in pairs or right in pairs}
    return [[k, sound, margin, int(i in rare or words[k] in targets), last] for i, (k, sound, margin, _, last) in vowel_list(table, symbols).items()]


def doubtful_vowels(said, text, symbols):
    words, symbols = text.split(), symbols.split()
    places = groups(symbols)
    return [vowel for vowel in said if vowel[2] < -1.0 and not helping_vowel(words[vowel[0]], vowel[1], vowel[4], symbols[places[vowel[0]][-1] + 1])]


def judge(m, text):
    m |= hearing(text, m["hyp"])
    if "said" in m:
        found = doubtful_vowels(m["said"], text, m["symbols"])
        m |= {"vowels": len(m["said"]), "doubtful": len(found), "doubtful_new": sum(vowel[3] for vowel in found)}
    return m


def word_counts(text, hyp):
    ref, heard = (bare(t).translate(FOLD) for t in (text, hyp))
    return [len(ref.split()), len(heard.split()), ref.replace(" ", "") == heard.replace(" ", "")]


def measure(batch):
    import align
    import eval as E
    import soxr
    import teachers
    import vowels as V
    from hadith_tts import phones

    folder = TASK / batch
    aligned = folder / "aligned"
    by_id = lambda path: {row["id"]: row for row in load(aligned / path)}
    features, rejected = by_id("features/train.jsonl"), by_id("features/train.rejected.jsonl")
    durations, gates = by_id("pass2/raw/train.jsonl"), by_id("pass2/train.rejected.jsonl")
    plan = {row["text"]: row["segments"] for row in load(aligned / PLAN)}
    asked = {row["id"]: row["teacher"] for row in batch_rows(batch)}
    targets, pairs = new_names(), unseen_pairs()
    store = folder / "measures.jsonl"
    done = measures(batch)
    save(store, done.values())
    whisper = functools.cache(lambda: E.load_whisper("cuda"))
    todo = [row for row in load(folder / "align-input.jsonl") if row["id"] not in done]
    lows, keys = [], []
    for row in todo:
        low = soxr.resample(read(Path(row["audio"])), RATE, 16000)
        lows.append((np.concatenate([np.zeros(16 * 300), low]).astype(np.float32), 16000))
        keys.append(hashlib.sha256(json.dumps(["task4", row["id"], 300]).encode() + low.astype(np.float32).tobytes()).hexdigest())
    heard = teachers.timed(whisper, lows, keys)
    del whisper
    with store.open("a", encoding="utf-8") as out:
        for row, hyp in zip(todo, heard):
            audio, text = read(Path(row["audio"])), row["text"]
            first, last = speech(audio)
            letters = len(norm(text).replace(" ", ""))
            tone = teachers.pitch(soxr.resample(audio[first:last], RATE, 16000))
            found = {"id": row["id"], "hyp": hyp, "seconds": len(audio) / RATE, "speech": (last - first) / RATE, "lead": first / RATE,
                     "tail": (len(audio) - last) / RATE, "ms_char": 1000 * (last - first) / RATE / letters,
                     "hertz": 100 * 2 ** (tone["median"] / 12) if tone else None}
            if row["id"] in rejected:
                found["align"] = [rejected[row["id"]]["reason"]]
            elif row["id"] in features:
                segments = plan.get(text, [[text, True]])
                symbols = [phones.BOS, *align.segment_sounds(segments), phones.EOS]
                table, places = table_of(batch, features[row["id"]]), groups(symbols)
                words = book_words(text)
                assert len(words) == len(places), (row["id"], len(words), len(places))
                said = said_vowels(table, symbols, words, targets, pairs)
                ends = [int(end) for end, segment in zip(np.cumsum([len(segment[0].split()) for segment in segments])[:-1], segments) if len(segment) == 2]
                commas = np.cumsum([len(segment.split()) for segment in asked[row["id"]].rstrip(".").split("،")])[:-1].tolist()
                kept, decided = teachers.shadda(table, text, symbols[1:-1], V.vocabulary(), lambda t: rival_sounds(t, segments))
                found |= {"symbols": " ".join(symbols), "said": said, "case": case_vowels(table, symbols, places, words),
                          "shadda": [int(kept), decided], "commas_asked": commas, "commas_made": ends,
                          "full_forms": [int(not segment[1]) for segment in segments], "align": gates.get(row["id"], {}).get("reasons", [])}
                record = durations.get(row["id"])
                if record and record["ok"]:
                    assert len(record["durations"]) == len(symbols), row["id"]
                    found["long_sp"] = sum(s == phones.SP and d >= LONG_PAUSE for s, d in zip(symbols, record["durations"]))
            out.write(json.dumps(found, ensure_ascii=False) + "\n")
            out.flush()
    print(f"{batch}: measured {len(todo)} clips")


def rival_sounds(text, segments):
    import align

    words, changed = text.split(), []
    for segment, *form in segments:
        size = len(segment.split())
        changed.append([" ".join(words[:size]), *form])
        words = words[size:]
    return align.segment_sounds(changed)


def measures(batch):
    texts = {row["id"]: row["text"] for row in load(TASK / batch / "align-input.jsonl")}
    return {row["id"]: judge(row, texts[row["id"]]) for row in load(TASK / batch / "measures.jsonl")}


def vowel_fault(m, limit=LIMITS["doubtful"], new=LIMITS["doubtful_new"]):
    return "vowels" in m and (m["doubtful"] > limit or m.get("doubtful_new", 0) > new)


def word_fault(m):
    text, heard, same_letters = m["words"]
    return text != heard and not same_letters


RULES = {
    "align": (lambda m: bool(m.get("align")) or "vowels" not in m, lambda m: "align: " + ", ".join(m.get("align") or ["not aligned"])),
    "cer": (lambda m: m["cer"] > LIMITS["cer"], lambda m: f"Whisper CER {m['cer']:.1%}"),
    "words": (word_fault, lambda m: f"Whisper hears {m['words'][1]} words of {m['words'][0]}"),
    "time": (lambda m: not LIMITS["ms_low"] <= m["ms_char"] <= LIMITS["ms_high"], lambda m: f"{m['ms_char']:.0f} ms a letter"),
    "pitch": (lambda m: m["hertz"] is None or abs(12 * np.log2(m["hertz"] / REFERENCE_HZ)) > LIMITS["semitones"],
              lambda m: f"median pitch {m['hertz'] or 0:.0f} Hz"),
    "vowels": (vowel_fault, lambda m: f"{m['doubtful']} doubtful vowels of {m['vowels']}, {m['doubtful_new']} in new names and pairs"),
}


def faults(m, rules=RULES):
    return [name for name in rules if RULES[name][0](m)]


def retry_helps(m):
    found = faults(m)
    return bool(found) and "vowels" not in found


def wilson(bad, total):
    if not total:
        return "-"
    p, z = bad / total, 1.96
    middle, half = (p + z * z / (2 * total)) / (1 + z * z / total), z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return f"{bad}/{total} ({p:.1%}, {max(middle - half, 0):.1%} to {middle + half:.1%})"


def reader():
    import eval as E
    import soxr
    import teachers

    out = CACHE / "clartts-24k-hp70"
    margins = {row["id"]: [v["margin"] for v in row["vowels"]] for row in load(CACHE / "vowel-margin.jsonl")}
    rows = [row for split in ("validation", "test") for row in load(out / f"{split}.jsonl")]
    whisper = functools.cache(lambda: E.load_whisper("cuda"))
    audios = [read(out / row["audio"]) for row in rows]
    lows = [soxr.resample(audio, RATE, 16000) for audio in audios]
    keys = [hashlib.sha256(json.dumps(["task4 reader", row["id"], 300]).encode() + low.astype(np.float32).tobytes()).hexdigest() for row, low in zip(rows, lows)]
    heard = teachers.timed(whisper, [(np.concatenate([np.zeros(16 * 300), low]).astype(np.float32), 16000) for low in lows], keys)
    found = []
    for row, audio, hyp in zip(rows, audios, heard):
        first, last = speech(audio)
        ref = norm(row["text"]).replace("ى", "ي")
        found.append({"id": row["id"], "split": row["split"], "hyp": hyp, "lead": first / RATE, "tail": (len(audio) - last) / RATE,
                      "ms_char": 1000 * (last - first) / RATE / len(ref.replace(" ", "")), "words": word_counts(row["text"], hyp),
                      "cer": teachers.errors(ref, norm(unicodedata.normalize("NFKC", hyp)).replace("ى", "ي"))["char errors"] / len(ref)})
        if row["id"] in margins:
            found[-1] |= {"vowels": len(margins[row["id"]]), "doubtful": sum(m < -1.0 for m in margins[row["id"]])}
    save(TASK / "reader" / "measures.jsonl", found)
    print(f"reader: {len(rows)} clips measured")


def controls():
    import vowels as V

    lines = ["| Clips | " + " | ".join(RULES) + " | any rule |", "| --- |" + " --- |" * (len(RULES) + 1)]
    for batch, title in (("pilot-silma-vb1s3", "SILMA, voice B1 (added words)"), ("pilot-voxcpm2", "VoxCPM2, voice 3 (another voice)")):
        found = measures(batch)
        for kind in ("name", "part"):
            group = [found[row["id"]] for row in batch_rows(batch) if row["stream"] == kind]
            lines.append(f"| {title}, {kind}s | " + " | ".join(str(sum(rule in faults(m) for m in group)) for rule in RULES)
                         + f" | {wilson(sum(bool(faults(m)) for m in group), len(group))} |")
    pick, batch = random.Random(DRY_SEED), "dry2"
    clean = [m for m in measures(batch).values() if not faults(m) and not m["doubtful"]]
    texts = {row["id"]: plain(row["teacher"]) for row in batch_rows(batch)}
    features = {row["id"]: row for row in load(TASK / batch / "aligned" / "features" / "train.jsonl")}
    seen = collections.Counter()
    for m in clean:
        words = norm(texts[m["id"]]).split()
        for size in (1, 3):
            k = pick.randrange(max(len(words) - size, 1))
            for side, ref in (("too many", words[:k] + words[k + size:]), ("missing", words[:k] + pick.choices(words, k=size) + words[k:])):
                ref = " ".join(ref)
                changed = {**hearing(ref, m["hyp"]), "ms_char": 1000 * m["speech"] / len(ref.replace(" ", ""))}
                for label, rules in (("cer and time", ("cer", "time")), ("cer, time and words", ("cer", "time", "words"))):
                    seen[f"{size} word{'s' * (size > 1)} {side} in the audio", label] += bool(faults(changed, rules))
        table, symbols = table_of(batch, features[m["id"]]), m["symbols"].split()
        places = [i for i, sound in enumerate(symbols) if sound in V.SHORT]
        for count in (1, 2, 3):
            changed = list(symbols)
            for i in pick.sample(places, min(count, len(places))):
                changed[i] = pick.choice(V.RIVALS[symbols[i]])
            doubtful = len(doubtful_vowels(vowel_list(table, changed).values(), texts[m["id"]], " ".join(changed)))
            for limit in (0, 1, 2):
                seen[f"{count} wrong short vowel{'s' * (count > 1)}", limit] += doubtful > limit
    lines += ["", f"The {len(clean)} clean clips of the dry batch (kept, with 0 doubtful vowels) against a text with an error put in (the audio does not change):", "",
              "| Error | cer and time | cer, time and words |", "| --- | --- | --- |"]
    for error in dict.fromkeys(key[0] for key in seen if "word" in key[0]):
        lines.append(f"| {error} | " + " | ".join(wilson(seen[error, label], len(clean)) for label in ("cer and time", "cer, time and words")) + " |")
    lines += ["", "| Error | More than 0 doubtful | More than 1 | More than 2 |", "| --- | --- | --- | --- |"]
    for error in dict.fromkeys(key[0] for key in seen if "vowel" in key[0]):
        lines.append(f"| {error} | " + " | ".join(wilson(seen[error, limit], len(clean)) for limit in (0, 1, 2)) + " |")
    lines += ["", "- A clean clip with one wrong short vowel passes the limits 1 and 2: these limits cannot see it. Only the limit 0 can.",
              "- The wrong vowel is a random rival, with the full sound of the right vowel in the audio. A real error of the teacher is often between two",
              "  vowels, so these rates are an upper bound for real errors.",
              "- The align rule did not run on the changed texts."]
    (RESULTS / "task4-controls.md").write_text("# Task 4: what the filter can see\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def formulas():
    old = {row["source"]: row for row in load(TASK / "dry" / "rows.jsonl") if row["seed"] == SEEDS[0]}
    changed = [row for row in batch_rows("dry2") if row["teacher"] != old[row["part"]]["teacher"]]
    kinds = [["عليه"], ["رضي"], ["حا", "ح"], ["الله"], ["وسلم"], ["عنه", "عنها", "عنهما", "عنهم"]]
    bare = {row["id"]: {norm(unicodedata.normalize("NFKC", w)).translate(FOLD) for w in unmarked(old[row["part"]]["teacher"])} for row in changed}
    uses, case, total = collections.defaultdict(lambda: [0, 0, 0]), collections.defaultdict(list), {}
    for name, batch in (("before", "dry-before"), ("after", "dry2")):
        found = measures(batch)
        total[name] = [(m["doubtful"], bool(faults(m))) for m in (found[row["id"]] for row in changed)]
        for row in changed:
            m, words = found[row["id"]], [norm(w).translate(FOLD) for w in plain(row["teacher"]).split()]
            for kind in kinds:
                for k, word in enumerate(words):
                    if word in kind and not bare[row["id"]].isdisjoint([*kind, "ح"] if "حا" in kind else kind):
                        vowels = [v for v in m["said"] if v[0] == k]
                        cell = uses[kind[0], name]
                        cell[0] += 1
                        cell[1] += any(v[2] < -1.0 for v in vowels)
                        cell[2] += any(v[2] < -1.0 and v[4] for v in vowels)
            for word, margin in m["case"]:
                case[word, name].append(margin)
    lines = [f"The {len(changed)} dry parts with a word with no vowel marks, seed {SEEDS[0]}. Before: the old audio. After: the audio of the marked text. The labels and the rules are the same.",
             "", "| Word | Uses | With a doubtful vowel, before | After | At the last sound, before | After |", "| --- | -: | --- | --- | -: | -: |"]
    for kind in kinds:
        (n, was, was_end), (m, now, now_end) = uses[kind[0], "before"], uses[kind[0], "after"]
        lines.append(f"| {kind[0]} | {n} | {wilson(was, n)} | {wilson(now, m)} | {was_end} | {now_end} |")
    lines += ["", "| Clips | Before | After |", "| --- | --- | --- |",
              "| Doubtful vowels in all | " + " | ".join(str(sum(d for d, _ in total[name])) for name in ("before", "after")) + " |",
              "| Rejected by a rule | " + " | ".join(wilson(sum(f for _, f in total[name]), len(changed)) for name in ("before", "after")) + " |",
              "", "The last vowel of the salutation inside a part (the label has `u`, `i`; for وسلم the label has no `a`). Full form: the text with the vowel scores better.", "",
              "| Word | Full form, before | After | Median margin, before | After |", "| --- | --- | --- | -: | -: |"]
    for word in SALUTATION[1:]:
        was, now = case[word, "before"], case[word, "after"]
        lines.append(f"| {word} | {wilson(sum(m > 0 for m in was), len(was))} | {wilson(sum(m > 0 for m in now), len(now))} | "
                     + " | ".join(f"{np.median(v):.2f}" if v else "-" for v in (was, now)) + " |")
    (RESULTS / "task4-formulas.md").write_text("# Task 4: the words with no vowel marks, before and after\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def quantiles(values):
    return " / ".join(f"{v:.3g}" for v in np.percentile(values, [5, 50, 95])) if len(values) else "-"


def calibrate():
    sets = {}
    for seed in (3, 2):
        found = measures(f"pilot-voxcpm2-vb1s{seed}")
        for kind in ("name", "part"):
            sets[f"B1 seed {seed}, {kind}s"] = [found[row["id"]] for row in batch_rows(f"pilot-voxcpm2-vb1s{seed}") if row["stream"] == kind]
    sets["ClArTTS reader, validation and test"] = load(TASK / "reader" / "measures.jsonl")
    limits = {"align": "tiny-voca annotate defaults, pass 2", "cer": f"over {LIMITS['cer']:.0%}", "words": "another number of words, if the letters are not the same",
              "time": f"outside {LIMITS['ms_low']} to {LIMITS['ms_high']} ms a letter", "pitch": f"more than {LIMITS['semitones']:g} semitones from {REFERENCE_HZ} Hz",
              "vowels": f"more than {LIMITS['doubtful']}, or more than {LIMITS['doubtful_new']} in new names and pairs"}
    usable = {title: ("cer", "words", "vowels") if "ClArTTS" in title else tuple(RULES) for title in sets}
    lines = ["| Rule | Limit | " + " | ".join(sets) + " |", "| --- | --- |" + " --- |" * len(sets)]
    for name in RULES:
        lines.append(f"| {name} | {limits[name]} | " + " | ".join(
            wilson(sum(name in faults(m, usable[title]) for m in group), len(group)) if name in usable[title] else "-" for title, group in sets.items()) + " |")
    lines.append("| any rule | | " + " | ".join(wilson(sum(bool(faults(m, usable[title])) for m in group), len(group)) for title, group in sets.items()) + " |")
    lines.append("| for information: vowels, more than 0 | | " + " | ".join(wilson(sum(vowel_fault(m, 0) for m in group), len(group)) for group in sets.values()) + " |")
    lines.append("| for information: words, also with the same letters | | "
                 + " | ".join(wilson(sum(m["words"][0] != m["words"][1] for m in group), len(group)) for group in sets.values()) + " |")
    lines += ["", "| Measure, 5% / 50% / 95% | " + " | ".join(sets) + " |", "| --- |" + " --- |" * len(sets)]
    for key, label in (("cer", "Whisper CER"), ("ms_char", "ms a letter"), ("hertz", "median pitch, Hz"), ("doubtful", "doubtful vowels"),
                       ("vowels", "vowels"), ("lead", "lead-in, s"), ("tail", "tail, s")):
        lines.append(f"| {label} | " + " | ".join(quantiles([m[key] for m in group if m.get(key) is not None]) for group in sets.values()) + " |")
    (RESULTS / "task4-calibration.md").write_text("# Task 4: the filter limits on trusted audio\n\n" + "\n".join(lines) + "\n\n"
                                                    f"- Date: {time.strftime('%Y-%m-%d')}. Commands: `uv run task4.py measure pilot-voxcpm2-vb1s3` and `-vb1s2` (after `clips` and `align`), "
                                                    "`reader`, `calibrate`. A cell: rejected/clips (share, 95% Wilson interval).\n", encoding="utf-8")
    print("\n".join(lines))


def judged(batch):
    found, made = measures(batch), {m["raw"]: m for m in load(TASK / "make.jsonl")}
    for row in batch_rows(batch):
        if row["id"] not in found:
            sys.exit(f"FAIL: {batch}: {row['id']} is not measured; run `task4.py run {batch}`")
        m = found[row["id"]]
        yield {**row, "batch": batch, "text": plain(row["teacher"]), **m, **{k: made[row["raw"]][k] for k in ("gpu_seconds", "audio_seconds", "peak_gb") if row["raw"] in made},
               "reasons": [RULES[name][1](m) for name in faults(m)]}


def settled(batch):
    again = {row["part"]: row for row in judged(f"{batch}r")} if (TASK / f"{batch}r" / "rows.jsonl").exists() else {}
    final = []
    for first in judged(batch):
        second = again.get(first["part"])
        status = ("kept" if not first["reasons"] else "removed, no retry" if not retry_helps(first) else "waits for a retry" if not second
                  else "removed" if second["reasons"] else "kept at the retry")
        kept = {"kept": first, "kept at the retry": second}.get(status)
        final.append({"part": first["part"], "stream": first["stream"], "status": status, "teacher": first["teacher"], "first": first, "second": second,
                      "kept": kept, "kept seconds": kept["seconds"] if kept else 0.0, "planned seconds": planned(first["teacher"])})
    if batch.rpartition("-")[0] not in STAGES:
        return final
    again = {row["part"]: row for name in (f"{batch}-text", f"{batch}-text2") if (TASK / name / "rows.jsonl").exists() for row in settled(name)}
    return with_list_text(final, {row["id"]: row["teacher text"] for row in selection()}, again)


def with_list_text(final, texts, again):
    rows = []
    for row in final:
        text = texts.get(row["part"], row["teacher"])
        if text != row["teacher"]:
            new = again.get(row["part"])
            row = new if new and new["teacher"] == text else {**row, "status": "old teacher text", "teacher": text, "kept": None, "kept seconds": 0.0}
        rows.append(row)
    return rows


def report(batch):
    final = settled(batch)
    n, firsts, seconds = len(final), [row["first"] for row in final], [row["second"] for row in final if row["second"]]
    lines = ["id\tstream\tstatus\tkept seed\treasons, first seed\treasons, retry seed\tclip seconds\tGPU seconds\tWhisper CER\tms a letter\tmedian pitch Hz"
             "\tdoubtful vowels\tin new names and pairs\tvowels\tdoubtful words\tcommas asked\tcommas made\tfull forms at commas\tfull form at the end\tteacher text"]
    for row in final:
        show, words = row["kept"] or row["second"] or row["first"], plain(row["teacher"]).split()
        lines.append("\t".join(str(v) for v in (
            row["part"], row["stream"], row["status"], row["kept"]["seed"] if row["kept"] else "", "; ".join(row["first"]["reasons"]),
            "; ".join(row["second"]["reasons"]) if row["second"] else "", f"{show['seconds']:.2f}",
            f"{sum(x.get('gpu_seconds', 0) for x in (row['first'], row['second']) if x):.1f}", f"{show['cer']:.3f}", f"{show['ms_char']:.0f}",
            f"{show['hertz'] or 0:.0f}", show.get("doubtful", ""), show.get("doubtful_new", ""), show.get("vowels", ""),
            " ".join(words[v[0]] for v in doubtful_vowels(show.get("said", []), plain(row["teacher"]), show.get("symbols", ""))), len(show.get("commas_asked", [])), len(show.get("commas_made", [])),
            sum(show.get("full_forms", [0])[:-1]), show.get("full_forms", [0])[-1], row["teacher"])))
    (RESULTS / f"task4-{batch}.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save(TASK / batch / "final.jsonl", [{k: row[k] for k in ("part", "stream", "status", "kept seconds", "planned seconds")}
                                         | {"kept": row["kept"]["id"] if row["kept"] else None, "batch": row["kept"]["batch"] if row["kept"] else None} for row in final])
    lines = ["| Rule | First seed: clips it rejects | Retry seed: clips it rejects |", "| --- | --- | --- |"]
    for name in RULES:
        lines.append(f"| {name} | " + " | ".join(wilson(sum(name in faults(m) for m in group), len(group)) for group in (firsts, seconds)) + " |")
    lines.append("| any rule | " + " | ".join(wilson(sum(bool(m["reasons"]) for m in group), len(group)) for group in (firsts, seconds)) + " |")
    lines += ["", "| Stream | Parts | Kept at the first seed | Kept after the retry | Kept audio, s a part |", "| --- | -: | --- | --- | -: |"]
    for stream in ("cover", "fill", None):
        group = [row for row in final if stream in (None, row["stream"])]
        if group:
            lines.append(f"| {stream or 'all'} | {len(group)} | {wilson(sum(row['status'] == 'kept' for row in group), len(group))} | "
                         f"{wilson(sum(row['kept'] is not None for row in group), len(group))} | {sum(row['kept seconds'] for row in group) / len(group):.2f} |")
    made = [m for m in firsts + seconds if "gpu_seconds" in m]
    gpu, audio = np.array([m["gpu_seconds"] for m in made]), np.array([m["audio_seconds"] for m in made])
    usual = float(np.mean([planned(row["teacher text"]) for row in selection()]))
    total, plan = sum(row["kept seconds"] for row in final), sum(row["planned seconds"] for row in final)
    make_part, check_part = gpu.mean() * usual / (plan / n), FILTER_SECONDS * usual / (plan / n)
    lines += ["", "| Vowel limit (first seed, no retry) | Kept | Parts for 5 hours | GPU hours of make |", "| --- | --- | -: | -: |"]
    for title, limit, new in ((f"{LIMITS['doubtful']}, and 0 in new names and pairs (the rule)", 1, 0), ("1", 1, 99), ("0", 0, 0), ("2", 2, 99)):
        kept = [m for m in firsts if not faults(m, [r for r in RULES if r != "vowels"]) and not vowel_fault(m, limit, new)]
        need = 5 * 3600 / (sum(m["seconds"] for m in kept) / plan) / usual if kept else 0
        lines.append(f"| {title} | {wilson(len(kept), n)} | {need:,.0f} | {need * make_part / 3600:.1f} |")
    again = sum(retry_helps(m) for m in firsts) / n
    lines += ["", "| Measure | Value |", "| --- | --- |",
              f"| Teacher audio a clip, s (mean, median, max) | {audio.mean():.2f}, {np.median(audio):.2f}, {audio.max():.2f} |",
              f"| GPU seconds a clip (mean, median, max) | {gpu.mean():.2f}, {np.median(gpu):.2f}, {gpu.max():.2f} |",
              f"| GPU peak, GB | {max(m['peak_gb'] for m in made):.2f} |",
              f"| Wall seconds of the filter a clip (clips, align, measure; measured on full-1) | {FILTER_SECONDS} |",
              f"| Kept audio, s | {total:.0f} |", f"| Kept audio / planned audio | {total / plan:.3f} |", f"| Clips that get a retry | {again:.1%} |",
              f"| Planned seconds a part, here and in the list | {plan / n:.2f}, {usual:.2f} |"]
    lines += ["", "| Kept audio | Parts | Clips with the retries | GPU hours of make | Wall hours of the filter | Wall hours in all |", "| --- | -: | -: | -: | -: | -: |"]
    for hours in STAGES["full"]:
        parts = hours * 3600 / (total / plan) / usual
        clips_, make_, filter_ = parts * (1 + again), parts * (1 + again) * make_part / 3600, parts * (1 + again) * check_part / 3600
        lines.append(f"| {hours:g} hours | {parts:,.0f} | {clips_:,.0f} | {make_:.1f} | {filter_:.1f} | {make_ + filter_:.1f} |")
    planned_commas, kept_commas = sum(len(m.get("commas_asked", [])) for m in firsts), sum(len(set(m.get("commas_asked", [])) & set(m.get("commas_made", []))) for m in firsts)
    made_commas, full = sum(len(m.get("commas_made", [])) for m in firsts), sum(sum(m.get("full_forms", [0])[:-1]) for m in firsts)
    lines += ["", f"Pause plan, first seed: the text has {planned_commas} commas; {kept_commas} of them have a pause of 160 ms or more. The plan has {made_commas} commas "
              f"({made_commas - kept_commas} at a place with no comma in the text), {full} of them after a full form. Clips with a full form at the end: "
              f"{sum(m.get('full_forms', [0])[-1] for m in firsts)}. Clips with a pause of 160 ms or more and no comma after pass 2: {sum(m.get('long_sp', 0) > 0 for m in firsts)}. "
              f"Shadda kept / decided: {sum(m['shadda'][0] for m in firsts if 'shadda' in m)}/{sum(m['shadda'][1] for m in firsts if 'shadda' in m)}."]
    (RESULTS / f"task4-{batch}.md").write_text(f"# Task 4: batch {batch}, {n} parts\n\n" + "\n".join(lines) + "\n\n"
                                               f"- Date: {time.strftime('%Y-%m-%d')}. Each part and its reasons: `results/task4-{batch}.tsv`. A cell: clips/all (share, 95% Wilson interval).\n",
                                               encoding="utf-8")
    print("\n".join(lines))
    print(dict(collections.Counter(row["status"] for row in final)))


def text_units(teacher, targets, pairs):
    import rare_pairs
    from hadith_tts.frontend import phonemize

    units = collections.Counter(("pair", " ".join(pair)) for _, pair in rare_pairs.word_pairs(phonemize(teacher).words) if pair in pairs)
    units.update(("name", word) for word in set(book_words(teacher)) if word in targets)
    return units


def at_word_end(said, text, vowel):
    from hadith_tts.frontend import TANWIN

    place, last = vowel[0], vowel[4]
    inside_word = [v for v in said if v[0] == place and not v[4]]
    return bool(last or set(text.split()[place]) & set(TANWIN) and vowel == inside_word[-1])


def vowel_class(m, vowel):
    place, last = vowel[0], at_word_end(m["said"], m["text"], vowel)
    words = m["text"].split()
    lost = last and place + 1 in m["commas_asked"] and place + 1 not in m["commas_made"]
    return "عليه" if norm(words[place]) == "عليه" else "word end at a comma that the plan took out" if lost else "other word end" if last else "other, inside a word"


def coverage_lines(final):
    import rare_pairs

    targets, pairs = new_names(), unseen_pairs()
    wanted, kept, in_labels, why = collections.Counter(), collections.Counter(), collections.Counter(), collections.defaultdict(list)
    for row in final:
        units = text_units(row["teacher"], targets, pairs)
        wanted += units
        if row["kept"]:
            kept += units
            in_labels.update(" ".join(left) for _, _, left, _ in rare_pairs.pairs(row["kept"]["symbols"].split()) if left in pairs)
        else:
            for unit in units:
                why[unit].append(f"{row['part']} ({'; '.join(row['first']['reasons'])})")
    of = lambda counts, kind: {unit[1]: count for unit, count in counts.items() if unit[0] == kind}
    lines = ["## Coverage", "", "| | In the parts | In the kept clips | In the labels of the kept clips |", "| --- | -: | -: | -: |",
             f"| Unseen pairs, kinds | {len(of(wanted, 'pair'))} | {len(of(kept, 'pair'))} | {len(in_labels)} |",
             f"| Unseen pairs, uses | {sum(of(wanted, 'pair').values())} | {sum(of(kept, 'pair').values())} | {sum(in_labels.values())} |",
             f"| New name words, kinds | {len(of(wanted, 'name'))} | {len(of(kept, 'name'))} | - |",
             "", "In the labels, a pair across a pause is not a pair.", "",
             "| Pair with no use in the labels of the kept clips | Uses in the parts | Uses in the kept clips | Rejected parts |", "| --- | -: | -: | --- |"]
    for pair, count in sorted(of(wanted, "pair").items(), key=lambda item: (-item[1], item[0])):
        if not in_labels[pair]:
            lines.append(f"| `{pair}` | {count} | {kept['pair', pair]} | {', '.join(why['pair', pair]) or '-'} |")
    gone = sorted(set(of(wanted, "name")) - set(of(kept, "name")))
    return lines + ["", f"New name words with no kept clip ({len(gone)}): {' '.join(gone) or '-'}"]


def earlier_stages(batch):
    kind, number = batch.rsplit("-", 1)
    return [f"{kind}-{k}" for k in range(1, int(number))]


def stage(batch):
    final = settled(batch)
    firsts = [row["first"] for row in final]
    lines = coverage_lines(final) + ["",
              "## The formulas (first seed)", "", "| Word | Uses | With a doubtful vowel | At the last sound | dry2, the 29 parts |", "| --- | -: | --- | -: | --- |"]
    earlier = {"عليه": "5/24", "رضي": "0/3", "حا": "0/3", "الله": "0/44"}
    for word, was in earlier.items():
        uses = [[v for v in m["said"] if v[0] == k and v[2] < -1.0] for m in firsts if "said" in m for k, w in enumerate(m["text"].split())
                if norm(w).translate(FOLD) == word]
        lines.append(f"| {word} | {len(uses)} | {wilson(sum(bool(u) for u in uses), len(uses))} | {sum(any(v[4] for v in u) for u in uses)} | {was} |")
    amr = [vowel[2] < -1.0 for m in firsts if "said" in m for vowel in amr_first_vowels(m)]
    lines += ["", f"The name عمرو, uses with a doubtful first vowel (عُمَر for عَمْر): {wilson(sum(amr), len(amr))}."]
    case = collections.defaultdict(list)
    for m in firsts:
        for word, margin in m.get("case", []):
            case[word].append(margin)
    lines += ["", "The last vowel of the salutation inside a part. Full form: the text with the vowel scores better.", "",
              "| Word | Full form | Median margin | dry2, the 29 parts |", "| --- | --- | -: | --- |"]
    for word, was in zip(SALUTATION[1:], ("24/24", "22/24", "1/1")):
        lines.append(f"| {word} | {wilson(sum(x > 0 for x in case[word]), len(case[word]))} | {np.median(case[word]) if case[word] else 0:.2f} | {was} |")
    classes, clips_of, total = collections.Counter(), collections.defaultdict(set), collections.Counter()
    for m in firsts:
        if "said" in m:
            for vowel in m["said"]:
                total[vowel_class(m, vowel)] += 1
            for vowel in doubtful_vowels(m["said"], m["text"], m["symbols"]):
                classes[vowel_class(m, vowel)] += 1
                clips_of[vowel_class(m, vowel)].add(m["id"])
    single = [m for m in firsts if m.get("doubtful") == 1]
    lines += ["", "## The doubtful vowels by class (first seed, with no helping vowel)", "", "The vowel before the `n` of a tanwin is a word end too.", "",
              "| Class | Vowels | Doubtful | Clips with one or more | The only doubtful vowel of its clip |", "| --- | -: | --- | -: | -: |"]
    for name, count in classes.most_common():
        only = sum(vowel_class(m, doubtful_vowels(m["said"], m["text"], m["symbols"])[0]) == name for m in single)
        lines.append(f"| {name} | {total[name]} | {wilson(count, total[name])} | {len(clips_of[name])} | {only} |")
    flat = [row for row in final if row["kept"] and not row["kept"]["doubtful"]]
    lines += ["", f"With flat 0 and the same retries: {wilson(len(flat), len(final))} of the parts and {sum(row['kept seconds'] for row in flat) / 3600:.3f} hours stay. "
              f"With the rule: {wilson(sum(row['kept'] is not None for row in final), len(final))} and {sum(row['kept seconds'] for row in final) / 3600:.3f} hours."]
    lines += input_lines(final) + heard_lines(firsts)
    from scipy.stats import spearmanr

    when = {m["raw"]: m["time"] for m in load(TASK / "make.jsonl")}
    ordered = sorted((m for m in firsts if m["hertz"]), key=lambda m: when[m["raw"]])
    lines += ["", "## The voice over the run (first seed, in the order of the generation)", "",
              "| Clips | Median pitch, Hz | Semitones from 122 Hz | ms a letter | Doubtful vowels a 100 vowels | Rejected |", "| --- | -: | -: | -: | -: | --- |"]
    for k, block in enumerate(np.array_split(np.arange(len(ordered)), max(round(len(ordered) / 100), 1))):
        group = [ordered[i] for i in block]
        hertz = np.median([m["hertz"] for m in group])
        lines.append(f"| {block[0] + 1} to {block[-1] + 1} | {hertz:.1f} | {12 * np.log2(hertz / REFERENCE_HZ):+.2f} | {np.median([m['ms_char'] for m in group]):.0f} | "
                     f"{100 * sum(m.get('doubtful', 0) for m in group) / max(sum(m.get('vowels', 0) for m in group), 1):.2f} | {wilson(sum(bool(m['reasons']) for m in group), len(group))} |")
    for key, label in (("hertz", "pitch"), ("ms_char", "ms a letter")):
        rho, p = spearmanr(range(len(ordered)), [m[key] for m in ordered])
        lines.append(("\n" if key == "hertz" else "") + f"- Order against {label}: Spearman {rho:+.3f} (p = {p:.2f}).")
    times = collections.defaultdict(float)
    for t in load(TASK / "times.jsonl"):
        if t["batch"] in (batch, f"{batch}r"):
            times[t["step"]] += t["seconds"]
    clips_now = len(final) + sum(row["second"] is not None for row in final)
    filter_ = sum(times[step] for step in ("clips", "align", "measure"))
    lines += ["", "## Time", "", "| Step | Hours |", "| --- | -: |", *(f"| {step} | {times[step] / 3600:.2f} |" for step in ("make", "clips", "align", "measure")),
              "", f"The filter: {filter_ / clips_now:.2f} s a clip for {clips_now} clips. The estimate had {FILTER_SECONDS if earlier_stages(batch) else 3.3} s."]
    share, again = sum(row["kept seconds"] for row in final) / sum(row["planned seconds"] for row in final), clips_now / len(final) - 1
    audio = sum(m["seconds"] for m in firsts) / sum(row["planned seconds"] for row in final)
    gpu = sum(m["gpu_seconds"] for m in firsts) / sum(m["seconds"] for m in firsts)
    every = [row for name in earlier_stages(batch) for row in settled(name)] + final
    made, used, hours = {m["raw"] for m in load(TASK / "make.jsonl")}, {row["part"] for row in every}, sum(row["kept seconds"] for row in every) / 3600
    lines += ["", "The next stages, from the parts that come next in the list:", "", "| Kept audio in all | More parts | Hours of make | Hours of filter | Hours |", "| -: | -: | -: | -: | -: |"]
    rest, now = (row for row in selection() if row["id"] not in used), hours
    for goal in STAGES["full"][len(earlier_stages(batch)) + 1:]:
        parts, new = 0, 0.0
        while now < goal:
            row = next(rest)
            length = planned(row["teacher text"])
            now, parts = now + length * share / 3600, parts + 1
            new += length * ((raw_name(row["id"], SEEDS[0], row["teacher text"]) + ".wav" not in made) + again)
        make_hours, filter_hours = new * audio * gpu / 3600, parts * (1 + again) * filter_ / clips_now / 3600
        lines.append(f"| {goal:g} | {parts:,} | {make_hours:.1f} | {filter_hours:.1f} | {make_hours + filter_hours:.1f} |")
    (RESULTS / f"task4-{batch}-analysis.md").write_text(f"# Task 4: analysis of {batch}, {len(final)} parts\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def blind_counts(batch):
    final, out = settled(batch), {}
    firsts = [row["first"] for row in final]
    said = [m for m in firsts if "said" in m]
    for name in RULES:
        out[f"Clips that the rule {name} rejects"] = sum(name in faults(m) for m in firsts), len(firsts)
    out["Clips that a rule rejects"] = sum(bool(m["reasons"]) for m in firsts), len(firsts)
    out["Parts lost after the retry"] = sum(row["kept"] is None for row in final), len(final)
    total = collections.Counter(vowel_class(m, vowel) for m in said for vowel in m["said"])
    doubts = collections.Counter(vowel_class(m, vowel) for m in said for vowel in doubtful_vowels(m["said"], m["text"], m["symbols"]))
    for name in sorted(total):
        out[f"Doubtful vowels: {name}"] = doubts[name], total[name]
    amr = [vowel[2] < -1.0 for m in said for vowel in amr_first_vowels(m)]
    out["Doubtful first vowel of عمرو"] = sum(amr), len(amr)
    short = [margin < 0 for m in said for margin in qala_margins(m)]
    out["قالا with a last vowel that scores better as short"] = sum(short), len(short)
    words = [(word.translate(FOLD), heard) for m in firsts for word, heard in zip(book_words(m["text"]), heard_words(m["text"], m["hyp"]))]
    out["Words that Whisper writes in another way"] = sum(word != heard for word, heard in words), len(words)
    kept = [row["kept"] for row in final if row["kept"]]
    for title, k in (("no pause repair", 0), ("with the pause repair", 1)):
        rows = [(m, pause_repair(m["batch"])[k][m["id"]]) for m in kept]
        loose = [loose_silences(new["symbols"].split(), new["durations"], silences(m["batch"], m["id"])) for m, new in rows]
        out[f"Word ends with a silence that is not on a pause, {title}"] = (sum(place is not None for found in loose for _, _, place, _ in found),
                                                                              sum(new["symbols"].split().count(mark) for _, new in rows for mark in ("<sp>", ",")))
        out[f"Kept clips with a vowel on silence, {title}"] = sum(bool(new["silent"]) for _, new in rows), len(rows)
    rows = [input_row(m) for m in kept]
    bad = [input_faults(m) for m in rows]
    for title in INPUT_RULES:
        out[f"Kept clips out of the input: {title}"] = sum(title in found for found in bad), len(bad)
    out["Kept clips out of the input, any rule"] = sum(map(bool, bad)), len(bad)
    quiet = [quiet_moves(m) for m in rows]
    out["Moved sounds under -30 dB"] = sum(len(found) for found, _ in quiet), sum(n for _, n in quiet)
    return out


def total(batch):
    from scipy.stats import fisher_exact

    names = [*earlier_stages(batch), batch]
    final = [row for name in names for row in settled(name)]
    counts, before = blind_counts(batch), blind_counts(names[-2])
    lines = [f"The rules were written before {batch}. The tables count the first seed, if the line does not say more. p: Fisher's exact test, two sides, not corrected for the number of lines.", "",
             "## The blind test", "", f"| Measure | {names[-2]} | {batch} | p |", "| --- | --- | --- | -: |"]
    for title, (bad, n) in counts.items():
        old, size = before.get(title, (0, 0))
        p = fisher_exact([[bad, n - bad], [old, size - old]])[1] if n and size else 1.0
        lines.append(f"| {title} | {wilson(old, size)} | {wilson(bad, n)} | {p:.3f} |")
    kept = [row for row in final if row["kept"]]
    lines += ["", f"# {' and '.join(names)} together", "", f"Kept: {wilson(len(kept), len(final))} of the parts, {sum(row['kept seconds'] for row in final) / 3600:.3f} hours.", ""]
    lines += coverage_lines(final)
    table = input_lines(final)
    lines += [line.replace("## The input of task 5", "## The input of task 5 without the pause repair (three rules)") for line in table[:table.index("| Clip | Words |") - 1]]
    lines += final_lines(final)
    (RESULTS / f"task4-{batch}-total.md").write_text(f"# Task 4: {batch} against {names[-2]}, and the total\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


@functools.cache
def intensity(batch, key):
    import parselmouth

    return parselmouth.Sound(read(TASK / batch / "clips" / f"{key}.wav"), RATE).to_intensity(100.0)


def silences(batch, key):
    return silent_runs(intensity(batch, key))


def silent_runs(found):
    quiet = np.concatenate([[0], found.values[0] < found.values.max() + SILENCE_DB, [0]]).astype(int)
    ends, times = np.flatnonzero(np.diff(quiet)), found.xs()
    return [(times[a], times[b - 1]) for a, b in zip(ends[::2], ends[1::2]) if times[b - 1] - times[a] >= LONG_PAUSE * 256 / RATE]


def loose_silences(symbols, durations, runs):
    ends, found, taken = np.concatenate([[0], np.cumsum(durations)]), [], set()
    runs = [(round(start * RATE / 256), round(stop * RATE / 256)) for start, stop in runs]
    inner = [(start, stop) for start, stop in runs if start >= ends[1] and stop < ends[-2]]
    for start, stop in inner:
        shared = {i: min(stop, ends[i + 1]) - max(start, ends[i]) for i, symbol in enumerate(symbols) if symbol in (",", ".")}
        on_pause = {i: frames for i, frames in shared.items() if frames > 0}
        if 2 * sum(on_pause.values()) >= stop - start:
            taken |= set(on_pause)
        else:
            found.append((start, stop))
    out = []
    for start, stop in found:
        near = [(min(abs(ends[i] - stop), abs(ends[i + 1] - stop)), i) for i, symbol in enumerate(symbols)
                if symbol in ("<sp>", ",") and stop > ends[max(i - 3, 0)] and start < ends[min(i + 3, len(durations))]]
        place = min(near)[1] if near and min(near)[1] not in taken else None
        out.append((start, stop, place, place is not None and stop > ends[place - 1] and start < ends[place + 2]))
    return out


def move_silence(durations, place, start, stop, floor=3):
    ends = np.concatenate([[0], np.cumsum(durations)])
    if min(stop, ends[place]) - start >= stop - max(start, ends[place + 1]):
        stop = ends[place + 1]
    else:
        start = ends[place]
    new, limit = ends.copy(), start
    for i in range(place, 0, -1):
        new[i] = limit if i == place else min(ends[i], limit)
        limit = new[i] - min(durations[i - 1], floor)
    limit = stop
    for i in range(place + 1, len(ends) - 1):
        new[i] = limit if i == place + 1 else max(ends[i], limit)
        limit = new[i] + min(durations[i], floor)
    moved = np.diff(new)
    return moved.tolist() if (moved >= 0).all() else list(durations)


def vowel_levels(batch, key, symbols, durations):
    import vowels as V

    found = intensity(batch, key)
    ends, peak = np.concatenate([[0], np.cumsum(durations)]) * 256 / RATE, found.values.max()
    levels = {i: found.get_value((ends[i] + ends[i + 1]) / 2) - peak for i, symbol in enumerate(symbols) if symbol in V.RIVALS}
    return {i: -200.0 if math.isnan(level) else float(level) for i, level in levels.items()}


def silent_vowels(symbols, durations, levels):
    return [i for i, level in levels.items() if level < QUIET_VOWEL_DB and symbols[i + 1] not in (",", ".")
            and (symbols[i + 1] == "<sp>" or durations[i] >= LONG_PAUSE)]


def split_at_commas(table, segments, commas):
    import align
    import vowels as V

    score = lambda plan: align.ctc_score(table, align.segment_sounds(plan), V.vocabulary())
    current, margins = [list(segment) for segment in segments], {}
    for comma in commas:
        start = 0
        for k, (text, *form) in enumerate(current):
            words = text.split()
            if start < comma < start + len(words):
                trial = [*current[:k], [" ".join(words[:comma - start]), True, "<sp>"], [" ".join(words[comma - start:]), *form], *current[k + 1:]]
                margins[comma] = score(trial) - score(current)
                if margins[comma] >= SURE:
                    current = trial
                break
            start += len(words)
    return current, margins


def long_marks(segments, symbols, durations):
    places, words, changed = groups(symbols), 0, []
    for text, *form in segments:
        words += len(text.split())
        long = len(form) == 2 and durations[places[words - 1][-1] + 1] >= LONG_PAUSE
        changed.append([text, form[0]] if long else [text, *form])
    return changed


def plan_pass(batch, rows, plan):
    folder = TASK / batch
    save(folder / "aligned" / plan, rows)
    out = (folder / "aligned").resolve()
    name = f"pass2-{plan.removeprefix('pauses-').removesuffix('.jsonl')}-" + hashlib.sha256((out / plan).read_bytes()).hexdigest()[:8]
    if not (out / name / "summary.json").exists():
        subprocess.run(["uv", "run", str(ROOT / "align.py"), "tiny_voca.annotate", "--features", str(out / "features"), "--output", str(out / name), "--dataset-revision",
                        f"task4-{batch}", "--splits", "train", "--device", "cpu", "--config", str(folder / "config.json"), *(["--resume"] if (out / name / "annotations.json").exists() else [])],
                       cwd=ROOT, check=True, env={**os.environ, "HADITH_TTS_T7": str(out), "HADITH_TTS_SPLITS": "train", "HADITH_TTS_PLAN": plan})
    return {row["id"]: row["reasons"] for row in load(out / name / "train.rejected.jsonl")}, {row["id"]: row.get("durations") for row in load(out / name / "raw" / "train.jsonl")}


def label(row):
    import align

    return ["<bos>", *align.segment_sounds(row["segments"]), "<eos>"]


def features_of(batch):
    return {row["id"]: row for row in load(TASK / batch / "aligned" / "features" / "train.jsonl")}


def labelled(batch, rows, gates, durations):
    found, features, targets, pairs = measures(batch), features_of(batch), new_names(), unseen_pairs()
    after = {key: m for key, m in found.items() if "said" not in m}
    for row in rows:
        key, text, symbols = row["id"], row["text"], label(row)
        m = judge({**found[key], "symbols": " ".join(symbols), "said": said_vowels(table_of(batch, features[key]), symbols, book_words(text), targets, pairs)}, text)
        silent = silent_vowels(symbols, durations[key], vowel_levels(batch, key, symbols, durations[key])) if durations[key] else []
        at = {i: k for k, place in enumerate(groups(symbols)) for i in place}
        after[key] = {**m, "align": gates.get(key, []), "silent": [text.split()[at[i]] for i in silent], "durations": durations[key], "segments": row["segments"],
                      "short_marks": sum(len(segment) == 3 for segment in row["segments"])}
    return after


@functools.cache
def comma_repair(batch):
    folder, features = TASK / batch, features_of(batch)
    plan = {row["text"]: row["segments"] for row in load(folder / "aligned" / PLAN)}
    durations = {row["id"]: row.get("durations") for row in load(folder / "aligned" / "pass2" / "raw" / "train.jsonl")}
    texts, rows, places = {row["id"]: row["text"] for row in load(folder / "align-input.jsonl")}, [], []
    for key, m in measures(batch).items():
        if "said" not in m:
            continue
        text, symbols, table = texts[key], m["symbols"].split(), table_of(batch, features[key])
        at, levels = groups(symbols), vowel_levels(batch, key, symbols, durations[key]) if durations[key] else {}
        level = {c: next((levels[i] for i in reversed(at[c - 1]) if i in levels), 0.0) for c in m["commas_asked"] if c not in m["commas_made"]}
        _, margins = split_at_commas(table, plan[text], list(level))
        segments, _ = split_at_commas(table, plan[text], [c for c in level if level[c] < QUIET_VOWEL_DB])
        rows.append({"id": key, "text": text, "segments": segments})
        places += [{"id": key, "word": text.split()[c - 1], "margin": margin, "level": level[c]} for c, margin in margins.items()]
    _, durations = plan_pass(batch, rows, REPAIRED_PLAN)
    rows = [{**row, "segments": long_marks(row["segments"], label(row), durations[row["id"]])} if durations[row["id"]] else row for row in rows]
    return measures(batch), labelled(batch, rows, *plan_pass(batch, rows, REPAIRED_PLAN)), places


def with_pause(segments, word, score):
    start = 0
    for k, (text, *form) in enumerate(segments):
        words = text.split()
        if word == start + len(words):
            return [*segments[:k], [text, form[0]], *segments[k + 1:]]
        if start < word < start + len(words):
            trials = [[*segments[:k], [" ".join(words[:word - start]), pausal], [" ".join(words[word - start:]), *form], *segments[k + 1:]] for pausal in (True, False)]
            return max(trials, key=score)
        start += len(words)


def repair_pauses(batch, rows, durations):
    import align
    import vowels as V

    features, gates = features_of(batch), None
    for _ in range(3):
        changed = 0
        for row in rows:
            if not durations[row["id"]]:
                continue
            symbols, table = label(row), table_of(batch, features[row["id"]])
            score = functools.cache(lambda plan: align.ctc_score(table, align.segment_sounds(json.loads(plan)), V.vocabulary()))
            words = {place[-1] + 1: k for k, place in enumerate(groups(symbols), 1)}
            for _, _, place, touches in loose_silences(symbols, durations[row["id"]], silences(batch, row["id"])):
                if place is None or symbols[place] != "<sp>":
                    continue
                trial = with_pause(row["segments"], words[place], lambda plan: score(json.dumps(plan)))
                if touches or len(trial) == len(row["segments"]) or score(json.dumps(trial)) > score(json.dumps(row["segments"])) + 1e-6:
                    changed += trial != row["segments"]
                    row["segments"] = trial
        if changed or gates is None:
            gates, durations = plan_pass(batch, rows, SILENCE_PLAN)
        if not changed:
            break
    for row in rows:
        if durations[row["id"]]:
            symbols = label(row)
            for start, stop, place, _ in loose_silences(symbols, durations[row["id"]], silences(batch, row["id"])):
                if place is not None and symbols[place] == ",":
                    durations[row["id"]] = move_silence(durations[row["id"]], place, start, stop)
    return gates, durations


@functools.cache
def pause_repair(batch):
    after = comma_repair(batch)[1]
    texts = {row["id"]: row["text"] for row in load(TASK / batch / "align-input.jsonl")}
    rows = [{"id": key, "text": texts[key], "segments": m["segments"]} for key, m in after.items() if "segments" in m]
    return after, labelled(batch, rows, *repair_pauses(batch, rows, {row["id"]: after[row["id"]]["durations"] for row in rows}))


def silence(batch):
    names = [name for base in (batch, f"{batch}-text", f"{batch}-text2") for name in (base, f"{base}r") if (TASK / name / "measures.jsonl").exists()]
    kept = {(row["kept"]["batch"], row["kept"]["id"]) for row in settled(batch) if row["kept"]}
    ends, missed, worse, same, forms, places = [0, 0], [0, 0], [], [0, 0], collections.Counter(), []
    doubts, other, left = [0, 0], [0, 0], []
    for name in names:
        before, after = pause_repair(name)
        for key, old in before.items():
            new = after[key]
            if not old.get("durations") or (name, key) not in kept:
                continue
            found = [loose_silences(m["symbols"].split(), m["durations"], silences(name, key)) for m in (old, new)]
            for k, m in enumerate((old, new)):
                ends[k] += sum(m["symbols"].split().count(mark) for mark in ("<sp>", ","))
                missed[k] += sum(place is not None for _, _, place, _ in found[k])
                other[k] += sum(place is None for _, _, place, _ in found[k])
                doubts[k] += m["doubtful"]
            words = new["text"].split() if "text" in new else [word for segment in new["segments"] for word in segment[0].split()]
            was = {int(end) for end in np.cumsum([len(segment[0].split()) for segment in old["segments"]]) }
            count = 0
            for segment in new["segments"][:-1]:
                count += len(segment[0].split())
                if count not in was:
                    forms["pause form" if segment[1] else "full form"] += 1
                    places.append(f"| {key} | {words[count - 1]} | {'pause' if segment[1] else 'full'} |")
            left += [f"{key} ({round((stop - start) * 256 / RATE * 1000)} ms)" for start, stop, place, _ in found[1] if place is not None]
            if not found[0]:
                same[0] += 1
                same[1] += old["symbols"] == new["symbols"] and old["durations"] == new["durations"]
            if new["doubtful"] > old["doubtful"]:
                worse.append(f"{key} ({old['doubtful']} to {new['doubtful']})")
    lines = ["| Kept clips | Before | After |", "| --- | --- | --- |",
             "| Word ends with a silence of 160 ms or more that is not on the frames of a pause | " + " | ".join(wilson(m, e) for m, e in zip(missed, ends)) + " |",
             f"| The same silences far from a word end (a closure in a word, the last stop of the clip) | {other[0]} | {other[1]} |",
             f"| Doubtful vowels | {doubts[0]} | {doubts[1]} |", "",
             f"New pauses: {sum(forms.values())} ({forms['pause form']} with the pause form, {forms['full form']} with the full form).", "",
             f"Clips with no such silence: {same[0]}; with the same label and the same durations: {same[1]}.", "",
             f"Clips with more doubtful vowels than before: {', '.join(worse) or 'none'}.", "",
             f"Word ends that still have the fault: {', '.join(left) or 'none'}."]
    lines += final_lines(settled(batch))
    lines += ["", "## The new pauses", "", "| Clip | Word before the pause | Form |", "| --- | --- | --- |", *places]
    (RESULTS / f"task4-{batch}-pauses.md").write_text(f"# Task 4: repair of the pause plan, {batch}\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def commas(batch):
    found, after, places = comma_repair(batch)
    changed = lambda p: p["margin"] >= SURE and p["level"] < QUIET_VOWEL_DB
    lines = [f"Commas that the plan took out: {len(places)}. The pause form is better by {SURE} or more: {sum(p['margin'] >= SURE for p in places)}. "
             f"Of these, the last vowel is under {QUIET_VOWEL_DB:g} dB against the peak of the clip: {sum(map(changed, places))}. Only these change. "
             f"After a new pass 2, {sum(map(changed, places)) - sum(m.get('short_marks', 0) for m in after.values())} of them have a pause of 160 ms or more and get `,`; the others keep `<sp>`.", "",
             "| Not changed, because the vowel has sound | Word | Margin | Level, dB |", "| --- | --- | -: | -: |"]
    lines += [f"| {p['id']} | {p['word']} | {p['margin']:.2f} | {p['level']:.1f} |" for p in places if p["margin"] >= SURE and not changed(p)]
    lines += ["", "| First seed | Plan of now | With the repair |", "| --- | --- | --- |",
              "| Doubtful vowels | " + " | ".join(str(sum(m.get("doubtful", 0) for m in group.values())) for group in (found, after)) + " |"]
    for title, test in (("Rejected by align", lambda m: RULES["align"][0](m)), ("Kept, the rule", lambda m: not faults(m)),
                        ("Kept, flat 0", lambda m: not faults(m) and not m["doubtful"])):
        lines.append(f"| {title} | " + " | ".join(wilson(sum(bool(test(m)) for m in group.values()), len(group)) for group in (found, after)) + " |")
    (RESULTS / f"task4-{batch}-commas.md").write_text(f"# Task 4: pause forms at the text commas, {batch}\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def other_doubt(m):
    symbols, found = m["symbols"].split(), []
    places = groups(symbols)
    for vowel in doubtful_vowels(m["said"], m["text"], m["symbols"]):
        word = [v for v in m["said"] if v[0] == vowel[0]]
        if not ("".join(symbols[i] for i in places[vowel[0]]) in ("ʕalajh", "ʕalajhi") and vowel is word[1]):
            found.append(vowel)
    return found


def input_row(m):
    before, after = pause_repair(m["batch"])
    return {**m, **after[m["id"]], "before": before[m["id"]]}


def new_pauses(m):
    before, now = m["before"]["symbols"].split(), m["symbols"].split()
    forms = dict(zip(np.cumsum([len(segment[0].split()) for segment in m["segments"]]).tolist(), (segment[1] for segment in m["segments"])))
    for k, (old, new) in enumerate(zip(groups(before), groups(now), strict=True), 1):
        if now[new[-1] + 1] == "," and before[old[-1] + 1] != ",":
            yield old, new, forms[k]


def cut_vowels(m):
    import vowels as V

    before, now, found = m["before"]["symbols"].split(), m["symbols"].split(), []
    for old, new, _ in new_pauses(m):
        vowels_ = [i for i in old if before[i] in V.RIVALS]
        if len(vowels_) > sum(now[i] in V.RIVALS for i in new):
            found.append(vowel_levels(m["batch"], m["id"], before, m["before"]["durations"])[vowels_[-1]])
    return found


def full_vowels(m):
    import vowels as V

    symbols = m["symbols"].split()
    return [vowel_levels(m["batch"], m["id"], symbols, m["durations"])[[i for i in new if symbols[i] in V.RIVALS][-1]] for _, new, pausal in new_pauses(m)
            if not pausal or symbols[new[-1]] in V.RIVALS]


def inner_silences(symbols, durations, loose):
    ends = np.concatenate([[0], np.cumsum(durations)])
    for start, stop, place, _ in loose:
        if place is None:
            shared = [max(0, min(stop, ends[i + 1]) - max(start, ends[i])) for i in range(len(symbols))]
            if symbols[int(np.argmax(shared))] not in STOPS or (stop - start) * 256 / RATE >= LONG_CLOSURE:
                yield start, stop


def loose_of(m):
    return loose_silences(m["symbols"].split(), m["durations"], silences(m["batch"], m["id"]))


@functools.cache
def plan_durations(batch):
    rows = [{"id": key, "text": m["text"], "segments": m["segments"]} for key, m in ((row["id"], {**row, **pause_repair(batch)[1][row["id"]]}) for row in load(TASK / batch / "align-input.jsonl")) if "segments" in m]
    order = {key: n for n, key in enumerate(pause_repair(batch)[1])}
    return plan_pass(batch, sorted(rows, key=lambda row: order[row["id"]]), SILENCE_PLAN)[1]


def quiet_moves(m):
    symbols, found, first = m["symbols"].split(), intensity(m["batch"], m["id"]), plan_durations(m["batch"])[m["id"]]
    (ends, was), times, values = (np.concatenate([[0], np.cumsum(d)]) * 256 / RATE for d in (m["durations"], first)), found.xs(), found.values[0] - found.values.max()
    moved = [i for i, symbol in enumerate(symbols) if symbol not in ("<bos>", "<eos>", "<sp>", ",", ".") and m["durations"][i] and (ends[i], ends[i + 1]) != (was[i], was[i + 1])]
    level = lambda i: np.mean(np.interp(np.arange(ends[i] + 128 / RATE, ends[i + 1], 256 / RATE), times, values))
    return [(symbols[i], round(float(level(i)), 1)) for i in moved if level(i) < SILENCE_DB], len(moved)


def other_doubt_words(m):
    return [m["text"].split()[vowel[0]] for vowel in other_doubt(m)]


INPUT_RULES = {
    "the align rule, with the repaired plan": lambda m: m["align"],
    "a doubtful vowel (the `a` of عليه not counted)": other_doubt_words,
    "a labelled vowel on silence": lambda m: m["silent"],
    "a new pause takes off a vowel that has sound": lambda m: [level for level in cut_vowels(m) if level >= QUIET_VOWEL_DB],
    "a new pause after a word that keeps its last vowel, and this vowel is on silence": lambda m: [level for level in full_vowels(m) if level < QUIET_VOWEL_DB],
    "a silence at a word end that is not on a pause": lambda m: [f"{(stop - start) * 256 / RATE * 1000:.0f} ms" for start, stop, place, _ in loose_of(m) if place is not None],
    "a silence inside a word": lambda m: [f"{(stop - start) * 256 / RATE * 1000:.0f} ms" for start, stop in inner_silences(m["symbols"].split(), m["durations"], loose_of(m))],
    "a moved sound is on silence": lambda m: [f"{symbol} {level}" for symbol, level in quiet_moves(m)[0]],
    "قالا with a short last vowel": lambda m: [f"{margin:.2f}" for margin in qala_margins(m) if margin < 0],
    "an added hamza after a pause that the teacher does not say (rule made after the data)": lambda m: list(hamza_faults(m)),
    "a doubled lam inside a word with a short long vowel (rule made after the data)":
        lambda m: [f"{margin:.2f}" for i in lam_vowels(m["text"], m["symbols"].split()) if (margin := short_margin(m, i)) < 0],
}


def qala_margins(m):
    symbols = m["symbols"].split()
    for word, place in zip(m["text"].split(), groups(symbols), strict=True):
        if bare(word) in ("قالا", "فقالا", "وقالا"):
            yield short_margin(m, [i for i in place if symbols[i] == "aː"][-1], symbols)


def added_hamzas(text, symbols):
    return [place[0] for word, place in zip(text.split(), groups(symbols), strict=True)
            if symbols[place[0] - 1] == "," and symbols[place[0]] == "ʔ" and word[0] not in "ءأإآؤئ"]


def hamza_margin(m, i):
    import align
    import vowels as V

    symbols = m["symbols"].split()
    score = lambda sounds: align.ctc_score(table_of(m["batch"], features_of(m["batch"])[m["id"]]), sounds[1:-1], V.vocabulary())
    return score(symbols) - score(symbols[:i] + symbols[i + 2:])


def hamza_faults(m):
    for i in added_hamzas(m["text"], m["symbols"].split()):
        frames, margin = m["durations"][i + 1], hamza_margin(m, i)
        if frames <= SHORT_HAMZA or margin < 0:
            yield f"{frames} frames, {margin:.2f}"


def lam_vowels(text, symbols):
    return [i for word, place in zip(text.split(), groups(symbols), strict=True) if DOUBLED_LAM.search(word)
            for i in place[2:] if symbols[i - 2:i + 1] == ["l", "l", "aː"]]


def input_faults(m):
    return {title: found for title, rule in INPUT_RULES.items() if (found := rule(m))}


def final_lines(final):
    import rare_pairs

    targets, pairs = new_names(), unseen_pairs()
    rows = [input_row(row["kept"]) for row in final if row["kept"]]
    bad = [input_faults(m) for m in rows]
    names = {unit[1] for row in final for unit in text_units(row["teacher"], targets, pairs) if unit[0] == "name"}
    lines = ["", "## The input of task 5", "", "The labels have the comma repair and the pause repair. Each line has the rules of the lines before it too.", "",
             "| Out, if the clip has | Clips that this rule rejects | Clips left | Hours | Unseen pairs in the labels, uses | Pair kinds | New name kinds |", "| --- | -: | -: | -: | -: | -: | -: |"]
    for n, title in enumerate([None, *INPUT_RULES]):
        left = [m for m, found in zip(rows, bad) if not set(found) & set(list(INPUT_RULES)[:n])]
        uses = collections.Counter(" ".join(pair) for m in left for _, _, pair, _ in rare_pairs.pairs(m["symbols"].split()) if pair in pairs)
        kinds = {unit[1] for m in left for unit in text_units(m["teacher"], targets, pairs) if unit[0] == "name"}
        lines.append(f"| {title or '(all kept clips of the filter)'} | {sum(title in found for found in bad) if title else '-'} | {len(left)} | {sum(m['seconds'] for m in left) / 3600:.3f} | {sum(uses.values())} | {len(uses)} | {len(kinds)} of {len(names)} |")
    return lines


def task5_input():
    stages = [name for k in range(1, len(STAGES["full"]) + 1) if (TASK / (name := f"full-{k}") / "measures.jsonl").exists()]
    out, table = [], ["part\tstage\tstream\tfilter\treasons, first seed\treasons, retry seed\tbatch\tclip\tseconds\tinput of task 5\twhy not"]
    for stage_ in stages:
        for row in settled(stage_):
            m, found = input_row(row["kept"]) if row["kept"] else None, None
            if m:
                found = input_faults(m)
                if not found:
                    with wave.open(str(TASK / m["batch"] / "clips" / f"{m['id']}.wav")) as clip:
                        frames = math.ceil(clip.getnframes() / 256)
                    assert sum(m["durations"]) == frames and len(m["durations"]) == len(m["symbols"].split()), (m["id"], sum(m["durations"]), frames)
                    out.append({"batch": m["batch"], "id": m["id"], "text": m["text"], "symbols": m["symbols"], "durations": [int(n) for n in m["durations"]]})
            table.append("\t".join((row["part"], stage_, row["stream"], row["status"], "; ".join(row["first"]["reasons"]), "; ".join(row["second"]["reasons"]) if row["second"] else "",
                                    m["batch"] if m else "", m["id"] if m else "", f"{m['seconds']:.2f}" if m else "", "yes" if m and not found else "no",
                                    "; ".join(f"{title}: {' '.join(map(str, values))}" for title, values in found.items()) if m else "removed by the filter")))
    assert len({(row["batch"], row["id"]) for row in out}) == len(out) == sum(line.split("\t")[9] == "yes" for line in table[1:])
    save(INPUT, out)
    CLIPS.write_text("\n".join(table) + "\n", encoding="utf-8")
    print(f"{len(out)} clips of {', '.join(stages)} in {INPUT}; {len(table) - 1} parts in {CLIPS.name}")


def input_lines(final, labels=lambda name: comma_repair(name)[1], note="The labels have the comma repair."):
    import rare_pairs

    pairs, rows = unseen_pairs(), [row for row in final if row["kept"]]
    repaired = {name: labels(name) for name in sorted({row["kept"]["batch"] for row in rows})}
    new = [{**row["kept"], **repaired[row["kept"]["batch"]][row["kept"]["id"]]} for row in rows]
    uses = lambda group: collections.Counter(" ".join(left) for m in group for _, _, left, _ in rare_pairs.pairs(m["symbols"].split()) if left in pairs)
    steps = [("Kept by the filter", lambda m: True), ("The align rule passes with the repaired plan", lambda m: not m["align"]),
             ("0 doubtful vowels, the `a` of عليه not counted", lambda m: not other_doubt(m)), ("No labelled vowel on silence", lambda m: not m["silent"])]
    lines = ["", "## The input of task 5", "", f"{note} Each line has the rules of the lines before it too.", "",
             "| Rule | Clips | Hours | Unseen pairs in the labels, uses | Kinds |", "| --- | -: | -: | -: | -: |"]
    group = new
    for title, test in steps:
        group = [m for m in group if test(m)]
        count = uses(group)
        lines.append(f"| {title} | {len(group)} | {sum(m['seconds'] for m in group) / 3600:.3f} | {sum(count.values())} | {len(count)} |")
    silent = [m for m in new if m["silent"]]
    lines += ["", f"Vowels on silence (under {QUIET_VOWEL_DB:g} dB at the middle, no pause after them in the label, at a word end or {LONG_PAUSE} frames or longer): "
              f"{sum(len(m['silent']) for m in silent)} in {len(silent)} kept clips.", "", "| Clip | Words |", "| --- | --- |"]
    return lines + [f"| {m['id']} | {' '.join(m['silent'])} |" for m in silent]


def amr_first_vowels(m):
    symbols, found = m["symbols"].split(), []
    for k, (word, place) in enumerate(zip(book_texts().get(m["text"], m["text"]).split(), groups(symbols), strict=True)):
        if SILENT_WAW.search(word):
            before = [symbols[i] for i in place[:[symbols[i] for i in place].index("ʕ")]]
            found.append([v for v in m["said"] if v[0] == k][sum(sound in ("a", "i", "u") for sound in before)])
    return found


def heard_lines(firsts):
    count, total = collections.Counter(), collections.Counter()
    for m in firsts:
        for word, heard in zip(book_words(m["text"]), heard_words(m["text"], m["hyp"])):
            word = word.translate(FOLD)
            total[word] += 1
            count[word, heard] += heard != word
    return ["", "## Words that Whisper writes in another way, 3 times or more (first seed)", "", "| Word | Whisper | Times | Uses |", "| --- | --- | -: | -: |",
            *(f"| {word} | {heard or '-'} | {n} | {total[word]} |" for (word, heard), n in count.most_common() if n >= 3)]


def sound_scores(table, symbols):
    import model
    import vowels as V
    from hadith_tts import phones

    said = [(i, model.aligner_label(s, V.vocabulary())) for i, s in enumerate(symbols) if s in phones.ARABIC_PHONES]
    return {i: float(table[max(first - 1, 0):last + 2, label].max()) for (i, label), (first, last) in zip(said, V.spans(table, [label for _, label in said]))}


def second_formant(batch, key, durations, i):
    import parselmouth

    hop = 256 / RATE
    start, length = sum(durations[:i]) * hop, durations[i] * hop
    found = parselmouth.Sound(read(TASK / batch / "clips" / f"{key}.wav"), RATE).to_formant_burg(max_number_of_formants=5, maximum_formant=5000)
    return float(np.nanmedian([found.get_value_at_time(2, t) for t in np.linspace(start + 0.3 * length, start + 0.7 * length, 7)]))


def amr_use(table, symbols, place):
    import align
    import vowels as V

    score = functools.partial(align.ctc_score, table, vocabulary=V.vocabulary())
    r, text = max(i for i in place if symbols[i] == "r"), score(symbols)
    ayn = max(i for i in place if i < r and symbols[i] == "ʕ")
    omar = score([*symbols[:ayn + 1], "u", "m", "a", *symbols[r:]]) - text
    if r == place[-1]:
        extra = max(score([*symbols[:r + 1], sound, *symbols[r + 1:]]) for sound in ("u", "uː")) - text
        return {"place": "pause", "margin": -extra, "right": extra <= 0 and omar <= 0}
    margin = V.heard(table, symbols)[r + 1][0]
    return {"place": symbols[r + 1], "margin": margin, "right": margin >= -1.0 and omar <= 0, "vowel": r + 1}


def letter_uses(batch, parts):
    from hadith_tts.phones import MARKS

    rows = {row["id"]: row for row in batch_rows(batch) if row["part"] in parts}
    features = {row["id"]: row for row in load(TASK / batch / "aligned" / "features" / "train.jsonl")}
    durations = {row["id"]: row.get("durations") for row in load(TASK / batch / "aligned" / "pass2" / "raw" / "train.jsonl")}
    for key, m in measures(batch).items():
        if key not in rows or "said" not in m:
            continue
        text, symbols, table = plain(rows[key]["teacher"]), m["symbols"].split(), table_of(batch, features[key])
        book, places, scores = book_texts().get(text, text).split(), groups(symbols), sound_scores(table, symbols)
        for k, (word, heard) in enumerate(zip(book, heard_words(text, m["hyp"]))):
            use = {"id": key, "word": word, "heard": heard}
            if MARKED_YA.search(word):
                yield {**use, "kind": "ya", "score": [scores[i] for i in places[k] if symbols[i] == "j"][-1]}
            elif SILENT_WAW.search(word):
                use |= {"kind": "amr", **amr_use(table, symbols, places[k])}
                yield use | ({"f2": second_formant(batch, key, durations[key], use["vowel"])} if "vowel" in use and durations.get(key) else {})
            elif word.rstrip("".join(MARKS)).endswith("ي") and "j" in [symbols[i] for i in places[k]]:
                yield {**use, "kind": "plain ya", "score": [scores[i] for i in places[k] if symbols[i] == "j"][-1]}


def heard_words(text, hyp):
    ref, words = [bare(word).translate(FOLD) for word in book_texts().get(text, text).split()], bare(hyp).translate(FOLD).split()
    heard = list(ref)
    for op, a, b, c, d in difflib.SequenceMatcher(None, ref, words, autojunk=False).get_opcodes():
        if op != "equal":
            for k in range(a, b):
                heard[k] = words[c + k - a] if b - a == d - c else " ".join(words[c:d])
    return heard


def retest(batch):
    new = {row["part"]: row for row in judged(f"{batch}-text")}
    old = {row["part"]: row for row in judged(batch) if row["part"] in new}
    uses = [list(letter_uses(name, new)) for name in (batch, f"{batch}-text")]
    lines = ["| ى with a mark | Before | After | ي at a word end, same parts |", "| --- | --- | --- | --- |"]
    groups_ = [[u for u in found if u["kind"] == "ya"] for found in uses] + [[u for u in uses[0] if u["kind"] == "plain ya"]]
    scores = [[u["score"] for u in group] for group in groups_]
    thing = [[u["heard"] == bare(u["word"]).translate(FOLD) for u in group if "شىء" in bare(u["word"])] for group in groups_[:2]]
    lines += ["| Uses | " + " | ".join(str(len(group)) for group in groups_) + " |",
              "| Whisper writes شيء | " + " | ".join(f"{sum(group)}/{len(group)}" for group in thing) + " | - |",
              "| Whisper writes the word | " + " | ".join(wilson(sum(u["heard"] == bare(u["word"]).translate(FOLD) for u in group), len(group)) for group in groups_) + " |",
              "| Score of the last `j`, median | " + " | ".join(f"{np.median(v):.2f}" for v in scores) + " |",
              "| Score of the last `j` under -4 | " + " | ".join(wilson(sum(x < -4 for x in v), len(v)) for v in scores) + " |",
              "", "| عمرو | Before | After |", "| --- | --- | --- |"]
    amr = [[u for u in found if u["kind"] == "amr"] for found in uses]
    for title, wanted in (("label `i`", "i"), ("label `u`", "u"), ("label `a`", "a"), ("at a pause", "pause"), ("all", None)):
        groups_ = [[u for u in found if wanted in (None, u["place"])] for found in amr]
        lines.append(f"| Right, {title} | " + " | ".join(f"{sum(u['right'] for u in group)}/{len(group)}" for group in groups_) + " |")
    lines += ["", "| Part | Word | Place, before and after | Margin, before and after | F2 of the case vowel, Hz | Whisper |", "| --- | --- | --- | --- | --- | --- |"]
    for a, b in zip(*amr, strict=True):
        lines.append(f"| {a['id']} | {a['word']} | {a['place']} / {b['place']} | {a['margin']:.2f} / {b['margin']:.2f} | "
                     + " / ".join(f"{u['f2']:.0f}" if "f2" in u else "-" for u in (a, b)) + f" | {a['heard']} / {b['heard']} |")
    lines += ["", "| Parts, first seed | Before | After |", "| --- | --- | --- |",
              "| Kept | " + " | ".join(wilson(sum(not row["reasons"] for row in group.values()), len(group)) for group in (old, new)) + " |",
              "| Doubtful vowels | " + " | ".join(str(sum(row.get("doubtful", 0) for row in group.values())) for group in (old, new)) + " |"]
    (RESULTS / f"task4-{batch}-retest.md").write_text(f"# Task 4: the repaired teacher text, parts of {batch}\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def mark_rows():
    made = {row["part"]: row["first"] for name in ("full-1", "full-2") for row in settled(name)}
    qala = [part for part, m in made.items() if QALA.search(m["teacher"])]
    inner = sorted((part for part, m in made.items() if part not in qala and "said" in m and LATE_MARK.search(m["teacher"])),
                   key=lambda part: -len(LATE_MARK.findall(made[part]["teacher"])))[:20]
    return [new_row(part, made[part]["stream"], marks_first(made[part]["teacher"], pattern), SEEDS[0]) for parts, pattern in ((qala, QALA), (inner, LATE_MARK)) for part in parts]


@functools.cache
def frames_of(batch):
    return {row["id"]: row.get("durations") for row in load(TASK / batch / "aligned" / "pass2" / "raw" / "train.jsonl")}


def short_margin(m, i, symbols=None):
    import align
    import vowels as V

    symbols = symbols or m["symbols"].split()
    table = table_of(m["batch"], features_of(m["batch"])[m["id"]])
    short = [*symbols[:i], "a", *symbols[i + 1:]]
    return align.ctc_score(table, symbols[1:-1], V.vocabulary()) - align.ctc_score(table, short[1:-1], V.vocabulary())


def long_uses(m, texts):
    symbols, frames = m.get("symbols", "").split(), frames_of(m["batch"]).get(m["id"]) if "said" in m else None
    if not frames:
        return
    mean = np.mean([n for symbol, n in zip(symbols, frames) if symbol in ("a", "i", "u")])
    for k, (word, place) in enumerate(zip(texts.split(), groups(symbols), strict=True)):
        longs = [i for i in place if symbols[i] == "aː"]
        if QALA.fullmatch(word):
            yield {"kind": "qala", "word": k, "margin": short_margin(m, longs[-1]), "ratio": frames[longs[-1]] / mean}
        elif LATE_MARK.search(word):
            vowels_ = [found.start() for found in re.finditer("ا(?=\u064e)|(?<=\u064e)ا(?!\u064e)|\u0670", word)]
            spots = [found.start() for found in LATE_MARK.finditer(word)]
            if len(vowels_) == len(longs):
                for spot in spots:
                    i = longs[vowels_.index(spot)]
                    yield {"kind": "inner", "word": k, "margin": short_margin(m, i), "ratio": frames[i] / mean}


def marks(batch):
    from scipy.stats import binomtest

    new = {m["part"]: m for m in judged(batch)}
    old = {row["part"]: row["first"] for name in ("full-1", "full-2") for row in settled(name) if row["part"] in new}
    first = {part: plain(m["teacher"]) for part, m in old.items()}
    found = [{(part, use["kind"], use["word"], n): use for part, m in group.items() for n, use in enumerate(long_uses(m, first[part]))} for group in (old, new)]
    lines = []
    for kind, title in (("qala", "قالا, the last long vowel"), ("inner", "ا before its fatha, inside a word")):
        keys = [key for key in found[0] if key[1] == kind and key in found[1]]
        before, after = ([group[key] for key in keys] for group in found)
        short = [[use["margin"] < 0 for use in group] for group in (before, after)]
        better, worse = sum(a and not b for a, b in zip(*short)), sum(b and not a for a, b in zip(*short))
        parts = {key[0] for key in keys}
        lines += [f"## {title}", "", f"{len(parts)} parts, {len(keys)} uses with a measure in both clips.", "", "| Measure | Old text | New text |", "| --- | --- | --- |",
                  "| Score of the long vowel minus a short `a` under 0 | " + " | ".join(wilson(sum(group), len(group)) for group in short) + " |",
                  "| Median of this score | " + " | ".join(f"{np.median([use['margin'] for use in group]):.2f}" for group in (before, after)) + " |",
                  "| Median ratio, frames of the long vowel to the mean short vowel | " + " | ".join(f"{np.median([use['ratio'] for use in group]):.2f}" for group in (before, after)) + " |",
                  "| Clips kept at the first seed | " + " | ".join(wilson(sum(not group[part]["reasons"] for part in parts), len(parts)) for group in (old, new)) + " |",
                  "| Doubtful vowels | " + " | ".join(str(sum(group[part].get("doubtful", 0) for part in parts)) for group in (old, new)) + " |",
                  "| Whisper writes the word | " + " | ".join(str(sum(heard_words(m["text"], m["hyp"])[key[2]] == norm(first[key[0]].split()[key[2]]).translate(FOLD) for key in keys for m in (group[key[0]],))) for group in (old, new)) + " |", "",
                  f"Short before and long after: {better}; long before and short after: {worse}; exact test, one side: p = {binomtest(better, better + worse, alternative='greater').pvalue if better + worse else 1:.3f}.", "",
                  "| Part | Word | Score, old and new | Ratio, old and new |", "| --- | --- | --- | --- |",
                  *(f"| {key[0]} | {first[key[0]].split()[key[2]]} | {a['margin']:.2f} / {b['margin']:.2f} | {a['ratio']:.2f} / {b['ratio']:.2f} |" for key, a, b in zip(keys, before, after)), ""]
    (RESULTS / f"task4-{batch}.md").write_text("# Task 4: the order of the marks at a long vowel\n\n" + "\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def run(batch):
    busy = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,name", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
    if busy:
        sys.exit(f"FAIL: the GPU has another job: {busy}")
    for name in (batch, f"{batch}r"):
        if batch_rows(name):
            for step in ("make", "clips", "align", "measure"):
                subprocess.run([*(VOX if step == "make" else ["uv", "run"]), str(ROOT / "task4.py"), step, name], cwd=ROOT, check=True)
    (marks if batch == "marks" else report)(batch)


def main():
    steps = {"heldout": heldout, "select": select, "reader": reader, "calibrate": calibrate, "controls": controls, "formulas": formulas, "teacher_text": teacher_text, "input": task5_input}
    on_batch = {"run": run, "make": make, "clips": clips, "align": run_align, "measure": measure, "report": report, "stage": stage, "commas": commas, "retest": retest, "silence": silence, "total": total}
    parser = argparse.ArgumentParser(description="Task 4 of version 0.2: the new speech of the teacher, and its filter.")
    parser.add_argument("step", choices=(*steps, *on_batch))
    parser.add_argument("batch", nargs="?")
    args = parser.parse_args()
    if (args.step in on_batch) != bool(args.batch):
        parser.error(f"{args.step}: give a batch only for {', '.join(on_batch)}")
    started = time.time()
    steps[args.step]() if args.step in steps else on_batch[args.step](args.batch)
    with (TASK / "times.jsonl").open("a") as log:
        log.write(json.dumps({"step": args.step, "batch": args.batch, "seconds": round(time.time() - started, 1), "end": time.time()}) + "\n")


if __name__ == "__main__":
    main()
