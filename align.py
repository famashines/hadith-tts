# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "huggingface-hub",
#     "numpy",
#     "pyarrow",
#     "scipy",
#     "soxr",
#     "tiny-voca[prepare,annotate] @ git+https://github.com/n4ze3m/tiny-voca@8ecb8f250ef9a7fea00a885662b80053e9de81ed",
#     "torch==2.6.0",
#     "torchaudio==2.6.0",
#     "transformers==4.*",
# ]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cu124" }
# torchaudio = { index = "pytorch-cu124" }
#
# [[tool.uv.index]]
# name = "pytorch-cu124"
# url = "https://download.pytorch.org/whl/cu124"
# explicit = true
# ///
import collections
import difflib
import hashlib
import importlib
import json
import multiprocessing
import os
import re
import sys
import wave
from pathlib import Path

from data import CACHE, CLARTTS, OUT, RATE, ROWS

import numpy as np
import soxr
from huggingface_hub import hf_hub_download

from hadith_tts import phones
from hadith_tts.frontend import g2p

ALIGNER = ("facebook/wav2vec2-lv-60-espeak-cv-ft", "ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4")
WEIGHTS_SHA256 = "3173bde9e9ce490fa0f989e413c42f25bc1820c020adc1e6b9b87025b3cfcc5e"
ALIGNER_RATE = 16000
LOGPROBS = CACHE / "aligner-logprobs"
T7 = Path(os.environ.get("HADITH_TTS_T7") or CACHE / f"t7-{OUT.name}")
EXTRACT = T7 / "extract"
FEATURES = T7 / "features"
TABLES = T7 / "tables"
PASS1 = T7 / "pass1"
PLAN = T7 / os.environ.get("HADITH_TTS_PLAN", "pauses.jsonl")
PASS2 = T7 / "pass2"
LONG_PAUSE = 15
MARGIN = {"end": 1.0, "pause": 1e-9}
GATES = ()
SEGMENTS = {}
FRAME_MS = 256 / 24
SPLITS = tuple(os.environ.get("HADITH_TTS_SPLITS", "train validation test").split())
WORKERS = int(os.environ.get("HADITH_TTS_WORKERS", 6))
LABELS = {p.symbol: p.aligner for p in phones.ARABIC}
LABEL = {symbol: labels[0] for symbol, labels in LABELS.items()}
SOUND = {p.symbol: p.sound for p in phones.ARABIC}
CONSONANTS = {p.symbol for p in phones.ARABIC if p.kind == "consonant"}
CONTROLS = ("b", "m", "n", "f", "k", "s")
TARGETS = ("sˤ", "dˤ", "tˤ", "ðˤ", "q", "ħ", "ʕ", "x", "ɣ", "r", "ʔ", "ɫ", "aː", "iː", "uː", "a", "i", "u")
BASE_STEP, MIN_COUNT = 32, 60
NONE = "no label"

SHORT = {phones.FATHA: "a", phones.DAMMA: "u", phones.KASRA: "i",
         phones.FATHATAN: "a", phones.DAMMATAN: "u", phones.KASRATAN: "i"}
TANWIN = {phones.FATHATAN, phones.DAMMATAN, phones.KASRATAN}
MARK_CLASS = "".join(phones.MARKS)
LETTER_MARKS = re.compile(f"([^{MARK_CLASS}])([{MARK_CLASS}]*)")
ALLAH = re.compile("[وفأ]?[بتكل]?ا?لله[م]?")


def rough_sounds(text):
    out, tanwin = [], False
    for word in text.split():
        letters = LETTER_MARKS.findall(word)
        allah = ALLAH.fullmatch("".join(letter for letter, _ in letters))
        for index, (letter, marks) in enumerate(letters):
            last = out[-1][0] if out else None
            shadda = phones.SHADDA in marks
            vowel = next((mark for mark in marks if mark in SHORT), None)
            was_tanwin, tanwin = tanwin, False
            if letter == "ا" and not vowel:
                after = letters[index + 1] if letters[index + 1:] else ("", "")
                if index == 0 or after == ("ل", "") or phones.SUKUN in after[1]:
                    if not out:
                        out += [["ʔ", ""], ["a" if after[0] == "ل" else "i", ""]]
                elif last == "a":
                    out[-1][0] = "aː"
                elif not was_tanwin and not (last in ("uː", "w") and index == len(letters) - 1):
                    out.append(["aː", ""])
                continue
            if letter in "وي" and not vowel and not shadda:
                short, glide = ("u", "w") if letter == "و" else ("i", "j")
                if last == short:
                    out[-1][0] = short + "ː"
                else:
                    out.append([glide, ""])
                continue
            if letter == "ى" and not vowel and not shadda:
                if last in ("a", "i"):
                    out[-1][0] = last + "ː"
                elif not was_tanwin:
                    out.append(["aː", ""])
                continue
            if letter == "ل" and not marks and letters[index + 1:] and phones.SHADDA in letters[index + 1][1]:
                continue
            if letter == "آ":
                out += [["ʔ", ""], ["aː", ""]]
                continue
            name = letter == "ل" and allah and shadda
            if name:
                symbol = "ɫ" if last in (None, "a", "u", "aː", "uː") else "l"
            elif letter == "ا":
                symbol = "ʔ" if index == 0 else None
            elif letter == "ى":
                symbol = "j"
            else:
                symbol = phones.LETTERS[letter][0]
            if symbol:
                out.append([symbol, "shadda" if shadda else ""])
            if vowel:
                out.append(["aː" if name and SHORT[vowel] == "a" else SHORT[vowel], ""])
                if vowel in TANWIN:
                    out.append(["n", ""])
                    tanwin = True
    merged = []
    for symbol, doubled in out:
        if merged and merged[-1][0] == symbol:
            merged[-1][1] = merged[-1][1] or "junction"
        else:
            merged.append([symbol, doubled])
    return merged


assert [s for s, _ in rough_sounds("قَالُوا بِاللَّهِ")] == ["q", "aː", "l", "uː", "b", "i", "l", "aː", "h", "i"]
assert rough_sounds("الشَّمْسُ")[:3] == [["ʔ", ""], ["a", ""], ["ʃ", "shadda"]]
assert [s for s, _ in rough_sounds("قَالَ وَاللَّهِ وَالْعِلْمُ فَاعْلَمْ")] == [
    "q", "aː", "l", "a", "w", "a", "ɫ", "aː", "h", "i", "w", "a", "l", "ʕ", "i", "l", "m", "u", "f", "a", "ʕ", "l", "a", "m"]
assert [s for s, _ in rough_sounds("خَبَرًا عَلَى")] == ["x", "a", "b", "a", "r", "a", "n", "ʕ", "a", "l", "aː"]


def sample():
    rows = [json.loads(line) for line in (OUT / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    train = [row for row in rows if row["split"] == "train"]
    picked, counts = [], collections.Counter()
    for index, row in enumerate(train):
        sounds = collections.Counter(symbol for symbol, _ in rough_sounds(row["text"]))
        if index % BASE_STEP == 0:
            picked.append(row)
            counts.update(sounds)
    for index, row in enumerate(train):
        sounds = collections.Counter(symbol for symbol, _ in rough_sounds(row["text"]))
        if index % BASE_STEP and any(counts[symbol] < MIN_COUNT for symbol in sounds if symbol in TARGETS):
            picked.append(row)
            counts.update(sounds)
    return picked


def fetch(name):
    return Path(hf_hub_download(ALIGNER[0], name, revision=ALIGNER[1]))


def recognise(rows):
    missing = [row for row in rows if not (LOGPROBS / f"{row['file']}.npy").exists()]
    if not missing:
        return 0
    import torch
    from transformers import Wav2Vec2ForCTC

    fetch("config.json")
    weights = fetch("pytorch_model.bin")
    with open(weights, "rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != WEIGHTS_SHA256:
        sys.exit(f"FAIL: pytorch_model.bin has SHA-256 {digest}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Wav2Vec2ForCTC.from_pretrained(weights.parent).to(device).eval()
    if device == "cuda":
        model = model.half()
    LOGPROBS.mkdir(parents=True, exist_ok=True)
    for row in missing:
        with wave.open(str(OUT / row["split"] / row["file"]), "rb") as clip:
            pcm = np.frombuffer(clip.readframes(clip.getnframes()), "<i2")
        audio = soxr.resample(pcm / 32768, RATE, ALIGNER_RATE)
        audio = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)
        with torch.inference_mode():
            values = torch.from_numpy(audio.astype(np.float32))[None].to(device, model.dtype)
            log_probs = model(values).logits[0].float().log_softmax(-1).cpu().numpy()
        part = LOGPROBS / f"{row['file']}.part"
        with open(part, "wb") as file:
            np.save(file, log_probs.astype(np.float16))
        part.replace(LOGPROBS / f"{row['file']}.npy")
    return len(missing)


def tokens(best, blank):
    out = []
    for frame, label in enumerate(best):
        if label == blank:
            continue
        if out and out[-1][0] == label:
            out[-1][3] += frame != out[-1][2] + 1
            out[-1][2] = frame
        else:
            out.append([int(label), frame, frame, 1])
    return out


def share(counter, top=3):
    total = sum(counter.values())
    return ", ".join(f"{label if label == NONE else f'`{label}`'} {100 * count / total:.0f}%" for label, count in counter.most_common(top))


def match(rows, names, blank):
    seen, emitted, endings = collections.Counter(), collections.Counter(), collections.Counter()
    got, chance = collections.defaultdict(collections.Counter), collections.defaultdict(list)
    for row in rows:
        log_probs = np.load(LOGPROBS / f"{row['file']}.npy").astype(np.float32)
        found = tokens(log_probs.argmax(1), blank)
        emitted.update(names[token[0]] for token in found)
        expected = rough_sounds(row["text"])
        if expected[-1][0] in ("a", "i", "u") or [e[0] for e in expected[-2:]] in (["a", "n"], ["i", "n"], ["u", "n"]):
            endings[names[found[-1][0]]] += 1
        matcher = difflib.SequenceMatcher(None, [LABEL[s] for s, _ in expected], [names[t[0]] for t in found], autojunk=False)
        pairs, gone = {}, set()
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal" or (tag == "replace" and i2 - i1 == j2 - j1 <= 2):
                pairs.update(zip(range(i1, i2), range(j1, j2)))
            elif tag == "delete" and i2 - i1 == 1:
                gone.add(i1)
        for index, (symbol, kind) in enumerate(expected):
            seen[symbol] += 1
            seen["doubled"] += kind == "shadda"
            if index - 1 in pairs and index + 1 in pairs:
                start, stop = found[pairs[index - 1]][2] + 1, found[pairs[index + 1]][1]
                if start >= stop:
                    start, stop = start - 1, stop + 1
                chance[symbol].append(log_probs[start:stop].max(0))
            if index in gone:
                got[symbol][NONE] += 1
            if index not in pairs:
                continue
            name, runs = names[found[pairs[index]][0]], found[pairs[index]][3]
            got[symbol][name] += 1
            if kind == "shadda":
                got["doubled"][name if name not in LABELS[symbol] else "two equal labels" if runs > 1 else "one label"] += 1
    return seen, got, chance, emitted, endings


def labels():
    rows = sample()
    print(f"recognised {recognise(rows)} clips in this run")
    vocabulary = json.loads(fetch("vocab.json").read_text(encoding="utf-8"))
    names = {index: label for label, index in vocabulary.items()}
    seen, got, chance, emitted, endings = match(rows, names, vocabulary["<pad>"])
    print(f"clips {len(rows)}  minutes {sum(row['seconds'] for row in rows) / 60:.1f}  aligner {ALIGNER[1]}")
    print("| Sound | Symbol | Labels in phones.py | Count | Found | Labels of the aligner | A label of phones.py, of all | Median probability |")
    print("| ----- | ------ | ------------------- | ----: | ----: | --------------------- | ---------------------------: | -----------------: |")
    different = []
    for symbol in TARGETS + CONTROLS:
        own = LABELS[symbol]
        if next(label for label, _ in got[symbol].most_common() if label != NONE) not in own:
            different.append(symbol)
        window = np.stack(chance[symbol])[:, [vocabulary[label] for label in own]]
        print(f"| {SOUND[symbol]}{' (control)' if symbol in CONTROLS else ''} | `{symbol}` | {', '.join(f'`{label}`' for label in own)} | {seen[symbol]} | "
              f"{100 * sum(got[symbol].values()) / seen[symbol]:.0f}% | {share(got[symbol])} | "
              f"{100 * sum(got[symbol][label] for label in own) / seen[symbol]:.0f}% | {np.exp(np.median(np.logaddexp.reduce(window, axis=1))):.2f} |")
    print(f"doubled consonant: {seen['doubled']} with shadda, found {sum(got['doubled'].values())}: {share(got['doubled'], 6)}")
    print(f"last label of the {sum(endings.values())} clips whose text ends with a short vowel or a tanwin: {share(endings, 8)}")
    print("labels that the aligner gave: " + " ".join(f"{label}:{count}" for label, count in emitted.most_common()))
    print("the first label of the aligner is not a label of phones.py: " + (" ".join(different) or "none"))
    found_share = sum(sum(c.values()) for s, c in got.items() if s != "doubled") / sum(n for s, n in seen.items() if s != "doubled")
    right = {symbol: got[symbol][LABEL[symbol]] / seen[symbol] for symbol in CONTROLS}
    print(f"sounds found {100 * found_share:.1f}%  controls with their own label, of all their occurrences: "
          + " ".join(f"{symbol} {100 * value:.0f}%" for symbol, value in right.items()))
    if min(right.values()) < 0.8:
        sys.exit("FAIL: a control sound does not come back as its own label, so the method is not sound")
    print(f"PASS: {len(rows)} clips, each control sound comes back as its own label in 80% or more of its occurrences")


def ctc_score(table, sounds, vocabulary):
    import model

    ids = np.array([model.aligner_label(sound, vocabulary) for sound in sounds if sound in phones.ARABIC_PHONES])
    states = np.zeros(2 * len(ids) + 1, dtype=np.int64)
    states[1::2] = ids
    skip = np.zeros(len(states), dtype=bool)
    skip[3::2] = ids[1:] != ids[:-1]
    score = np.full(len(states), -np.inf)
    score[:2] = table[0, states[:2]]
    for frame in table[1:]:
        one = np.concatenate(([-np.inf], score[:-1]))
        two = np.where(skip, np.concatenate(([-np.inf, -np.inf], score[:-2])), -np.inf)
        score = np.maximum(np.maximum(score, one), two) + frame[states]
    return float(max(score[-2:]))


def cut(text, boundaries):
    tokens = text.split()
    words = [g2p(" ".join(tokens[:count])).count(phones.SP) + 1 for count in range(1, len(tokens) + 1)]
    places = sorted({max(index for index, count in enumerate(words, 1) if count == boundary)
                     for boundary in boundaries if boundary in words[:-1]})
    return [" ".join(tokens[a:b]) for a, b in zip([0, *places], [*places, len(tokens)])]


def segment_sounds(segments):
    sounds = []
    for text, pausal, *mark in segments:
        sounds += g2p(text, pausal=pausal) + (mark or [","])
    return sounds[:-1] + ["."]


def clip_sounds(text):
    return segment_sounds(SEGMENTS.get(text, [[text, True]]))


def tiny_phonemize(text):
    from tiny_voca.text import BOS, EOS, SYMBOL_TO_ID, Phonemized

    symbols = (BOS, *clip_sounds(text), EOS)
    return Phonemized(symbols, tuple(SYMBOL_TO_ID[symbol] for symbol in symbols), (0,) * len(symbols), ())


def wave_key(wave):
    return hashlib.sha256(np.ascontiguousarray(wave).tobytes()).hexdigest()


def wave_file(wave, config):
    return EXTRACT / config.acoustic_fingerprint[:12] / f"{wave_key(wave)}.pt"


def saved_tables(model, inner):
    def log_probs(self, wave, sample_rate):
        saved = TABLES / f"{wave_key(wave)}.npy"
        if saved.exists():
            return model.sum_labels(np.load(saved), self.vocabulary)
        table = inner(self, wave, sample_rate)
        part = saved.with_suffix(".part")
        with open(part, "wb") as file:
            np.save(file, table[:, :len(self.vocabulary)])
        part.replace(saved)
        return table
    return log_probs


def extract_one(audio):
    import soundfile
    import torch
    from tiny_voca import Config
    from tiny_voca.prepare import extract

    torch.set_num_threads(1)
    wave, _ = soundfile.read(OUT / audio, dtype="float32")
    target = wave_file(wave, Config())
    if not target.exists():
        try:
            sample = extract(wave, Config())
        except ValueError:
            return
        part = target.with_suffix(".part")
        torch.save(sample, part)
        part.replace(target)


def cached_extract(original):
    import torch

    def extract(wave, config):
        saved = wave_file(wave, config)
        return torch.load(saved, weights_only=True) if saved.exists() else original(wave, config)
    return extract


def tiny(module, *arguments):
    try:
        import model
    except ModuleNotFoundError:
        sys.exit("STOP: model.py is not in this folder")
    model.install()
    from tiny_voca import align as tiny_align
    from tiny_voca import prepare, text

    assert text.SYMBOLS == phones.SYMBOLS
    text.phonemize = tiny_phonemize
    if not getattr(prepare.extract, "saved", False):
        runtime = text.frontend_runtime
        text.frontend_runtime = lambda: {**runtime(), "pauses": hashlib.sha256(PLAN.read_bytes()).hexdigest() if SEGMENTS else None}
        prepare.extract = cached_extract(prepare.extract)
        prepare.extract.saved = True
        TABLES.mkdir(parents=True, exist_ok=True)
        tiny_align.PhoneRecognizer.log_probs = saved_tables(model, tiny_align.PhoneRecognizer.log_probs)
    sys.argv = [module, *map(str, arguments)]
    importlib.import_module(module).main()


def features():
    import model

    model.install()
    from tiny_voca import Config

    audios = [json.loads(line)["audio"] for name in SPLITS for line in (OUT / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
    (EXTRACT / Config().acoustic_fingerprint[:12]).mkdir(parents=True, exist_ok=True)
    with multiprocessing.get_context("fork").Pool(WORKERS) as pool:
        for count, _ in enumerate(pool.imap_unordered(extract_one, audios, chunksize=4), 1):
            if count % 500 == 0:
                print(f"extract {count}/{len(audios)}", flush=True)
    saved = sum(1 for _ in (EXTRACT / Config().acoustic_fingerprint[:12]).glob("*.pt"))
    print(f"extract: {saved} saved results for {len(audios)} clips")
    for name in SPLITS:
        state = FEATURES / f"{name}.preparation.json"
        if not (state.exists() and json.loads(state.read_text())["complete"]):
            tiny("tiny_voca.prepare", "--inputs", OUT / f"{name}.jsonl", "--output", FEATURES, "--split", name, *(["--resume"] if state.exists() else []))
    counts = {name: json.loads((FEATURES / f"{name}.preparation.json").read_text()) for name in SPLITS}
    for name, state in counts.items():
        print(f"{name:10} accepted {state['accepted']:5} rejected {state['rejected']:3}")
    if any(state["rejected"] for state in counts.values()):
        sys.exit(f"FAIL: tiny_voca.prepare rejected clips; see {FEATURES}/<split>.rejected.jsonl")
    print(f"PASS: tiny_voca.prepare accepted each clip; features in {FEATURES}")


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def annotate(output, *options):
    resume = ["--resume"] if (output / "annotations.json").exists() else []
    tiny("tiny_voca.annotate", "--features", FEATURES, "--output", output, "--dataset-revision", CLARTTS[1], *resume, *options)
    summary = json.loads((output / "summary.json").read_text())
    for name in SPLITS:
        split = summary["splits"][name]
        print(f"{name:10} accepted {split['accepted']:5} rejected {split['rejected']:4} {split['rejection_reasons']}")
    for key, values in summary["splits"]["train"]["qc_quantiles"].items():
        print(f"train {key:25} " + "  ".join(f"{q}%: {value:g}" for q, value in values.items()))
    accepted = sum(summary["splits"][name]["accepted"] for name in SPLITS[:2])
    total = sum(len(jsonl(OUT / f"{name}.jsonl")) for name in SPLITS[:2])
    print(f"limits {summary['limits']}")
    print(f"train and validation: {accepted} of {total} clips pass ({accepted / total:.1%}), {total - accepted} rejected; "
          f"{accepted / ROWS['train']:.1%} of the {ROWS['train']} ClArTTS train clips")
    print(f"pause symbols: {summary['pause_tokens']}")
    voicing = sum(row["reasons"] == ["vowels_not_voiced"] for name in SPLITS[:2] for row in jsonl(output / f"{name}.rejected.jsonl"))
    print(f"with the alignment limits alone: {accepted + voicing} of {total} clips pass ({(accepted + voicing) / total:.1%}); "
          f"the voicing limit alone rejects {voicing}")
    return accepted / total, json.loads((output / "annotations.json").read_text())["complete"]


def pass1():
    annotate(PASS1)
    print(f"PASS: pass 1 is in {PASS1}; the limits are the tiny-voca defaults, and the pause step reads raw/")


def aligned():
    for name in SPLITS:
        rows = {row["id"]: row for row in jsonl(FEATURES / f"{name}.jsonl")}
        for record in jsonl(PASS1 / "raw" / f"{name}.jsonl"):
            if record["ok"]:
                yield name, rows[record["id"]], record["durations"]


def inner_pauses(text, durations):
    symbols = [phones.BOS, *g2p(text), ".", phones.EOS]
    assert len(symbols) == len(durations), text
    places = [index for index, symbol in enumerate(symbols) if symbol == phones.SP]
    return [(word, durations[index]) for word, index in enumerate(places, 1) if durations[index]]


def decide(job):
    import model
    import torch

    torch.set_num_threads(1)
    text, path, boundaries, vocabulary = job
    wave = torch.load(FEATURES / path, weights_only=True)["wave"].numpy()
    table = model.sum_labels(np.load(TABLES / f"{wave_key(wave)}.npy"), vocabulary)
    segments = [[part, True] for part in cut(text, boundaries)]
    assert " ".join(part for part, _ in segments) == " ".join(text.split())
    base = ctc_score(table, segment_sounds(segments), vocabulary)
    results = []
    for index, (part, _) in enumerate(segments):
        place = "end" if index == len(segments) - 1 else "pause"
        if g2p(part, pausal=False) == g2p(part):
            results.append((place, "one form"))
            continue
        trial = [[part, number != index] for number, (part, _) in enumerate(segments)]
        margin = ctc_score(table, segment_sounds(trial), vocabulary) - base
        segments[index][1] = margin < MARGIN[place]
        results.append((place, "pause form" if margin <= 0 else "pause form, not sure" if margin < MARGIN[place] else "full form"))
    return text, segments, results


def pauses():
    clips = list(aligned())
    lengths = [frames for _, row, durations in clips for _, frames in inner_pauses(row["text"], durations)]
    with_pause = sum(bool(inner_pauses(row["text"], durations)) for _, row, durations in clips)
    boundaries = sum(g2p(row["text"]).count(phones.SP) for _, row, _ in clips)
    print(f"clips {len(clips)}  with an inner pause {with_pause} ({with_pause / len(clips):.1%})  "
          f"word boundaries {boundaries}  with a pause {len(lengths)} ({len(lengths) / boundaries:.1%})")
    print("length of the inner pauses, quantiles in ms: " + "  ".join(
        f"{q}%: {np.percentile(lengths, q) * FRAME_MS:.0f}" for q in (1, 5, 25, 50, 75, 90, 95, 99, 100)))
    step = 5
    bins = collections.Counter(min(frames // step, 40) for frames in lengths)
    for index in range(1, max(bins) + 1):
        label = f"from {index * step * FRAME_MS:4.0f} ms" + (" up" if index == 40 else "   ")
        print(f"{label} {bins[index]:6} {'#' * round(60 * bins[index] / max(bins.values()))}")
    if LONG_PAUSE is None:
        sys.exit("STOP: LONG_PAUSE is not set; confirm the limit for a long pause first")
    vocabulary = json.loads(fetch("vocab.json").read_text(encoding="utf-8"))
    jobs = {}
    for _, row, durations in clips:
        long = [word for word, frames in inner_pauses(row["text"], durations) if frames >= LONG_PAUSE]
        jobs.setdefault(row["text"], (row["text"], row["path"], long, vocabulary))
    counts = collections.Counter()
    with multiprocessing.get_context("fork").Pool(WORKERS) as pool, open(PLAN.with_suffix(".part"), "w", encoding="utf-8") as plan:
        for text, segments, results in pool.imap(decide, jobs.values(), chunksize=16):
            plan.write(json.dumps({"text": text, "segments": segments}, ensure_ascii=False) + "\n")
            counts.update(results)
            counts["texts", "with a long pause"] += len(segments) > 1
    PLAN.with_suffix(".part").replace(PLAN)
    print(f"long pause: {LONG_PAUSE} frames ({LONG_PAUSE * FRAME_MS:.0f} ms) or more; texts {len(jobs)} for {len(clips)} clips, "
          f"the first clip of a text decides")
    for (place, result), count in sorted(counts.items()):
        print(f"{place:6} {result:22} {count:6}")
    print(f"PASS: the pause plan of {len(jobs)} texts is in {PLAN}")


def pass2():
    SEGMENTS.update((row["text"], row["segments"]) for row in jsonl(PLAN))
    share, complete = annotate(PASS2, *GATES)
    if share < 0.95 or not complete:
        sys.exit(f"FAIL: {share:.1%} of the train and validation clips pass, complete is {complete}")
    print(f"PASS: 95% or more of the train and validation clips pass the alignment; annotations in {PASS2}")


if __name__ == "__main__":
    steps = {"labels": labels, "features": features, "pass1": pass1, "pauses": pauses, "pass2": pass2}
    if sys.argv[1:] and sys.argv[1].startswith("tiny_voca."):
        if os.environ.get("HADITH_TTS_PLAN"):
            SEGMENTS.update((row["text"], row["segments"]) for row in jsonl(PLAN))
        tiny(*sys.argv[1:])
    elif len(sys.argv) == 2 and sys.argv[1] in steps:
        steps[sys.argv[1]]()
    else:
        sys.exit("usage: uv run align.py labels | features | pass1 | pauses | pass2 | tiny_voca.<module> <arguments>")
