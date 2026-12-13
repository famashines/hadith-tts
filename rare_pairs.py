# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "faster-whisper==1.*",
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
import collections
import functools
import json
import random
import sys
import time

import align
import eval as E
import model
import vowels as V
from hadith_tts import frontend, phones

import jiwer
import numpy as np
import onnxruntime as ort
import torch

FREQUENT, DOUBTFUL, IBN_PARTS = 500, -1.0, 100
BUCKETS = ((0, 10), (10, 50), (50, 500), (500, 10**9))
LISTED = (("b", "n"), ("f", "j"), ("w", "uː"), ("k", "ʕ"), ("x", "b"), ("ħ", "j"), ("s", "ħ"), ("j", "m"), ("j", "d"))
CLASSES = (("`s ʃ f θ`", ("s", "ʃ", "f", "θ")), ("`h`", ("h",)), ("`x ħ sˤ`", ("x", "ħ", "sˤ")), ("short vowels", V.SHORT),
           ("long vowels", V.LONG), ("all other sounds", None))
NAMED = frozenset(sound for _, sounds in CLASSES if sounds for sound in sounds)
BREAKS = frozenset((",", ".", "?", "!", ";", ":", "<bos>", "<eos>"))


def pairs(symbols):
    said, before = [], None
    for i, symbol in enumerate(symbols):
        if symbol in BREAKS:
            before = None
        elif symbol in phones.ARABIC_PHONES:
            said.append([i, symbol, (before, symbol) if before else None, None])
            if before:
                said[-2][3] = (before, symbol)
            before = symbol
    return said


assert [(s, left, right) for _, s, left, right in pairs(["<bos>", "b", "<sp>", "n", ",", "a", "<eos>"])] == [
    ("b", None, ("b", "n")), ("n", ("b", "n"), None), ("a", None, None)]


def sound_scores(table, symbols):
    said = pairs(symbols)
    ids = [model.aligner_label(sound, V.vocabulary()) for _, sound, _, _ in said]
    best = table[:, :len(V.vocabulary())].max(axis=1)
    for (_, sound, left, right), label, (first, last) in zip(said, ids, V.spans(table, ids)):
        window = slice(max(first - 1, 0), last + 2)
        yield sound, left, right, min(0.0, float((table[window, label] - best[window]).max())) < DOUBTFUL


def reader(counts):
    found = []
    for split in align.SPLITS:
        for row in align.jsonl(align.PASS2 / f"{split}.jsonl"):
            wave = torch.load(align.FEATURES / row["path"], weights_only=True)["wave"].numpy()
            table = model.sum_labels(np.load(align.TABLES / f"{align.wave_key(wave)}.npy").astype(np.float32), V.vocabulary())
            symbols = row["symbols"].split()
            if split == "train":
                counts.update(left for _, _, left, _ in pairs(symbols) if left)
            found += sound_scores(table, symbols)
    return found


def speak(path, parts):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    ort.set_seed(0)
    session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
    one = np.array([1.0], np.float32)
    for part in parts:
        audio, durations = session.run(["audio", "durations"], {
            "tokens": np.array([part.sounds.ids], np.int64), "stress": np.zeros((1, len(part.sounds.ids)), np.int64),
            "voice": np.array([0], np.int64), "speed": one, "pitch_shift": one * 0, "pitch_range": one})
        assert audio.shape[1] == durations.sum() * 256
        yield audio[0] * min(1.0, 0.99 / max(np.abs(audio[0]).max(), 1e-9))


def rate(found):
    return f"{np.mean(found):.1%} ({len(found)})" if len(found) else "-"


class Side:
    def __init__(self, found, counts):
        self.pair, usual = collections.defaultdict(list), collections.defaultdict(list)
        self.rows = []
        for sound, left, right, bad in found:
            for side, pair in (("after", left), ("before", right)):
                if pair:
                    self.pair[side, pair].append(bad)
                    self.rows.append((side, sound, counts[pair], bad))
                    if counts[pair] >= FREQUENT:
                        usual[side, sound].append(bad)
        self.usual = {key: np.mean(values) for key, values in usual.items()}

    def bucket(self, low, top):
        chosen = [(bad, self.usual[side, sound]) for side, sound, count, bad in self.rows if low <= count < top and (side, sound) in self.usual]
        if not chosen:
            return "-", "-"
        return rate([bad for bad, _ in chosen]), f"{np.mean([expected for _, expected in chosen]):.1%}"

    def cell(self, side, pair):
        sound = pair[1] if side == "after" else pair[0]
        usual = self.usual.get((side, sound))
        return f"{rate(self.pair.get((side, pair), []))} / {'-' if usual is None else f'{usual:.1%}'}"


def by_class(found, sounds):
    return rate([bad for sound, _, _, bad in found if (sound in sounds if sounds else sound not in NAMED)])


def ibn(rows_heard):
    wanted, others, instead = collections.Counter(), collections.Counter(), collections.Counter()
    names = ("بن", "ابن")
    for ref, hyp in rows_heard:
        out = jiwer.process_words(ref, hyp)
        for chunk in out.alignments[0]:
            for k in range(chunk.ref_end_idx - chunk.ref_start_idx):
                word = out.references[0][chunk.ref_start_idx + k]
                heard = out.hypotheses[0][chunk.hyp_start_idx + k] if chunk.type != "delete" and chunk.hyp_start_idx + k < chunk.hyp_end_idx else ""
                ok = heard == word or (word in names and heard in names)
                (wanted if word in names else others)["ok" if ok else "wrong" if heard else "missing"] += 1
                if word in names and not ok:
                    instead[heard or "(missing)"] += 1
    return wanted, others, instead


def ibn_line(title, found):
    wanted, others, instead = ibn(found)
    if not wanted:
        return f"| {title} | 0 | - | - | - | - |"
    n, m = sum(wanted.values()), sum(others.values())
    return (f"| {title} | {n} | {wanted['wrong'] / n:.1%} | {wanted['missing'] / n:.1%} | {(others['wrong'] + others['missing']) / m:.1%} | "
            f"{', '.join(f'{w} {c}' for w, c in instead.most_common(6))} |")


def main():
    path, name = sys.argv[1], sys.argv[2]
    torch.set_num_threads(2)
    rows = E.hadith_rows()
    parts = [part for row in rows for part in frontend.cut(row["text"])]
    assert len(parts) == E.HADITH_PARTS
    counts = collections.Counter()
    real = reader(counts)
    print(f"reader done; b n in the training clips: {counts['b', 'n']}", flush=True)
    table = V.recogniser()
    audios, machine = [], []
    for n, (part, audio) in enumerate(zip(parts, speak(path, parts)), 1):
        machine += sound_scores(table(audio), part.sounds.symbols)
        audios.append(audio)
        if n % 100 == 0:
            print(f"  {n}/{len(parts)}", flush=True)
    theirs, ours = Side(real, counts), Side(machine, counts)
    uses = collections.Counter(left for _, _, left, _ in machine if left)
    report = [
        f"# Rare sound pairs: {name}",
        "",
        f"Model: the {len(parts)} parts of the {len(rows)} hadith of the pinned set. Reader: all ClArTTS clips. A sound is doubtful when the",
        f"aligner label of the sound is never within {-DOUBTFUL} (log) of the best label in its frames. Pair counts: the ClArTTS training clips.",
        "",
        "## By the number of training examples of the pair",
        "",
        "`same sound` is the rate of the same sounds in pairs with 500 examples or more.",
        "",
        "| Training examples | Model | Model, same sound | Reader | Reader, same sound |",
        "| --- | ---: | ---: | ---: | ---: |",
        *(f"| {low} to {top - 1 if top < 10**9 else 'more'} | {' | '.join((*ours.bucket(low, top), *theirs.bucket(low, top)))} |"
          for low, top in BUCKETS),
        "",
        "## The listed pairs",
        "",
        "Each cell: doubtful rate (number of sounds) / rate of the same sound in frequent pairs.",
        "",
        "| Pair | Training | Uses here | Model, 2nd sound | Model, 1st sound | Reader, 2nd sound | Reader, 1st sound |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        *(f"| `{a} {b}` | {counts[a, b]} | {uses[a, b]} | {ours.cell('after', (a, b))} | {ours.cell('before', (a, b))} | "
          f"{theirs.cell('after', (a, b))} | {theirs.cell('before', (a, b))} |" for a, b in LISTED),
        "",
    ]
    report += [
        "## By sound class",
        "",
        "Doubtful rate (number of sounds).",
        "",
        "| Sounds | Model | Reader |",
        "| --- | ---: | ---: |",
        *(f"| {title} | {by_class(machine, sounds)} | {by_class(real, sounds)} |" for title, sounds in CLASSES),
        "",
    ]
    out = E.ROOT / "results" / f"rare-pairs-{name}.md"
    out.write_text("\n".join(report))
    print("\n".join(report), flush=True)

    baseline = E.ROOT / "results" / "baseline-clips.jsonl"
    if not baseline.exists():
        print("Part on `بن` and `ابن` skipped: it needs results/baseline-clips.jsonl, which this repository does not have.")
        return
    named = [k for k, part in enumerate(parts) if {"بن", "ابن"} & set(E.norm_ar(" ".join(w for w, _ in part.words)).split())]
    chosen = sorted(random.Random(12).sample(named, min(IBN_PARTS, len(named))))
    whisper = functools.cache(lambda: E.load_whisper("cpu"))
    keys = [f"rare-{name}-{k}-{parts[k].sounds.ids}" for k in chosen]
    hyps = E.transcribe(whisper, [(audios[k], 24000) for k in chosen], "ar", keys)
    said = [(E.norm_ar(" ".join(w for w, _ in parts[k].words)), E.norm_ar(hyp)) for k, hyp in zip(chosen, hyps)]
    recorded = [(E.norm_ar(row["ref"]), E.norm_ar(row["hyp"]))
                for row in map(json.loads, baseline.read_text().splitlines())
                if row["run"] == "ClArTTS test recordings"]
    extra = [
        "## `بن` and `ابن` in the text of the recogniser",
        "",
        f"Model: {len(chosen)} of the {len(named)} parts with one of the two words. `بن` heard as `ابن` counts as correct.",
        "",
        "| Audio | `بن`/`ابن` | Wrong | Missing | All other words, wrong or missing | Heard instead |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
        ibn_line(f"model {name}, hadith", said),
        ibn_line("reader, 205 test texts", recorded),
        "",
        f"- Date: {time.strftime('%Y-%m-%d')}. Command: `uv run rare_pairs.py <model.onnx> {name}`. CPU, 2 threads.",
        "",
    ]
    out.write_text("\n".join(report + extra))
    print("\n".join(extra))


if __name__ == "__main__":
    main()
