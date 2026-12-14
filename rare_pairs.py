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
from hadith_tts import frontend, hadith, phones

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
T8B_PASS2 = E.CACHE / "t7-clartts-24k-hp70-afftdn20-low2000" / "pass2-newplan"
LISTED_TRAINING = (628, 9, 8, 40, 41, 27, 11, 22, 50)
NOT_NAMES = frozenset("بن ابن بنت عن أن أنه أنها عليه صلى وسلم رضى رضي عنه عنها عنهما النبي رسول الله ح من سمع يقول".split())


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


def word_pairs(words):
    before = None
    for i, (_, symbols) in enumerate(words):
        for symbol in symbols:
            if symbol in BREAKS:
                before = None
            elif symbol in phones.ARABIC_PHONES:
                if before:
                    yield i, (before, symbol)
                before = symbol


assert list(word_pairs([("x", ("b", "a")), (",", (",",)), ("y", ("n", "u", "m"))])) == [(0, ("b", "a")), (2, ("n", "u")), (2, ("u", "m"))]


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


def trained(folder):
    return collections.Counter(left for row in align.jsonl(folder / "train.jsonl") for _, _, left, _ in pairs(row["symbols"].split()) if left)


def is_name(word):
    return word not in NOT_NAMES and not E.SAYING.fullmatch(word) and not E.PASSED_ON.fullmatch(word)


def names():
    t8, t8b = trained(align.PASS2), trained(T8B_PASS2)
    assert tuple(t8[pair] for pair in LISTED) == LISTED_TRAINING, "the T8 training pairs differ from results/rare-pairs-step-27500.md"
    unseen = lambda pair: not (t8[pair] or t8b[pair])
    trained_words = {word for folder in (align.PASS2, T8B_PASS2) for row in align.jsonl(folder / "train.jsonl") for word in E.norm_ar(row["text"]).split()}
    spoken_uses = spoken_new = 0
    hadith_count = chains = parts = parts_unseen = 0
    uses = {"chain": collections.Counter(), "body": collections.Counter()}
    found = collections.defaultdict(lambda: [0, 0, collections.Counter(), collections.Counter()])
    for _, _, text in hadith.rows():
        hadith_count += 1
        spoken, ends = [], []
        for part in frontend.cut(text):
            got = list(word_pairs(part.sounds.words))
            assert [pair for _, pair in got] == [left for _, _, left, _ in pairs(part.sounds.symbols) if left]
            place = {}
            for i, (word, symbols) in enumerate(part.sounds.words):
                if any(symbol in phones.ARABIC_PHONES for symbol in symbols):
                    place[i] = len(spoken)
                    spoken.append(word)
            ends += [(place[i], pair) for i, pair in got]
            parts += 1
            parts_unseen += any(unseen(pair) for _, pair in got)
        plain = [E.norm_ar(word) for word in spoken]
        spoken_uses += len(plain)
        spoken_new += sum(word not in trained_words for word in plain)
        cut = E.chain_length(plain) or 0
        chains += cut > 0
        missing = collections.defaultdict(list)
        for i, pair in ends:
            if unseen(pair):
                missing[i].append(pair)
                uses["chain" if i < cut else "body"][pair] += 1
        for i in range(cut):
            if is_name(plain[i]):
                row = found[plain[i]]
                row[0] += 1
                row[3][spoken[i]] += 1
                if missing[i]:
                    row[1] += 1
                    row[2].update(missing[i])
    rare = sorted(((word, row) for word, row in found.items() if row[1] or word not in trained_words), key=lambda item: (-item[1][0], item[0]))
    new = [(word, row) for word, row in found.items() if word not in trained_words]
    paired = [(word, row) for word, row in found.items() if row[1]]
    show = lambda pair: " ".join(pair)
    table = ["word\tuses in chains\tin the training text\tuses with an unseen pair\tunseen pairs\tmost frequent form"] + [
        f"{word}\t{row[0]}\t{'yes' if word in trained_words else 'no'}\t{row[1]}\t{', '.join(f'{show(pair)} {n}' for pair, n in row[2].most_common())}\t{row[3].most_common(1)[0][0]}"
        for word, row in rare]
    (E.ROOT / "results" / "rare-names.tsv").write_text("\n".join(table) + "\n")
    tokens = sum(row[0] for row in found.values())
    new_tokens, paired_tokens = sum(row[0] for _, row in new), sum(row[1] for _, row in paired)
    all_pairs = uses["chain"] + uses["body"]
    report = [
        "# Narrator names and sound pairs with no training example",
        "",
        f"All {hadith_count:,} hadith of the six books, cut as in real use (`frontend.cut()`): {parts:,} parts. A pair is two sounds in a row,",
        "also across a word space, and not across a pause. A pair is unseen when the training clips of T8 and of T8b have no example of it.",
        f"Training pairs: {len(t8):,} kinds (T8, `{align.PASS2.relative_to(E.CACHE)}`), {len(t8b):,} kinds (T8b, `{T8B_PASS2.relative_to(E.CACHE)}`).",
        "",
        "| Value | Count |",
        "| --- | ---: |",
        f"| Parts with one or more unseen pairs | {parts_unseen:,} of {parts:,} ({parts_unseen / parts:.1%}) |",
        f"| Kinds of unseen pairs | {len(all_pairs)} |",
        f"| Uses of unseen pairs, in chains / in bodies | {sum(uses['chain'].values()):,} / {sum(uses['body'].values()):,} |",
        f"| Hadith with a chain boundary | {chains:,} of {hadith_count:,} |",
        f"| Name words in the chains: kinds / uses | {len(found):,} / {tokens:,} |",
        f"| Name words not in the training text: kinds / uses | {len(new):,} / {new_tokens:,} ({new_tokens / tokens:.1%} of the uses) |",
        f"| Name words with an unseen pair: kinds / uses | {len(paired):,} / {paired_tokens:,} ({paired_tokens / tokens:.1%} of the uses) |",
        f"| All spoken words not in the training text: uses | {spoken_new:,} of {spoken_uses:,} ({spoken_new / spoken_uses:.1%}) |",
        "",
        "- A name word is a word before the chain boundary of `eval.chain_length()` that is not a word of `NOT_NAMES`, of",
        "  `eval.PASSED_ON` or of `eval.SAYING`. The word is without vowel marks. No reader has checked that each one is a name.",
        "- A pair belongs to the word of its second sound. The pair into the first sound of a word comes from the word before.",
        "- Words are compared without vowel marks, so a word in the training text can still have other vowels there.",
        "- The full list: `results/rare-names.tsv`: each name word that is not in the training text or has an unseen pair, sorted by",
        "  the uses in chains. It is the name set of version 0.2.",
        "",
        "## The unseen pairs",
        "",
        "| Pair | Uses | In chains | In bodies |",
        "| --- | ---: | ---: | ---: |",
        *(f"| `{show(pair)}` | {n:,} | {uses['chain'][pair]:,} | {uses['body'][pair]:,} |" for pair, n in all_pairs.most_common()),
        "",
        "## The 40 most used name words that are not in the training text",
        "",
        "| Word | Uses in chains | With an unseen pair |",
        "| --- | ---: | ---: |",
        *(f"| {word} | {row[0]:,} | {row[1]:,} |" for word, row in sorted(new, key=lambda item: (-item[1][0], item[0]))[:40]),
        "",
        "## The 20 name words with the most uses with an unseen pair",
        "",
        "| Word | Uses in chains | With an unseen pair | Unseen pairs |",
        "| --- | ---: | ---: | --- |",
        *(f"| {word} | {row[0]:,} | {row[1]:,} | {', '.join(f'`{show(pair)}` {n}' for pair, n in row[2].most_common())} |"
          for word, row in sorted(paired, key=lambda item: (-item[1][1], item[0]))[:20]),
        "",
        f"- Date: {time.strftime('%Y-%m-%d')}. Command: `uv run rare_pairs.py names`.",
        "",
    ]
    (E.ROOT / "results" / "rare-names.md").write_text("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    names() if sys.argv[1:] == ["names"] else main()
