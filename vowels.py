# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "huggingface-hub",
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
import json
import multiprocessing
import random
import time

import align
import clips as T7
import model
import synth
from hadith_tts import hadith, phones
from hadith_tts.frontend import g2p

import numpy as np
import onnxruntime as ort
import torch
from huggingface_hub import hf_hub_download
from scipy.signal import resample_poly
from torchaudio.functional import forced_align

SHORT, LONG = ("a", "i", "u"), ("aː", "iː", "uː")
RIVALS = {vowel: [other for other in group if other != vowel] for group in (SHORT, LONG) for vowel in group}
THRESHOLDS = (0.0, -0.5, -1.0, -2.0, -3.0, -5.0)
DOUBTFUL = -1.0
DETAILS = align.CACHE / "vowel-margin.jsonl"
SWAP_SEED, SWAPS, APART = 12, 3, 6
RESULTS = align.Path(__file__).resolve().parent / "results"


@functools.cache
def vocabulary():
    return json.loads(open(hf_hub_download(align.ALIGNER[0], "vocab.json", revision=align.ALIGNER[1])).read())


def spans(table, ids):
    path, _ = forced_align(torch.from_numpy(table)[None], torch.tensor([ids]), blank=0)
    found, previous = [], 0
    for frame, label in enumerate(path[0].tolist()):
        if label and label != previous:
            found.append([frame, frame])
        elif label:
            found[-1][1] = frame
        previous = label
    assert len(found) == len(ids), "forced alignment did not visit every sound"
    return found


def window_margins(table, sounds):
    said = [(i, sound) for i, sound in enumerate(sounds) if sound in phones.ARABIC_PHONES]
    ids = [model.aligner_label(sound, vocabulary()) for _, sound in said]
    for (i, sound), (first, last) in zip(said, spans(table, ids)):
        if sound in RIVALS:
            window = table[max(first - 1, 0):last + 2]
            own = window[:, vocabulary()[sound]].max()
            yield i, {other: float(window[:, vocabulary()[other]].max() - own) for other in RIVALS[sound]}


def margins(table, sounds):
    written = align.ctc_score(table, sounds, vocabulary())
    for i, sound in enumerate(sounds):
        if sound in RIVALS:
            yield i, {other: align.ctc_score(table, [*sounds[:i], other, *sounds[i + 1:]], vocabulary()) - written for other in RIVALS[sound]}


def clip(row):
    torch.set_num_threads(1)
    wave = torch.load(align.FEATURES / row["path"], weights_only=True)["wave"].numpy()
    saved = align.TABLES / f"{align.wave_key(wave)}.npy"
    if not saved.exists():
        return None
    table = model.sum_labels(np.load(saved).astype(np.float32), vocabulary())
    sounds = row["symbols"].split()
    groups, words = [], row["text"].split()
    for i, sound in enumerate(sounds):
        if sound in phones.ARABIC_PHONES:
            if not i or sounds[i - 1] not in phones.ARABIC_PHONES:
                groups.append(i)
    found = []
    for (i, rivals), (_, whole) in zip(window_margins(table, sounds), margins(table, sounds), strict=True):
        word = sum(start <= i for start in groups) - 1
        found.append({
            "vowel": sounds[i],
            "final": sounds[i + 1] not in phones.ARABIC_PHONES,
            "word": words[word] if len(words) == len(groups) else "",
            "margin": -max(rivals.values()),
            "clip_margin": -max(whole.values()),
            "rivals": {other: round(float(score), 3) for other, score in rivals.items()},
        })
    return {"id": row["id"], "split": row["split"], "vowels": found}


def swap(symbols, key):
    pick = random.Random(f"{SWAP_SEED}:{key}")
    short = [i for i, sound in enumerate(symbols) if sound in SHORT]
    places = []
    for i in pick.sample(short, len(short)):
        if len(places) < SWAPS and all(abs(i - other) >= APART for other in places):
            places.append(i)
    return {i: pick.choice(RIVALS[symbols[i]]) for i in places}


assert all(new in ("i", "u") for new in swap(["a"] * 30, "x").values()) and len(swap(["a"] * 30, "x")) == SWAPS


def recogniser():
    from transformers import Wav2Vec2ForCTC

    align.fetch("config.json")
    weights = align.fetch("pytorch_model.bin")
    with open(weights, "rb") as file:
        assert hashlib.file_digest(file, "sha256").hexdigest() == align.WEIGHTS_SHA256
    network = Wav2Vec2ForCTC.from_pretrained(weights.parent).eval()

    def table(audio):
        audio = resample_poly(audio.astype(np.float64), 2, 3)
        audio = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)
        with torch.inference_mode():
            values = network(torch.from_numpy(audio.astype(np.float32))[None]).logits[0].log_softmax(-1).numpy()
        return model.sum_labels(values[:, :len(vocabulary())], vocabulary())

    return table


def heard(table, symbols):
    return {i: (-max(rivals.values()), max(rivals, key=rivals.get)) for i, rivals in window_margins(table, symbols)}


def doubtful(values, limit=DOUBTFUL):
    values = list(values)
    return share(sum(value < limit for value in values), len(values))


def check_model(path, name, limit, split, stops=None, voice=0):
    torch.set_num_threads(2)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    ort.set_seed(0)
    session = synth.open_model(path, options) if stops else ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
    table = recogniser()
    one = np.array([1.0], np.float32)

    def speak(symbols, stress):
        tokens = [phones.SYMBOL_TO_ID[symbol] for symbol in symbols]
        if stops:
            audio, durations = synth.shaped(session, tokens, stress, 1.0, 0.0, stops[0], stops[1], voice)
            return synth.room(audio, stops[2]), durations
        audio, durations = session.run(["audio", "durations"], {
            "tokens": np.array([tokens], np.int64), "stress": np.array([stress], np.int64),
            "voice": np.array([voice], np.int64), "speed": one, "pitch_shift": one * 0, "pitch_range": one})
        assert audio.shape[1] == durations.sum() * 256
        return audio[0], durations[0]

    rows = align.jsonl(align.PASS2 / f"{split}.jsonl")[:limit]
    said, swapped, ends, starts = [], [], [], []
    for n, row in enumerate(rows, 1):
        symbols = row["symbols"].split()
        reader = dict(zip((i for i, sound in enumerate(symbols) if sound in RIVALS),
                          (vowel["margin"] for vowel in clip({**row, "split": split})["vowels"]), strict=True))
        audio, durations = speak(symbols, row["stress"])
        ends.append(int(durations[-2:].sum()))
        starts.append(int(durations[0]))
        plain = heard(table(audio), symbols)
        changes = swap(symbols, row["id"])
        wrong = heard(table(speak([changes.get(i, sound) for i, sound in enumerate(symbols)], row["stress"])[0]), symbols)
        for i, (margin, _) in plain.items():
            said.append({"vowel": symbols[i], "aj": symbols[i] == "a" and symbols[i + 1] == "j", "model": margin, "reader": reader[i]})
        swapped += [{"wrong": wrong[i][0], "named": wrong[i][1] == new, "plain": plain[i][0], "reader": reader[i]} for i, new in changes.items()]
        if n % 50 == 0:
            print(f"  {n}/{len(rows)}", flush=True)

    def compare(label, keep):
        chosen = [vowel for vowel in said if keep(vowel)]
        return label, len(chosen), doubtful(v["reader"] for v in chosen), doubtful(v["model"] for v in chosen)

    def places(label, key):
        return label, doubtful(v[key] for v in swapped), doubtful((v[key] for v in swapped), -5)

    frame = 256 / 24
    report = [
        f"# Vowel check of the model: {name}",
        "",
        f"The {len(rows)} ClArTTS {split} clips that the data step accepted. The model says the same sounds as the reader (the symbols of the data step).",
        f"Doubtful: margin under {DOUBTFUL}. Method: forced alignment, then the best frame of the vowel against the best frame of each other vowel of its length.",
        "",
        "## Does the check see a wrong vowel?",
        "",
        f"{len(swapped)} short vowels were replaced by another one in the input of the model (seed {SWAP_SEED}). The margin is",
        "for the vowel of the text, at the same places.",
        *table_lines(("Audio at these places", f"Margin under {DOUBTFUL}", "Margin under -5"), [
            places("model, wrong vowel in the input", "wrong"),
            places("model, correct input", "plain"),
            places("reader", "reader")]),
        "",
        f"The margin is under {DOUBTFUL} and the best other vowel is the one that was put in: "
        f"{share(sum(v['named'] and v['wrong'] < DOUBTFUL for v in swapped), len(swapped))} of the places.",
        "",
        "## Rate of doubtful vowels, model against reader",
        *table_lines(("Vowels", "Count", "Reader", "Model"), [
            compare("all", lambda v: True), compare("all without `a` before `j`", lambda v: not v["aj"]),
            compare("`a` before `j`", lambda v: v["aj"]),
            *(compare(f"`{vowel}`", lambda v, vowel=vowel: v["vowel"] == vowel) for vowel in SHORT + LONG)]),
        "",
        "## Part joint",
        "",
        f"Median length that the model gives: `. <eos>` {np.median(ends) * frame:.0f} ms, `<bos>` {np.median(starts) * frame:.0f} ms. "
        "This is the pause at a part joint before any added silence, if these frames are silent.",
        "",
        f"- Date: {time.strftime('%Y-%m-%d')}. Command: `uv run vowels.py --onnx {align.Path(path).name}{" --ends " + " ".join(f"{value:g}" for value in stops) if stops else ""}{f' --voice {voice}' if voice else ''} --name {name}`. CPU, 2 threads.",
        "",
    ]
    (RESULTS / f"vowel-model-{name}.md").write_text("\n".join(report))
    print("\n".join(report))


def check_clips(items, name, limit, split):
    torch.set_num_threads(2)
    table = recogniser()
    rows = T7.rows(limit, split)
    found = {}
    for label, folder in T7.sources(items):
        found[label] = []
        for row in rows:
            symbols = row["symbols"].split()
            for i, (margin, _) in heard(table(T7.read(folder, row).astype(np.float32)), symbols).items():
                found[label].append({"vowel": symbols[i], "aj": symbols[i] == "a" and symbols[i + 1] == "j", "margin": margin})
        print(f"{label} done", flush=True)

    def line(title, keep):
        chosen = [[v for v in vowels if keep(v)] for vowels in found.values()]
        return title, len(chosen[0]), *(doubtful(v["margin"] for v in vowels) for vowels in chosen)

    report = [
        f"# Vowel margin of audio files: {name}",
        "",
        f"The {len(rows)} ClArTTS {split} clips that the data step accepted. Doubtful: margin under {DOUBTFUL}. Method: forced alignment, then the best frame of the vowel against the best frame of each other vowel of its length.",
        *table_lines(("Vowels", "Count", *found), [
            line("all", lambda v: True), line("all without `a` before `j`", lambda v: not v["aj"]),
            line("`a` before `j`", lambda v: v["aj"]),
            *(line(f"`{vowel}`", lambda v, vowel=vowel: v["vowel"] == vowel) for vowel in SHORT + LONG)]),
        "",
        f"- Date: {time.strftime('%Y-%m-%d')}. Command: `uv run vowels.py "
        + " ".join(f"--clips '{label}={align.Path(folder).name}'" for label, folder in T7.sources(items)) + f" --name {name}`. CPU, 2 threads.",
        "",
    ]
    (RESULTS / f"vowel-clips-{name}.md").write_text("\n".join(report))
    print("\n".join(report))


def share(part, whole):
    return f"{part / whole:.2%}" if whole else "-"


def table_lines(head, rows):
    return ["", "| " + " | ".join(head) + " |", "|" + " --- |" * len(head), *("| " + " | ".join(map(str, row)) + " |" for row in rows)]


def main():
    parser = argparse.ArgumentParser(description="Vowel margin. No --onnx: the real recordings. With --onnx: the check of a model.")
    parser.add_argument("--onnx")
    parser.add_argument("--clips", action="append", default=[], metavar="NAME=FOLDER",
                        help="vowel rate of wav files with the names of the test clips")
    parser.add_argument("--name")
    parser.add_argument("--ends", type=float, nargs=3, metavar=("LIFT", "STRETCH", "TAIL"),
                        help="--onnx with the stop processing of synth.py: --lift-ends, --stretch-ends and --tail (synth.py now: 8 1 44)")
    parser.add_argument("--limit", type=int, help="first N clips only, to test the script")
    parser.add_argument("--split", default="test", choices=("test", "validation"), help="ClArTTS clips for --onnx and --clips")
    parser.add_argument("--voice", type=int, default=0, help="the number of the voice in --onnx (default 0)")
    args = parser.parse_args()
    if args.onnx:
        suffix = (f"-voice{args.voice}" if args.voice else "") + ("-validation" if args.split != "test" else "")
        return check_model(args.onnx, (args.name or align.Path(args.onnx).stem) + suffix, args.limit, args.split, args.ends, args.voice)
    if args.clips:
        return check_clips(args.clips, args.name or "clips", args.limit, args.split)
    started = time.time()
    rows = [row for name in align.SPLITS for row in align.jsonl(align.PASS2 / f"{name}.jsonl")][:args.limit]
    with multiprocessing.Pool(2) as pool:
        done = pool.map(clip, rows, chunksize=20)
    clips = [found for found in done if found]
    DETAILS.write_text("".join(json.dumps(found, ensure_ascii=False) + "\n" for found in clips))
    vowels = [vowel for found in clips for vowel in found["vowels"]]
    values = np.array([vowel["margin"] for vowel in vowels])
    whole = np.array([vowel["clip_margin"] for vowel in vowels])
    flagged = [vowel for vowel in vowels if vowel["margin"] < DOUBTFUL]
    rate = len(flagged) / len(vowels)
    counts = np.array([sum(sound in RIVALS for sound in g2p(text)) for _, _, text in hadith.rows()])

    def group(label, keep):
        chosen = [vowel for vowel in vowels if keep(vowel)]
        return label, len(chosen), share(sum(vowel["margin"] < DOUBTFUL for vowel in chosen), len(chosen))

    words = collections.Counter(vowel["word"] for vowel in flagged if vowel["word"])
    report = [
        "# Vowel margin on the real ClArTTS recordings",
        "",
        "The tables use the method of `tiny-voca-ar` (`harakat.vowel_margins`): forced alignment, then the best frame of the",
        "vowel against the best frame of each other vowel of the same length, one frame wider on each side.",
        "",
        f"- Clips: {len(clips)} of {len(rows)} (skipped: no saved aligner output for {len(rows) - len(clips)}).",
        f"- Vowels: {len(vowels)}. Doubtful (margin under {DOUBTFUL}): {len(flagged)}, {rate:.2%}.",
        f"- Clips with 1 doubtful vowel or more: {share(sum(any(v['margin'] < DOUBTFUL for v in found['vowels']) for found in clips), len(clips))}.",
        f"- Hadith: {len(counts)}, median {int(np.median(counts))} vowels. With this rate for each vowel alone, "
        f"{np.mean(1 - (1 - rate) ** counts):.1%} of the hadith have 1 doubtful vowel or more. This assumes independent flags.",
        *table_lines(("Margin under", "Vowels", "Clips"), [
            (t, share((values < t).sum(), len(values)), share(sum(any(v["margin"] < t for v in f["vowels"]) for f in clips), len(clips)))
            for t in THRESHOLDS]),
        *table_lines(("Vowel", "Count", "Doubtful"), [group(name, lambda v, name=name: v["vowel"] == name) for name in SHORT + LONG]),
        *table_lines(("Position", "Count", "Doubtful"), [group("end of a word", lambda v: v["final"]), group("inside a word", lambda v: not v["final"])]),
        *table_lines(("Word", "Doubtful vowels"), words.most_common(20)),
        "",
        "## The other measure: the score of the whole clip with one vowel replaced",
        *table_lines(("Margin under", "Vowels"), [(t, share((whole < t).sum(), len(whole))) for t in THRESHOLDS]),
        "",
        f"Doubtful in both measures: {share(((values < DOUBTFUL) & (whole < DOUBTFUL)).sum(), len(values))} of the vowels.",
        "",
        f"- Date: {time.strftime('%Y-%m-%d')}. Command: `uv run vowels.py`. CPU, 2 processes, {(time.time() - started) / 60:.0f} minutes.",
        f"- Aligner `{align.ALIGNER[0]}` at `{align.ALIGNER[1][:8]}`, labels of `model.py`, saved output of the data step. Each vowel: {DETAILS.name} in the cache folder.",
        "",
    ]
    out = RESULTS / "vowel-margin.md"
    out.write_text("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    main()
