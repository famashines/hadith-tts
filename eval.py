# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "faster-whisper==1.*",
#     "huggingface-hub",
#     "jiwer",
#     "numpy",
#     "nvidia-cublas-cu12",
#     "nvidia-cudnn-cu12==9.*",
#     "onnx",
#     "onnxruntime",
#     "pyarrow",
#     "soundfile",
#     "soxr",
#     "whisper-normalizer",
# ]
# ///
import argparse
import collections
import ctypes
import functools
import hashlib
import importlib.util
import json
import math
import os
import platform
import random
import re
import shlex
import statistics
import sys
import time
import unicodedata
import zipfile
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE = Path.home() / ".cache" / "hadith-tts"
os.environ["HF_HOME"] = str(CACHE / "huggingface")

import jiwer
import numpy as np
import onnx
import onnxruntime as ort
import pyarrow.parquet as pq
import soxr
from huggingface_hub import hf_hub_download
from whisper_normalizer.english import EnglishTextNormalizer

import clips as T7
import synth
from hadith_tts import frontend, hadith

WHISPER = ("Systran/faster-whisper-large-v3", "edaa852ec7e145841d8ffdb056a99866b5f0a478")
TINY_VOCA = ("n4ze3m/tiny-voca", "5fe06641d0afecb3c04bc9faca2cf64d9b2b1600")
TINY_VOCA_DATA = ("n4ze3m/tiny-voca", "63b6b89622e984d7c7a0799ca4b4c443dd5f48b2")
CLARTTS = ("MBZUAI/ClArTTS", "2f6e820abba8b5168b346c43479a324d8d37e35a")
ONNX_SHA256 = "fe6d918791a15b82e37465981d7f27a070e46b46635e5a3482fc8dff87a1ae46"
TINY_VOCA_AR = ("abdullah/tiny-voca-ar-v2", "62f2ce7f8336c34e6dcee4f80c349552a003f9a7")
AR_VOICES = ("7001", "7003")
HADITH_SEED, HADITH_PER_BOOK, HADITH_PARTS = 12, 34, 859
HADITH_SHA256 = "45999424c17948717631934af3cb909f12cd3778d72431a34f23470a4c83b028"
AR_WHEEL_SHA256 = "4222f30451892ce8efa9952aa95c3d6f37f8b2488cdb16656f45733d13239690"
AR_ONNX_SHA256 = "3f065f5ed0d2f7b932dea86dba3de111ad5b1d24b29b3ab34b138fa9c72d6d89"
AR_OPTIMIZED_SHA256 = "d4fef7050cdfc63969cae340a7d139652d51b1bcf2bc4973cc66f7076f82fe44"

norm_en = EnglishTextNormalizer()


def norm_ar(text):
    out = []
    for c in unicodedata.normalize("NFC", text):
        kind = unicodedata.category(c)
        if kind in ("Mn", "Cf") or c == "ـ":
            continue
        out.append(" " if kind[0] in "PS" else c)
    return " ".join("".join(out).split())


assert norm_ar("بِسْمِ اللَّـهِ، أَ") == "بسم الله أ"

NORM = {"ar": norm_ar, "en": norm_en}


def fetch(repo, name, **kw):
    return hf_hub_download(repo[0], name, revision=repo[1], **kw)


def synthesize(model, rows, voice, ends=None):
    ort.set_seed(0)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = synth.open_model(model, options) if ends else ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])

    def run(row):
        if ends:
            lift, stretch, tail = ends
            return synth.room(synth.shaped(session, row["tokens"], row["stress"], 1.0, 0.0, lift, stretch, voice)[0], tail)
        one = np.array([1.0], np.float32)
        audio, durations = session.run(["audio", "durations"], {
            "tokens": np.array([row["tokens"]], np.int64),
            "stress": np.array([row["stress"]], np.int64),
            "voice": np.array([voice], np.int64),
            "speed": one,
            "pitch_shift": one * 0,
            "pitch_range": one,
        })
        assert audio.shape[1] == durations.sum() * 256, "the audio length is not the sum of the durations times 256"
        return audio[0]

    def speak(row):
        audios = [run(part) for part in row.get("parts") or [row]]
        scale = min(1.0, 0.99 / max(max(np.abs(a).max() for a in audios), 1e-9))
        return [a * scale for a in audios]

    speak(rows[0])
    timed = rows[:50]
    factors = []
    for _ in range(3):
        start = time.perf_counter()
        seconds = sum(len(a) for row in timed for a in speak(row)) / 24000
        factors.append(seconds / (time.perf_counter() - start))
    return [[(a, 24000) for a in speak(row)] for row in rows], statistics.median(factors)


def model_size(path):
    weights = onnx.load(path).graph.initializer
    return sum(math.prod(w.dims) for w in weights), os.path.getsize(path) / 1e6


def load_whisper(device):
    if device == "cuda":
        import nvidia.cublas.lib
        import nvidia.cudnn.lib

        for package, names in (
            (nvidia.cublas.lib, ["libcublas.so.12"]),
            (nvidia.cudnn.lib, ["libcudnn_ops.so.9", "libcudnn_cnn.so.9"]),
        ):
            for name in names:
                ctypes.CDLL(os.path.join(list(package.__path__)[0], name), mode=ctypes.RTLD_GLOBAL)
    from faster_whisper import WhisperModel

    for name in ("config.json", "model.bin", "preprocessor_config.json", "tokenizer.json", "vocabulary.json"):
        path = fetch(WHISPER, name)
    return WhisperModel(os.path.dirname(path), device=device, compute_type="float16" if device == "cuda" else "int8", cpu_threads=2)


def transcribe(whisper, clips, lang, keys):
    store = CACHE / "hyps.jsonl"
    done = {}
    if store.exists():
        for line in store.read_text().splitlines():
            try:
                done.update(json.loads(line))
            except json.JSONDecodeError:
                pass
    for n, ((audio, rate), key) in enumerate(zip(clips, keys), 1):
        if key in done:
            continue
        segments, _ = whisper().transcribe(
            soxr.resample(audio.astype(np.float32), rate, 16000),
            language=lang,
            beam_size=5,
            temperature=0.0,
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        done[key] = " ".join(s.text.strip() for s in segments)
        with store.open("a") as f:
            f.write("\n" + json.dumps({key: done[key]}, ensure_ascii=False))
        if n % 100 == 0:
            print(f"  {n}/{len(clips)}", file=sys.stderr)
    return [done[key] for key in keys]


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def clartts():
    table = pq.read_table(fetch(CLARTTS, "data/test-00000-of-00001.parquet", repo_type="dataset"))
    rows = table.to_pylist()
    return rows, [(np.array(r["audio"], np.float32), r["sampling_rate"]) for r in rows]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def front_row(text, most=10):
    parts = frontend.cut(text, most=most)
    return {
        "text": text,
        "parts": [{"tokens": list(p.sounds.ids), "stress": [0] * len(p.sounds.ids)} for p in parts],
        "gaps": frontend.silences(parts)[:-1],
        "problems": [problem for p in parts for problem in p.sounds.problems],
    }


def join(audios, gaps):
    pieces = [audios[0]]
    for audio, samples in zip(audios[1:], gaps, strict=True):
        pieces += [np.zeros(samples, np.float32), audio]
    return np.concatenate(pieces)


assert len(join([np.ones(256), np.ones(512)], [100])) == 868


SAYING = re.compile("[وف]?(قال|قالت|قالا|قالوا|يقول|تقول)")
PASSED_ON = re.compile("[وف]?(حدثنا|حدثني|حدثناه|حدثنيه|حدثتنا|حدثتني|أخبرنا|أخبرني|أخبرتنا|أخبرتني|أنبأنا|أنبأني|سمعت|سمعنا|قرأت)")


def chain_length(words):
    for i, word in enumerate(words):
        if word == "أن" and words[i + 1:i + 2] in (["رسول"], ["النبي"], ["نبي"]):
            return i
        if SAYING.fullmatch(word) and not any(PASSED_ON.fullmatch(other) for other in words[i + 1:i + 5]):
            return i + 1
    return None


assert chain_length("حدثنا أ قال حدثنا ب عن ج قال قال رسول الله".split()) == 8
assert chain_length("عن ج أن رسول الله نهى".split()) == 2
assert chain_length("حدثنا أ عن ب مثله".split()) is None


def split_errors(out, cut):
    sides = [[0, 0], [0, 0]]
    for chunk in out.alignments[0]:
        if chunk.type == "insert":
            sides[chunk.ref_start_idx >= cut][0] += chunk.hyp_end_idx - chunk.hyp_start_idx
            continue
        for i in range(chunk.ref_start_idx, chunk.ref_end_idx):
            sides[i >= cut][0] += chunk.type != "equal"
            sides[i >= cut][1] += 1
    return sides


assert split_errors(jiwer.process_words("a b c", "a x c d"), 1) == [[0, 1], [2, 2]]


def spoken_words(text):
    tokens = frontend.tokens_of(text)
    words = (norm_ar(tokens[i][2]).replace("\u06e5", "").replace("\ufffd", "") for i in frontend.phonemize(text).tokens if tokens[i][0] == "word")
    return [word for word in words if word]


def hadith_rows():
    books = collections.defaultdict(list)
    for book, number, text in hadith.rows():
        books[book].append((book, number, text))
    pick = random.Random(HADITH_SEED)
    chosen = [row for found in books.values() for row in pick.sample(found, HADITH_PER_BOOK)]
    digest = hashlib.sha256("\n".join(f"{b}\t{n}\t{t}" for b, n, t in chosen).encode()).hexdigest()
    if digest != HADITH_SHA256:
        sys.exit(f"FAIL: the hadith test set has SHA-256 {digest}, the pin is {HADITH_SHA256}")
    rows = []
    for book, number, text in chosen:
        words = spoken_words(text)
        rows.append({**front_row(text), "book": book, "number": number, "ref": " ".join(words), "cut": chain_length(words)})
    parts = sum(len(row["parts"]) for row in rows)
    if parts != HADITH_PARTS:
        sys.exit(f"FAIL: cut() gives {parts} parts for the hadith test set, the pin is {HADITH_PARTS}")
    return rows


def chain_table(label, rows, refs, heard_texts):
    totals = {key: [[0, 0], [0, 0]] for key in ("Words", "Characters")}
    found = [(row, ref, heard) for row, ref, heard in zip(rows, refs, heard_texts) if row["cut"] is not None]
    for row, ref, heard in found:
        chain = " ".join(ref.split()[:row["cut"]])
        for key, out, cut in (("Words", jiwer.process_words(ref, heard), row["cut"]),
                              ("Characters", jiwer.process_characters(ref, heard), len(chain) + 1)):
            for total, side in zip(totals[key], split_errors(out, cut)):
                total[0] += side[0]
                total[1] += side[1]
    words, chars = totals["Words"], totals["Characters"]
    return [
        "",
        f"## Chain and body: {label}",
        "",
        f"Hadith with a chain boundary: {len(found)} of {len(rows)}. The others are not in this table.",
        "About 20 of the 197 boundaries of the full set look wrong (judged by the words beside them, not by a reader of Arabic).",
        "",
        "| Part | Words | WER | CER |",
        "| ---- | ----: | --: | --: |",
        *(f"| {name} | {words[i][1]} | {words[i][0] / words[i][1]:.2%} | {chars[i][0] / chars[i][1]:.2%} |" for i, name in enumerate(("Chain", "Body"))),
    ]


def boundary_list(rows):
    lines = ["book\tnumber\tchain words\tend of the chain\tstart of the body"]
    for row in rows:
        words, cut = row["ref"].split(), row["cut"]
        sides = ["", " ".join(words[:8])] if cut is None else [" ".join(words[:cut][-6:]), " ".join(words[cut:cut + 6])]
        lines.append("\t".join([row["book"], str(row["number"]), "none" if cut is None else str(cut), *sides]))
    return "\n".join(lines) + "\n"


def baseline_jobs():
    model = fetch(TINY_VOCA, "onnx/model.onnx")
    assert sha256(model) == ONNX_SHA256
    sentences = jsonl(fetch(TINY_VOCA_DATA, "annotations/v4/test.jsonl", repo_type="dataset"))
    for voice, speaker in enumerate(("F2", "M2")):
        rows = [r for r in sentences if r["speaker"] == speaker]
        yield f"tiny-voca English, {speaker}", "en", rows, model, voice
    yield "ClArTTS test recordings", "ar", None, None, None


def arabic_frontend():
    wheel = fetch(TINY_VOCA_AR, "code/tiny_voca_ar-0.2.1-py3-none-any.whl")
    assert sha256(wheel) == AR_WHEEL_SHA256
    with zipfile.ZipFile(wheel) as archive:
        source = archive.extract("tiny_voca/text.py", CACHE / "tiny-voca-ar" / TINY_VOCA_AR[1])
    spec = importlib.util.spec_from_file_location("tiny_voca_ar_text", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def arabic_rows():
    frontend = arabic_frontend()
    rows, refused = [], []
    for n, row in enumerate(clartts()[0]):
        text = row["text"].rstrip()
        phones = frontend.phonemize(text if text.endswith((".", "?", "!", "\u061f", "\u2026")) else text + ".")
        reasons = (["needs_tashkeel"] if frontend.needs_tashkeel(text) else []) + [f"skips {word}" for word in phones.unknown]
        if reasons:
            refused.append(f"- clip {n}: {', '.join(reasons)}: {text}")
        rows.append({"text": row["text"], "symbols": list(phones.symbols), "tokens": list(phones.ids), "stress": list(phones.stress)})
    model = fetch(TINY_VOCA_AR, "onnx/model.onnx")
    assert sha256(model) == AR_ONNX_SHA256
    return model, rows, refused


def arabic_jobs():
    model, rows, refused = arabic_rows()
    optimized = fetch(TINY_VOCA_AR, "onnx/model-optimized.onnx")
    assert sha256(optimized) == AR_OPTIMIZED_SHA256
    notes = [
        f"- Model and front end: `{TINY_VOCA_AR[0]}`, tag v0.2.1 at `{TINY_VOCA_AR[1][:8]}`, `onnx/model.onnx`, loaded at run time.",
        "- Speed of `onnx/model-optimized.onnx` (the same audio), one thread: "
        + ", ".join(f"{voice} {synthesize(optimized, rows[:50], n)[1]:.1f}x" for n, voice in enumerate(AR_VOICES)) + ".",
        f"- Texts that the front end refuses or reads only in part: {len(refused) or 'none'} of {len(rows)}.",
        *refused,
    ]
    return [(f"tiny-voca-ar, {voice}", "ar", rows, model, n) for n, voice in enumerate(AR_VOICES)], notes


def main():
    parser = argparse.ArgumentParser(description="Word error rate, one-thread speed and model size. No arguments: the baselines.")
    parser.add_argument("--onnx", help="model to measure on the ClArTTS test texts, with the tiny-voca ONNX inputs")
    parser.add_argument("--name", help="row name and results file name for --onnx")
    parser.add_argument("--hadith", action="store_true", help="measure --onnx on the pinned hadith test set, not on ClArTTS")
    parser.add_argument("--arabic-baseline", action="store_true", help="measure tiny-voca-ar, both voices, on the ClArTTS test texts")
    parser.add_argument("--quick", action="store_true", help="first 50 texts of --onnx: a quick look, not a reported number")
    parser.add_argument("--clips", action="append", default=[], metavar="NAME=FOLDER",
                        help="measure wav files with the names of the ClArTTS test clips, for example a denoised copy")
    parser.add_argument("--split", default="test", choices=("test", "validation"),
                        help="ClArTTS clips for --onnx and --clips; choose a model state on validation, report it on test")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"), help="for Whisper only")
    parser.add_argument("--speed", action="store_true", help="only the one-thread speed and the size of --onnx; needs a quiet computer")
    parser.add_argument("--ends", type=float, nargs=3, metavar=("LIFT", "STRETCH", "TAIL"),
                        help="--onnx with the stop processing of synth.py: --lift-ends, --stretch-ends and --tail (synth.py now: 8 1 44)")
    parser.add_argument("--lead", type=int, default=0, metavar="MS",
                        help="silence in milliseconds before each clip or part that the recogniser reads; the released values use 0")
    parser.add_argument("--voice", type=int, default=0, help="the number of the voice in --onnx (default 0)")
    args = parser.parse_args()
    if args.voice and not args.onnx:
        parser.error("--voice goes with --onnx")
    if (args.hadith or args.quick) and not args.onnx:
        parser.error("--hadith and --quick need --onnx")

    if args.split != "test" and (args.hadith or args.quick or not (args.onnx or args.clips)):
        parser.error("--split validation goes with --onnx or --clips, without --hadith and --quick")
    if args.clips and (args.onnx or args.arabic_baseline):
        parser.error("--clips runs alone")
    if args.lead < 0:
        parser.error("--lead must be 0 or more")

    if args.speed:
        if not args.onnx:
            parser.error("--speed needs --onnx")
        speed = synthesize(args.onnx, [front_row(r["text"]) for r in clartts()[0][:50]], args.voice)[1]
        params, megabytes = model_size(args.onnx)
        print(f"{speed:.1f}x real time on one CPU thread, {params:,} parameters, {megabytes:.1f} MB, load average {os.getloadavg()[0]:.1f}")
        return

    notes = []
    if args.arabic_baseline:
        name, (jobs, notes) = "arabic-baseline", arabic_jobs()
    elif args.onnx:
        name = (args.name or Path(args.onnx).stem) + (f"-voice{args.voice}" if args.voice else "") + ("-hadith" if args.hadith else "") + ("-quick" if args.quick else "") + ("-validation" if args.split != "test" else "")
        if args.hadith:
            forms = [(name, hadith_rows())]
        else:
            texts = [r["text"] for r in (clartts()[0] if args.split == "test" else T7.rows(split=args.split))]
            forms = [(name, [front_row(t, most=0) for t in texts]), (f"{name}, as in real use", [front_row(t) for t in texts])]
        forms = [(label, rows[:50] if args.quick else rows) for label, rows in forms]
        jobs = [(label, "ar", rows, args.onnx, args.voice) for label, rows in forms]
        notes = [f"- **Quick look, not a reported number:** only the first {len(forms[0][1])} texts."] if args.quick else []
        if not args.hadith:
            notes.append(f"- `{name}`: `cut(most=0)`, no added comma. `{name}, as in real use`: the default `cut()`.")
        notes += [
            f"- {label}: each part of `hadith_tts.frontend.cut()` is one model call and the recogniser reads it alone. "
            f"Texts in more than one part: {sum(len(r['parts']) > 1 for r in rows)}, with a front end problem: {sum(bool(r['problems']) for r in rows)}, of {len(rows)}."
            for label, rows in forms
        ]
    elif args.clips:
        name = args.name or "clips"
        jobs = [(label, "ar", T7.rows(split=args.split), None, folder) for label, folder in T7.sources(args.clips)]
        notes = [f"- The {len(T7.rows(split=args.split))} ClArTTS {args.split} clips that the data step accepted, at 24 kHz: {', '.join(f'`{label}`' for label, _ in T7.sources(args.clips))}."]
    else:
        name, jobs = "baseline", list(baseline_jobs())
    if args.ends:
        if not args.onnx:
            parser.error("--ends goes with --onnx")
        name += "-ends-" + "-".join(f"{value:g}" for value in args.ends)
        notes.append("- `--ends {:g} {:g} {:g}`: the stop processing of `synth.py`: lift {:g} dB, last sound before a stop {:g} times longer, tail {:g} dB "
                     "(the gain of the decay response; 0: none). The tail is added to each part alone. The released values use none.".format(*args.ends, *args.ends))
    if args.lead:
        name += f"-lead{args.lead}"
        notes.append(f"- `--lead {args.lead}`: {args.lead} ms of silence before each clip or part that the recogniser reads. The released values use 0 ms.")

    runs = []
    for label, lang, rows, model, voice in jobs:
        print(label, file=sys.stderr)
        if model:
            clips, speed = synthesize(model, rows, voice, args.ends)
            params, megabytes = model_size(model)
            size = (f"{speed:.1f}x", f"{params:,}", f"{megabytes:.1f}")
        else:
            if rows:
                clips = [[(T7.read(voice, row), T7.RATE)] for row in rows]
            else:
                rows, found = clartts()
                clips = [[clip] for clip in found]
            size = ("-", "-", "-")
        source = sha256(model) if model else CLARTTS[1]
        if args.clips:
            source, voice = [hashlib.sha256(parts[0][0].tobytes()).hexdigest() for parts in clips], 0
        keys = [
            [
                hashlib.sha256(json.dumps([WHISPER[1], lang, source[n] if args.clips else source, voice, n, *tail] + ([args.lead] if args.lead else []) + (["ends", *args.ends] if args.ends else [])).encode()).hexdigest()
                for tail in ([(part["tokens"], k, args.device) for k, part in enumerate(r["parts"])] if "parts" in r else [(r.get("tokens"),)])
            ]
            for n, r in enumerate(rows)
        ]
        runs.append((label, lang, rows, clips, size, keys))

    whisper = functools.cache(lambda: load_whisper(args.device))
    lines = [
        "| Run | Clips | Audio | Words | WER | CER | Speed, 1 thread | Parameters | MB |",
        "| --- | ----: | ----: | ----: | --: | --: | --------------: | ---------: | -: |",
    ]
    details, confusions, chains = [], [], []
    for label, lang, rows, clips, size, keys in runs:
        print(f"Whisper: {label}", file=sys.stderr)
        heard = iter(transcribe(whisper, [(np.concatenate([np.zeros(rate * args.lead // 1000, np.float32), audio]), rate) for parts in clips for audio, rate in parts],
                                lang, [key for parts in keys for key in parts]))
        hyps = [" ".join(next(heard) for _ in parts) for parts in clips]
        refs = [r.get("ref") or NORM[lang](r["text"]) for r in rows]
        normed = [NORM[lang](unicodedata.normalize("NFKC", h) if args.hadith else h) for h in hyps]
        if args.hadith:
            refs, normed = ([text.replace("\u0649", "\u064a") for text in side] for side in (refs, normed))
            chains += chain_table(label, rows, refs, normed)
        words_out = jiwer.process_words(refs, normed)
        cer = jiwer.cer(refs, normed)
        joined = [(join([a for a, _ in parts], row.get("gaps", [])), parts[0][1]) for row, parts in zip(rows, clips)]
        minutes = sum(len(a) / rate for a, rate in joined) / 60
        words = sum(len(r.split()) for r in refs)
        lines.append(f"| {label} | {len(clips)} | {minutes:.1f} min | {words} | {words_out.wer:.2%} | {cer:.2%} | " + " | ".join(size) + " |")
        for n, (row, hyp, ref, out) in enumerate(zip(rows, hyps, refs, normed)):
            w, c = jiwer.process_words(ref, out), jiwer.process_characters(ref, out)
            details.append({
                "run": label,
                "clip": n,
                **({"ref": row["text"], "hyp": hyp} if lang == "ar" else {}),
                **({k: row[k] for k in ("book", "number", "cut")} if args.hadith else {}),
                "words": w.hits + w.substitutions + w.deletions,
                "word_errors": {"sub": w.substitutions, "del": w.deletions, "ins": w.insertions},
                "chars": c.hits + c.substitutions + c.deletions,
                "char_errors": {"sub": c.substitutions, "del": c.deletions, "ins": c.insertions},
            })
        if lang == "ar" and not args.hadith:
            pairs = collections.Counter()
            for chunks, said, heard in zip(words_out.alignments, words_out.references, words_out.hypotheses):
                for chunk in chunks:
                    if chunk.type == "substitute":
                        pairs.update(zip(said[chunk.ref_start_idx:chunk.ref_end_idx], heard[chunk.hyp_start_idx:chunk.hyp_end_idx]))
            confusions += [
                "",
                f"## Most frequent wrong word pairs: {label}",
                "",
                f"Substitutions: {words_out.substitutions}. Deletions: {words_out.deletions}. Insertions: {words_out.insertions}. Different pairs: {len(pairs)}.",
                "",
                "| Reference | Whisper | Count |",
                "| --------: | ------: | ----: |",
                *(f"| {said} | {heard} | {count} |" for (said, heard), count in pairs.most_common(30)),
            ]

    cpu = next(l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name"))
    packages = ", ".join(f"{p} {version(p)}" for p in ("faster-whisper", "ctranslate2", "onnxruntime", "jiwer", "whisper-normalizer"))
    report = "\n".join([
        f"# {name}",
        "",
        *lines,
        "",
        f"- Date: {time.strftime('%Y-%m-%d')}. Command: `{shlex.join(['uv', 'run', 'eval.py', *sys.argv[1:]])}`.",
        f"- WER and CER: corpus level (all errors / all reference words or characters; CER counts spaces). Whisper `{WHISPER[0]}` at `{WHISPER[1][:8]}`, on {args.device}, beam 5, temperature 0.",
        "- Arabic text rule: NFC, remove all combining marks (vowels, shadda, sukun, dagger alef), tatweel and format marks, punctuation to space. Letters do not change.",
        "- English text rule: Whisper `EnglishTextNormalizer`.",
        *(["- Hadith set: alef maqsura counts as ya on both sides, because the source often writes a final ya without dots."] if args.hadith else []),
        f"- Speed: seconds of audio / seconds of ONNX synthesis, one thread, median of 3 passes over the first 50 clips. No phonemizer time. CPU: {cpu}. Load average: {os.getloadavg()[0]:.1f}.",
        "- MB: size of the ONNX file, 1 MB = 1,000,000 bytes.",
        f"- Versions: Python {platform.python_version()}, {packages}.",
        *notes,
        *chains,
        *confusions,
        "",
    ])
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / f"{name}.md").write_text(report)
    if args.hadith and not args.quick:
        (out / "hadith-test.tsv").write_text(boundary_list(rows))
    (out / f"{name}-clips.jsonl").write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in details))
    if args.hadith:
        (out / f"{name}-counts.jsonl").write_text("".join(
            json.dumps({k: v for k, v in d.items() if k not in ("ref", "hyp")} | {"parts": len(rows[d["clip"]]["parts"])}) + "\n" for d in details))
    print(report)


if __name__ == "__main__":
    main()
