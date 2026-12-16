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
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import soundfile

PILOT = Path.home() / ".cache" / "hadith-tts" / "pilot"
TEXTS = PILOT / "texts.jsonl"
ROOT = Path(__file__).resolve().parent
VOICE_DESCRIPTION = ("An adult male narrator with a warm, low voice. He reads classical Arabic prose calmly but with feeling, "
                     "with clear diction and a steady, unhurried pace.")
VOICE_SEED = 3
VOICE_TEXT = "قَالَ أَهْلُ الْعِلْمِ إِنَّ الصَّبْرَ مِفْتَاحُ الْفَرَجِ وَإِنَّ مَعَ الْعُسْرِ يُسْرًا فَلَا تَيْأَسْ مِنْ رَحْمَةِ اللَّهِ."
VOICE_TEXT_B = ("كَانَ الشَّيْخُ يَجْلِسُ فِي ظِلِّ الشَّجَرَةِ كُلَّ صَبَاحٍ، يَقْرَأُ كِتَابًا قَدِيمًا "
                "وَيَحْكِي لِتَلَامِيذِهِ عَنِ الْبِحَارِ وَالْمُدُنِ الْبَعِيدَةِ.")
CANDIDATES = ("voxcpm2", "silma", "chatterbox")
CARRIER, NAME_CARRIER = "قَالَ {} أَمْسِ.", "حَدَّثَنَا {} قَالَ."
NOT_NAMES = ("حدث", "أخبر")
GROUPS = (
    ("كَتَبَ", "كُتِبَ", "كُتُبٌ", "كَتَّبَ"), ("عَلِمَ", "عُلِمَ", "عَلَّمَ", "عِلْمٌ", "عَلَمٌ"), ("دَرَسَ", "دُرِسَ", "دَرَّسَ", "دَرْسٌ"),
    ("مَلِكٌ", "مُلْكٌ", "مَلَكَ"), ("قَدِمَ", "قَدَّمَ", "قَدَمٌ", "قِدَمٌ"), ("شَعَرَ", "شَعْرٌ", "شِعْرٌ"), ("حَمَلَ", "حُمِلَ", "حِمْلٌ", "حَمَّلَ"),
    ("فَهِمَ", "فُهِمَ", "فَهَّمَ", "فَهْمٌ"), ("سَلِمَ", "سَلَّمَ", "سُلَّمٌ", "سِلْمٌ"), ("خَلَقَ", "خُلِقَ", "خُلُقٌ", "خَلْقٌ"),
    ("عَقَدَ", "عَقْدٌ", "عِقْدٌ"), ("نَصَرَ", "نُصِرَ", "نَصْرٌ"), ("كَسَرَ", "كُسِرَ", "كَسَّرَ", "كَسْرٌ"), ("رَجُلٌ", "رِجْلٌ"),
    ("حُبٌّ", "حَبٌّ"), ("جَدٌّ", "جِدٌّ"), ("بَرٌّ", "بِرٌّ", "بُرٌّ"), ("مُعَلِّمٌ", "مُعَلَّمٌ"), ("مُدَرِّسٌ", "مُدَرَّسٌ"),
    ("مُرْسِلٌ", "مُرْسَلٌ"), ("يَكْتُبُ", "يُكْتَبُ"), ("يَعْلَمُ", "يُعْلَمُ", "يُعَلِّمُ"), ("ذَهَبَ", "ذَهَبٌ"),
    ("حَسَنٌ", "حُسْنٌ", "حَسَّنَ"), ("قَبْلَ", "قَبِلَ", "قَبَّلَ"), ("بَعْدَ", "بُعْدٌ", "بَعُدَ"), ("عَدَدٌ", "عَدَّدَ"),
    ("ظَهَرَ", "ظَهْرٌ", "ظُهْرٌ"), ("صَدَقَ", "صِدْقٌ", "صَدَّقَ"), ("نَظَرَ", "نَظَرٌ", "نَظَّرَ", "نُظِرَ"),
)
NAMES, PARTS = 50, 30
SILMA_SPEED = 1 / 1.3
SILMA_MATCHED = {"h3": SILMA_SPEED * 60 / 81, "name": SILMA_SPEED * 51 / 74, "part": SILMA_SPEED}
MAIN_RUNS = ("voxcpm2", "silma", "silma-default", "chatterbox")
MAIN_PAIRS = ("silma:voxcpm2", "chatterbox:voxcpm2", "hadith-tts-0.1.2:voxcpm2")
MODEL = "hadith-tts-0.1.2"


def bare(word):
    return "".join(c for c in word if not "ً" <= c <= "ْ" and c != "ٰ")


def part_text(part):
    words = ["،" if sounds == (",",) else "." if sounds == (".",) else text for text, sounds in part.words]
    return " ".join(w for w in words if w).replace(" ،", "،").replace(" .", ".")


def texts():
    import eval as E
    from hadith_tts import frontend

    rows = [{"id": f"h{g:02d}-{w}", "kind": "h3", "text": CARRIER.format(word), "rivals": [CARRIER.format(o) for o in group if o != word]}
            for g, group in enumerate(GROUPS) for w, word in enumerate(group)]
    table = list(csv.DictReader((ROOT / "results" / "rare-names.tsv").open(encoding="utf-8"), delimiter="\t"))
    counts = collections.Counter(word for _, _, text in E.hadith.rows() for word in E.norm_ar(text).split())
    names = [row for row in table if row["in the training text"] == "no"
             and not any(stop in row["word"] for stop in NOT_NAMES)
             and not (row["word"][:1] in ("و", "ف") and counts[row["word"][1:]] > counts[row["word"]])]
    names.sort(key=lambda row: -int(row["uses in chains"]))
    rows += [{"id": f"n{k:02d}", "kind": "name", "text": NAME_CARRIER.format(row["most frequent form"]), "word": row["word"]}
             for k, row in enumerate(names[:NAMES])]
    parts = [part_text(part) for row in E.hadith_rows() for part in frontend.cut(row["text"])]
    rows += [{"id": f"p{k:02d}", "kind": "part", "text": text} for k, text in enumerate([p for p in parts if len(p.split()) >= 6][:PARTS])]
    PILOT.mkdir(parents=True, exist_ok=True)
    TEXTS.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(f"{TEXTS}: {sum(r['kind'] == 'h3' for r in rows)} H3, {sum(r['kind'] == 'name' for r in rows)} names, {sum(r['kind'] == 'part' for r in rows)} parts")


def voice_text(voice):
    return VOICE_TEXT_B if voice.startswith("voice-b") else VOICE_TEXT


def design(seeds, second):
    import torch
    from voxcpm import VoxCPM

    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False)
    for seed in seeds:
        torch.manual_seed(seed)
        audio = model.generate(text=f"({VOICE_DESCRIPTION}){VOICE_TEXT_B if second else VOICE_TEXT}", cfg_value=2.0, inference_timesteps=10)
        name = PILOT / (f"voice-b-{seed}.wav" if second else "voice.wav" if seeds == [VOICE_SEED] else f"voice-{seed}.wav")
        soundfile.write(name, audio, model.tts_model.sample_rate)
        print(f"{name}: {len(audio) / model.tts_model.sample_rate:.1f} s")


def speaker(candidate, voice, seed, matched):
    import torch

    if not torch.cuda.is_available():
        sys.exit("FAIL: no CUDA device: this torch cannot use the GPU, so the speed and memory are not of the GPU")
    voice, text = str(PILOT / f"{voice}.wav"), voice_text(voice)
    if candidate == "voxcpm2":
        from voxcpm import VoxCPM

        model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False)
        return model.tts_model.sample_rate, lambda line, kind: model.generate(
            text=line, prompt_wav_path=voice, prompt_text=text, reference_wav_path=voice, cfg_value=2.0, inference_timesteps=10)
    if candidate == "silma":
        from silma_tts.api import SilmaTTS

        model = SilmaTTS()

        def run(line, kind):
            speed = SILMA_MATCHED[kind] if matched else SILMA_SPEED
            audio, rate, _ = model.infer(ref_file=voice, ref_text=text, gen_text=line, seed=seed, speed=speed)
            run.rate = rate
            return audio
        return None, run
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS

    model = ChatterboxMultilingualTTS.from_pretrained(device="cuda", t3_model="v3")
    return model.sr, lambda line, kind: model.generate(line, language_id="ar", audio_prompt_path=voice)[0].cpu().numpy()


def make(candidate, voice, seed, kinds, tag):
    import torch

    rows = [row for row in map(json.loads, TEXTS.read_text(encoding="utf-8").splitlines()) if row["kind"] in kinds]
    out = PILOT / (f"{candidate}-{tag}" if tag else candidate)
    out.mkdir(parents=True, exist_ok=True)
    rate, run = speaker(candidate, voice, seed, bool(tag))
    log = json.loads((out / "log.json").read_text())["rows"] if (out / "log.json").exists() else []
    done = {r["id"] for r in log}
    for n, row in enumerate(rows, 1):
        if row["id"] in done:
            continue
        torch.manual_seed(seed)
        start = time.perf_counter()
        audio = np.asarray(run(row["text"], row["kind"]), np.float32).squeeze()
        seconds = time.perf_counter() - start
        found = rate or run.rate
        soundfile.write(out / f"{row['id']}.wav", audio, found)
        log.append({"id": row["id"], "seconds": seconds, "audio": len(audio) / found})
        if n % 20 == 0:
            print(f"  {n}/{len(rows)}", flush=True)
    peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    (out / "log.json").write_text(json.dumps({"peak_gb": peak, "voice": voice, "seed": seed, "rows": log}))
    print(f"{out.name}: {len(rows)} files, real-time factor {sum(r['seconds'] for r in log) / sum(r['audio'] for r in log):.2f}, GPU peak {peak:.1f} GB")


def resampled(audio, rate, to):
    import soxr

    return soxr.resample(audio.astype(np.float64), rate, to) if rate != to else audio.astype(np.float64)


def pitch(audio):
    import librosa

    f0, voiced, _ = librosa.pyin(audio.astype(np.float32), fmin=70, fmax=400, sr=16000, frame_length=1024)
    kept = voiced & np.isfinite(f0)
    if kept.sum() <= 20:
        return None
    tones = 12 * np.log2(f0[kept] / 100)
    where = np.flatnonzero(kept) / len(f0)
    middle = float(np.median(tones))
    far = np.abs(tones - middle) > 6
    upper, lower = np.percentile(tones, [75, 25])
    return {"std": float(tones.std()), "robust": float((upper - lower) / 1.349), "median": middle, "voiced": int(kept.sum()),
            "far": int(far.sum()), "first": int((far & (where < 0.2)).sum()), "last": int((far & (where >= 0.8)).sum())}


def pitch_summary(found):
    found = [f for f in found if f]
    far = sum(f["far"] for f in found)
    return {"spread": float(np.mean([f["std"] for f in found])), "robust": float(np.mean([f["robust"] for f in found])),
            "between": float(np.std([f["median"] for f in found])), "hertz": float(100 * 2 ** (np.median([f["median"] for f in found]) / 12)),
            "far": far / sum(f["voiced"] for f in found), "normal": float(np.mean([math.erfc(6 / f["robust"] / math.sqrt(2)) for f in found])),
            "far first": far and sum(f["first"] for f in found) / far,
            "far last": far and sum(f["last"] for f in found) / far}


def paired(details, a, b, kinds):
    left = {d["id"]: d for d in details if d["run"] == a and d["kind"] in kinds}
    right = {d["id"]: d for d in details if d["run"] == b and d["kind"] in kinds}
    ids = sorted(left.keys() & right.keys())
    found = {}
    for unit, size in (("errors", "words"), ("char errors", "chars")):
        diff = np.array([left[i][unit] - right[i][unit] for i in ids], float)
        total = sum(left[i][size] for i in ids)
        found[unit] = (100 * diff.sum() / total, 196 * diff.std(ddof=1) * np.sqrt(len(ids)) / total, int(sum(left[i][unit] for i in ids)),
                       int(sum(right[i][unit] for i in ids)), total)
    return found


assert abs(paired([{"run": r, "id": i, "kind": "name", "errors": e, "words": 3, "char errors": e, "chars": 9}
                   for r, i, e in (("a", 1, 1), ("a", 2, 1), ("b", 1, 0), ("b", 2, 0))], "a", "b", ("name",))["errors"][0] - 100 / 3) < 1e-9


def loudness(audio):
    frames = audio[:len(audio) // 320 * 320].reshape(-1, 320)
    power = (frames ** 2).mean(axis=1)
    active = power > power.max() * 1e-4
    return audio * 10 ** ((-23 - 10 * np.log10(power[active].mean() + 1e-12)) / 20)


def model_audio(rows, path):
    import importlib.util
    import inspect

    import onnxruntime as ort

    from hadith_tts.hadith import source

    spec = importlib.util.spec_from_file_location("pilot_synth", path)
    synth = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(synth)
    onnx = PILOT.parent / "release-0.1" / "hadith-tts-0.1.onnx"
    ort.set_seed(0)
    session = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    tail = {"tail": 44.0} if "tail" in inspect.signature(synth.speak).parameters else {}
    if not tail:
        sys.exit("FAIL: this synth.py has no tail: give the synth.py of version 0.1.2 or later")
    return {row["id"]: (synth.speak(session, source(row["text"]), lift=8.0, **tail)[0], synth.RATE) for row in rows}


def joined(symbols):
    from hadith_tts import phones

    sounds = [sound for sound in symbols if sound in phones.ARABIC_PHONES]
    return [sound for k, sound in enumerate(sounds) if k == 0 or sound != sounds[k - 1]]


assert joined(["<bos>", "k", "a", "t", "t", "a", "b", "a", "."]) == ["k", "a", "t", "a", "b", "a"]


def labels(symbols, vocabulary):
    import model

    found = [model.aligner_label(sound, vocabulary) for sound in joined(symbols)]
    return [label for k, label in enumerate(found) if k == 0 or label != found[k - 1]]


def shadda(probs, text, own, vocabulary, g2p):
    import align

    words, kept, decided = text.split(), 0, 0
    score = align.ctc_score(probs, own, vocabulary)
    for k, word in enumerate(words):
        if "ّ" in word:
            rival = g2p(" ".join(words[:k] + [word.replace("ّ", "")] + words[k + 1:]))
            if rival != own:
                decided += 1
                kept += score > align.ctc_score(probs, rival, vocabulary)
    return kept, decided


def errors(ref, hyp):
    import jiwer

    words, chars = jiwer.process_words(ref, hyp or "x"), jiwer.process_characters(ref, hyp or "x")
    return {"errors": words.substitutions + words.deletions + words.insertions, "words": len(ref.split()),
            "char errors": chars.substitutions + chars.deletions + chars.insertions, "chars": len(ref)}


def timed(whisper, clips, keys):
    import eval as E

    store = E.CACHE / "hyps-timed.jsonl"
    done = {}
    if store.exists():
        for line in store.read_text().splitlines():
            done.update(json.loads(line) if line.strip() else {})
    for (audio, rate), key in zip(clips, keys):
        if key not in done:
            segments, _ = whisper().transcribe(audio.astype(np.float32), language="ar", beam_size=5, temperature=0.0,
                                               condition_on_previous_text=False, without_timestamps=False)
            done[key] = " ".join(segment.text.strip() for segment in segments)
            with store.open("a") as f:
                f.write(json.dumps({key: done[key]}, ensure_ascii=False) + "\n")
    return [done[key] for key in keys]


def measure(device, synth, runs, pairs, kinds, out, limit, stamps, trim):
    import unicodedata

    import align
    import clips as T7
    import eval as E
    import librosa
    import quality as Q
    import vowels as V
    from hadith_tts.frontend import g2p

    rows = [json.loads(line) for line in TEXTS.read_text(encoding="utf-8").splitlines()]
    rows = [row for kind in kinds for row in [r for r in rows if r["kind"] == kind][:limit]]
    sets = {run: {row["id"]: soundfile.read(PILOT / run / f"{row['id']}.wav", dtype="float64") for row in rows} for run in runs}
    sets[MODEL] = model_audio(rows, synth)
    table, utmos, vocabulary = V.recogniser(), Q.utmos(), V.vocabulary()
    whisper = E.functools.cache(lambda: E.load_whisper(device))
    lead = 300
    details, report = [], []

    def heard(clips, keys):
        found = timed(whisper, clips, keys) if stamps else E.transcribe(whisper, clips, "ar", keys)
        return [E.norm_ar(unicodedata.normalize("NFKC", h)).replace("ى", "ي") for h in found]

    def tone(low):
        return pitch(librosa.effects.trim(low, top_db=40)[0] if trim else low)

    for name, audios in sets.items():
        found = {"H3 pass": 0, "H3 decided": 0, "shadda": [0, 0], "vowels": [], "UTMOS": [], "pitch": [], "words": 0, "seconds": 0.0,
                 "ms": collections.defaultdict(lambda: [0.0, 0])}
        clips, keys, done = [], [], []
        for row in rows:
            audio, rate = audios[row["id"]]
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            probs = table(resampled(audio, rate, 24000).astype(np.float32))
            symbols = g2p(row["text"])
            item = {"run": name, "id": row["id"], "kind": row["kind"], "ref": E.norm_ar(row["text"]).replace("ى", "ي")}
            if row["kind"] == "h3":
                own = align.ctc_score(probs, joined(symbols), vocabulary)
                rivals = [align.ctc_score(probs, joined(g2p(r)), vocabulary) for r in row["rivals"]
                          if labels(g2p(r), vocabulary) != labels(symbols, vocabulary)]
                if rivals:
                    found["H3 decided"] += 1
                    item["H3 pass"] = bool(own > max(rivals))
                    found["H3 pass"] += item["H3 pass"]
            kept, decided = shadda(probs, row["text"], symbols, vocabulary, g2p)
            item["shadda"] = [int(kept), decided]
            found["shadda"] = [found["shadda"][0] + kept, found["shadda"][1] + decided]
            found["vowels"] += [margin for margin, _ in V.heard(probs, symbols).values()]
            low = resampled(audio, rate, 16000)
            found["UTMOS"].append(utmos(np.clip(loudness(low), -1, 1))["UTMOS"])
            found["ms"][row["kind"]][0] += len(audio) / rate * 1000
            found["ms"][row["kind"]][1] += len(row["text"])
            if row["kind"] == "part":
                item["pitch"] = tone(low)
                found["pitch"].append(item["pitch"])
                found["words"] += len(E.norm_ar(row["text"]).split())
                found["seconds"] += len(librosa.effects.trim(low, top_db=40)[0]) / 16000
            clips.append((np.concatenate([np.zeros(16 * lead, np.float32), low.astype(np.float32)]), 16000))
            keys.append(E.hashlib.sha256(json.dumps(["pilot", name, row["id"], lead]).encode() + low.astype(np.float32).tobytes()).hexdigest())
            done.append(item)
        for item, hyp in zip(done, heard(clips, keys)):
            item |= {"hyp": hyp} | errors(item["ref"], hyp)
        details += done
        line = {"run": name}
        for kind in kinds:
            pick = [d for d in done if d["kind"] == kind]
            line[f"{kind} WER"] = sum(d["errors"] for d in pick) / sum(d["words"] for d in pick)
            line[f"{kind} CER"] = sum(d["char errors"] for d in pick) / sum(d["chars"] for d in pick)
            line[f"{kind} ms"] = found["ms"][kind][0] / found["ms"][kind][1]
        values = np.array(found["vowels"])
        line |= {"doubtful": float((values < V.DOUBTFUL).mean()), "UTMOS": float(np.mean(found["UTMOS"])),
                 "shadda": f"{found['shadda'][0]}/{found['shadda'][1]}", "rate": 60 * found["words"] / found["seconds"]}
        line |= pitch_summary(found["pitch"]) if found["pitch"] else {}
        if found["H3 decided"]:
            line["H3"] = f"{found['H3 pass']}/{found['H3 decided']}"
        log = PILOT / name / "log.json"
        if log.exists():
            saved = json.loads(log.read_text())
            line |= {"rtf": sum(r["seconds"] for r in saved["rows"]) / sum(r["audio"] for r in saved["rows"]), "gpu": saved["peak_gb"]}
        report.append(line)
        print(line, flush=True)
    reader = []
    for row, (wave, _, _) in zip(T7.rows()[:PARTS], Q.reader_clips(T7.rows()[:PARTS])):
        low = resampled(wave, 24000, 16000)
        reader.append((tone(low), len(E.norm_ar(row["text"]).split()), len(librosa.effects.trim(low, top_db=40)[0]) / 16000))
    report.append({"run": "ClArTTS reader, 30 test clips"} | pitch_summary([r[0] for r in reader])
                  | {"rate": 60 * sum(r[1] for r in reader) / sum(r[2] for r in reader)})
    voices = []
    for path in sorted(PILOT.glob("voice*.wav")):
        audio, rate = soundfile.read(path, dtype="float64")
        low = resampled(audio, rate, 16000)
        ref = E.norm_ar(voice_text(path.stem))
        hyp = E.norm_ar(unicodedata.normalize("NFKC", timed(whisper, [(np.concatenate([np.zeros(16 * lead, np.float32), low.astype(np.float32)]), 16000)],
                        [E.hashlib.sha256(json.dumps(["pilot voice", path.name]).encode() + low.astype(np.float32).tobytes()).hexdigest()])[0]))
        voices.append({"voice": path.stem, "seconds": len(audio) / rate, "UTMOS": utmos(np.clip(loudness(low), -1, 1))["UTMOS"],
                       "CER": errors(ref, hyp)["char errors"] / len(ref)} | pitch_summary([tone(low)]))
    comparisons = []
    for pair in pairs:
        a, b = pair.split(":")
        for group in [(kind,) for kind in kinds] + [tuple(kinds)]:
            comparisons.append({"pair": f"{a} minus {b}", "texts": " + ".join(group)} | paired(details, a, b, group))
    (ROOT / "results" / f"{out}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in report + voices + comparisons + details))
    cell = lambda line, key, form: format(line[key], form) if key in line else "-"
    names = {"h3": "H3", "name": "names", "part": "parts"}
    lines = [
        f"# {'Teacher pilot: three larger speech models with one designed voice' if out == 'teacher-pilot' else 'Teacher pilot, extra run: voice and seed'}",
        "",
        f"Texts: `{TEXTS.name}`, made by `uv run teachers.py texts`: " + ", ".join(
            f"{sum(r['kind'] == k for r in rows)} {d}" for k, d in (("h3", f"words of gate H3 in `{CARRIER}`"),
                                                                     ("name", f"narrator names with no training example in `{NAME_CARRIER}`"),
                                                                     ("part", "parts of the hadith test set (6 words or more)")) if k in kinds) + ".",
        "",
        f"| Run | H3 | Shadda kept | Doubtful vowels | WER {' / '.join(names[k] for k in kinds)} | CER {' / '.join(names[k] for k in kinds)} | UTMOS"
        f" | Median pitch, Hz | Pitch spread, st | Robust spread, st | Spread between parts, st | Far frames | Far, normal curve | Far: first 20% / last 20%"
        f" | ms a character {' / '.join(names[k] for k in kinds)} | Words a minute | RTF | GPU GB |",
        "| --- |" + " -: |" * 17,
    ]
    for line in report:
        wer = " / ".join(f"{line[f'{k} WER']:.1%}" for k in kinds) if f"{kinds[0]} WER" in line else "-"
        cer = " / ".join(f"{line[f'{k} CER']:.1%}" for k in kinds) if f"{kinds[0]} CER" in line else "-"
        ms = " / ".join(f"{line[f'{k} ms']:.0f}" for k in kinds) if f"{kinds[0]} ms" in line else "-"
        where = f"{line['far first']:.0%} / {line['far last']:.0%}" if "far first" in line else "-"
        lines.append(f"| {line['run']} | {line.get('H3', '-')} | {line.get('shadda', '-')} | {cell(line, 'doubtful', '.2%')} | {wer} | {cer} | {cell(line, 'UTMOS', '.2f')}"
                     f" | {cell(line, 'hertz', '.0f')} | {cell(line, 'spread', '.2f')} | {cell(line, 'robust', '.2f')} | {cell(line, 'between', '.2f')}"
                     f" | {cell(line, 'far', '.1%')} | {cell(line, 'normal', '.1%')} | {where} | {ms} | {cell(line, 'rate', '.0f')} | {cell(line, 'rtf', '.2f')} | {cell(line, 'gpu', '.1f')} |")
    lines += ["", "Paired differences over the same texts (first run minus second run), in points, with the 95% interval:", "",
              "| Pair | Texts | WER difference | Word errors | CER difference |", "| --- | --- | -: | -: | -: |"]
    for c in comparisons:
        w, ch = c["errors"], c["char errors"]
        lines.append(f"| {c['pair']} | {c['texts']} | {w[0]:+.1f} ± {w[1]:.1f} | {w[2]} against {w[3]} of {w[4]} | {ch[0]:+.2f} ± {ch[1]:.2f} |")
    lines += ["", "Designed voices (reference clips):", "",
              "| Clip | Seconds | UTMOS | Whisper CER | Median pitch, Hz | Pitch spread, st | Robust spread, st | Far frames |", "| --- | -: | -: | -: | -: | -: | -: | -: |"]
    for v in voices:
        lines.append(f"| {v['voice']} | {v['seconds']:.1f} | {v['UTMOS']:.2f} | {v['CER']:.1%} | {v['hertz']:.0f} | {v['spread']:.2f} | {v['robust']:.2f} | {v['far']:.1%} |")
    lines += [
        "",
        "- H3: the written word scores best among the words of its group that the recogniser can tell apart (CTC Viterbi score of"
        " `align.ctc_score`, sounds of our front end, equal sounds next to each other joined, so a shadda pair is not decided)."
        " The judge of the gate (tiny-voca-ar `harakat.judge`) uses its own front end and the full CTC likelihood:"
        " compare the runs here, not these counts with the gate, which needs 98%. This judge cannot see a missing shadda.",
        "- Shadda kept: for each word with a shadda, the whole text with the doubled sound scores better than the same text with that"
        " shadda removed (CTC Viterbi score, doubled sounds not joined, as the first H3 judge). The recogniser needs a blank between two equal"
        " labels, so this count is biased against a doubled sound: compare the runs, not the share.",
        f"- SILMA: speed {SILMA_SPEED:.3f} (`silma`), or 1 (`silma-default`). Its code makes text with more than 20% marks 1.3 times faster,"
        " and text under 25 characters 1.3 times slower. Runs with a tag (`-v7s3`) use the speed of each text kind that gives the time"
        " a character of VoxCPM2: " + ", ".join(f"{k} {v:.3f}" for k, v in SILMA_MATCHED.items()) + ".",
        f"- Doubtful vowels: share of the vowels with a margin under {V.DOUBTFUL} (`vowels.heard`), all texts.",
        f"- WER and CER: Whisper as in `eval.py`{', but with timestamps, so that words added after a pause count' if stamps else ''},"
        f" {lead} ms of silence before each clip, the Arabic text rule of `eval.py`. The interval of a"
        " paired difference is 1.96 standard deviations of the text differences, times the square root of the text count, over the word count.",
        "- UTMOS: 16 kHz, the active speech at -23 dBFS. Pitch: pYIN, 70 to 400 Hz, on the hadith parts"
        + (", with the quiet start and end cut (40 dB under the loudest frame)" if trim else "") + ". Pitch spread: the mean standard"
        " deviation in a part. Robust spread: the interquartile range over 1.349, mean of the parts. Spread between parts: the standard deviation"
        " of the part medians. Far frames: voiced frames more than 6 semitones from the median of their part; first and last 20%: the share of"
        " these frames in the first and the last fifth of the clip. Far, normal curve: the share of far frames that a normal curve with the robust spread of each part gives, mean of the parts. Far frames at one end of the clip can be"
        " pYIN errors on a quiet start or end, not speech (`--trim` cuts them). No measure here shows emotion.",
        "- Whisper limit: with no timestamps (the default of `eval.transcribe`), Whisper does not hear words that a model adds after a"
        " pause: `voice-b-7` gives a CER of 0.0% with no timestamps and more than 20% with timestamps (see the table of the designed voices). `--timestamps` counts these words."
        " The Whisper CER of the designed voices always uses timestamps.",
        "- ms a character: audio length over the characters of the written text, marks and spaces included.",
        "- Words a minute: written words over the audio with the silence at the two ends removed (40 dB), hadith parts.",
        f"- Voices: VoxCPM2 voice design, description: \"{VOICE_DESCRIPTION}\". `voice` (seed {VOICE_SEED}) and `voice-1` to `voice-7` say"
        " `VOICE_TEXT`, which has the words of Qur'an 94:6 (إِنَّ مَعَ الْعُسْرِ يُسْرًا). `voice-b-<seed>` say `VOICE_TEXT_B`, a sentence of"
        " this project with no words of the Qur'an or of hadith. The voices are not the voice of a real person.",
        f"- Date: {time.strftime('%Y-%m-%d')}. Commands: `uv run teachers.py texts`, `teachers.py design` and `teachers.py make <name>`"
        " in the environment of each model (see the plan of version 0.2, task 2), then `uv run teachers.py measure`.",
        "",
    ]
    if "h3" in kinds:
        lines += ["H3 words that fail:", ""]
        words = {row["id"]: row["text"].split()[1] for row in rows if row["kind"] == "h3"}
        for line in report:
            if "H3" in line:
                failed = [words[d["id"]] for d in details if d["run"] == line["run"] and d.get("H3 pass") is False]
                lines.append(f"- {line['run']}: {len(failed)}: {' '.join(failed)}")
        lines.append("")
    (ROOT / "results" / f"{out}.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="Pilot of larger speech models as teachers (task 2 of the plan of version 0.2).")
    parser.add_argument("step", choices=("texts", "design", "make", "measure"))
    parser.add_argument("candidate", nargs="?", choices=CANDIDATES)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--synth", type=Path, default=ROOT / "synth.py", help="the synth.py of the release to compare with")
    parser.add_argument("--seeds", type=int, nargs="+", default=[VOICE_SEED], help="design: the seeds to try")
    parser.add_argument("--second-text", action="store_true", help="design: say VOICE_TEXT_B")
    parser.add_argument("--voice", default="voice", help="make: the reference clip in the pilot folder, with no .wav")
    parser.add_argument("--seed", type=int, default=VOICE_SEED, help="make: the seed of each text")
    parser.add_argument("--tag", help="make: the run is in <candidate>-<tag>; SILMA then matches the time a character of VoxCPM2")
    parser.add_argument("--kinds", nargs="+", default=["h3", "name", "part"], choices=("h3", "name", "part"))
    parser.add_argument("--runs", nargs="+", default=list(MAIN_RUNS), help="measure: the run folders")
    parser.add_argument("--pairs", nargs="*", default=list(MAIN_PAIRS), help="measure: a:b, the paired difference a minus b")
    parser.add_argument("--out", default="teacher-pilot", help="measure: the name of the result files in results/")
    parser.add_argument("--timestamps", action="store_true", help="measure: Whisper with timestamps, so that added words count")
    parser.add_argument("--trim", action="store_true", help="measure: cut the quiet start and end of each clip before the pitch measure")
    parser.add_argument("--limit", type=int, help="the most texts of each kind to measure (default all)")
    args = parser.parse_args()
    if args.step == "make" and not args.candidate:
        parser.error("make needs a candidate")
    {"texts": texts, "design": lambda: design(args.seeds, args.second_text),
     "make": lambda: make(args.candidate, args.voice, args.seed, args.kinds, args.tag),
     "measure": lambda: measure(args.device, args.synth, args.runs, args.pairs, args.kinds, args.out, args.limit, args.timestamps, args.trim)}[args.step]()


if __name__ == "__main__":
    main()
