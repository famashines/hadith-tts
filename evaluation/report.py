import base64
import collections
import functools
import html
import io
import json
import re
import struct
import zlib

import numpy as np

from evaluation import corpus, pipeline, qaala, references, score, signal
from evaluation.qaala import HOME, Settings

OUT = corpus.ROOT / "results" / "evaluation"
DEFECTS = corpus.ROOT / "evaluation" / "defects.json"
TIERS = ("smoke", "development", "regression", "challenge", "long")
GROUPS = ("linguistic", "timing", "quality", "acoustic", "prosody")
PARTS = ("teacher", "teacher timing, pitch and energy", "teacher timing and pitch", "teacher timing", "all from the student", "all from the student, pitch wobble 0.3 st")


@functools.cache
def load(name):
    return pipeline.load(name) if (pipeline.RUNS / name / "rows.jsonl").exists() else None


def kept(name):
    path = HOME / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))["result"] if path.exists() else None


def numeric(cell):
    return re.fullmatch(r"[-+]?[\d.,]+(e[-+]?\d+)?%?( \[.*\])?( of [\d,]+)?|-", str(cell).strip()) is not None


def table(head, rows):
    rows = [list(map(str, row)) for row in rows]
    right = [k and all(numeric(row[k]) for row in rows) for k in range(len(head))]
    return ["", "| " + " | ".join(head) + " |", "| " + " | ".join("---:" if r else "---" for r in right) + " |", *("| " + " | ".join(row) + " |" for row in rows), ""]


def number(value):
    return "-" if value is None or not np.isfinite(value) else f"{value:,.0f}" if abs(value) >= 100 else f"{value:.1f}" if abs(value) >= 10 else f"{value:.2f}" if abs(value) >= 1 else f"{value:.4f}"


def filled(rows):
    return [row for row in rows if any(value != "-" for value in row[1:])]


def cell(rows, metric, count=1000):
    found = score.summary(rows, metric, count) if rows else None
    return "-" if found is None else f"{number(found['value'])} [{number(found['low'])}, {number(found['high'])}]"


def metric_tables(names, groups=GROUPS, level=3):
    runs = {name: rows for name in names if (rows := load(name))}
    lines = []
    for group in groups:
        rows = filled([(metric, *(cell(rows, metric) for rows in runs.values())) for metric, (own, *_) in score.METRICS.items() if own == group])
        if rows:
            lines += [f"{'#' * level} {group.capitalize()}", *table(("Metric", *runs), rows)]
    return lines


def worst(rows, metric, count=5):
    way = score.METRICS[metric][1] or -1
    found = [(pair[0] / pair[1], row["id"]) for row in rows if (pair := score.METRICS[metric][2](row)) is not None]
    return [f"{name} ({number(value)})" for value, name in sorted(found, key=lambda item: way * item[0])[:count]]


def changes(found, names, least=None):
    return [(metric, number(row["before"]), number(row["after"]), f"{row['delta']:+.4g} [{row['low']:+.3g}, {row['high']:+.3g}]", f"{row['holm']:.3f}", f"{row['effect']:+.2f}") for metric, row in found.items() if (metric in names if names else True) and (least is None or row["holm"] < least)]


CHANGE = ("Metric", "Before", "After", "Change [95%]", "p (Holm)", "d")


def confusions(rows, count=20):
    found = collections.Counter((a or "(none)", b or "(none)") for row in rows for _, _, a, b in row.get("phones", {}).get("wrong", []))
    return found.most_common(count)


def words_heard_wrong(rows, count=20):
    both = collections.Counter()
    for row in rows:
        if row.get("whisper") and row.get("fast"):
            sides = [{i: (a, b) for i, a, b in row[name]["wrong"] if i is not None} for name in ("whisper", "fast")]
            for i in sides[0].keys() & sides[1].keys():
                both[(sides[0][i][0], sides[0][i][1] or "(none)", sides[1][i][1] or "(none)")] += 1
    return both.most_common(count)


def sound_rates(voice):
    known, total, bad = {row["id"]: row for row in corpus.load() if row["tier"] != "final"}, collections.Counter(), collections.defaultdict(collections.Counter)
    for tier in ("smoke", "development", "challenge"):
        for row in load(f"{tier}-voice{voice}") or []:
            for symbols in known[row["id"]]["symbols"]:
                total.update(score.unmarked(score.normal_sounds(pipeline.marked(symbols)))[0])
            for _, _, said, heard in row["phones"]["wrong"]:
                if said:
                    bad[said][heard or "(none)"] += 1
    return {sound: (sum(bad[sound].values()), total[sound], ", ".join(f"{heard} {n}" for heard, n in bad[sound].most_common(3))) for sound in total}


def by_sound(rows, kind):
    total, bad = collections.Counter(), collections.Counter()
    for row in rows:
        lowest = {}
        for item in row.get("margins", []):
            if item["kind"] == kind:
                key = item["part"], item["at"]
                if key not in lowest or item["margin"] < lowest[key][0]:
                    lowest[key] = item["margin"], item["context"][min(2, item["at"])]
        for margin, sound in lowest.values():
            total[sound] += 1
            bad[sound] += margin < score.LIMITS[kind]
    return [(sound, total[sound], bad[sound], f"{bad[sound] / total[sound]:.2%}") for sound in sorted(total, key=lambda s: -bad[s] / total[s]) if total[sound] >= 20]


def topics(rows):
    groups = collections.defaultdict(list)
    for row in rows:
        if row.get("choice"):
            groups[row["topic"]].append(row)
    return [(topic, len(own), sum(not row["choice"]["own"] for row in own), ", ".join(f"{row['id']}" for row in own if not row["choice"]["own"])[:160]) for topic, own in sorted(groups.items())]


def vowel_space(rows):
    found = collections.defaultdict(list)
    for row in rows:
        for item in row["signal"]["formants"]:
            found[item["sound"], item["before"]].append((item["f1"], item["f2"]))
    return [(sound, *(f"{np.median([v[0] for v in found[sound, place]]):.0f} / {np.median([v[1] for v in found[sound, place]]):.0f}" if len(found[sound, place]) > 10 else "-" for place in ("plain", "emphatic", "other"))) for sound in ("a", "aː", "i", "iː", "u", "uː")]


def hiss(rows):
    found = collections.defaultdict(list)
    for row in rows:
        for item in row["signal"]["fricatives"]:
            found[item["sound"]].append(item["centroid"])
    return {sound: (len(values), float(np.median(values))) for sound, values in found.items()}


def durations(rows):
    found = collections.defaultdict(list)
    for row in rows:
        for item in row["signal"]["lengths"]:
            if not item["final"]:
                found[item["sound"] + (" doubled" if item["double"] else "")].append(item["ms"])
    return {sound: (len(values), float(np.mean(values)), float(np.std(values) / np.mean(values))) for sound, values in found.items() if len(values) >= 20}


def provenance(names):
    lines = ["", "## Provenance", ""]
    rows = []
    for name in names:
        if (pipeline.RUNS / name / "run.json").exists():
            about = pipeline.about(name)
            rows.append((name, about["texts"], about["commit"][:7], about["changed files"], about["model"]["sha256"][:8], (about["corpus"] or "")[:8], f"{about['seconds'] / 60:.0f} min", about["time"]))
    lines += table(("Run", "Texts", "Commit", "Files not committed", "Model", "Corpus", "Time used", "Made"), rows)
    if rows:
        about = pipeline.about(rows[0][0])
        lines += [f"- Machine: {about['machine']}, {about['cpu']} threads, {about['gpu']}. Python {about['python']}. " + ", ".join(f"{k} {v}" for k, v in about["packages"].items()) + ".",
                  "- Evaluators: " + "; ".join(f"{k}: {v}" for k, v in about["evaluators"].items()) + ".", ""]
    return lines


CLASSES = ("Directly measured", "Strongly supported by independent evaluators", "Supported by one evaluator", "Cross-model disagreement", "Previously documented", "Unverified hypothesis", "Inconclusive", "False positive")
FIELDS = ("id", "title", "category", "description", "severity", "confidence", "class", "layer", "status", "cause", "other", "experiment", "correction", "test", "command", "samples")


def defects():
    return json.loads(DEFECTS.read_text(encoding="utf-8")) if DEFECTS.exists() else []


def defect_lines():
    entries = defects()
    if not entries:
        return []
    order = {"P0": 0, "P1": 1, "P2": 2, "-": 3}
    lines = ["## Fault register", "", "Severity is how bad the fault is if it is real. Confidence is how sure the evidence is. They are independent.",
             *table(("ID", "Fault", "Severity", "Confidence", "Evidence", "Layer", "Status"), [(f"[{e['id']}](#{e['id'].lower()})", e["title"], e["severity"], e["confidence"], e["class"], e["layer"], e["status"]) for e in sorted(entries, key=lambda e: (order[e["severity"]], e["id"]))])]
    for entry in entries:
        lines += [f"### {entry['id']}", "", f"**{entry['title']}** ({entry['category']})", "", entry["description"], ""]
        rows = []
        for metric, *names in entry.get("measure", []):
            rows += [(metric, name, cell(load(name), metric)) for name in names if load(name)]
        if rows:
            lines += table(("Measurement", "Run", "Value [95%]"), rows)
        if entry.get("measure"):
            metric, name, *_ = entry["measure"][0]
            if load(name):
                lines += [f"- Worst texts of `{name}` for {metric}: {', '.join(worst(load(name), metric))}"]
        lines += [f"- {label}: {entry[key]}" for label, key in (("Measured values", "values"), ("Sounds", "sounds"), ("Words", "words"), ("Places", "contexts"), ("Samples and times", "samples"), ("Probable cause", "cause"), ("Other explanations", "other"), ("Experiment", "experiment"), ("Correction", "correction"), ("Regression test", "test"), ("Command", "command")) if entry.get(key)] + [""]
    return lines


def ablation_lines():
    found = kept("ablations")
    if not found:
        return []
    lines = ["## Ablations", "", "One input or one step changes; the texts, the model and the noise stay the same. The first table is the natural spread: the same texts with another noise seed. A row is in a table only if its Holm p is under 0.05.", ""]
    for group, items in found.items():
        lines += [f"### {group}", ""]
        for label, rows in items.items():
            rows = changes(rows, None, 0.05)
            lines += [f"**{label}**" + ("" if rows else ": no clear change in any watched metric"), *(table(CHANGE, rows) if rows else [""])]
    return lines


def context_lines():
    found = kept("context")
    if not found:
        return []
    lines = ["### Pauses by place", "", "Pauses between two words, from the durations of the model."]
    for voice, facts in found["voices"].items():
        lines += [f"", f"Voice {voice}:", *table(("Place", "Pauses", "Mean ms", "Median ms", "5% to 95%", "CV"), [(place, v["n"], f"{v['mean']:.0f}", f"{v['median']:.0f}", f"{v['low']:.0f} to {v['high']:.0f}", f"{v['cv']:.2f}") for place, v in sorted(facts["pauses"].items())])]
    lines += ["### Chain of narrators against the main text", "", "Mean of each hadith; pitch in semitones over 100 Hz."]
    lines += table(("Voice", "Part", "Pitch st", "Spread st", "Sounds/s", "Share of pause"), [(voice, part, *(f"{facts['regions'][part][key][0]:.2f}" for key in ("pitch", "spread", "rate", "pause share"))) for voice, facts in found["voices"].items() if facts["regions"] for part in ("isnad", "matn")])
    lines += ["### Word stress", "", "Stressed against other syllables of words of 2 or more syllables that are not at a pause. The place of the stress is the rule of `evaluation/phonetics.py` (heavy syllable near the end). Pitch and level are against the middle of the phrase."]
    rows = []
    for name, facts in (*((f"Qaala voice {voice}, {found['tier']}", facts["stress"]) for voice, facts in found["voices"].items()), *((f"{name}, teacher clips", facts) for name, facts in found["teacher"].items())):
        rows += [(name, kind, *(f"{v[key][0]:{form}} / {v[key][1]:{form}}" for key, form in (("ms", ".0f"), ("st", "+.2f"), ("db", "+.1f")))) for kind, v in facts.items()]
    return lines + table(("Speech", "Vowel", "Length ms", "Pitch st", "Level dB"), rows)


def training_lines():
    found = kept("training")
    if not found:
        return []
    voices = {"clartts": "0 (real reader)", "b1": "1 (teacher)"}
    lines = ["## Training clips", "", "The labels that the released model learned from (`task5`, arm 2). Lengths come from the forced alignment of the training.",
             *table(("Voice", "Clips", "Hours", "Sounds", "Sound pairs", "Pairs of the regression suite with no clip", "Clips with a stress label"), [(voices[name], v["clips"], f"{v['hours']:.1f}", f"{v['sounds']:,}", v["sound pairs"], f"{v['pairs of the regression suite not in the training clips']} of {v['pairs of the regression suite']}", v["clips with a stress label"]) for name, v in found.items()]),
             *table(("Voice", "Comma pauses", "Median ms", "5% to 95%", "CV", "Long vowel ms", "Short vowel ms"), [(voices[name], v["comma pauses"], f"{v['comma ms'][2]:.0f}", f"{v['comma ms'][0]:.0f} to {v['comma ms'][4]:.0f}", f"{v['comma CV']:.2f}", f"{v['long vowel ms']:.0f}", f"{v['short vowel ms']:.0f}") for name, v in found.items()])]
    return lines + [*(f"- Rarest sounds, voice {voices[name]}: " + ", ".join(f"{sound} {count}" for sound, count in v["rarest sounds"]) + "." for name, v in found.items()), ""]


def sample_lines():
    found = kept("samples")
    if not found:
        return []
    lines = ["## Published samples", "", f"Word times of the site for Tirmidhi 441, voice 1: {found['times'][1]} of {found['times'][0]} are equal to new ones from the released model."]
    for name, versions in found["published"].items():
        lines += ["", f"### {name}", *table(("Version", "s", "Peak dBFS", "True peak", "Raw peak", "RMS", "LUFS", "F0 median", "F0 5 to 95%", "Pause share", "Low F0 at ends", "HNR", "CPP"),
                 [(label, *(number(f.get(key)) for key in ("seconds", "peak", "true peak", "raw peak", "rms", "lufs", "f0 median")), f"{f['f0 low']:.0f} to {f['f0 high']:.0f}", *(number(f.get(key)) for key in ("pause share", "low end", "hnr", "cpp"))) for label, f in versions.items()]),
                  "Pauses: " + "; ".join(f"{label} " + ", ".join(f"{a:.2f}-{b:.2f}" for a, b in f["pauses"][:5]) for label, f in versions.items() if label in ("voice 1, processed", "voice 1, AAC of the site"))]
    drift = found["long"]
    lines += ["", "### Drift in long readings", "", f"{len(drift)} long texts, voice 1, {np.mean([row['parts'] for row in drift]):.0f} parts and {np.mean([row['seconds'] for row in drift]):.0f} s each (mean).",
              *table(("Value", "Change each minute, mean", "SD between texts", "Spread between the parts of one text"), [(name, *(f"{f([row[f'{name} per minute'] for row in drift]):+.2f}" for f in (np.mean, np.std)), f"{np.mean([row[f'{name} spread'] for row in drift]):.2f}") for name in ("pitch", "level", "rate")]), "Pitch in semitones, level in dB, rate in sounds each second."]
    return lines


def reference_lines():
    runs = {name: load(f"reference-{folder}") for name, (folder, *_) in references.SYSTEMS.items()}
    runs |= {f"Qaala voice {voice}": load(f"reference-qaala-voice{voice}") for voice in (1, 0)} | {"Real reader (ClArTTS test)": load("reference-reader")}
    runs = {name: rows for name, rows in runs.items() if rows}
    if not runs:
        return []
    facts = {name: (repo, licence, relation) for name, (_, repo, licence, relation) in references.SYSTEMS.items()}
    lines = ["## Other speech systems", "", "All read the same pilot texts; the reader reads other texts. A system is used as a comparison only for the abilities that it passes. The limits are in `evaluation/references.py` (GATES) and were written before the result.", ""]
    rows = []
    for name, own in runs.items():
        good, _ = references.eligible(own)
        rows.append((name, *facts.get(name, ("-", "-", "-")), len(own), ", ".join(ability for ability, passed in good.items() if passed) or "none"))
    lines += table(("System", "Source", "Licence", "Relation to Qaala", "Texts", "Passed abilities"), rows)
    common = set.intersection(*({row["id"] for row in own} for name, own in runs.items() if "reader" not in name))
    lines += [f"The {len(common)} texts that each system has, and the reader:"]
    shown = [metric for metric in score.METRICS if metric not in ("words added Whisper", "words lost Whisper")]
    same = {name: own if "reader" in name else [row for row in own if row["id"] in common] for name, own in runs.items()}
    return lines + table(("Metric", *same), filled([(metric, *(cell(own, metric, 400) for own in same.values())) for metric in shown]))


def oracle_lines():
    runs = {condition: load(f"oracle-{condition.replace(' ', '-').replace(',', '')}") for condition in PARTS}
    runs = {name: rows for name, rows in runs.items() if rows}
    if not runs:
        return []
    shown = ("WER FastConformer", "PER phones", "vowel doubtful", "UTMOS", "DNSMOS SIG", "F0 spread st", "phrase range st", "declination st", "final fall st", "F0 reset st", "same contour", "contour template", "HNR dB", "CPP dB", "jitter", "jitter at ends", "shimmer", "low F0 at ends", "low F0 inside",
             "last consonant dB", "pause share", "comma pause ms", "comma pause spread ms", "sounds per s", "final lengthening", "long to short", "double to single", "nPVI")
    return ["## Which part of the model makes the fault?", "", f"{len(runs['teacher'])} validation clips of the teacher voice that the student did not train on. Each column puts one more value of the teacher into the student. "
            "A fault that stays with the teacher's timing, pitch and energy comes from the waveform part. A fault that goes away with the teacher's pitch comes from the pitch predictor.", *table(("Metric", *runs), [(metric, *(cell(rows, metric, 500) for rows in runs.values())) for metric in shown])]


def repair_lines():
    found = kept("repair")
    if not found:
        return []
    fit, ms = found["fit"], found["ms"]
    return ["## Front-end change", "", f"The working front end against commit `{found['commit'][:7]}`: {found['changed']} of the hadith get other sounds. {found['texts']} of them (one for each group, not in `final`) are measured.", "",
            *(f"- {name}: the new sounds fit the audio better in {fit[name]['new sounds fit better']} of {fit[name]['parts']} parts (phone recogniser); the changed sounds are {ms[name][1]:.0f} ms long (mean of {ms[name][0]})." for name in ("before", "after")),
            *table(CHANGE, changes(found["metrics"], ("WER FastConformer", "PER phones", "vowel doubtful", "length doubtful", "vowel doubtful wav2vec2", "UTMOS", "DNSMOS SIG", "last consonant dB", "sounds per s", "word starts within 40 ms")))]


def selftest_lines():
    found = kept("selftest")
    if not found:
        return []
    lines = ["## Tests of the evaluators", "", "The program puts a known fault into the speech and looks if the metric finds it.",
             *table(("Control", "Kind", "Metric", "Before", "Expected", "After", "Passed"), [(row["control"], row["kind"], row["metric"], number(row["before"]) if "before" in row else "", number(row["expected"]) if row.get("expected") else "", number(row["after"]) if "after" in row else ", ".join(row.get("flagged", [])) or "no metric moved", "yes" if row["passed"] else "**no**") for row in found["controls"]]),
             "### Can the sound checks find a wrong sound?", "", "Places of the smoke suite where the program gave the model a wrong sound (other short vowel, other length, single for double, the near consonant). The limit is the margin that 1% of the sounds of the real reader are under."]
    rows = []
    for kind, values in found["detection"].items():
        limit = score.LIMITS.get(kind, score.SECOND)
        facts = score.detector(values["same places"], values["bad"], limit)
        everywhere = score.detector(values["good"], values["bad"], limit)
        rows.append((kind, facts["n bad"], f"{facts['auc']:.3f}", number(limit), f"{facts['sensitivity']:.0%}", f"{everywhere['specificity']:.2%}", f"{everywhere['precision at 1:100']:.0%}"))
    return lines + table(("Check", "Wrong places", "AUC", "Limit", "Wrong sounds found", "Right sounds kept", "Precision if 1 in 100 is wrong"), rows) + [
        "Thus a doubtful sound is a place to listen to, not a proof of an error, and a clean result does not prove that each vowel is right.", ""]


def markdown():
    qaala_runs = [f"{tier}-voice{voice}" for tier in TIERS for voice in (1, 0)]
    present = [name for name in qaala_runs if load(name)]
    main = "development-voice1" if "development-voice1" in present else "smoke-voice1"
    lines = ["# Qaala: evaluation report", "", "This file is made by `uv run evaluate.py report`. No human listened to the audio for this report, and no machine here is an authority on Arabic or on hadith.", "",
             "A value has a 95% bootstrap interval over groups of near-equal hadith. `p (Holm)` is a paired sign-flip test, corrected for the number of metrics. `d` is the paired effect size.", ""]
    missing = [name for name in qaala_runs if name not in present]
    if missing:
        lines += [f"Not run: {', '.join(missing)}. The suite `final` is closed.", ""]
    lines += defect_lines() + sample_lines() + ["", "## All suites", "", *metric_tables(present)]
    if load(main) and load(main.replace("voice1", "voice0")):
        lines += ["## Voice 0 (before) against voice 1 (after)", "", f"Suite `{main[:-7]}`, the same texts.", *table(CHANGE, changes(score.compare(load(main.replace("voice1", "voice0")), load(main)), None))]
    rows = load(main)
    lines += ["## Sounds and words", "", f"From `{main}`. The phone recogniser is independent of the training of the two voices.", "", "Sound differences that it hears most (expected, heard):",
              *table(("Expected", "Heard", "Uses"), [(a, b, n) for (a, b), n in confusions(rows)]), "Words that Whisper and FastConformer both hear in another way (folded spelling):", *table(("Text", "Whisper", "FastConformer", "Uses"), [(*words, n) for words, n in words_heard_wrong(rows)])]
    one, two = sound_rates(1), sound_rates(0)
    lines += ["Share of each sound that the phone recogniser hears as another sound or not at all, suites smoke, development and challenge:",
              *table(("Sound", "Voice 1", "Share", "Heard as", "Voice 0", "Share", "Heard as"), [(sound, *(value for bad, size, heard in (one[sound], two[sound]) for value in (f"{bad} of {size:,}", f"{bad / size:.1%}", heard or "-"))) for sound in sorted(one, key=lambda s: -one[s][0] / one[s][1]) if sound in two])]
    for kind in ("vowel", "contrast", "double"):
        lines += [f"Doubtful sounds by sound, check `{kind}`:", *table(("Sound", "Places", "Doubtful", "Share"), by_sound(rows, kind)[:14])]
    for name in ("challenge-voice1", "challenge-voice0"):
        if load(name):
            lines += [f"Minimal pairs, `{name}`: is the text a better fit to the audio than its rival?", *table(("Topic", "Texts", "Rival wins", "Texts where the rival wins"), topics(load(name)))]
    lines += context_lines() + ["### Lengths, vowel space and hiss", "", f"From `{main}` and voice 0 on the same texts."]
    other = load(main.replace("voice1", "voice0")) or rows
    one, two, hiss1, hiss0 = durations(rows), durations(other), hiss(rows), hiss(other)
    lines += table(("Sound", "Places", "Voice 1 ms", "CV", "Voice 0 ms", "CV"), [(sound, one[sound][0], f"{one[sound][1]:.0f}", f"{one[sound][2]:.2f}", f"{two[sound][1]:.0f}", f"{two[sound][2]:.2f}") for sound in sorted(one) if sound in two])
    lines += ["Formants 1 / 2 in Hz, middle of the vowel, voice 1:", *table(("Vowel", "After s d t ð k", "After sˤ dˤ tˤ ðˤ q", "After other sounds"), vowel_space(rows))]
    lines += ["Centre of the hiss over 1 kHz, in Hz:", *table(("Sound", "Places", "Voice 1", "Voice 0"), [(sound, hiss1[sound][0], f"{hiss1[sound][1]:.0f}", f"{hiss0[sound][1]:.0f}") for sound in hiss1 if sound in hiss0])]
    lines += repair_lines() + training_lines() + oracle_lines() + reference_lines() + ablation_lines() + selftest_lines()
    return "\n".join(lines + provenance([path.name for path in sorted(pipeline.RUNS.iterdir(), key=lambda path: path.stat().st_mtime)])) + "\n"


def wav(audio):
    import soundfile

    out = io.BytesIO()
    soundfile.write(out, np.clip(audio, -1, 1), signal.RATE, format="OGG", subtype="VORBIS")
    return f"data:audio/ogg;base64,{base64.b64encode(out.getvalue()).decode()}"


def picture(audio, height=128, least=-75.0):
    size = 1024
    step = max(signal.HOP, len(audio) // 900)
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(np.asarray(audio, float), size // 2), size)[::step]
    level = signal.db(np.abs(np.fft.rfft(windows * np.hanning(size))) ** 2)[:, :height * 2].reshape(len(windows), height, 2).mean(2)
    grey = (255 * (1 - np.clip((level - level.max() - least) / -least, 0, 1))).astype(np.uint8).T[::-1]
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    body = zlib.compress(b"".join(b"\0" + line.tobytes() for line in grey))
    return "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", grey.shape[1], height, 8, 0, 0, 0, 0)) + chunk(b"IDAT", body) + chunk(b"IEND", b"")).decode()


def curve(audio, width=900, height=90):
    hertz = signal.praat_pitch(audio)
    points = [(width * k / len(hertz), height * (1 - np.clip((signal.tones(value) + 9) / 24, 0, 1))) for k, value in enumerate(hertz) if np.isfinite(value)]
    return f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="pitch">' + "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="1.2"/>' for x, y in points) + "</svg>"


def player(label, audio):
    return f'<figure><figcaption>{html.escape(label)} ({len(audio) / signal.RATE:.1f} s)</figcaption><audio controls preload="none" src="{wav(audio)}"></audio><img alt="spectrogram" src="{picture(audio)}">{curve(audio)}</figure>'


def examples():
    from evaluation import samples

    blocks = []
    text = samples.text_of("tirmidhi", "441")
    read = lambda voice, **change: qaala.read(text, Settings(voice=voice)._replace(**change), ("tirmidhi", "441"))
    blocks.append(("Tirmidhi 441", text, [player("voice 1, processed", read(1).audio), player("voice 1, raw model output", read(1, lift=0.0, tail=0.0).audio), player("voice 0, processed", read(0).audio)]))
    for row in references.texts(("part",))[:4]:
        blocks.append((f"Pilot text {row['id']}", row["text"], [player("Qaala voice 1", references.own(row, Settings())), player("Qaala voice 0", references.own(row, Settings(voice=0)))] + [
            player(name, references.wave(path)) for name, (folder, *_) in references.SYSTEMS.items() if (path := references.PILOT / folder / f"{row['id']}.wav").exists()]))
    known = {row["id"]: row for row in corpus.load() if row["tier"] != "final"}
    rows = load("development-voice1") or load("smoke-voice1")
    for metric in ("WER FastConformer", "low F0 at ends", "pause share"):
        for shown in worst(rows, metric, 2):
            row = known[shown.split(" ")[0]]
            blocks.append((f"{row['book']} {row['number']}: worst for {metric}, {shown}", row["text"], [player(f"voice {voice}", pipeline.synthesize(row, Settings(voice=voice)).audio) for voice in (1, 0)]))
    return blocks


STYLE = "body{font:15px/1.5 system-ui,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem;color:#222;background:#fff}table{border-collapse:collapse;display:block;overflow-x:auto;font-size:13px}td,th{border:1px solid #ccc;padding:2px 8px;text-align:left}td.n{text-align:right}td:first-child{white-space:nowrap}figure{margin:1rem 0}img,svg,audio{width:100%;display:block}img{height:128px}circle{fill:#0a58ca}.text{direction:rtl;font-size:20px}code{background:#f3f3f3}"


def inline(text):
    text = re.sub(r"\[(.+?)\]\(#(.+?)\)", r'<a href="#\2">\1</a>', html.escape(text))
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", re.sub(r"`(.+?)`", r"<code>\1</code>", text))


def page(text, blocks):
    body, rows = [], []

    def flush():
        if rows:
            cells = [[inline(c.strip()) for c in line.strip("|").split(" | ")] for line in rows if not line.startswith("| ---")]
            body.append("<table><tr>" + "".join(f"<th>{c}</th>" for c in cells[0]) + "</tr>" + "".join("<tr>" + "".join(f"<td class=n>{c}</td>" if numeric(c) else f"<td>{c}</td>" for c in row) + "</tr>" for row in cells[1:]) + "</table>")
            rows.clear()

    for line in text.splitlines():
        if line.startswith("|"):
            rows.append(line)
            continue
        flush()
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            title = line.lstrip("# ")
            body.append(f'<h{level} id="{html.escape(title.lower().replace(" ", "-"))}">{inline(title)}</h{level}>')
        elif line.startswith("- "):
            body.append(f"<li>{inline(line[2:])}</li>")
        elif line:
            body.append(f"<p>{inline(line)}</p>")
    flush()
    body = [re.sub(r"((?:<li>.*?</li>)+)", r"<ul>\1</ul>", "".join(body))]
    audio = "".join(f'<h3>{html.escape(title)}</h3><p class="text" lang="ar">{html.escape(own)}</p>{"".join(players)}' for title, own, players in blocks)
    return f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Qaala evaluation</title><style>{STYLE}</style><body>{"".join(body)}<h2>Audio</h2><p>Each picture: the spectrum to 6 kHz, then the pitch (-9 to +15 semitones over 100 Hz).</p>{audio}</body></html>'


def write(audio=True):
    OUT.mkdir(parents=True, exist_ok=True)
    text = markdown()
    (OUT / "report.md").write_text(text, encoding="utf-8")
    print(OUT / "report.md")
    if audio:
        (HOME / "report.html").write_text(page(text, examples()), encoding="utf-8")
        print(HOME / "report.html")
