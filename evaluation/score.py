import collections
import json
import re
from pathlib import Path

import numpy as np

from evaluation import signal as S
from evaluation.evaluators import LONG, SHORT, STOP
from evaluation.signal import VOWELS

FOLD = str.maketrans("أإآٱىةؤئ", "اااايهوي")
ISNAD_NAMES = re.compile("^(?:بن|ابن|ابي|ابو|ابا|عبد|عبيد|بنت|ام)$")
LIMITS = json.loads((Path(__file__).parent / "limits.json").read_text(encoding="utf-8"))["limits"]


def folded(words):
    return [word.translate(FOLD) for word in words]


def steps(reference, heard):
    import jiwer

    out = jiwer.process_words(" ".join(reference), " ".join(heard) or "-")
    for chunk in out.alignments[0]:
        for k in range(max(chunk.ref_end_idx - chunk.ref_start_idx, chunk.hyp_end_idx - chunk.hyp_start_idx)):
            i = chunk.ref_start_idx + k if chunk.ref_start_idx + k < chunk.ref_end_idx else None
            j = chunk.hyp_start_idx + k if chunk.hyp_start_idx + k < chunk.hyp_end_idx else None
            yield chunk.type, i, j


def word_errors(reference, heard, regions):
    import jiwer

    reference, heard = folded(reference), folded(heard)
    twice = [sum(a == b for a, b in zip(words, words[1:])) for words in (reference, heard)]
    found = {"words": len(reference), "substitute": 0, "delete": 0, "insert": 0, "repeat": max(0, twice[1] - twice[0]), "wrong": []}
    for kind, i, j in steps(reference, heard):
        if kind == "equal":
            continue
        found[kind] += 1
        found["wrong"].append([i, reference[i] if i is not None else None, heard[j] if j is not None else None])
    found["errors"] = found["substitute"] + found["delete"] + found["insert"]
    chars = jiwer.process_characters(" ".join(reference), " ".join(heard) or "-")
    found["char errors"], found["chars"] = chars.substitutions + chars.deletions + chars.insertions, len(" ".join(reference))
    bad = {i for i, *_ in found["wrong"] if i is not None}
    found["first"], found["last"] = 0 in bad, len(reference) - 1 in bad
    for name, members in regions.items():
        found[name] = [len(bad & set(members)), len(members)]
    return found


def regions(words, cut, comment):
    size = len(words)
    chain = set(range(cut)) if cut else set()
    note = set(range(comment, size)) if comment is not None and comment < size else set()
    plain = folded(words)
    names = {k for k in chain if ISNAD_NAMES.match(plain[k]) or k and ISNAD_NAMES.match(plain[k - 1]) or k + 1 < size and plain[k + 1] in ("بن", "ابن")}
    return {"isnad": sorted(chain - note), "matn": sorted(set(range(size)) - chain - note) if cut is not None else [], "commentary": sorted(note), "names": sorted(names)}


def normal_sounds(sounds):
    found = []
    for k, sound in enumerate(sounds):
        if sound in ("uː", "iː") and k + 1 < len(sounds) and sounds[k + 1] == ("w" if sound == "uː" else "j"):
            found += [sound[0], "w" if sound == "uː" else "j"]
        else:
            found.append("l" if sound == "ɫ" else sound)
    return found


def unmarked(marked):
    found, last, at = [], set(), 0
    for sound in marked:
        if sound == STOP:
            last.add(at - 1)
        else:
            found.append(sound)
            at += 1
    return found, last | {at - 1}


def joins(sounds, k):
    allah = sounds[k] == "aː" and sounds[k - 2:k] in (["l", "l"], ["ɫ", "ɫ"]) and sounds[k + 1:k + 2] == ["h"]
    closed = len(sounds) > k + 2 and sounds[k] in SHORT and sounds[k + 1] not in VOWELS and sounds[k + 2] not in VOWELS
    return allah or closed


def sound_errors(marked, heard):
    from evaluation.evaluators import alignment

    reference, last = unmarked(normal_sounds(marked))
    other = normal_sounds(heard)
    wrong, finals, habits, previous = [], [], 0, None
    for i, j in alignment(reference, other):
        a, b = reference[i] if i is not None else None, other[j] if j is not None else None
        place = i if i is not None else previous
        if a != b:
            if place is not None and (place in last or i is None and place + 1 in last):
                finals.append([i, a, b])
            elif a is None and b == "aː" and previous is not None and reference[max(previous - 1, 0):previous + 1] == ["a", "n"]:
                habits += 1
            elif a and b and a[0] == b[0] and {a, b} in ({"a", "aː"}, {"i", "iː"}, {"u", "uː"}) and joins(reference, i):
                habits += 1
            else:
                wrong.append([i, a, b])
        previous = i if i is not None else previous
    return {"sounds": len(reference) - len(last), "errors": len(wrong), "wrong": wrong, "finals": finals, "habits": habits, "stops": len(last)}


def counted(margins, kind, limit=None):
    chosen = collections.defaultdict(list)
    for row in margins:
        if row["kind"] == kind:
            chosen[row["part"], row["at"]].append(row["margin"])
    values = [min(found) for found in chosen.values()]
    return sum(value < (LIMITS[kind] if limit is None else limit) for value in values), len(values)


def time_errors(own, judged):
    found = []
    for (a, b), (c, d, score) in zip(own, judged, strict=True):
        found.append([1000 * (c - a), 1000 * (d - b), score])
    return found


def rate(get):
    def metric(row):
        found = get(row)
        return None if found is None or not found[1] else (float(found[0]), float(found[1]))
    return metric


def at_stops(added):
    return rate(lambda row: (sum((expected is None) == added for _, _, expected, _ in row["phones"]["finals"]), row["phones"]["stops"]) if row.get("phones") else None)


def value(name, group="signal"):
    def metric(row):
        found = row.get(group, {}).get(name)
        return None if found is None or not np.isfinite(found) else (float(found), 1.0)
    return metric


def asr(name, key="errors", size="words"):
    return rate(lambda row: (row[name][key], row[name][size]) if row.get(name) else None)


def region(name, part):
    return rate(lambda row: row[name].get(part) if row.get(name) else None)


def edge(name, part):
    return rate(lambda row: (row[name][part], 1) if row.get(name) else None)


def margin(kind):
    return rate(lambda row: counted(row["margins"], kind) if "margins" in row else None)


AIM = 25.0
SECOND = -1.0


def second(limit):
    return rate(lambda row: (sum(v["margin"] < limit for v in row["vowels"]), len(row["vowels"])) if row.get("vowels") else None)


def timing(limit):
    def get(row):
        if not row.get("times"):
            return None
        errors = [abs(start - AIM) for start, _, score in row["times"] if score >= 0.3]
        return sum(error <= limit for error in errors), len(errors)
    return rate(get)


def listed(name, keep, get=None):
    def found(row):
        values = [row_ for row_ in row.get("signal", {}).get(name, []) if keep(row_)]
        return (sum(get(v) for v in values), len(values)) if values else None
    return rate(found)


def spread(name, keep, get):
    def found(row):
        values = [get(v) for v in row.get("signal", {}).get(name, []) if keep(v)]
        return (float(np.std(values)), 1) if len(values) > 2 else None
    return rate(found)


METRICS = {
    "WER Whisper": ("linguistic", -1, asr("whisper")), "CER Whisper": ("linguistic", -1, asr("whisper", "char errors", "chars")),
    "WER FastConformer": ("linguistic", -1, asr("fast")), "CER FastConformer": ("linguistic", -1, asr("fast", "char errors", "chars")),
    "words lost Whisper": ("linguistic", -1, asr("whisper", "delete")), "words added Whisper": ("linguistic", -1, asr("whisper", "insert")),
    "words lost FastConformer": ("linguistic", -1, asr("fast", "delete")), "words added FastConformer": ("linguistic", -1, asr("fast", "insert")),
    "minimal pairs lost": ("linguistic", -1, rate(lambda row: (not row["choice"]["own"], 1) if row.get("choice") else None)), "stop sounds wrong": ("linguistic", -1, rate(lambda row: (row["phones"]["final errors"], row["phones"]["stops"]) if row.get("phones") else None)), "words repeated": ("linguistic", -1, asr("fast", "repeat")),
    "stop sounds lost or changed": ("linguistic", -1, at_stops(False)), "endings added at stops": ("linguistic", 0, at_stops(True)),
    "WER isnad": ("linguistic", -1, region("fast", "isnad")), "WER matn": ("linguistic", -1, region("fast", "matn")), "WER commentary": ("linguistic", -1, region("fast", "commentary")),
    "WER names": ("linguistic", -1, region("fast", "names")), "first word wrong": ("linguistic", -1, edge("fast", "first")), "last word wrong": ("linguistic", -1, edge("fast", "last")),
    "PER phones": ("linguistic", -1, asr("phones", "errors", "sounds")), "vowel doubtful": ("linguistic", -1, margin("vowel")), "vowel doubtful wav2vec2": ("linguistic", -1, second(SECOND)), "length doubtful": ("linguistic", -1, margin("length")),
    "double doubtful": ("linguistic", -1, margin("double")), "contrast doubtful": ("linguistic", -1, margin("contrast")),
    "word starts within 20 ms": ("timing", 1, timing(20)), "word starts within 40 ms": ("timing", 1, timing(40)), "word starts within 80 ms": ("timing", 1, timing(80)),
    "UTMOS": ("quality", 1, value("UTMOS", "quality")), "DNSMOS OVRL": ("quality", 1, value("OVRL", "quality")), "DNSMOS SIG": ("quality", 1, value("SIG", "quality")), "DNSMOS BAK": ("quality", 1, value("BAK", "quality")),
    "true peak dBFS": ("acoustic", 0, value("true peak")), "raw peak dBFS": ("acoustic", -1, value("raw peak")), "LUFS": ("acoustic", 0, value("lufs")), "pause floor dB": ("acoustic", 1, value("floor")),
    "F0 median Hz": ("acoustic", 0, value("f0 median")), "F0 spread st": ("prosody", 0, value("f0 spread")), "F0 estimators agree": ("acoustic", 1, value("f0 agree")), "F0 octave errors": ("acoustic", -1, value("f0 octave")),
    "HNR dB": ("acoustic", 1, value("hnr")), "CPP dB": ("acoustic", 1, value("cpp")), "high band dB": ("acoustic", 0, value("high band")), "jitter": ("acoustic", -1, value("jitter")), "jitter at ends": ("acoustic", -1, value("jitter end")), "shimmer": ("acoustic", -1, value("shimmer")),
    "low F0 at ends": ("acoustic", -1, value("low end")), "low F0 inside": ("acoustic", -1, value("low middle")), "own F0 at the 70 Hz floor": ("acoustic", -1, value("own f0 at floor")), "own low last vowels": ("acoustic", -1, value("own low ends")),
    "last consonant dB": ("acoustic", 1, listed("endings", lambda r: r["sound"] not in S.VOWELS, lambda r: r["db"])),
    "last consonant lost": ("acoustic", -1, listed("endings", lambda r: r["sound"] not in S.VOWELS, lambda r: r["db"] < -30)),
    "sounds per s": ("prosody", 0, value("sounds per s")), "pause share": ("prosody", -1, value("pause share")), "pause ms": ("prosody", 0, value("pause ms")), "pause CV": ("prosody", 1, value("pause cv")),
    "comma pause ms": ("prosody", 0, listed("token pauses", lambda r: r["source"] == ",", lambda r: r["ms"])), "stop pause ms": ("prosody", 0, listed("token pauses", lambda r: r["source"] == "stop", lambda r: r["ms"])),
    "cut pause ms": ("prosody", -1, listed("token pauses", lambda r: r["source"] == "cut", lambda r: r["ms"])), "comma pause spread ms": ("prosody", 1, spread("token pauses", lambda r: r["source"] == ",", lambda r: r["ms"])),
    "pauses per minute": ("prosody", -1, value("pauses per minute")), "phrase s": ("prosody", 0, value("phrase s")), "phrase range st": ("prosody", 1, value("phrase range")), "declination st": ("prosody", 0, value("declination")),
    "final fall st": ("prosody", 0, value("final fall")), "F0 reset st": ("prosody", 0, value("reset")), "same contour": ("prosody", -1, value("same contour")), "contour template": ("prosody", -1, value("template")),
    "joint F0 reset st": ("prosody", 0, listed("joints", lambda r: True, lambda r: abs(r["reset"]))), "joint level step dB": ("acoustic", -1, listed("joints", lambda r: True, lambda r: abs(r["level"]))),
    "resonance dB": ("acoustic", -1, value("resonance", "spectrum")), "resonance unvoiced dB": ("acoustic", 0, value("resonance unvoiced", "spectrum")),
    "resonance vowels dB": ("acoustic", -1, value("resonance vowels", "spectrum")), "resonance fricatives dB": ("acoustic", 0, value("resonance fricatives", "spectrum")),
    "resonance at ends dB": ("acoustic", -1, value("resonance ends", "spectrum")), "resonance peak Hz": ("acoustic", 0, value("peak hz", "spectrum")),
    "resonance peak width Hz": ("acoustic", 0, value("peak width", "spectrum")), "resonance peak dB": ("acoustic", -1, value("peak db", "spectrum")),
    "resonance band share dB": ("acoustic", 0, value("band share", "spectrum")), "resonance persistence": ("acoustic", -1, value("persistence", "spectrum")),
    "pause band share dB": ("acoustic", 0, value("pause band share", "spectrum")),
    "decay in speech dB/s": ("room", 1, value("decay", "room")), "SRMR": ("room", 1, value("srmr", "room")), "level after speech dB": ("room", 0, value("after", "room")), "clicks per minute": ("room", -1, value("clicks", "room")),
    "final lengthening": ("prosody", 0, value("final lengthening")), "long to short": ("prosody", 0, value("long to short")), "double to single": ("prosody", 0, value("double to single")), "nPVI": ("prosody", 0, value("npvi")),
}


def table_of(rows, metric):
    found = [METRICS[metric][2](row) for row in rows]
    return np.array([(np.nan, np.nan) if pair is None else pair for pair in found], float)


def ratio(pairs, axis=None):
    return np.nansum(pairs[..., 0], axis) / np.nansum(pairs[..., 1], axis)


def resamples(size, clusters=None, count=2000, seed=0):
    pick = np.random.default_rng(seed)
    if clusters is None or len(set(clusters)) == size:
        return [np.array(draw) for draw in pick.integers(0, size, (count, size))]
    groups = collections.defaultdict(list)
    for k, cluster in enumerate(clusters):
        groups[cluster].append(k)
    members = list(groups.values())
    return [np.concatenate([members[k] for k in draw]) for draw in pick.integers(0, len(members), (count, len(members)))]


def summary(rows, metric, count=2000):
    pairs = table_of(rows, metric)
    known = np.isfinite(pairs[:, 1])
    if known.sum() < 2:
        return None
    pairs, clusters = pairs[known], [row["cluster"] for row, keep in zip(rows, known) if keep]
    draws = [ratio(pairs[draw], 0) for draw in resamples(len(pairs), clusters, count)]
    return {"value": float(ratio(pairs, 0)), "low": float(np.percentile(draws, 2.5)), "high": float(np.percentile(draws, 97.5)), "n": int(known.sum())}


def paired(left, right, metric, count=4000):
    names = {row["id"]: row for row in right}
    both = [(row, names[row["id"]]) for row in left if row["id"] in names]
    if not both:
        return None
    a, b = (table_of([pair[k] for pair in both], metric) for k in (0, 1))
    known = np.isfinite(a[:, 1]) & np.isfinite(b[:, 1])
    if known.sum() < 5:
        return None
    a, b = a[known], b[known]
    clusters = [pair[0]["cluster"] for pair, keep in zip(both, known) if keep]
    draws = np.array([ratio(b[draw], 0) - ratio(a[draw], 0) for draw in resamples(len(a), clusters, count)])
    differences = b[:, 0] / b[:, 1] - a[:, 0] / a[:, 1]
    flips = np.random.default_rng(1).choice((-1.0, 1.0), (count, len(a)))
    centre = (a + b) / 2
    half = (b - a) / 2
    totals = np.stack([centre[:, 0].sum() + flips @ half[:, 0], centre[:, 1].sum() + flips @ half[:, 1], centre[:, 0].sum() - flips @ half[:, 0], centre[:, 1].sum() - flips @ half[:, 1]])
    null = totals[0] / totals[1] - totals[2] / totals[3]
    delta = float(ratio(b, 0) - ratio(a, 0))
    spread_ = differences.std(ddof=1)
    return {"before": float(ratio(a, 0)), "after": float(ratio(b, 0)), "delta": delta, "low": float(np.percentile(draws, 2.5)), "high": float(np.percentile(draws, 97.5)),
            "p": float((1 + (np.abs(null) >= abs(delta) - 1e-12).sum()) / (count + 1)), "effect": float(differences.mean() / spread_) if spread_ > 0 else 0.0, "n": int(known.sum())}


def holm(found):
    order = sorted(found, key=lambda name: found[name]["p"])
    worst = 0.0
    for rank, name in enumerate(order):
        worst = max(worst, min(1.0, found[name]["p"] * (len(order) - rank)))
        found[name]["holm"] = worst
    return found


def compare(left, right, metrics=METRICS):
    return holm({name: found for name in metrics if (found := paired(left, right, name))})


def separation(good, bad):
    good, bad = np.sort(np.asarray(good, float)), np.asarray(bad, float)
    below, same = np.searchsorted(good, bad, "left"), np.searchsorted(good, bad, "right") - np.searchsorted(good, bad, "left")
    return float(1 - (below + same / 2).sum() / (len(good) * len(bad)))


def detector(good, bad, limit):
    good, bad = np.asarray(good), np.asarray(bad)
    hits, alarms = (bad < limit).sum(), (good < limit).sum()
    return {"n good": len(good), "n bad": len(bad), "sensitivity": float(hits / len(bad)), "specificity": float(1 - alarms / len(good)),
            "precision at 1:100": float((hits / len(bad)) / (hits / len(bad) + 100 * max(alarms / len(good), 1e-9))), "auc": separation(good, bad)}


CLASSES = {"short vowels": SHORT, "long vowels": LONG, "emphatic": ("sˤ", "dˤ", "tˤ", "ðˤ", "q"), "throat": ("ħ", "ʕ", "h", "ʔ", "x", "ɣ"), "between the teeth": ("θ", "ð"), "nasal and liquid": ("m", "n", "l", "ɫ", "r"),
           "hiss": ("s", "ʃ", "z", "f"), "stops": ("b", "t", "d", "k", "dʒ"), "glides": ("w", "j")}
