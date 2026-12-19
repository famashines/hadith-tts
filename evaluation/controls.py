import json
import random

import numpy as np

from evaluation import pipeline, score, signal
from evaluation.qaala import Settings
from hadith_tts.phones import SYMBOL_TO_ID as ID
from hadith_tts.phones import SYMBOLS

SEED, APART = 7, 8
SWAPS = {"s": "sˤ", "t": "tˤ", "d": "dˤ", "ð": "z", "θ": "s", "q": "k", "ħ": "h", "ʕ": "ʔ", "ʃ": "s", "x": "ɣ"}
SWAPS |= {other: sound for sound, other in SWAPS.items() if other not in SWAPS}


def places(symbols, kind):
    for k, sound in enumerate(symbols):
        before, after = symbols[k - 1] if k else "", symbols[k + 1] if k + 1 < len(symbols) else ""
        glide = after in ("w", "j") or before in ("w", "j")
        if kind == "vowel" and sound in score.SHORT and not glide:
            yield k, [random.Random(f"{SEED}:{k}:{len(symbols)}").choice([v for v in score.SHORT if v != sound])]
        elif kind == "length" and sound in (*score.SHORT, *score.LONG) and not glide and after not in signal.SILENT:
            yield k, [sound[0] if sound in score.LONG else sound + "ː"]
        elif kind == "double" and sound not in signal.VOWELS | signal.SILENT and sound not in ("w", "j", "ɫ") and before == sound:
            yield k, []
        elif kind == "contrast" and sound in SWAPS and sound not in (before, after):
            yield k, [SWAPS[sound]]


def edited(row, kind, most=3):
    parts, marks = [], []
    for part, symbols in enumerate(row["symbols"]):
        options = list(places(symbols, kind))
        random.Random(f"{SEED}:{row['id']}:{part}").shuffle(options)
        chosen = {}
        for k, new in options:
            if len(chosen) < most and all(abs(k - other) >= APART for other in chosen):
                chosen[k] = new
        parts.append([ID[new] for k, sound in enumerate(symbols) for new in chosen.get(k, [sound])])
        sounds = [k for k, sound in enumerate(symbols) if sound not in signal.SILENT]
        for k in chosen:
            at = sounds.index(k)
            marks.append((part, at - 1 if kind == "double" else at))
    return {**row, "parts": parts}, marks


def detection(rows, settings=Settings()):
    plain = pipeline.measure(rows, settings, ("phones", "vowels"))
    found = {}
    for kind in ("vowel", "length", "double", "contrast"):
        changed, marks = zip(*(edited(row, kind) for row in rows))
        wrong = pipeline.measure(list(changed), settings, ("phones", "vowels") if kind == "vowel" else ("phones",))
        good, bad = [], []
        for before, after, where in zip(plain, wrong, marks):
            a, b = lowest(before, kind), lowest(after, kind)
            good += [a[place] for place in where if place in a and place in b]
            bad += [b[place] for place in where if place in a and place in b]
        everywhere = [value for record in plain for value in lowest(record, kind).values()]
        found[kind] = {"good": everywhere, "same places": good, "bad": bad}
        if kind == "vowel":
            tables = [{(row["part"], row["at"]): row["margin"] for row in record["vowels"]} for record in plain], [{(row["part"], row["at"]): row["margin"] for row in record["vowels"]} for record in wrong]
            found["vowel wav2vec2"] = {"good": [value for table in tables[0] for value in table.values()], "same places": [table[place] for table, where in zip(tables[0], marks) for place in where if place in table],
                                       "bad": [table[place] for table, where in zip(tables[1], marks) for place in where if place in table]}
    return found


def lowest(record, kind):
    found = {}
    for row in record["margins"]:
        if row["kind"] == kind:
            key = (row["part"], row["at"])
            found[key] = min(found.get(key, np.inf), row["margin"])
    return found


def curve(good, bad, limits=(-0.5, -1, -2, -3, -5, -8)):
    return {limit: score.detector(good, bad, limit) for limit in limits}


def drop_word(row):
    symbols = row["symbols"][0]
    edges = [k for k, sound in enumerate(symbols) if sound == "<sp>"]
    if len(edges) < 3:
        return row
    a, b = edges[1], edges[2]
    return {**row, "parts": [[ID[s] for s in symbols[:a] + symbols[b:]], *row["parts"][1:]]}


def repeat_word(row):
    symbols = row["symbols"][0]
    edges = [k for k, sound in enumerate(symbols) if sound == "<sp>"]
    if len(edges) < 3:
        return row
    a, b = edges[1], edges[2]
    return {**row, "parts": [[ID[s] for s in symbols[:b] + symbols[a:]], *row["parts"][1:]]}


def mix_words(row):
    symbols = row["symbols"][0]
    edges = [k for k, sound in enumerate(symbols) if sound == "<sp>"]
    if len(edges) < 4:
        return row
    a, b, c = edges[:3]
    return {**row, "parts": [[ID[s] for s in symbols[:a] + symbols[b:c] + symbols[a:b] + symbols[c:]], *row["parts"][1:]]}


def noisy(audio, speech):
    level = np.sqrt((audio ** 2).mean()) * 10 ** (-25 / 20)
    return audio + np.random.default_rng(0).standard_normal(len(audio)) * level


def clipped(audio, speech):
    return np.clip(audio * 4, -1, 1)


def low_pass(audio, speech):
    from scipy.signal import butter, sosfiltfilt

    return sosfiltfilt(butter(8, 3000, fs=signal.RATE, output="sos"), audio)


def weak_ends(audio, speech):
    out = audio.copy()
    named = signal.spans(speech)
    for k, (symbol, start, end, _) in enumerate(named):
        if symbol not in signal.SILENT and next((s for s, a, b, _ in named[k + 1:] if b > a), ".") in signal.SILENT:
            out[int(start * signal.RATE):int(end * signal.RATE)] *= 0.1
    return out


def equal_pauses(audio, speech):
    gaps = signal.pauses(audio)
    out, at = [], 0
    for a, b in gaps:
        out += [audio[at:int(a * signal.RATE)], np.zeros(int(0.4 * signal.RATE))]
        at = int(b * signal.RATE)
    return np.concatenate([*out, audio[at:]])


def no_pauses(audio, speech):
    out, at = [], 0
    for a, b in signal.pauses(audio):
        out.append(audio[at:int((a + 0.02) * signal.RATE)])
        at = int((b - 0.02) * signal.RATE)
    return np.concatenate([*out, audio[at:]])


def pulse_voice(irregular=False, seconds=2.0, hertz=120.0):
    pick, audio, at = np.random.default_rng(0), np.zeros(int(seconds * signal.RATE)), 0.0
    k = 0
    while at < len(audio) - 1:
        late = irregular and at > len(audio) - 0.3 * signal.RATE
        audio[int(at)] = 0.5 if late and k % 2 else 1.0
        rate = 55.0 if late else hertz
        at += signal.RATE / rate * (1 + (0.12 * pick.standard_normal() if late else 0))
        k += 1
    response = np.exp(-np.arange(400) / 60) * np.sin(2 * np.pi * 600 * np.arange(400) / signal.RATE)
    return np.convolve(audio, response)[:len(audio)] * 0.5


SETTINGS = (
    ("no pitch movement", {"pitch_range": 0.0}, "F0 spread st", -1, None), ("pitch 3 semitones up", {"semitones": 3.0}, "F0 median Hz", 1, 2 ** (3 / 12)),
    ("speed 1.3", {"speed": 1.3}, "sounds per s", 1, 1.3), ("pauses 20 dB quieter", {"quiet": 20.0}, "pause floor dB", 1, None),
)
AUDIO = (
    ("white noise 25 dB below speech", noisy, "floor", -1), ("clipping", clipped, "clipped", 1), ("low-pass 3 kHz", low_pass, "high band", -1),
    ("equal pauses", equal_pauses, "pause cv", -1), ("no pauses", no_pauses, "pause share", -1),
)
TOKENS = (("one word deleted", drop_word, "words lost", 1), ("one word said twice", repeat_word, "words added", 1), ("two words exchanged", mix_words, "WER", 1))


def signs(before, after, way):
    import math

    moved = [b - a for a, b in zip(before, after) if a is not None and b is not None and np.isfinite(a) and np.isfinite(b)]
    hits, size = sum(way * d > 0 for d in moved), sum(d != 0 for d in moved)
    chance = sum(math.comb(size, k) for k in range(hits, size + 1)) / 2 ** size if size else 1.0
    return {"before": float(np.mean([a for a in before if a is not None])), "after": float(np.mean([b for b in after if b is not None])), "moved": f"{hits}/{len(moved)}", "p": chance, "passed": chance < 0.001}


def run(rows, settings=Settings()):
    results = []
    plain = pipeline.measure(rows, settings, ("signal", "whisper", "fast", "times", "quality"))
    again = pipeline.measure(rows, settings._replace(seed=1), ("signal", "whisper", "fast", "times", "quality"))
    null = score.compare(plain, again)
    results.append({"control": "the same text with another noise seed", "kind": "null", "metric": f"{len(null)} metrics", "passed": sum(found["holm"] < 0.01 for found in null.values()) == 0,
                    "flagged": [name for name, found in null.items() if found["holm"] < 0.01]})
    for name, change, metric, way, size in SETTINGS:
        other = pipeline.measure(rows, settings._replace(**change), ("signal",))
        found = score.paired(plain, other, metric)
        results.append({"control": name, "kind": "synthesis", "metric": metric, "before": found["before"], "after": found["after"], "p": found["p"], "expected": found["before"] * size if size else None,
                        "passed": way * found["delta"] > 0 and found["p"] < 0.001 and (size is None or abs(found["after"] / found["before"] / size - 1) < 0.05)})
    for name, change, metric, way in TOKENS:
        other = pipeline.measure([change(row) for row in rows], settings, ("whisper", "fast"))
        for judge in ("Whisper", "FastConformer"):
            found = score.paired(plain, other, f"{metric} {judge}")
            results.append({"control": name, "kind": "sounds", "metric": f"{metric} {judge}", "before": found["before"], "after": found["after"], "p": found["p"], "passed": way * found["delta"] > 0 and found["p"] < 0.001})
    speeches = [pipeline.synthesize(row, settings) for row in rows]
    facts = [signal.describe(speech.audio, both=False) for speech in speeches]
    for name, change, metric, way in AUDIO:
        other = [signal.describe(change(speech.audio.astype(np.float64), speech), both=False) for speech in speeches]
        results.append({"control": name, "kind": "audio", "metric": metric, **signs([f.get(metric) for f in facts], [f.get(metric) for f in other], way)})
    ends = lambda speech: float(np.mean([row["db"] for row in signal.endings(speech)]))
    results.append({"control": "last sounds 20 dB weaker", "kind": "audio", "metric": "last sound dB", **signs([ends(s) for s in speeches], [ends(s._replace(audio=weak_ends(s.audio, s))) for s in speeches], -1)})
    shifted = [{**row, "times": [[a + 60, b + 60, c] for a, b, c in row["times"]]} for row in plain]
    found = score.paired(plain, shifted, "word starts within 40 ms")
    results.append({"control": "word times 60 ms late", "kind": "times", "metric": "word starts within 40 ms", "before": found["before"], "after": found["after"], "p": found["p"], "passed": found["delta"] < 0 and found["p"] < 0.001})
    good, creaky = (signal.describe(np.r_[pulse_voice(flag), np.zeros(4800)], both=True) for flag in (False, True))
    results.append({"control": "made pulses with irregular 55 Hz ends", "kind": "made", "metric": "jitter end", "before": good["jitter end"], "after": creaky["jitter end"], "passed": creaky["jitter end"] > 3 * good["jitter end"] and abs(good["f0 median"] - 120) < 2})
    return results, null


def calibrate(reader, share=0.01):
    from evaluation.pipeline import corpus

    limits = {kind: round(float(np.quantile([value for record in reader for value in lowest(record, kind).values()], share)), 2) for kind in ("vowel", "length", "double", "contrast")}
    path = corpus.ROOT / "evaluation" / "limits.json"
    path.write_text(json.dumps({"limits": limits, "rule": f"the margin that {share:.0%} of the sounds of the ClArTTS test recordings are under", "clips": len(reader)}, indent=1) + "\n", encoding="utf-8")
    score.LIMITS.update(limits)
    return limits
