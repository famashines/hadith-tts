import collections
import statistics

import numpy as np

from evaluation import phonetics, pipeline, qaala, signal
from evaluation.qaala import Settings
from hadith_tts import frontend

SAID = frozenset("قال قالت فقال فقالت قالوا فقالوا يقول تقول قلت فقلت وقال وقالت".split())
CHAIN = frozenset("عن حدثنا حدثني أخبرنا أخبرني أنبأنا سمعت أن ثنا وحدثنا وحدثني وأخبرنا".split())
QUOTES = frozenset("\"“”«»'‘’")


def follows(between, word):
    if QUOTES & set(between):
        return "at a quotation mark"
    if "." in between or "؟" in between or "!" in between:
        return "at the end of a sentence"
    return "before a speech verb" if word in SAID else "before a link of the chain" if word in CHAIN else "other places"


def pauses(row, settings=Settings(), least=100):
    source, parts = qaala.parts_of(row["text"], settings, (row["book"], row["number"]))
    speech = pipeline.synthesize(pipeline.rows_for(row, settings), settings)
    durations = [speech.durations[speech.parts == part].tolist() for part in range(len(parts))]
    words = frontend.timeline(source, parts, durations).words
    return [{"id": row["id"], "ms": after.start_ms - before.end_ms, "place": follows(source.text[before.end:after.start], phonetics.bare(source.text[after.start:after.end]).strip(".,،؛:\"“”")), "mark": next((mark for mark in source.text[before.end - 1:after.start] if mark in "،,.؟!:؛"), "none")}
            for before, after in zip(words, words[1:]) if after.start_ms - before.end_ms >= least], chain_facts(row, words, speech)


def chain_facts(row, words, speech):
    spoken, regions = pipeline.asr_reference(row)
    if len(spoken) != sum(word.count for word in words) or not regions["isnad"] or len(regions["matn"]) < 8:
        return None
    cut, at, split = len(regions["isnad"]), 0, None
    for word in words:
        if at >= cut:
            split = word.start_ms / 1000
            break
        at += word.count
    if split is None:
        return None
    vowel, starts = signal.vowel_frames(speech), np.repeat(speech.starts / signal.RATE, speech.durations)
    found = {}
    for name, keep, sounds in (("isnad", starts < split, speech.starts / signal.RATE < split), ("matn", starts >= split, speech.starts / signal.RATE >= split)):
        chosen = signal.tones(speech.pitch[keep & vowel])
        size = [(symbol not in signal.SILENT, frames * signal.STEP) for symbol, frames, own in zip(speech.symbols, speech.durations, sounds) if own]
        talk = sum(seconds for said, seconds in size if said)
        found[name] = {"pitch": float(np.median(chosen)), "spread": float(chosen.std()), "rate": sum(said for said, _ in size) / talk, "pause share": 1 - talk / sum(seconds for _, seconds in size)}
    return found


def stressed(symbols, durations, pitch, audio):
    edges, found = np.r_[0, np.cumsum(durations)], []
    phrase, words, current = [], [], []
    for k, symbol in enumerate([*symbols, "<eos>"]):
        if symbol not in signal.SILENT:
            current.append(k)
            continue
        if current:
            words.append(current)
            current = []
        if symbol != "<sp>" and words:
            phrase.append(words)
            words = []
    for words in phrase:
        rows = []
        for number, word in enumerate(words[:-1]):
            sounds = [symbols[k] for k in word]
            try:
                parts, main = phonetics.syllables(sounds), phonetics.stress(sounds)
            except (ValueError, IndexError):
                continue
            if len(parts) < 2 or main is None:
                continue
            at = 0
            for place, part in enumerate(parts):
                vowel = next((at + j for j, sound in enumerate(part) if sound in signal.VOWELS), None)
                at += len(part)
                if vowel is None or place == len(parts) - 1:
                    continue
                a, b = edges[word[vowel]], edges[word[vowel] + 1]
                piece = audio[a * signal.HOP:b * signal.HOP].astype(np.float64)
                if b > a and len(piece):
                    rows.append({"main": place == main, "long": symbols[word[vowel]].endswith("ː"), "ms": 1000 * (b - a) * signal.STEP,
                                 "st": float(np.nanmean(signal.tones(pitch[a:b]))), "db": float(signal.db((piece ** 2).mean()))})
        if len(rows) > 3:
            middle = {name: float(np.nanmedian([row[name] for row in rows])) for name in ("st", "db")}
            found += [{**row, **{name: row[name] - middle[name] for name in middle}} for row in rows]
    return found


def prominence(rows):
    result = {}
    for label, long in (("short", False), ("long", True)):
        groups = [[row for row in rows if row["long"] == long and row["main"] == main] for main in (True, False)]
        if min(map(len, groups)) > 20:
            result[label] = {"n": [len(group) for group in groups], **{name: [float(np.nanmean([row[name] for row in group])) for group in groups] for name in ("ms", "st", "db")}}
    return result


def run(rows, settings=Settings()):
    gaps, chains, stress = [], [], []
    for row in rows:
        own, facts = pauses(row, settings)
        gaps += own
        chains += [facts] if facts else []
        speech = pipeline.synthesize(pipeline.rows_for(row, settings), settings)
        at = 0
        for part, gap in enumerate(speech.gaps):
            chosen = speech.parts == part
            sizes = speech.durations[chosen]
            frames = int(sizes.sum())
            begin = int(speech.durations[speech.parts < part].sum())
            stress += stressed([s for s, keep in zip(speech.symbols, chosen) if keep], sizes, speech.pitch[begin:begin + frames], speech.audio[at:at + frames * signal.HOP])
            at += frames * signal.HOP + int(gap)
    table = collections.defaultdict(list)
    for gap in gaps:
        table[gap["place"]].append(gap["ms"])
    regions = {name: {key: [statistics.fmean(chain[name][key] for chain in chains), statistics.stdev(chain["matn"][key] - chain["isnad"][key] for chain in chains)] for key in chains[0][name]} for name in ("isnad", "matn")} if len(chains) > 2 else {}
    return {"pauses": {place: {"n": len(ms), "mean": statistics.fmean(ms), "median": statistics.median(ms), "low": float(np.percentile(ms, 5)), "high": float(np.percentile(ms, 95)), "cv": statistics.pstdev(ms) / statistics.fmean(ms)} for place, ms in table.items()},
            "regions": regions, "hadith with a chain and a matn": len(chains), "stress": prominence(stress)}


def teacher(limit=None):
    from evaluation import oracle
    from hadith_tts.phones import SYMBOLS

    found = {}
    net = oracle.network()
    for condition in ("teacher", "all from the student"):
        rows = []
        for row, stored in oracle.clips("validation", limit=limit):
            wave, durations = oracle.speak(net, row, stored, condition)
            wave = np.asarray(wave, np.float64)
            pitch = signal.praat_pitch(wave)
            pitch = np.r_[pitch, np.full(max(0, sum(durations) - len(pitch)), np.nan)]
            rows += stressed([SYMBOLS[token] for token in row["tokens"]], np.array(durations), pitch, wave)
        found[condition] = prominence(rows)
    return found
