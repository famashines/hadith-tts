import collections
import json

import numpy as np

from evaluation import corpus, signal
from evaluation.oracle import DATA
from hadith_tts.phones import SYMBOLS


def rows(split="train"):
    with (DATA / f"{split}.jsonl").open(encoding="utf-8") as file:
        yield from map(json.loads, file)


def run():
    voices = collections.defaultdict(lambda: {"clips": 0, "seconds": 0.0, "sounds": collections.Counter(), "pairs": set(), "pause": collections.defaultdict(list), "long": [], "short": [], "stressed": 0})
    for row in rows():
        own = voices[row["speaker"]]
        symbols, sizes = [SYMBOLS[token] for token in row["tokens"]], np.array(row["durations"]) * signal.STEP
        own["clips"] += 1
        own["seconds"] += float(sizes.sum())
        own["stressed"] += any(row["stress"])
        said = [symbol for symbol in symbols if symbol not in signal.SILENT]
        own["sounds"].update(said)
        own["pairs"] |= set(zip(said, said[1:]))
        for k, (symbol, size) in enumerate(zip(symbols, sizes)):
            if symbol == "," and 0 < k < len(symbols) - 1:
                group = [j for j in range(max(0, k - 1), min(len(symbols), k + 2)) if symbols[j] in signal.SILENT]
                own["pause"][","].append(float(1000 * sizes[group].sum()))
            elif symbol.endswith("ː"):
                own["long"].append(float(1000 * size))
            elif symbol in signal.VOWELS:
                own["short"].append(float(1000 * size))
    needed = collections.Counter(tuple(feature.split(" ")[1:]) for row in corpus.load("regression") for feature in row["features"] if feature.startswith("pair "))
    result = {}
    for speaker, own in voices.items():
        total = sum(own["sounds"].values())
        commas = np.array([ms for ms in own["pause"][","] if ms > 50])
        result[speaker] = {"clips": own["clips"], "hours": own["seconds"] / 3600, "sounds": total, "rarest sounds": [(sound, count) for sound, count in sorted(own["sounds"].items(), key=lambda item: item[1])[:8]],
                           "sound pairs": len(own["pairs"]), "pairs of the regression suite not in the training clips": sum(pair not in own["pairs"] for pair in needed), "pairs of the regression suite": len(needed),
                           "comma pauses": len(commas), "comma ms": [float(value) for value in np.percentile(commas, (5, 25, 50, 75, 95))] if len(commas) else None, "comma CV": float(commas.std() / commas.mean()) if len(commas) else None,
                           "commas with no pause": float(np.mean([ms <= 50 for ms in own["pause"][","]])) if own["pause"][","] else None, "long vowel ms": float(np.mean(own["long"])), "short vowel ms": float(np.mean(own["short"])), "clips with a stress label": own["stressed"]}
    return result
