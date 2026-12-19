import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile

from evaluation import corpus, pipeline, score, signal
from evaluation.qaala import Settings
from hadith_tts import frontend, hadith
from hadith_tts.phones import SYMBOL_TO_ID

DUMP = "import json,sys; from hadith_tts import frontend; print(json.dumps([[list(p.sounds.symbols) for p in frontend.cut(t)] for t in json.load(sys.stdin)]))"


def said_at(commit, texts):
    with tempfile.TemporaryDirectory() as folder:
        packed = subprocess.run(["git", "archive", commit, "hadith_tts"], cwd=corpus.ROOT, capture_output=True, check=True).stdout
        tarfile.open(fileobj=io.BytesIO(packed)).extractall(folder, filter="data")
        return json.loads(subprocess.run([sys.executable, "-c", DUMP], cwd=folder, input=json.dumps(texts), capture_output=True, text=True, check=True, env={**os.environ, "PYTHONPATH": folder, "HADITH_TTS_DATA": str(hadith.DATA)}).stdout)


def changed(commit, limit=60):
    books, closed = corpus.books(), {row["cluster"] for row in corpus.load("final")}
    groups, seen, found, total = corpus.clusters(books), set(), [], 0
    for (book, number, text), cluster, old in zip(books, groups, said_at(commit, [text for *_, text in books]), strict=True):
        parts = frontend.cut(text)
        new = [list(part.sounds.symbols) for part in parts]
        if old == new:
            continue
        total += 1
        if [len(part) for part in old] == [len(part) for part in new] and cluster not in closed | seen and sum(map(len, old)) < 400 and len(found) < limit:
            seen.add(cluster)
            found.append({"id": f"{book}-{number}", "tier": "repair", "book": book, "number": number, "cluster": cluster, "text": text, "new": new, "old": old, "gaps": frontend.silences(parts)})
    return found, total


def run(commit):
    from evaluation import evaluators as V

    rows, total = changed(commit)
    pipeline.log(f"{total} hadith have other sounds than at {commit}; {len(rows)} are measured")
    sides = {name: [{**row, "symbols": row[key], "parts": [[SYMBOL_TO_ID[s] for s in part] for part in row[key]]} for row in rows] for name, key in (("before", "old"), ("after", "new"))}
    found = {"commit": commit, "changed": total, "texts": len(rows), "fit": {}, "ms": {}}
    for name, own in sides.items():
        pipeline.measure(own, Settings(), ("signal", "whisper", "fast", "phones", "vowels", "times", "quality"), f"repair-{name}")
        audios, options, sizes = [], [], []
        for row in own:
            speech = pipeline.synthesize(row, Settings())
            for part, piece in enumerate(pipeline.pieces(speech)):
                if row["old"][part] != row["new"][part]:
                    audios.append(piece)
                    options.append([pipeline.marked(row["new"][part]), pipeline.marked(row["old"][part])])
            flat = [a != b for old, new in zip(row["old"], row["new"]) for a, b in zip(old, new)]
            sizes += [1000 * signal.STEP * float(size) for moved, size in zip(flat, speech.durations) if moved]
        margins = [-values[1] for values in V.choices(audios, options)]
        found["fit"][name] = {"parts": len(margins), "new sounds fit better": sum(value > 0 for value in margins), "margins": margins}
        found["ms"][name] = [len(sizes), sum(sizes) / len(sizes)]
    V.release()
    found["metrics"] = score.compare(pipeline.load("repair-before"), pipeline.load("repair-after"))
    return found
