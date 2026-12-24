import statistics
import time

import numpy as np

from evaluation import pipeline, score

RULES = {
    "linguistic": {"WER Whisper": 0.005, "WER FastConformer": 0.005, "PER phones": 0.004, "stop sounds wrong": 0.03, "vowel doubtful": 0.004, "vowel doubtful wav2vec2": 0.004, "double doubtful": 0.004, "contrast doubtful": 0.004,
                   "words lost FastConformer": 0.003, "words repeated": 0.001, "WER names": 0.01, "first word wrong": 0.02, "last word wrong": 0.02},
    "acoustic": {"HNR dB": 0.5, "CPP dB": 0.5, "low F0 at ends": 0.03, "last consonant dB": 1.0, "pause floor dB": 3.0, "joint level step dB": 0.3, "raw peak dBFS": 0.3},
    "prosody": {"pause share": 0.02, "same contour": 0.05, "pause CV": 0.03, "phrase range st": 0.5, "pauses per minute": 1.5},
    "timing": {"word starts within 40 ms": 0.01},
    "quality": {"UTMOS": 0.05, "DNSMOS SIG": 0.05},
}
KEPT = {"sounds per s": 0.8, "F0 median Hz": 6.0, "LUFS": 1.5}
LIMITS = {"parameters": 5_000_000, "megabytes": 25.0, "times real time": 30.0, "times real time, full path": 30.0}


def verdict(found, margin, way):
    low, high = sorted((-way * found["low"], -way * found["high"]))
    worse = -way * found["delta"]
    if high <= margin:
        return "pass"
    return "fail" if low > 0 and worse > margin else "not clear"


def judged(before, after, rules=RULES):
    rows = []
    for group, metrics in rules.items():
        for name, margin in metrics.items():
            found = score.paired(before, after, name)
            rows.append((group, name, margin, found, "no data" if found is None else verdict(found, margin, score.METRICS[name][1])))
    for name, margin in KEPT.items():
        found = score.paired(before, after, name)
        kept = None if found is None else "pass" if max(abs(found["low"]), abs(found["high"])) <= margin else "fail" if min(abs(found["low"]), abs(found["high"])) > margin else "not clear"
        rows.append(("kept", name, margin, found, kept or "no data"))
    return rows


def artifact(name):
    from pathlib import Path

    from evaluation.qaala import MODEL, digest

    model = pipeline.about(name)["model"]
    places = [Path(model["path"])] if model.get("path") else [MODEL]
    for path in places:
        if path.exists() and digest(path) == model["sha256"]:
            return path
    raise ValueError(f"the model of the run {name} ({model['file']}, sha256 {model['sha256'][:12]}) is not at {', '.join(map(str, places))}; set HADITH_TTS_ONNX to it and measure again")


def deployment(model, voice=1, texts=12, settings=None):
    import onnx
    import onnxruntime as ort

    from evaluation import corpus, qaala

    path = model
    size = sum(int(np.prod(weight.dims)) for weight in onnx.load(path).graph.initializer)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    one, speeds, full = np.array([1.0], np.float32), [], []
    rows = corpus.load("smoke")[:texts]
    settings = (settings or qaala.Settings(voice=voice))._replace(voice=voice)

    def speak(part):
        ids = np.array([part], np.int64)
        return session.run(["audio", "durations"], {"tokens": ids, "stress": np.zeros_like(ids), "voice": np.array([voice], np.int64), "speed": one, "pitch_shift": one * 0, "pitch_range": one})

    def process(row, outputs):
        pieces = []
        for part, gap, (audio, frames) in zip(row["parts"], row["gaps"], outputs):
            pieces += [qaala.processed(audio[0], part, frames[0], settings), np.zeros(gap, np.float32)]
        return qaala.synth.finished(np.concatenate(pieces), settings.tail, settings.cut, settings.voice, *qaala.weights([(part, frames[0]) for part, (_, frames) in zip(row["parts"], outputs)], row["gaps"], settings))

    speak(rows[0]["parts"][0])
    for _ in range(3):
        start = time.perf_counter()
        outputs = [[speak(part) for part in row["parts"]] for row in rows]
        model_time = time.perf_counter() - start
        seconds = sum(audio.shape[1] for found in outputs for audio, _ in found) / 24000
        start = time.perf_counter()
        joined = [process(row, found) for row, found in zip(rows, outputs)]
        speeds.append(seconds / model_time)
        full.append(sum(map(len, joined)) / 24000 / (model_time + time.perf_counter() - start))
    found = {"parameters": size, "megabytes": path.stat().st_size / 1e6, "times real time": statistics.median(speeds), "times real time, full path": statistics.median(full)}
    return [(name, value, LIMITS[name], "pass" if (value >= LIMITS[name] if name.startswith("times real time") else value <= LIMITS[name]) else "fail") for name, value in found.items()]


def check(before, after):
    from evaluation.qaala import Settings

    rows = judged(pipeline.load(before), pipeline.load(after))
    for group, name, margin, found, result in rows:
        numbers = "" if found is None else f"{found['before']:.4f} -> {found['after']:.4f}, {found['delta']:+.4f} [{found['low']:+.4f}, {found['high']:+.4f}]"
        print(f"{result:9} {group:10} {name:28} margin {margin:g}  {numbers}")
    about = pipeline.about(after)
    settings = Settings(**{name: value for name, value in about["settings"].items() if name in Settings._fields})
    for name, value, limit, result in deployment(artifact(after), settings.voice, settings=settings):
        print(f"{result:9} {'deployment':10} {name:28} limit {limit:g}  {value:,.1f}")
        rows.append(("deployment", name, limit, None, result))
    results = {row[-1] for row in rows}
    return 1 if "fail" in results else 2 if results & {"not clear", "no data"} else 0
