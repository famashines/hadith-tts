import json
import os
import subprocess
import sys

from evaluation import corpus, gates, pipeline, qaala, score
from evaluation.qaala import CACHE, Settings

FOLDER = corpus.ROOT / "results" / "evaluation"
LINGUISTIC = {("stop sounds lost or changed" if name == "stop sounds wrong" else name): margin for name, margin in gates.RULES["linguistic"].items()}
RULES = {**gates.RULES, "linguistic": LINGUISTIC, "room": {"decay in speech dB/s": 10.0, "SRMR": 0.05, "clicks per minute": 0.5}, "resonance": {"resonance dB": 0.5}}
VOICES = (0, 1)
SUITES = ("regression",)
REPORTED = ("endings added at stops",)


def read(path):
    plan = json.loads(path.read_text(encoding="utf-8"))
    if not plan["better"]:
        raise ValueError("the plan promises no improvement: 'better' is empty")
    for aim in plan["better"]:
        way = score.METRICS[aim["metric"]][1]
        if not way or aim["by"] <= 0 or aim["voice"] not in VOICES:
            raise ValueError(f"{aim}: a promise needs a voice, a metric with a better direction, and 'by' over 0")
    if not plan["blind"].startswith("release-"):
        raise ValueError("'blind' must be a suite made by `evaluate.py corpus blind`")
    for side in ("before", "after"):
        if qaala.digest(CACHE / plan[side]["model"]) != plan[side]["sha256"]:
            raise ValueError(f"the model file of '{side}' does not have the sha256 of the plan")
        for voice in VOICES:
            settings(plan, side, voice)
    return plan


def settings(plan, side, voice):
    return Settings(voice=voice, **plan[side]["settings"][str(voice)]).check()


def committed(path):
    name = path.resolve().relative_to(corpus.ROOT)
    if pipeline.git("status", "--porcelain", "--", str(name)) or not (commit := pipeline.git("log", "-1", "--format=%H", "--", str(name))):
        raise ValueError(f"commit {name} before the measurement: the promise must be older than the result")
    return commit


def unused(plan):
    for path in FOLDER.glob("release-*.json"):
        found = json.loads(path.read_text(encoding="utf-8"))
        if found["version"] != plan["version"] and found["blind"] == plan["blind"]:
            raise ValueError(f"the suite {plan['blind']} was used for {found['version']}; make a new one with `evaluate.py corpus blind`")
        if found["version"] == plan["version"] and found["blind"] and found["after"] != plan["after"]:
            raise ValueError(f"another candidate of {plan['version']} opened {found['blind']}; use a new version number and a new blind suite")


def same(plan, voice):
    return plan["before"]["sha256"] == plan["after"]["sha256"] and settings(plan, "before", voice) == settings(plan, "after", voice)


def measure(plan, side, suite, voice):
    name, wanted = f"release-{plan['version']}-{side}-{suite}-voice{voice}", settings(plan, side, voice)
    try:
        about = pipeline.about(name)
    except FileNotFoundError:
        about = None
    rows = corpus.load(suite)
    if about and about["model"]["sha256"] == plan[side]["sha256"] and about["settings"] == wanted._asdict() and about["processing"] == qaala.fingerprint() \
            and [row["id"] for row in pipeline.load(name)] == [row["id"] for row in rows]:
        return name
    options = [part for key, value in wanted._asdict().items() for part in (f"--{key.replace('_', '-')}", str(value))]
    subprocess.run([sys.executable, "-B", str(corpus.ROOT / "evaluate.py"), "analyze", "--tier", suite, "--open-final", "--name", name, *options],
                   cwd=corpus.ROOT, env={**os.environ, "HADITH_TTS_ONNX": str(CACHE / plan[side]["model"])}, check=True)
    return name


def promised(aim, before, after):
    found = score.paired(before, after, aim["metric"])
    if found is None:
        return None, "no data"
    way = score.METRICS[aim["metric"]][1]
    return found, "pass" if way * found["delta"] >= aim["by"] and min(way * found["low"], way * found["high"]) > 0 else "fail"


def decide(rows):
    return "release" if rows and any(row["group"] == "promise" for row in rows) and all(row["result"] == "pass" for row in rows) else "no release"


def run(path):
    plan, commit = read(path), committed(path)
    unused(plan)
    if not corpus.load(plan["blind"]):
        raise ValueError(f"the corpus has no suite {plan['blind']}")
    rows, reported = [], []

    def add(suite, voice, group, name, limit, found, result):
        keep = None if found is None else {key: found[key] for key in ("before", "after", "delta", "low", "high", "n")}
        rows.append({"suite": suite, "voice": voice, "group": group, "metric": name, "limit": limit, "found": keep, "result": result})

    changed = [voice for voice in VOICES if not same(plan, voice)]
    for suite in (*SUITES, plan["blind"]):
        for voice in changed:
            before, after = (pipeline.load(measure(plan, side, suite, voice)) for side in ("before", "after"))
            for group, name, limit, found, result in gates.judged(before, after, RULES):
                add(suite, voice, group, name, limit, found, result)
            reported += [{"suite": suite, "voice": voice, "metric": name, "found": score.paired(before, after, name)} for name in REPORTED]
            for aim in plan["better"]:
                if aim["voice"] == voice:
                    add(suite, voice, "promise", aim["metric"], aim["by"], *promised(aim, before, after))
        if decide(rows) == "no release":
            break
    for aim in plan["better"]:
        if aim["voice"] not in changed:
            add(None, aim["voice"], "promise", aim["metric"], aim["by"], None, "fail")
    for voice in changed:
        for name, value, limit, result in gates.deployment(CACHE / plan["after"]["model"], voice, settings=settings(plan, "after", voice)):
            rows.append({"suite": None, "voice": voice, "group": "deployment", "metric": name, "limit": limit, "value": value, "result": result})
    opened = any(row["suite"] == plan["blind"] for row in rows)
    found = {"version": plan["version"], "decision": decide(rows), "plan": str(path.resolve().relative_to(corpus.ROOT)), "plan commit": commit, "code commit": pipeline.git("rev-parse", "HEAD"),
             "before": plan["before"], "after": plan["after"], "blind": plan["blind"] if opened else None, "processing": qaala.fingerprint(),
             "same as before": [voice for voice in VOICES if voice not in changed], "rows": rows, "reported": reported}
    FOLDER.mkdir(parents=True, exist_ok=True)
    (FOLDER / f"release-{plan['version']}.json").write_text(json.dumps(found, indent=1, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
    show(found)
    return 0 if found["decision"] == "release" else 1


def show(found):
    for row in found["rows"]:
        if row["result"] != "pass" or row["group"] == "promise":
            values = row["found"]
            numbers = f"{values['before']:.4f} -> {values['after']:.4f}, {values['delta']:+.4f} [{values['low']:+.4f}, {values['high']:+.4f}]" if values else ""
            print(f"{row['result']:9} {row['suite'] or '-':11} voice {row['voice']} {row['group']:10} {row['metric']:28} limit {row['limit']:g}  {numbers}")
    for row in found["reported"]:
        print(f"no limit  {row['suite']:11} voice {row['voice']} {row['metric']}: {row['found']['before']:.4f} -> {row['found']['after']:.4f}")
    counts = {name: sum(row["result"] == name for row in found["rows"]) for name in ("pass", "fail", "not clear", "no data")}
    print(f"{found['version']}: {found['decision'].upper()} ({', '.join(f'{name} {count}' for name, count in counts.items())})")
