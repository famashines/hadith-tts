import collections
import hashlib
import itertools
import json
import subprocess
from pathlib import Path

import numpy as np

from evaluation import corpus, gates, pipeline, qaala, score, signal
from evaluation.qaala import HOME, Settings

CHEAP = ("spectrum",)
REFERENCES = HOME / "qe23" / "references.json"


def use(revision):
    global SPEC_PATH, SPEC, FOLDER, RESULTS, REPORT, FROZEN, PREFIX, RULES, MARGINS, PHONE
    first = revision == 1
    SPEC_PATH = Path(__file__).parent / ("qe23.json" if first else f"qe23-{revision}.json")
    SPEC = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    FOLDER = HOME / "qe23" / ("" if first else f"revision-{revision}")
    RESULTS = corpus.ROOT / "results" / "evaluation" / "qe23" / ("" if first else f"revision-{revision}")
    REPORT = corpus.ROOT / "results" / "evaluation" / ("qe23.md" if first else f"qe23-revision-{revision}.md")
    FROZEN = RESULTS / "frozen.json"
    PREFIX = "qe23" if first else f"qe23r{revision}"
    RULES = SPEC["rules"]
    MARGINS, PHONE = RULES["fricative acoustic margins"], RULES["phoneme recognition margin"]


use(1)


def slug(label):
    return label.replace(",", "").replace(" ", "-")


def grid_label(hz, cut, q, tail, spare=0):
    return f"{hz:g} Hz {cut:g} dB Q {q:g} tail {tail:g}" + (f" spared {spare:g} ms" if spare else "")


def configurations():
    found = dict(SPEC["controls"])
    grid = SPEC["grid"]
    for hz, cut, q, tail, spare in itertools.product(grid["band_hz"], grid["band_db"], grid["band_q"], grid["tail"], grid.get("band_spare", [0])):
        found[grid_label(hz, cut, q, tail, spare)] = {"band_hz": hz, "band_db": cut, "band_q": q, "tail": tail, **({"band_spare": spare} if spare else {})}
    return found


def settings_of(change, seed=0):
    return Settings(voice=1, seed=seed)._replace(**{name: float(value) for name, value in change.items()}).check()


def in_grid(label):
    return label not in SPEC["controls"]


def keep(name, value):
    FOLDER.mkdir(parents=True, exist_ok=True)
    (FOLDER / f"{name}.json").write_text(json.dumps(value, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    return value


def kept(name):
    path = FOLDER / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def run_name(suite, label, seed=0):
    return f"{PREFIX}-{suite}-{slug(label)}" + (f"-seed{seed}" if seed else "")


def measured(rows, suite, label, stages, seed=0):
    name = run_name(suite, label, seed)
    path = pipeline.RUNS / name / "run.json"
    if path.exists():
        about = pipeline.about(name)
        wanted = settings_of(configurations()[label], seed)._asdict()
        if about["settings"] == wanted and about.get("processing") == qaala.fingerprint() and about.get("stages") == list(stages) and about["texts"] == len(rows):
            return pipeline.load(name)
    found = pipeline.measure(rows, settings_of(configurations()[label], seed), stages, name)
    about = pipeline.about(name)
    (pipeline.RUNS / name / "run.json").write_text(json.dumps({**about, "stages": list(stages), "experiment": f"{SPEC['experiment']} revision {SPEC['revision']}", "configuration": label},
                                                              indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return found


def interval(pairs, clusters, count=4000):
    pairs = np.asarray(pairs, float)
    draws = [score.ratio(pairs[draw], 0) for draw in score.resamples(len(pairs), clusters, count)]
    return float(score.ratio(pairs, 0)), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def verdict(low, high, margin, n=None, least=0):
    if n is not None and n < least:
        return "too few"
    if -margin <= low and high <= margin:
        return "pass"
    return "fail" if low > margin or high < -margin else "not clear"


def one_sided(low, high, margin, way, n=None, least=0):
    if n is not None and n < least:
        return "too few"
    worse_low, worse_high = sorted((way * low, way * high))
    return "pass" if worse_high <= margin else "fail" if worse_low > margin else "not clear"


def resonance_change(before, after):
    found = score.paired(before, after, "resonance dB")
    reduction, low, high = -found["delta"], -found["high"], -found["low"]
    target = RULES["resonance target"]
    return {"before": found["before"], "after": found["after"], "reduction": reduction, "low": low, "high": high, "n": found["n"],
            "target": reduction >= target["mean reduction dB"] and low >= target["lower bound of the 95% interval dB"]}


def out_of_band(before, after):
    changes = []
    for a, b in zip(before, after, strict=True):
        left, right = a.get("spectrum", {}).get("ltas voiced"), b.get("spectrum", {}).get("ltas voiced")
        if left and right:
            edges = np.arange(len(left)) * signal.FINE
            keep_ = (edges < 3000) | (edges >= 4500)
            changes.append(float(np.abs(np.array(right) - np.array(left))[keep_].mean()))
    return float(np.mean(changes))


def token_pairs(before, after):
    table = collections.defaultdict(list)
    for k, (a, b) in enumerate(zip(before, after, strict=True)):
        rows_a = {row["token"]: row for row in a["spectrum"]["fricative rows"]}
        for row in b["spectrum"]["fricative rows"]:
            if row["token"] in rows_a:
                table[row["sound"]].append((k, a.get("cluster", k), rows_a[row["token"]], row))
    return table


def fricative_checks(before, after, by=None):
    found = {}
    for sound, pairs in sorted(token_pairs(before, after).items()):
        groups = collections.defaultdict(list)
        for k, cluster, a, b in pairs:
            groups[(by(a) if by else "all")].append((k, cluster, a, b))
        for group, members in groups.items():
            row = {"n": len(members)}
            for name, margin in (("cv", MARGINS["C/V level dB"]), ("centroid", MARGINS["centroid Hz"])):
                usable = [(k, cluster, b[name] - a[name]) for k, cluster, a, b in members if a.get(name) is not None and b.get(name) is not None]
                if len(usable) < 2:
                    row[name] = {"n": len(usable), "verdict": "too few"}
                    continue
                texts = sorted({k for k, *_ in usable})
                index = {k: j for j, k in enumerate(texts)}
                sums = np.zeros((len(texts), 2))
                clusters = [None] * len(texts)
                for k, cluster, change in usable:
                    sums[index[k]] += (change, 1)
                    clusters[index[k]] = cluster
                mean, low, high = interval(sums, clusters, 2000)
                checked = one_sided(low, high, margin, -1, len(usable), MARGINS["minimum tokens"]) if name == "cv" else verdict(low, high, margin, len(usable), MARGINS["minimum tokens"])
                row[name] = {"n": len(usable), "mean": mean, "low": low, "high": high, "verdict": checked}
            row["band"] = float(np.mean([b["band"] - a["band"] for *_, a, b in members]))
            row["spread"] = float(np.mean([b["spread"] - a["spread"] for *_, a, b in members]))
            found[f"{sound}" if by is None else f"{sound} | {group}"] = row
    return found


def failed(checks):
    return sorted(name for name, row in checks.items() if any(row[key]["verdict"] == "fail" for key in ("cv", "centroid")))


def unclear(checks):
    return sorted(name for name, row in checks.items() if any(row[key]["verdict"] in ("not clear", "too few") for key in ("cv", "centroid")))


def reference_sounds(symbols):
    tagged = []
    for k, symbol in enumerate(symbols):
        if symbol not in signal.SILENT:
            tagged.append((symbol, k))
        elif symbol != "<sp>" and tagged and tagged[-1][0] != "|":
            tagged.append(("|", None))
    tagged = tagged[:-1] if tagged and tagged[-1][0] == "|" else tagged
    normal = []
    for j, (sound, k) in enumerate(tagged):
        following = tagged[j + 1] if j + 1 < len(tagged) else (None, None)
        if sound in ("uː", "iː") and following[0] == ("w" if sound == "uː" else "j"):
            normal += [(sound[0], k), (following[0], following[1])]
        else:
            normal.append(("l" if sound == "ɫ" else sound, k))
    found, last, at = [], set(), 0
    for sound, k in normal:
        if sound == "|":
            last.add(at - 1)
        else:
            found.append((sound, k))
            at += 1
    expected = score.unmarked(score.normal_sounds(pipeline.marked(symbols)))
    assert [sound for sound, _ in found] == expected[0] and last | {at - 1} == expected[1], "the per-phoneme table no longer follows score.unmarked"
    return found, last | {at - 1}


def phoneme_table(runs, rows, by=None):
    where = {row["id"]: row for row in rows}
    texts = [record["id"] for record in runs[0] if record.get("phones")]
    tables = []
    for run in runs:
        named = {record["id"]: record for record in run}
        table = collections.defaultdict(lambda: np.zeros((len(texts), 2)))
        for t, name in enumerate(texts):
            row, record = where[name], named[name]
            wrong = collections.defaultdict(set)
            for part, i, a, b in record["phones"]["wrong"]:
                if i is not None:
                    wrong[part].add(i)
            for part, symbols in enumerate(row["symbols"]):
                sounds, last = reference_sounds(symbols)
                place = {r["at"]: r for r in signal.places(symbols)}
                for i, (sound, k) in enumerate(sounds):
                    if i in last:
                        continue
                    group = sound if by is None else f"{sound} | {by(place.get(k, {}))}"
                    table[group][t] += (i in wrong[part], 1)
        tables.append(table)
    clusters = [where[name]["cluster"] if where[name]["cluster"] is not None else name for name in texts]
    return tables, clusters


def phoneme_checks(before, after, rows, sounds=signal.SAFETY, by=None):
    (left, right), clusters = phoneme_table([before, after], rows, by)
    found = {}
    for group in sorted(set(left) | set(right)):
        if group.split(" | ")[0] not in sounds:
            continue
        a, b = left[group], right[group]
        n = int(a[:, 1].sum())
        if not n:
            continue
        draws = [score.ratio(b[draw], 0) - score.ratio(a[draw], 0) for draw in score.resamples(len(a), clusters, 2000)]
        delta, low, high = float(score.ratio(b, 0) - score.ratio(a, 0)), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))
        found[group] = {"n": n, "before": float(score.ratio(a, 0)), "after": float(score.ratio(b, 0)), "delta": delta, "low": low, "high": high,
                        "verdict": one_sided(low, high, PHONE["error rate"], 1, n, PHONE["minimum uses"])}
    return found


def gate_rows(before, after):
    return [{"group": group, "metric": name, "margin": margin, "verdict": result, **({key: found[key] for key in ("before", "after", "delta", "low", "high", "n")} if found else {})}
            for group, name, margin, found, result in gates.judged(before, after)]


def gate_ok(rows, strict=("linguistic", "timing")):
    bad = [row for row in rows if row["verdict"] == "fail" or row["group"] in strict and row["verdict"] in ("not clear", "no data")]
    return not bad, [f"{row['metric']}: {row['verdict']}" for row in bad]


def levels_ok(before, after):
    pairs = [(a["spectrum"]["levels"], b["spectrum"]["levels"]) for a, b in zip(before, after, strict=True)]
    lufs = np.array([b["lufs"] - a["lufs"] for a, b in pairs])
    return {"LUFS change": float(lufs.mean()), "LUFS change range": [float(lufs.min()), float(lufs.max())], "largest true peak": max(b["true peak"] for _, b in pairs),
            "clipped": sum(b["clipped"] for _, b in pairs), "largest peak": max(b["peak"] for _, b in pairs),
            "ok": abs(lufs.mean()) <= gates.KEPT["LUFS"] and max(b["true peak"] for _, b in pairs) <= -1.0 and sum(b["clipped"] for _, b in pairs) == 0 and max(b["peak"] for _, b in pairs) < 20 * np.log10(0.99) - 0.01}


def references_stage():
    from evaluation import references

    if REFERENCES.exists():
        return json.loads(REFERENCES.read_text(encoding="utf-8"))
    _lines, clips = references.reader()
    reader = [signal.resonance(audio) for audio in clips]
    pilot = [row for row in references.texts(("part", "name", "h3")) if (references.PILOT / "voxcpm2-vb1s2" / f"{row['id']}.wav").exists()]
    teacher = [signal.resonance(references.wave(references.PILOT / "voxcpm2-vb1s2" / f"{row['id']}.wav")) for row in pilot]
    student = [signal.resonance(references.own(row, Settings(voice=1))) for row in pilot]
    student_raw = [signal.resonance(references.own(row, Settings(voice=1, lift=0.0, tail=0.0))) for row in pilot]
    rows = corpus.load("development")
    voice0 = pipeline.measure(rows, Settings(voice=0), CHEAP, "qe23-development-voice0")
    values = lambda found: [row["resonance"] for row in found if row.get("resonance") is not None]
    paired = [(s["resonance"], t["resonance"], r["resonance"]) for s, t, r in zip(student, teacher, student_raw) if None not in (s["resonance"], t["resonance"], r["resonance"])]
    pairs = np.array(paired)
    draws = [np.mean(pairs[draw, 0] - pairs[draw, 1]) for draw in score.resamples(len(pairs), None, 4000)]
    summary = lambda v: {"n": len(v), "mean": float(np.mean(v)), "p10": float(np.percentile(v, 10)), "p50": float(np.percentile(v, 50)), "p90": float(np.percentile(v, 90))}
    found = {
        "reader": summary(values(reader)), "teacher": summary(values(teacher)), "voice 1 on the pilot texts": summary(values(student)), "voice 1 raw on the pilot texts": summary(values(student_raw)),
        "voice 0": summary([row["spectrum"]["resonance"] for row in voice0 if row["spectrum"].get("resonance") is not None]),
        "student minus teacher": {"n": len(pairs), "mean": float((pairs[:, 0] - pairs[:, 1]).mean()), "low": float(np.percentile(draws, 2.5)), "high": float(np.percentile(draws, 97.5))},
        "processing minus raw": float((pairs[:, 0] - pairs[:, 2]).mean()),
        "voicing": "audio only, the rule of evaluation/qe23.json", "pilot texts": [row["id"] for row in pilot],
        "ltas": {"reader": np.mean([row["ltas voiced"] for row in reader if row.get("ltas voiced")], 0).tolist(),
                 "teacher": np.mean([row["ltas voiced"] for row in teacher if row.get("ltas voiced")], 0).tolist(),
                 "voice 1": np.mean([row["ltas voiced"] for row in student if row.get("ltas voiced")], 0).tolist(),
                 "voice 0": np.mean([row["spectrum"]["ltas voiced"] for row in voice0 if row["spectrum"].get("ltas voiced")], 0).tolist()},
    }
    REFERENCES.write_text(json.dumps(found, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    return found


def valid(rows, label):
    base, other = settings_of({}), settings_of(configurations()[label])
    problems = []
    for row in rows:
        a, b = pipeline.synthesize(row, base), pipeline.synthesize(row, other)
        if len(a.audio) != len(b.audio):
            problems.append(f"{row['id']}: sample count {len(b.audio)} against {len(a.audio)}")
        if not np.isfinite(b.audio).all():
            problems.append(f"{row['id']}: values that are not finite")
        if not (np.array_equal(a.durations, b.durations) and np.array_equal(a.raw, b.raw)):
            problems.append(f"{row['id']}: the raw audio or the durations changed")
    return problems


def smoke():
    rows = corpus.load("smoke")
    base = measured(rows, "smoke", "released", CHEAP)
    found = {}
    for label in configurations():
        run = measured(rows, "smoke", label, CHEAP)
        found[label] = {"problems": valid(rows, label), "levels": levels_ok(base, run), "out of band dB": out_of_band(base, run)}
        found[label]["passed"] = not found[label]["problems"] and found[label]["levels"]["ok"] and (found[label]["out of band dB"] < 0.5 or label == "too strong cut")
        pipeline.log(f"smoke {label}: {'pass' if found[label]['passed'] else 'FAIL'}")
    return keep("smoke", found)


def rank(label, row, reader):
    change = configurations()[label]
    inside = reader["p10"] <= row["resonance"]["after"] <= reader["p90"]
    return (not inside, round(row["out of band dB"], 3), change["band_db"], -change["band_q"], change["tail"] > 0)


def cheap_stage(rows, reader):
    base = measured(rows, "development-cheap", "released", CHEAP)
    found = {}
    for label in configurations():
        run = measured(rows, "development-cheap", label, CHEAP)
        if label == "released":
            continue
        resonance = resonance_change(base, run)
        checks = fricative_checks(base, run)
        row = {"resonance": resonance, "over-correction": resonance["after"] < reader["p10"], "inside reader range": reader["p10"] <= resonance["after"] <= reader["p90"],
               "out of band dB": out_of_band(base, run), "levels": levels_ok(base, run), "fricatives": checks, "fricatives failed": failed(checks), "fricatives not clear": unclear(checks)}
        row["passed"] = resonance["target"] and not row["over-correction"] and row["levels"]["ok"] and not row["fricatives failed"]
        found[label] = row
        pipeline.log(f"cheap {label}: resonance -{resonance['reduction']:.2f} dB [{resonance['low']:.2f}, {resonance['high']:.2f}], out of band {row['out of band dB']:.3f}, fricatives failed {row['fricatives failed']}, {'pass' if row['passed'] else 'no'}")
    strong = found["too strong cut"]
    sensitive = any(name in strong["fricatives failed"] for name in ("ʃ", "s"))
    if not sensitive:
        for row in found.values():
            row["passed"] = False
    passing = sorted((label for label, row in found.items() if row["passed"] and in_grid(label)), key=lambda label: rank(label, found[label], reader))
    counts = SPEC.get("shortlist", {"tail 0": 2, "tail 44": 1})
    no_tail = [label for label in passing if configurations()[label]["tail"] == 0][:counts["tail 0"]]
    tail = [label for label in passing if configurations()[label]["tail"] > 0][:counts["tail 44"]]
    shortlist = sorted(no_tail + tail, key=lambda label: rank(label, found[label], reader))
    return {"configurations": found, "sensitive": sensitive, "passing": passing, "shortlist": shortlist}


def development():
    rows = corpus.load("development")
    reader = references_stage()["reader"]
    cheap = kept("development-cheap") or keep("development-cheap", cheap_stage(rows, reader))
    shortlist = cheap["shortlist"]
    base = measured(rows, "development", "released", pipeline.STAGES)
    found = {"shortlist": shortlist, "sensitive": cheap["sensitive"], "runs": {}}
    for label in [*(["no tail"] if "no tail" in SPEC["controls"] else []), *shortlist]:
        run = measured(rows, "development", label, pipeline.STAGES)
        found["runs"][label] = candidate_checks(base, run, rows)
    strong = measured(rows, "development", "too strong cut", ("phones",))
    found["too strong cut phonemes"] = phoneme_checks(base, strong, rows)
    found["recogniser sensitive"] = any(row["verdict"] == "fail" for name, row in found["too strong cut phonemes"].items() if name in ("ʃ", "s", "sˤ"))
    return keep("development", found)


def candidate_checks(base, run, rows):
    gate = gate_rows(base, run)
    ok, why = gate_ok(gate)
    phonemes = phoneme_checks(base, run, rows)
    bad_phonemes = sorted(name for name, row in phonemes.items() if row["verdict"] == "fail")
    return {"gate": gate, "gate ok": ok, "gate problems": why, "phonemes": phonemes, "phonemes failed": bad_phonemes,
            "phonemes not clear": sorted(name for name, row in phonemes.items() if row["verdict"] != "pass"),
            "resonance": resonance_change(base, run), "passed": ok and not bad_phonemes}


def later_suite(suite):
    rows = corpus.load(suite)
    shortlist = kept("development")["shortlist"]
    if not shortlist:
        raise ValueError("no setting is on the shortlist: this stage is not run")
    base = measured(rows, suite, "released", pipeline.STAGES)
    found = {}
    for label in shortlist:
        run = measured(rows, suite, label, pipeline.STAGES)
        checks = candidate_checks(base, run, rows)
        checks["passed"] = not any(row["verdict"] == "fail" for row in checks["gate"]) and not checks["phonemes failed"]
        found[label] = checks
    return keep(suite, found)


def seeds():
    rows = corpus.load("development")[:60]
    shortlist = kept("development")["shortlist"]
    if not shortlist:
        raise ValueError("no setting is on the shortlist: this stage is not run")
    found = {}
    for seed in SPEC["seeds"]["robustness"]:
        base = measured(rows, "development60", "released", ("spectrum", "fast", "phones"), seed)
        for label in shortlist:
            run = measured(rows, "development60", label, ("spectrum", "fast", "phones"), seed)
            rules = {name: (row["verdict"], row.get("delta")) for name, row in ((r["metric"], r) for r in gate_rows(base, run)) if name in ("WER FastConformer", "PER phones")}
            resonance = resonance_change(base, run)
            found.setdefault(label, {})[str(seed)] = {"resonance": resonance, "rules": rules, "passed": resonance["target"] and all(v != "fail" for v, _ in rules.values())}
    return keep("seeds", found)


def ffmpeg_version():
    return subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, check=False).stdout.splitlines()[0]


def aac_job(item):
    import tempfile

    import soundfile

    row, change = item
    speech = pipeline.synthesize(row, settings_of(change))
    with tempfile.TemporaryDirectory() as folder:
        wav, m4a = Path(folder) / "a.wav", Path(folder) / "a.m4a"
        soundfile.write(wav, speech.audio, signal.RATE, subtype="PCM_16")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-c:a", "aac", "-b:a", "48k", "-movflags", "+faststart", str(m4a)], check=True)
        decoded = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(m4a), "-ac", "1", "-ar", str(signal.RATE), "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32)
    pcm = speech.audio
    size = min(len(pcm), len(decoded))
    window = slice(signal.RATE // 2, min(size, signal.RATE * 10))
    lags = range(-64, 65)
    lag = max(lags, key=lambda k: float(np.dot(pcm[window], np.roll(decoded[:size], -k)[window])))
    aligned = np.roll(decoded[:size], -lag) if lag else decoded[:size]
    coded = speech._replace(audio=np.r_[aligned, np.zeros(len(pcm) - size, np.float32)].astype(np.float32))
    return {"length": len(decoded) - len(pcm), "lag": int(lag), "pcm": signal.resonance(pcm), "aac": {**signal.resonance(coded.audio, coded), "fricative rows": signal.fricatives(coded)},
            "true peak": signal.levels(coded.audio)["true peak"], "lufs": signal.levels(coded.audio)["lufs"]}


def aac():
    import concurrent.futures

    rows = corpus.load("development")
    shortlist = kept("development")["shortlist"]
    found = {"encoder": ffmpeg_version(), "command": "ffmpeg -i <name>.wav -c:a aac -b:a 48k -movflags +faststart <name>.m4a"}
    coded = {}
    for label in ["released", *shortlist]:
        with concurrent.futures.ProcessPoolExecutor(pipeline.WORKERS) as pool:
            coded[label] = list(pool.map(aac_job, [(row, configurations()[label]) for row in rows], chunksize=4))
    as_rows = lambda label: [{"id": row["id"], "cluster": row["cluster"] if row["cluster"] is not None else row["id"], "spectrum": item["aac"]} for row, item in zip(rows, coded[label])]
    for label in shortlist:
        resonance = resonance_change(as_rows("released"), as_rows(label))
        checks = fricative_checks(as_rows("released"), as_rows(label))
        peaks = max(item["true peak"] for item in coded[label])
        lags = sorted({item["lag"] for item in coded[label]})
        lengths = sorted({item["length"] for item in coded[label]})
        found[label] = {"resonance": resonance, "fricatives failed": failed(checks), "largest true peak": peaks, "lags": lags, "length changes": lengths,
                        "pcm against aac resonance": float(np.mean([item["aac"]["resonance"] - item["pcm"]["resonance"] for item in coded[label] if item["aac"]["resonance"] is not None and item["pcm"]["resonance"] is not None])),
                        "passed": resonance["reduction"] >= 2.0 and peaks <= -1.0 and all(abs(lag) <= signal.RATE // 1000 for lag in lags) and not failed(checks)}
    found["released"] = {"largest true peak": max(item["true peak"] for item in coded["released"]), "lags": sorted({item["lag"] for item in coded["released"]}),
                         "length changes": sorted({item["length"] for item in coded["released"]}),
                         "pcm against aac resonance": float(np.mean([item["aac"]["resonance"] - item["pcm"]["resonance"] for item in coded["released"] if item["aac"]["resonance"] is not None and item["pcm"]["resonance"] is not None]))}
    return keep("aac", found)


def choose():
    development_, cheap = kept("development"), kept("development-cheap")
    if not development_["shortlist"]:
        return None, [], cheap
    stages = {name: kept(name) for name in ("challenge", "long", "seeds", "aac")}
    missing = [name for name, value in stages.items() if value is None]
    if missing:
        raise ValueError(f"run the stages first: {', '.join(missing)}")
    rows = []
    for label in development_["shortlist"]:
        reasons = []
        if not development_["runs"][label]["passed"]:
            reasons.append("development: " + "; ".join(development_["runs"][label]["gate problems"] + [f"phoneme {name}" for name in development_["runs"][label]["phonemes failed"]]))
        for suite in ("challenge", "long"):
            if not stages[suite][label]["passed"]:
                reasons.append(f"{suite}: fail")
        if not all(row["passed"] for row in stages["seeds"][label].values()):
            reasons.append("seeds: fail")
        if not stages["aac"][label]["passed"]:
            reasons.append("AAC: fail")
        rows.append((label, reasons))
    chosen = next((label for label, reasons in rows if not reasons), None)
    return chosen, rows, cheap


def git(*args):
    return subprocess.run(["git", *args], cwd=corpus.ROOT, capture_output=True, text=True, check=False).stdout.strip()


def freeze():
    chosen, rows, _ = choose()
    environment = pipeline.environment()
    found = {"experiment": SPEC["experiment"], "revision": SPEC["revision"], "protocol sha256": hashlib.sha256(SPEC_PATH.read_bytes()).hexdigest(),
             "candidate": chosen, "settings": settings_of(configurations()[chosen])._asdict() if chosen else None, "baseline settings": settings_of({})._asdict(),
             "decisions": {label: reasons or ["passed every stage"] for label, reasons in rows}, "code commit": git("rev-parse", "HEAD"), "files not committed": len(git("status", "--porcelain").splitlines()),
             "model": environment["model"], "processing fingerprint": qaala.fingerprint(), "evaluators": environment["evaluators"], "packages": environment["packages"], "corpus sha256": environment["corpus"],
             "rules": "evaluation/qe23.json rules and evaluation/gates.py RULES, KEPT and LIMITS at the code commit"}
    RESULTS.mkdir(parents=True, exist_ok=True)
    FROZEN.write_text(json.dumps(found, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return found


def regression():
    if not FROZEN.exists() or git("status", "--porcelain", str(FROZEN)) or not git("ls-files", str(FROZEN)):
        raise ValueError("commit results/evaluation/qe23/frozen.json first: the regression suite needs a frozen candidate")
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    if not frozen["candidate"]:
        raise ValueError("no candidate passed the development stages; the regression suite stays closed")
    if frozen["processing fingerprint"] != qaala.fingerprint() or frozen["model"]["sha256"] != qaala.digest(qaala.MODEL):
        raise ValueError("the processing code or the model is not the frozen one")
    rows = corpus.load("regression")
    label = frozen["candidate"]
    base = measured(rows, "regression", "released", pipeline.STAGES)
    run = measured(rows, "regression", label, pipeline.STAGES)
    if pipeline.about(run_name("regression", label))["model"]["sha256"] != pipeline.about(run_name("regression", "released"))["model"]["sha256"]:
        raise ValueError("the baseline and the candidate used other model files")
    checks = candidate_checks(base, run, rows)
    checks["fricatives"] = fricative_checks(base, run)
    checks["fricatives failed"] = failed(checks["fricatives"])
    checks["deployment"] = [list(row) for row in gates.deployment(gates.artifact(run_name("regression", label)), 1, settings=settings_of(configurations()[label]))]
    checks["deployment baseline"] = [list(row) for row in gates.deployment(gates.artifact(run_name("regression", "released")), 1, settings=settings_of({}))]
    checks["passed"] = checks["passed"] and checks["resonance"]["target"] and not checks["fricatives failed"] and all(row[-1] == "pass" for row in checks["deployment"])
    return keep("regression", {"candidate": label, **checks})


STAGES = {"references": references_stage, "smoke": smoke, "development": development, "challenge": lambda: later_suite("challenge"), "long": lambda: later_suite("long"),
          "seeds": seeds, "aac": aac, "freeze": freeze, "regression": regression}


COLOURS = ("#1b6ca8", "#c8553d", "#2a9d8f", "#8d6a9f", "#e9c46a", "#555555")


def lines_svg(series, title, x_label, y_label, xs, low=None, high=None, width=720, height=300):
    ys = np.concatenate([np.asarray(values, float) for _, values in series])
    low = np.nanmin(ys) if low is None else low
    high = np.nanmax(ys) if high is None else high
    left, bottom = 56, 40
    x = lambda value: left + (width - left - 10) * (value - xs[0]) / (xs[-1] - xs[0])
    y = lambda value: 10 + (height - bottom - 10) * (1 - (np.clip(value, low, high) - low) / (high - low))
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" font-family="sans-serif" font-size="11"><title>{title}</title>',
             f'<rect x="{left}" y="10" width="{width - left - 10}" height="{height - bottom - 10}" fill="none" stroke="#999"/>']
    for tick in np.linspace(low, high, 5):
        parts.append(f'<text x="{left - 4}" y="{y(tick) + 4:.1f}" text-anchor="end">{tick:.0f}</text><line x1="{left}" x2="{width - 10}" y1="{y(tick):.1f}" y2="{y(tick):.1f}" stroke="#eee"/>')
    for tick in np.linspace(xs[0], xs[-1], 7):
        parts.append(f'<text x="{x(tick):.1f}" y="{height - bottom + 14}" text-anchor="middle">{tick:.0f}</text>')
    parts.append(f'<text x="{(width + left) / 2}" y="{height - 6}" text-anchor="middle">{x_label}</text><text x="12" y="{(height - bottom) / 2}" transform="rotate(-90 12 {(height - bottom) / 2})" text-anchor="middle">{y_label}</text>')
    for k, (name, values) in enumerate(series):
        points = " ".join(f"{x(a):.1f},{y(b):.1f}" for a, b in zip(xs, values) if np.isfinite(b))
        colour = COLOURS[k % len(COLOURS)]
        parts.append(f'<polyline points="{points}" fill="none" stroke="{colour}" stroke-width="1.5"/><text x="{left + 8}" y="{24 + 14 * k}" fill="{colour}">{name}</text>')
    return "".join(parts) + "</svg>\n"


def response_rows(labels):
    hertz = np.arange(0, 12000, 5.0)
    rows = []
    for label in labels:
        change = configurations()[label]
        if not change.get("band_db"):
            continue
        response = 20 * np.log10(qaala.synth.peaking(hertz, change["band_hz"], change["band_db"], change["band_q"]))
        half = hertz[response <= -change["band_db"] / 2]
        three = hertz[response <= -3]
        impulse = np.zeros(48000, np.float32)
        impulse[24000] = 1.0
        out = qaala.synth.band(impulse, change["band_hz"], change["band_db"], change["band_q"]) - impulse
        energy = np.cumsum(np.abs(out[24000:]) ** 2 + np.abs(out[24000::-1][:24000]) ** 2)
        rows.append({"label": label, "centre Hz": float(hertz[np.argmin(response)]), "cut dB": float(-response.min()), "half-cut width Hz": float(half[-1] - half[0]),
                     "3 dB width Hz": float(three[-1] - three[0]) if len(three) else 0.0, "at 3,000 Hz dB": float(response[hertz == 3000][0]), "at 4,500 Hz dB": float(response[hertz == 4500][0]),
                     "at 6,000 Hz dB": float(response[hertz == 6000][0]), "ringing 99% ms": float(np.searchsorted(energy, 0.99 * energy[-1]) / signal.RATE * 1000)})
    return rows, hertz


def picture_file(audio, path):
    import base64

    from evaluation import report

    path.write_bytes(base64.b64decode(report.picture(audio, 128).split(",", 1)[1]))


def text_of_441():
    from evaluation import samples

    return samples.text_of("tirmidhi", "441")


def full_or_cheap(label):
    for suite in ("development", "development-cheap"):
        if (pipeline.RUNS / run_name(suite, label) / "run.json").exists():
            return suite, pipeline.load(run_name(suite, label))
    raise ValueError(f"no development run of {label}")


def pack_items(rows, base, label):
    long_rows = corpus.load("long")
    seconds = {row["id"]: len(pipeline.synthesize(row, settings_of({})).audio) / signal.RATE for row in long_rows}
    long_pick = min(long_rows, key=lambda row: abs(seconds[row["id"]] - 90))
    index = {record["id"]: record for record in base}
    chain = max(rows, key=lambda row: len(pipeline.asr_reference(row)[1]["isnad"]))
    hiss = lambda row: sum(s in ("s", "ʃ", "sˤ", "z", "θ", "ð") for part in row["symbols"] for s in part) / max(1, row["sounds"])
    hissy = max((row for row in rows if row["sounds"] > 150), key=hiss)
    ends = lambda row: score.METRICS["last consonant dB"][2](index[row["id"]])
    weak = min((row for row in rows if ends(row)), key=lambda row: ends(row)[0] / ends(row)[1])
    value = lambda row: index[row["id"]].get("spectrum", {}).get("resonance") or 0
    items = [("Tirmidhi 441", None), ("long hadith", long_pick), ("long chain of narrators", chain), ("many hissing sounds", hissy), ("weak phrase ends", weak),
             ("strongest resonance at baseline", max(rows, key=value)), ("weakest resonance at baseline", min(rows, key=value))]
    _, run = full_or_cheap(label)
    after = {record["id"]: record for record in run}
    if all("fast" in record for record in run):
        wer = lambda name: (after[name]["fast"]["errors"] - index[name]["fast"]["errors"]) / max(1, index[name]["fast"]["words"])
        items.append((f"largest rise of FastConformer errors with {label}", max(rows, key=lambda row: wer(row["id"]))))
    drops = collections.defaultdict(list)
    for k, cluster, a, b in token_pairs(base, [after[record["id"]] for record in base]).get("ʃ", []):
        if a.get("cv") is not None and b.get("cv") is not None:
            drops[base[k]["id"]].append(b["cv"] - a["cv"])
    if drops:
        worst = min(drops, key=lambda name: np.mean(drops[name]))
        items.append((f"largest fall of ʃ with {label}", next(row for row in rows if row["id"] == worst)))
    return items


def listening_pack(versions):
    import random

    import soundfile

    rows = corpus.load("development")
    base = pipeline.load(run_name("development", "released"))
    folder = FOLDER / "pack"
    folder.mkdir(parents=True, exist_ok=True)
    key, listed = {}, []
    first = next(label for version, label in versions.items() if version != "baseline")
    for n, (title, row) in enumerate(pack_items(rows, base, first), 1):
        audios = {}
        for version, label in versions.items():
            settings = settings_of(configurations()[label])
            audios[version] = qaala.read(text_of_441(), settings, ("tirmidhi", "441")).audio if row is None else pipeline.synthesize(row, settings).audio
        reference = pipeline.loudness(audios["baseline"])
        order = list(versions)
        random.Random(f"qe23:{SPEC['revision']}:{n}").shuffle(order)
        key[f"{n:02d}"] = {"title": title, "text": "tirmidhi-441" if row is None else row["id"]}
        for letter, version in zip("ABC", order):
            audio = audios[version] * 10 ** ((reference - pipeline.loudness(audios[version])) / 20)
            soundfile.write(folder / f"{n:02d}-{letter}.wav", np.clip(audio, -1, 1), signal.RATE, subtype="PCM_16")
            key[f"{n:02d}"][letter] = version
        listed.append(f"{n:02d}  {title}  ({key[f'{n:02d}']['text']})")
    (folder / "README.txt").write_text(f"Blind listening pack of experiment QE-23 revision {SPEC['revision']}. Each item has {len(versions)} versions ({', '.join('ABC'[:len(versions)])}) in a random\n"
                                       "order, at the same integrated loudness. The key is not in this folder.\n\n" + "\n".join(listed) + "\n", encoding="utf-8")
    (FOLDER / "pack-key.json").write_text(json.dumps({"versions": versions, "items": key}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return folder


def gate_table(rows):
    from evaluation import report

    shown = [row for row in rows if row["verdict"] != "pass"] or rows[:0]
    return report.table(("Rule", "Group", "Margin", "Before", "After", "Change [95%]", "Verdict"),
                        [(row["metric"], row["group"], f"{row['margin']:g}", f"{row['before']:.4f}", f"{row['after']:.4f}", f"{row['delta']:+.4f} [{row['low']:+.4f}, {row['high']:+.4f}]", row["verdict"])
                         for row in shown if "before" in row]) if shown else ["", "All rules pass.", ""]


def phoneme_lines(checks, title):
    from evaluation import report

    rows = [(name.replace(" | ", ", "), row["n"], f"{row['before']:.3f}", f"{row['after']:.3f}", f"{row['delta']:+.3f} [{row['low']:+.3f}, {row['high']:+.3f}]", row["verdict"]) for name, row in checks.items()]
    return [title, *report.table(("Sound", "Uses", "Error before", "Error after", "Change [95%]", "Verdict"), rows)]


def fricative_lines(checks, title):
    from evaluation import report

    rows = []
    for name, row in checks.items():
        cv, centre = row["cv"], row["centroid"]
        rows.append((name.replace(" | ", ", "), row["n"], f"{cv['mean']:+.2f} [{cv['low']:+.2f}, {cv['high']:+.2f}]" if "mean" in cv else "-", cv["verdict"],
                     f"{centre['mean']:+.0f} [{centre['low']:+.0f}, {centre['high']:+.0f}]" if "mean" in centre else "-", centre["verdict"], f"{row['band']:+.2f}", f"{row['spread']:+.0f}"))
    return [title, *report.table(("Sound", "Tokens", "C/V level dB [95%]", "Verdict", "Centroid Hz [95%]", "Verdict", "3.5-4 kHz share dB", "Spread Hz"), rows)]


def protocol_commit():
    return git("log", "--diff-filter=A", "--format=%h", "--", str(SPEC_PATH.relative_to(corpus.ROOT))).splitlines()[-1]


def nearest(cheap, reader):
    grid = [label for label in cheap["configurations"] if in_grid(label)]
    return sorted(grid, key=lambda label: (len(cheap["configurations"][label]["fricatives failed"]), not cheap["configurations"][label]["resonance"]["target"],
                                           rank(label, cheap["configurations"][label], reader)))


def processing_cost(labels):
    import time

    rows = corpus.load("smoke")[:12]
    found = {}
    for label in labels:
        settings = settings_of(configurations()[label])
        seconds, spent = 0.0, []
        for _ in range(3):
            took = 0.0
            for row in rows:
                speech = pipeline.synthesize(row, settings_of({}))
                parts = [(speech.tokens[speech.parts == k], speech.durations[speech.parts == k]) for k in range(len(speech.gaps))]
                start = time.perf_counter()
                done = qaala.synth.band(speech.audio, *settings.cut)
                if settings.band_spare:
                    weight = qaala.synth.spared(parts, list(speech.gaps), settings.band_spare)
                    done = speech.audio + weight.astype(np.float32) * (done - speech.audio)
                took += time.perf_counter() - start
                seconds += len(speech.audio) / signal.RATE / 3
            spent.append(took)
        found[label] = float(np.median(spent) / seconds * 1000)
    return found


def write_report():
    from evaluation import controls, report

    references, smoke_, cheap, development_ = references_stage(), kept("smoke"), kept("development-cheap"), kept("development")
    challenge_, long_, seeds_, aac_, regression_ = kept("challenge"), kept("long"), kept("seeds"), kept("aac"), kept("regression")
    frozen = json.loads(FROZEN.read_text(encoding="utf-8")) if FROZEN.exists() else {}
    chosen = frozen.get("candidate")
    shortlist = development_["shortlist"]
    ref = references
    misses = [] if chosen else nearest(cheap, ref["reader"])[:2]
    focus = chosen or (misses[0] if misses else None)
    link = RESULTS.relative_to(REPORT.parent)
    commit = protocol_commit()
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows_dev = corpus.load("development")
    base = pipeline.load(run_name("development", "released"))
    about = pipeline.about(run_name("development", "released"))
    lines = [f"# Experiment QE-23 revision {SPEC['revision']}: results", "",
             (f"Made by `uv run evaluate.py qe23 report --revision {SPEC['revision']}` from the saved stages. Protocol: `evaluation/{SPEC_PATH.name}`, committed as {commit} "
             "before any suite text was measured with its settings. No human listened for these results."), "", "## Result", "",
             f"Hypothesis: {SPEC['hypothesis']}", "",
             ("No setting passed all stages: **no candidate**. The regression suite stays closed." if not chosen else
              f"Candidate: **{chosen}**. Regression: **{'pass' if regression_ and regression_['passed'] else 'fail' if regression_ else 'not run'}**."), ""]
    lines += ["## 1. Baseline", "", f"- Model `{about['model']['file']}`, SHA256 `{about['model']['sha256']}`, voice 1, the released post-processing: lift of last sounds 8, room tail 44 dB, level -9.9 dB, no cut.",
              f"- Processing fingerprint `{about.get('processing')}`; code commit of the development runs `{about['commit'][:7]}`.", ""]
    lines += ["## 2. Evidence for QE-23 and 3. teacher against student", "", "`resonance dB` of the protocol (voiced frames, band 3.5 to 4 kHz against the flanks):",
              *report.table(("Audio", "Texts", "Mean", "10th percentile", "Median", "90th percentile"),
                            [(name, ref[name]["n"], f"{ref[name]['mean']:.2f}", f"{ref[name]['p10']:.2f}", f"{ref[name]['p50']:.2f}", f"{ref[name]['p90']:.2f}") for name in ("reader", "voice 0", "teacher", "voice 1 on the pilot texts", "voice 1 raw on the pilot texts")]),
              (f"- Voice 1 minus the teacher on the same {ref['student minus teacher']['n']} pilot texts: {ref['student minus teacher']['mean']:+.2f} dB [{ref['student minus teacher']['low']:+.2f}, {ref['student minus teacher']['high']:+.2f}]. "
              "The student does not make the band stronger; it is a little weaker. The band comes from the teacher."),
              f"- The released processing against the raw model output: {ref['processing minus raw']:+.2f} dB. The post-processing does not make the band.",
              ("- The first figure of +9.8 dB (QE-23 entry) used another rule (band 3.5 to 3.9 kHz against the mean of 2 to 5 kHz, 200 random task 4 teacher clips, Hann 1024 with 75% overlap, "
              "voiced = power from 80 to 1,000 Hz over 60% and within 30 dB of the loudest frame). It is not compared with these values."),
              "", f"![Long-term spectrum of voiced frames]({link}/ltas.svg)", ""]
    xs = np.arange(len(ref["ltas"]["reader"])) * signal.FINE + signal.FINE / 2
    normal = lambda values: np.asarray(values) - np.mean(np.asarray(values)[(xs > 300) & (xs < 3000)])
    (RESULTS / "ltas.svg").write_text(lines_svg([(name, normal(values)) for name, values in ref["ltas"].items()], "Long-term spectrum of voiced frames", "Hz", "dB (mean of 300 to 3,000 Hz = 0)", xs, -45, 15), encoding="utf-8")
    lines += ["## 4. The measure", "", f"The rules are in the `measure` block of `evaluation/{SPEC_PATH.name}`. Controls with made audio (`evaluation/controls.py`, also in `evaluate.py selftest`):",
              *report.table(("Control", "Passed"), [(row["control"], "yes" if row["passed"] else "NO") for row in controls.resonance_controls()])]
    lines += ["## 5. Protocol", "", f"- `evaluation/{SPEC_PATH.name}` was committed as {commit} before stage A of this revision. Its rules were not changed after that.",
              f"- Seen before the freeze: {SPEC['seen before the freeze']}",
              ("- Reading of one rule: the screening names 'LUFS and true peak of KEPT', but KEPT has only LUFS. The screening used the LUFS margin of KEPT and, for the peak, "
              "no clipped sample, a true peak at or under -1 dBTP and no action of the peak guard."),
              (f"- Stage A (smoke, 40 texts): {sum(row['passed'] for row in smoke_.values())} of {len(smoke_)} settings give the same sample count, raw audio and durations as the baseline, "
              "finite values, no clipping, no action of the peak guard, and (except the too strong cut) less than 0.5 dB change outside 3 to 4.5 kHz."), ""]
    lines += ["## 6. All settings (development, cheap checks)", "",
              (f"Reader range for rule 6: {ref['reader']['p10']:.2f} to {ref['reader']['p90']:.2f} dB. The too strong cut {'fails' if cheap['sensitive'] else 'does NOT fail'} the fricative check of ʃ or s, "
              f"so the fricative checks are {'sensitive' if cheap['sensitive'] else 'not sensitive'}."),
              *report.table(("Setting", "Resonance after", "Fall [95%]", "Target", "Out of band dB", "LUFS change", "Fricatives that fail", "Passed"),
                            [(label, f"{row['resonance']['after']:.2f}", f"{row['resonance']['reduction']:.2f} [{row['resonance']['low']:.2f}, {row['resonance']['high']:.2f}]", "yes" if row["resonance"]["target"] else "no",
                              f"{row['out of band dB']:.3f}", f"{row['levels']['LUFS change']:+.2f}", ", ".join(row["fricatives failed"]) or "-", "yes" if row["passed"] else "no") for label, row in cheap["configurations"].items()])]
    rejected = [(label, "; ".join(why for why, bad in (("resonance target not reached", not row["resonance"]["target"]), ("over-correction", row["over-correction"]), ("levels", not row["levels"]["ok"]),
                                                       ("fricatives: " + ", ".join(row["fricatives failed"]), bool(row["fricatives failed"]))) if bad)) for label, row in cheap["configurations"].items() if not row["passed"] and in_grid(label)]
    lines += ["## 7. Rejected settings", "", *(report.table(("Setting", "Reason"), rejected) if rejected else ["", "No grid setting failed the cheap checks.", ""])]
    lines += ["## 8. Selection", "", f"Passing grid settings in the selection order: {', '.join(cheap['passing']) or 'none'}.", f"Shortlist: {', '.join(shortlist) or 'none'}.", ""]
    if frozen.get("decisions"):
        lines += report.table(("Setting", "Decision"), [(label, "; ".join(reasons)) for label, reasons in frozen["decisions"].items()])
    if misses:
        lines += [f"Nearest misses (fewest fricative fails, then the selection order): {', '.join(misses)}. The sections below show them as diagnostics, not as candidates.", ""]
    lines += ["## 9. Sounds", ""]
    if focus:
        suite, after = full_or_cheap(focus)
        before = pipeline.load(run_name(suite, "released"))
        pos = lambda row: row.get("position")
        for label in misses or [chosen]:
            lines += fricative_lines(cheap["configurations"][label]["fricatives"] if label in cheap["configurations"] else fricative_checks(before, after),
                                     f"Fricative acoustics of {label} against the baseline (development, every token of 30 ms or more, C/V level one-sided, centroid two-sided):")
        lines += fricative_lines({name: row for name, row in fricative_checks(before, after, pos).items() if name.split(" | ")[0] in ("s", "ʃ", "sˤ")}, f"s, ʃ and sˤ by place in the word ({focus}):")
        if chosen:
            lines += [*phoneme_lines(development_["runs"][chosen]["phonemes"], "Phone recogniser, error rate of each sound (development):"),
                      *phoneme_lines(phoneme_checks(base, after, rows_dev, ("s", "ʃ", "sˤ"), pos), "s, ʃ and sˤ by place in the word (phone recogniser):")]
    lines += phoneme_lines(development_["too strong cut phonemes"], f"The too strong cut, phone recogniser (control; the recogniser {'finds' if development_['recogniser sensitive'] else 'does NOT find'} "
                           "a change in s, ʃ or sˤ, so a pass of this recogniser is not evidence that a sound is safe):")
    unique = {}
    for label, change in configurations().items():
        if change.get("band_db"):
            unique.setdefault((change["band_hz"], change["band_db"], change["band_q"]), label)
    response, hertz = response_rows(list(unique.values()))
    lines += ["## 10. Frequency response", "",
              ("Measured on the response that `synth.peaking` gives and on an impulse through `synth.band` (zero phase, so no delay and no group delay; the ringing is the span that holds 99% of the energy "
              "of the change, both sides together). A spared setting has this response outside the spared sounds and no change inside them."),
              *report.table(("Cut", "Centre Hz", "Cut dB", "Half-cut width Hz", "3 dB width Hz", "At 3,000 Hz dB", "At 4,500 Hz dB", "At 6,000 Hz dB", "Ringing ms"),
                            [(f"{hz:g} Hz {db:g} dB Q {q:g}", f"{row['centre Hz']:.0f}", f"{row['cut dB']:.2f}", f"{row['half-cut width Hz']:.0f}", f"{row['3 dB width Hz']:.0f}", f"{row['at 3,000 Hz dB']:.2f}",
                              f"{row['at 4,500 Hz dB']:.2f}", f"{row['at 6,000 Hz dB']:.2f}", f"{row['ringing 99% ms']:.2f}") for (hz, db, q), row in zip(unique, response)]),
              f"![Frequency response]({link}/response.svg)", ""]
    shown = [label for label in (*(misses or [chosen]), "too strong cut") if label in configurations() and configurations()[label].get("band_db")]
    (RESULTS / "response.svg").write_text(lines_svg([(label, 20 * np.log10(qaala.synth.peaking(hertz, configurations()[label]["band_hz"], configurations()[label]["band_db"], configurations()[label]["band_q"])))
                                                     for label in dict.fromkeys(shown)], "Response of the cut", "Hz", "dB", hertz, -21, 1), encoding="utf-8")
    if focus:
        mean_ltas = lambda run, key: np.mean([row["spectrum"][key] for row in run if row["spectrum"].get(key)], 0)
        (RESULTS / "voiced-unvoiced.svg").write_text(lines_svg([("baseline, voiced", mean_ltas(before, "ltas voiced")), (f"{focus}, voiced", mean_ltas(after, "ltas voiced")),
                                                                ("baseline, unvoiced", mean_ltas(before, "ltas unvoiced")), (f"{focus}, unvoiced", mean_ltas(after, "ltas unvoiced"))],
                                                               "Development, long-term spectrum", "Hz", "dB", xs, None, None), encoding="utf-8")
        text = text_of_441()
        for name, label in (("441-baseline", "released"), ("441-setting", focus)):
            picture_file(qaala.read(text, settings_of(configurations()[label]), ("tirmidhi", "441")).audio, RESULTS / f"{name}.png")
        metric = lambda run, name: score.summary(run, name)
        lines += ["## 11. Voiced and unvoiced spectra", "", f"![Voiced and unvoiced spectra]({link}/voiced-unvoiced.svg)", "",
                  *report.table(("Measure (development)", "Baseline", focus), [(name, f"{metric(before, name)['value']:.3f}", f"{metric(after, name)['value']:.3f}") for name in score.METRICS
                                                                              if name.startswith(("resonance", "pause band")) and metric(before, name) and metric(after, name)]),
                  "## 12. Spectrograms of Tirmidhi 441 (0 to 6 kHz)", "", "Baseline:", "", f"![Tirmidhi 441 baseline]({link}/441-baseline.png)", "", f"{focus}:", "", f"![Tirmidhi 441 {focus}]({link}/441-setting.png)", ""]
    lines += ["## 13 and 14. Gates", ""]
    for label, found in development_["runs"].items():
        lines += [f"Development, {label} (rules that do not pass):", *gate_table(found["gate"]),
                  (f"- Resonance fall {found['resonance']['reduction']:.2f} dB [{found['resonance']['low']:.2f}, {found['resonance']['high']:.2f}]; phonemes that fail: {', '.join(found['phonemes failed']) or 'none'}; "
                  f"not a pass (not clear or too few): {', '.join(found['phonemes not clear']) or 'none'}."), ""]
    for suite, found in (("Challenge", challenge_), ("Long", long_)):
        for label, row in (found or {}).items():
            lines += [f"{suite}, {label}:", *gate_table(row["gate"]), f"- Passed: {'yes' if row['passed'] else 'no'}.", ""]
    for label, row in (seeds_ or {}).items():
        lines += [f"- Seeds, {label}: " + "; ".join(f"seed {seed}: fall {value['resonance']['reduction']:.2f} dB, " + ", ".join(f"{name} {verdict_}" for name, (verdict_, _) in value["rules"].items())
                                                    for seed, value in row.items())]
    if not shortlist:
        lines += ["- Stages C (challenge), D (long), the robustness seeds and F (regression) were not run: no setting is on the shortlist.", ""]
    if regression_:
        lines += ["", f"Regression (1,000 texts), {regression_['candidate']} against the baseline:", *gate_table(regression_["gate"]),
                  (f"- Resonance fall {regression_['resonance']['reduction']:.2f} dB [{regression_['resonance']['low']:.2f}, {regression_['resonance']['high']:.2f}]; fricative checks that fail: "
                  f"{', '.join(regression_['fricatives failed']) or 'none'}; phonemes that fail: {', '.join(regression_['phonemes failed']) or 'none'}; not a pass: {', '.join(regression_['phonemes not clear']) or 'none'}."),
                  *phoneme_lines(regression_["phonemes"], "Regression, phone recogniser by sound:"), *fricative_lines(regression_["fricatives"], "Regression, fricative acoustics:")]
    lines += ["## 15. Processing cost", ""]
    if regression_:
        lines += [*report.table(("Check", "Baseline", "Candidate", "Limit"), [(a[0], f"{a[1]:,.1f}", f"{b[1]:,.1f}", f"{b[2]:g}") for a, b in zip(regression_["deployment baseline"], regression_["deployment"])]),
                  "- 'times real time' is the ONNX model alone on one thread; 'full path' adds the lift, the tail, the cut and the level step. Both are medians of three passes over 12 smoke texts.", ""]
    costs = processing_cost([label for label in dict.fromkeys([focus, *misses]) if label])
    lines += ["- The cut alone (`synth.band`, and `synth.spared` with the mix for a spared setting), one thread, median of three passes over 12 smoke texts: "
              + "; ".join(f"{label}: {value:.2f} ms for each second of audio" for label, value in costs.items()) + ".", ""]
    lines += ["## 16. AAC 48 kbit/s", ""]
    if aac_:
        lines += [f"Encoder: {aac_['encoder']}; {aac_['command']}.",
                  *report.table(("Setting", "Fall after AAC [95%]", "Largest true peak dBTP", "Lags (samples)", "Length change (samples)", "AAC minus PCM resonance dB", "Fricatives that fail", "Passed"),
                                [(label, f"{row['resonance']['reduction']:.2f} [{row['resonance']['low']:.2f}, {row['resonance']['high']:.2f}]" if "resonance" in row else "-", f"{row['largest true peak']:.2f}",
                                  ", ".join(map(str, row["lags"])), ", ".join(map(str, row["length changes"])), f"{row['pcm against aac resonance']:+.2f}", ", ".join(row.get("fricatives failed", [])) or "-",
                                  "yes" if row.get("passed", True) else "no") for label, row in aac_.items() if isinstance(row, dict)])]
    else:
        lines += ["Not run in this revision.", ""]
    return lines, chosen, misses


def report_stage():
    lines, chosen, misses = write_report()
    notes = RESULTS / "notes.md"
    REPORT.write_text("\n".join(lines) + "\n" + (notes.read_text(encoding="utf-8") if notes.exists() else ""), encoding="utf-8")
    pack = None
    if SPEC["revision"] > 1:
        versions = {"baseline": "released", **({"candidate": chosen} if chosen else {f"nearest {k}": label for k, label in enumerate(misses, 1)})}
        pack = listening_pack(versions)
    manifest()
    return {"report": str(REPORT), "pack": str(pack)}


def manifest():
    frozen = json.loads(FROZEN.read_text(encoding="utf-8")) if FROZEN.exists() else {}
    development_, regression_ = kept("development") or {}, kept("regression")
    runs = sorted(path.name for path in pipeline.RUNS.iterdir() if path.name.startswith(f"{PREFIX}-"))
    about = pipeline.about(run_name("development", "released"))
    option = "" if SPEC["revision"] == 1 else f" --revision {SPEC['revision']}"
    found = {"experiment": SPEC["experiment"], "defects": SPEC["defects"], "revision": SPEC["revision"], "hypothesis": SPEC["hypothesis"], "parent": SPEC["parent"],
             "protocol": f"evaluation/{SPEC_PATH.name}", "protocol commit": protocol_commit(), "protocol sha256": hashlib.sha256(SPEC_PATH.read_bytes()).hexdigest(),
             "baseline run": run_name("development", "released"), "runs": runs, "code commit": git("rev-parse", "HEAD"), "files not committed": len(git("status", "--porcelain").splitlines()),
             "model": about["model"], "checkpoint": "none (no training)", "training data": "none (no training)", "corpus sha256": about["corpus"], "frontend": git("log", "-1", "--format=%H", "--", "hadith_tts"),
             "processing fingerprint": qaala.fingerprint(), "evaluators": about["evaluators"], "packages": about["packages"], "hardware": {"machine": about["machine"], "cpu": about["cpu"], "gpu": about["gpu"]},
             "settings": {label: settings_of(change)._asdict() for label, change in configurations().items()}, "seeds": SPEC["seeds"], "selection": SPEC["selection order"],
             "shortlist": development_.get("shortlist"), "frozen": frozen, "regression": {"passed": regression_["passed"], "problems": regression_["gate problems"]} if regression_ else None,
             "decision": "accept" if regression_ and regression_["passed"] else "reject" if regression_ else "no candidate" if frozen and not frozen.get("candidate") else "open",
             "commands": ["uv run evaluate.py doctor", *(f"uv run evaluate.py qe23 {stage}{option}" for stage in ("references", "smoke", "development", "challenge", "long", "seeds", "aac", "freeze", "regression", "report")),
                          "python3 -B -m unittest"],
             "large files": str(FOLDER)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "manifest.json").write_text(json.dumps(found, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")


STAGES["report"] = report_stage
