# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "huggingface-hub",
#     "jiwer",
#     "numpy",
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
import hashlib
import json
import time

import clips as T7
import eval as E
import quality as Q
import rare_pairs as R
import vowels as V

import numpy as np
import torch
from scipy.stats import binomtest

BASE = E.ROOT / "results" / "gate-baseline.json"
BACK_BASE = E.ROOT / "results" / "gate-baseline-x.json"
FRICATIVES, BACK = R.CLASSES[0][1], R.CLASSES[2][1]
KEYS = (("UTMOS", "UTMOS naturalness"), ("floor", "Pauses below speech, dB"), ("SIG", "DNSMOS SIG"),
        ("BAK", "DNSMOS BAK"), ("OVRL", "DNSMOS OVRL"), ("cpp", "CPP vowels, dB"))
UTMOS_LIMIT, ALPHA = -0.03, 0.05


def measure(path, scored=True, voice=0):
    rows = T7.rows(split="validation")
    spoken = list(Q.model_clips(path, rows, voice))
    print("synthesis done", flush=True)
    quality = Q.measure(spoken, [Q.dnsmos(), Q.utmos()]) if scored else []
    table = V.recogniser()
    fricatives, back, vowels = [], [], []
    for audio, symbols, _ in spoken:
        scores = table(audio.astype(np.float32))
        flags = [[sound, bool(flag)] for sound, _, _, flag in R.sound_scores(scores, symbols)]
        fricatives += [item for item in flags if item[0] in FRICATIVES]
        back += [item for item in flags if item[0] in BACK]
        vowels += [bool(margin < V.DOUBTFUL) for margin, _ in V.heard(scores, symbols).values()]
    return {
        "model_sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
        "clips": [row["id"] for row in rows],
        "quality": [{key: round(float(clip[key]), 5) for key, _ in KEYS if key in clip} for clip in quality],
        "fricatives": fricatives,
        "vowels": vowels,
        "back": back,
    }


def interval(values):
    values = np.array(values)
    return values.mean(), 1.96 * values.std(ddof=1) / np.sqrt(len(values))


def signs(base, new):
    worse = sum(n and not b for b, n in zip(base, new, strict=True))
    better = sum(b and not n for b, n in zip(base, new, strict=True))
    p = binomtest(worse, worse + better).pvalue if worse + better else 1.0
    return worse, better, p, worse > better and p < ALPHA


assert signs([False] * 10, [True] * 10)[3] and not signs([False], [True])[3] and not signs([True] * 10, [False] * 10)[3]


def freeze_back(base, found, name):
    assert found["model_sha256"] == base["model_sha256"], "not the model of the frozen baseline"
    assert found["clips"] == base["clips"] and found["fricatives"] == base["fricatives"], "not the audio of the frozen baseline"
    BACK_BASE.write_text(json.dumps({key: found[key] for key in ("model_sha256", "clips", "back")}, ensure_ascii=False) + "\n")
    for sound in (*BACK, None):
        flags = [flag for said, flag in found["back"] if sound in (None, said)]
        print(f"{name} {sound or ' '.join(BACK)}: {np.mean(flags):.2%} of {len(flags)}")


def freeze(found, name):
    found = {key: value for key, value in found.items() if key != "back"}
    lines = [
        "# Gate baseline",
        "",
        f"`{name}` on the {len(found['clips'])} ClArTTS validation clips. Per-clip and per-position values: `results/gate-baseline.json`.",
        "",
        "| Measure | mean ± 95% interval |",
        "| --- | ---: |",
    ]
    for key, title in KEYS:
        mean, half = interval([clip[key] for clip in found["quality"] if key in clip])
        lines.append(f"| {title} | {mean:.3f} ± {half:.3f} |")
    lines += ["", "| Doubtful for the aligner | share | positions |", "| --- | ---: | ---: |"]
    groups = [(f"`{sound}`", [flag for said, flag in found["fricatives"] if said == sound]) for sound in FRICATIVES]
    groups.append(("`s ʃ f θ`", [flag for _, flag in found["fricatives"]]))
    groups.append(("vowels (margin under -1.0)", found["vowels"]))
    lines += [f"| {title} | {np.mean(flags):.2%} | {len(flags)} |" for title, flags in groups]
    lines += ["", f"- Date: {time.strftime('%Y-%m-%d')}. Command: `uv run gate.py --freeze {name}=model.onnx`. CPU, 2 threads.",
              f"- Model SHA-256: `{found['model_sha256']}`.", ""]
    BASE.write_text(json.dumps(found, ensure_ascii=False) + "\n")
    BASE.with_suffix(".md").write_text("\n".join(lines))
    print("\n".join(lines))


def verdict(fail, gain):
    return "FAIL" if fail else "pass, better" if gain else "pass"


def compare(base, extra, found, name, against, voice=0):
    assert found["clips"] == base["clips"], "the validation clips differ from the baseline"
    assert [sound for sound, _ in found["fricatives"]] == [sound for sound, _ in base["fricatives"]]

    def paired(key):
        return interval([new[key] - old[key] for new, old in zip(found["quality"], base["quality"], strict=True)
                         if key in new and key in old])

    gates, failed = [], []

    def gate(title, value, result):
        gates.append(f"| {title} | {value} | {result} |")
        if result.startswith("FAIL"):
            failed.append(title)

    mean, half = paired("UTMOS")
    gate(f"1. UTMOS (fail: whole interval below {UTMOS_LIMIT})", f"{mean:+.3f} ± {half:.3f}",
         verdict(mean + half < UTMOS_LIMIT, mean - half > 0))
    for sound in (*FRICATIVES, None):
        flags = [[flag for said, flag in side["fricatives"] if sound in (None, said)] for side in (base, found)]
        worse, better, p, fail = signs(*flags)
        gate(f"2. Aligner `{sound or ' '.join(FRICATIVES)}`",
             f"{np.mean(flags[0]):.1%} -> {np.mean(flags[1]):.1%}, {worse} worse, {better} better, p={p:.3g}",
             verdict(fail, better > worse and p < ALPHA))
    worse, better, p, fail = signs(base["vowels"], found["vowels"])
    gate("3. Doubtful vowels",
         f"{np.mean(base['vowels']):.2%} -> {np.mean(found['vowels']):.2%}, {worse} worse, {better} better, p={p:.3g}",
         verdict(fail, better > worse and p < ALPHA))
    mean, half = paired("floor")
    reached = mean - half > 0
    gates.append(f"| 4. Target: pauses below speech, dB (interval above 0) | {mean:+.2f} ± {half:.2f} | "
                 f"{'reached' if reached else 'not reached'} |")
    assert [sound for sound, _ in found["back"]] == [sound for sound, _ in extra["back"]]
    more = []
    for sound in (None, "sˤ"):
        flags = [[flag for said, flag in side["back"] if sound in (None, said)] for side in (extra, found)]
        worse, better, p, fail = signs(*flags)
        more.append(f"| Aligner `{sound or ' '.join(BACK)}` | {np.mean(flags[0]):.1%} -> {np.mean(flags[1]):.1%} "
                    f"({len(flags[0])}), {worse} worse, {better} better, p={p:.3g} | {verdict(fail, better > worse and p < ALPHA)} |")
    lines = [
        f"# Gates: {name} against the baseline",
        "",
        f"The {len(found['clips'])} ClArTTS validation clips, paired with `{against}`. `better`: better at 95%.",
        "",
        "| Gate | new minus baseline, or baseline -> new | result |",
        "| --- | --- | --- |",
        *gates,
        "",
        f"No-harm gates failed: {', '.join(failed) if failed else 'none'}. Pause floor target: {'reached' if reached else 'not reached'}.",
        "Target 5 (band condition of ʃ f θ) is measured by the band check (`bands.py`). The new state replaces the",
        "baseline only if no gate fails and target 4 or 5 is reached.",
        "",
        "Extra rule for states trained with the pulse mute, set after the baseline was frozen:",
        "no increase of the doubtful share at 95%.",
        "",
        "| Extra rule | baseline -> new | result |",
        "| --- | --- | --- |",
        *more,
        "",
        "| Reported, no gate | new minus baseline |",
        "| --- | ---: |",
    ]
    for key, title in KEYS[2:]:
        mean, half = paired(key)
        lines.append(f"| {title} | {mean:+.3f} ± {half:.3f} |")
    lines += ["", "WER and CER: `uv run eval.py --split validation --onnx model.onnx --name NAME --device cuda`.", "",
              f"- Date: {time.strftime('%Y-%m-%d')}. Command: `uv run gate.py {name}=model.onnx{f' --voice {voice}' if voice else ''}`. CPU, 2 threads.",
              f"- Model SHA-256: `{found['model_sha256']}`.", ""]
    (E.ROOT / "results" / f"gate-{name}.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="Gates of a new model state against the frozen baseline, on the validation clips.")
    parser.add_argument("model", metavar="NAME=FILE.onnx")
    parser.add_argument("--freeze", action="store_true", help="store this model as the baseline; never over an old one")
    parser.add_argument("--freeze-x", action="store_true", help="add the x ħ sˤ positions of the baseline model")
    parser.add_argument("--base", metavar="results/gate-NAME.json",
                        help="pair with a state that an earlier run measured, not with the frozen baseline")
    parser.add_argument("--voice", type=int, default=0, help="the number of the voice in the model (default 0)")
    args = parser.parse_args()
    if args.voice and (args.freeze or args.freeze_x):
        parser.error("the frozen baseline is voice 0")
    torch.set_num_threads(2)
    Q.STORE.mkdir(parents=True, exist_ok=True)
    ((name, path),) = T7.sources([args.model])
    if args.freeze:
        assert not BASE.exists(), f"{BASE.name} is frozen"
        freeze(measure(path), name)
    elif args.freeze_x:
        assert not BACK_BASE.exists(), f"{BACK_BASE.name} is frozen"
        freeze_back(json.loads(BASE.read_text()), measure(path, scored=False), name)
    else:
        if args.base:
            against, base = args.base, json.loads(open(args.base).read())
            extra = base
        else:
            against = "results/gate-baseline.json"
            base, extra = json.loads(BASE.read_text()), json.loads(BACK_BASE.read_text())
        found = measure(path, voice=args.voice)
        name += f"-voice{args.voice}" if args.voice else ""
        saved = E.ROOT / "results" / f"gate-{name}.json"
        assert saved not in (BASE, BACK_BASE), f"{saved.name} is frozen"
        saved.write_text(json.dumps(found, ensure_ascii=False) + "\n")
        compare(base, extra, found, name, against, args.voice)


if __name__ == "__main__":
    main()
