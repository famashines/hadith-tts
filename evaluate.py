# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "faster-whisper==1.*",
#     "huggingface-hub",
#     "jiwer",
#     "librosa",
#     "numpy",
#     "nvidia-cublas-cu12",
#     "nvidia-cudnn-cu12==9.*",
#     "onnx",
#     "onnxruntime",
#     "praat-parselmouth",
#     "pyarrow",
#     "pyloudnorm",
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
# torch = { index = "pytorch-cu124" }
# torchaudio = { index = "pytorch-cu124" }
#
# [[tool.uv.index]]
# name = "pytorch-cu124"
# url = "https://download.pytorch.org/whl/cu124"
# explicit = true
# ///
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path.home() / ".cache" / "hadith-tts" / "huggingface"))

from evaluation import corpus, pipeline
from evaluation.qaala import HOME, MODEL, MODEL_SHA256, Settings, digest

TIERS = ("smoke", "development", "regression", "long", "challenge")


def keep(name, found):
    HOME.mkdir(parents=True, exist_ok=True)
    (HOME / f"{name}.json").write_text(json.dumps({"made": pipeline.environment(), "result": found}, ensure_ascii=False, default=float), encoding="utf-8")


def settings_of(args):
    given = {name: getattr(args, name) for name in Settings._fields if getattr(args, name, None) is not None}
    return Settings(**given).check()


def doctor(args):
    import torch

    from evaluation import evaluators
    from hadith_tts import hadith

    checks = [("the model file", MODEL.exists() and (digest(MODEL) == MODEL_SHA256 or "HADITH_TTS_ONNX" in os.environ), str(MODEL))]
    checks += [(f"the book {book}", hadith.path(book).exists(), str(hadith.path(book))) for book in hadith.BOOKS]
    checks += [(f"the source {name}", (corpus.SOURCES / name).exists(), str(corpus.SOURCES / name)) for name in ("open-hadith-data", "lk-hadith")]
    checks += [("the corpus", corpus.MANIFEST.exists(), str(corpus.MANIFEST))]
    for label, repo in (("FastConformer", evaluators.FAST), ("the phone recogniser", evaluators.PHONES)):
        try:
            checks.append((label, True, evaluators.snapshot(repo)))
        except Exception as error:
            checks.append((label, False, f"{type(error).__name__}: {repo[0]}"))
    checks.append(("a CUDA card (the CPU is much slower)", torch.cuda.is_available(), torch.cuda.get_device_name() if torch.cuda.is_available() else "none"))
    for label, good, detail in checks:
        print(f"{'ok  ' if good else 'MISS'} {label}: {detail}")
    sys.exit(0 if all(good for _, good, _ in checks) else 1)


def corpus_command(args):
    from evaluation import corpus_report

    if args.action == "fetch":
        return corpus.fetch(pipeline.log)
    if args.action == "build":
        keep("corpus", corpus.build(pipeline.log))
    if args.action == "refresh":
        keep("corpus-refresh", corpus.refresh(pipeline.log))
    if args.action == "blind":
        print(corpus.blind(pipeline.log))
    corpus_report.write()


def frontend(args):
    from evaluation import differential

    found = differential.all_rows(pipeline.log)
    differential.write(found)


def repair(args):
    from evaluation import repair as module

    found = module.run(args.commit)
    keep("repair", found)
    print(json.dumps({name: value for name, value in found.items() if name not in ("metrics", "fit")}))
    print({name: {key: value for key, value in own.items() if key != "margins"} for name, own in found["fit"].items()})


def qualify(args):
    from evaluation import controls, references

    found = references.qualify()
    limits = controls.calibrate(found["Reader (ClArTTS test recordings)"])
    pipeline.log(f"limits from the reader: {limits}")


def analyze(args):
    rows = corpus.load(args.tier)[:args.limit_texts]
    if not rows:
        sys.exit(f"FAIL: the corpus has no tier {args.tier}")
    if (args.tier == "final" or args.tier.startswith("release-")) and not args.open_final:
        sys.exit(f"FAIL: the suite {args.tier} is closed. `evaluate.py release` opens it one time, for a release decision")
    pipeline.measure(rows, settings_of(args), name=args.name or f"{args.tier}-voice{args.voice}")


def synthesize(args):
    import soundfile

    from evaluation import signal

    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    for row in corpus.load(args.tier)[:args.limit_texts]:
        soundfile.write(folder / f"{row['id']}.wav", pipeline.synthesize(pipeline.rows_for(row, settings_of(args)), settings_of(args)).audio, signal.RATE, subtype="PCM_24")
    print(folder)


def selftest(args):
    from evaluation import controls

    rows = corpus.load("smoke")
    results, null = controls.run(rows)
    detected = controls.detection(rows)
    keep("selftest", {"controls": results, "noise": null, "detection": detected})
    results += [{"kind": "resonance", **row} for row in controls.resonance_controls()]
    results += [{"kind": "room", **row} for row in controls.room_controls(rows)]
    failed = [row["control"] for row in results if not row["passed"]]
    print(f"{len(results) - len(failed)} of {len(results)} controls passed" + (f"; failed: {failed}" if failed else ""))


def oracle(args):
    from evaluation import oracle as module

    module.run(args.limit_texts)


def details(args):
    from evaluation import context, samples, training

    rows = corpus.load("development")
    keep("training", training.run())
    keep("samples", {"times": samples.times_agree(), "published": samples.published(), "long": samples.long_form(corpus.load("long"))})
    keep("context", {"tier": "development", "voices": {voice: context.run(rows, Settings(voice=voice)) for voice in (1, 0)}, "teacher": context.teacher()})


def ablate(args):
    from evaluation import experiments

    keep("ablations" + (f"-{args.groups}" if args.groups else ""), experiments.run(corpus.load("development")[:args.limit_texts or 60], args.groups, args.voice))


def compare(args):
    from evaluation import score

    for name, row in score.compare(pipeline.load(args.before), pipeline.load(args.after)).items():
        print(f"{name:28} {row['before']:10.4f} {row['after']:10.4f} {row['delta']:+10.4f} [{row['low']:+.4f}, {row['high']:+.4f}] p {row['holm']:.4f} d {row['effect']:+.2f} n {row['n']}")


def gate(args):
    from evaluation import gates

    sys.exit(gates.check(args.before, args.after))


def release(args):
    from evaluation import release as module

    sys.exit(module.run(Path(args.plan)))


def qe23(args):
    from evaluation import qe23 as module

    module.use(args.revision)
    found = module.STAGES[args.stage]()
    print(json.dumps(found, ensure_ascii=False, default=float)[:4000])


def report(args):
    from evaluation import report as module

    module.write(audio=not args.no_audio)


def everything(args):
    corpus_command(argparse.Namespace(action="build"))
    frontend(args)
    qualify(args)
    selftest(args)
    for tier in ("smoke", "development", "challenge", "long"):
        for voice in (1, 0):
            analyze(argparse.Namespace(tier=tier, voice=voice, limit_texts=None, open_final=False, name=None))
    oracle(argparse.Namespace(limit_texts=None))
    details(args)
    ablate(argparse.Namespace(groups=None, limit_texts=60, voice=1))
    report(argparse.Namespace(no_audio=False))


def main():
    parser = argparse.ArgumentParser(description="Machine evaluation of Qaala.")
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name, run, help):
        found = commands.add_parser(name, help=help)
        found.set_defaults(run=run)
        return found

    def options(found, tier=True):
        if tier:
            found.add_argument("--tier", default="smoke", help=f"{', '.join(TIERS)}, final or a blind suite release-<n>")
            found.add_argument("--limit-texts", type=int, help="the first N texts only")
        found.add_argument("--voice", type=int, default=1)
        for name, kind in Settings.__annotations__.items():
            if name != "voice":
                found.add_argument(f"--{name.replace('_', '-')}", type=kind)
        return found

    add("doctor", doctor, "look for the model, the sources and the evaluators")
    add("corpus", corpus_command, "fetch the sources, build the corpus, write its report").add_argument("action", choices=("fetch", "build", "refresh", "blind", "coverage"))
    add("frontend", frontend, "compare the front end with the independent reference on all the hadith")
    add("repair", repair, "measure the hadith that a front-end change gives other sounds").add_argument("commit", help="the commit before the change")
    add("references", qualify, "qualify the other systems and the reader, set the limits of the sound checks")
    add("selftest", selftest, "find known faults that the program puts into the speech")
    options(add("synthesize", synthesize, "write wav files")).add_argument("--out", required=True)
    found = options(add("analyze", analyze, "synthesize and measure one tier"))
    found.add_argument("--name")
    found.add_argument("--open-final", action="store_true")
    add("oracle", oracle, "put the timing, pitch and energy of the teacher into the student").add_argument("--limit-texts", type=int)
    add("details", details, "the published samples, drift in long texts, pauses by place, chain against main text, word stress")
    found = add("ablate", ablate, "change one thing at a time")
    found.add_argument("--groups", help="for example AD")
    found.add_argument("--limit-texts", type=int)
    found.add_argument("--voice", type=int, default=1)
    for name, run, text in (("compare", compare, "the paired differences of two runs"), ("gate", gate, "pass or fail a new run against an old run")):
        found = add(name, run, text)
        found.add_argument("before")
        found.add_argument("after")
    add("release", release, "decide if a version can be released: no loss, and the promised improvement").add_argument("plan", help="a committed JSON file in evaluation/releases")
    command = add("qe23", qe23, "experiment QE-23: the cut near 3.75 kHz")
    command.add_argument("stage", choices=("references", "smoke", "development", "challenge", "long", "seeds", "aac", "freeze", "regression", "report"))
    command.add_argument("--revision", type=int, default=1, choices=(1, 2), help="the protocol revision (default 1)")
    add("report", report, "write the Markdown and HTML reports from the saved runs").add_argument("--no-audio", action="store_true")
    add("run", everything, "all stages; saved scores are used again")
    args = parser.parse_args()
    try:
        args.run(args)
    except ValueError as error:
        sys.exit(f"FAIL: {error}")


if __name__ == "__main__":
    main()
