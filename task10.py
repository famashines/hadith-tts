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
import random
import sys
import time
from pathlib import Path

import numpy as np

import synth
import task4 as T
import task5

ONNX = Path.home() / ".cache/hadith-tts/task5/runs/arm-2-61768b25223c/onnx/step-00070000.onnx"
TRAIN = task5.HOME / "data" / "arm-2" / "train.jsonl"
TEACHER, OLD, NEW, READER = "teacher", "voice 1, lift of voice 0", "voice 1, own lift", "voice 0, shipped"
ALL_LIMIT, CLASS_LIMIT, LAST_LIMIT, ENOUGH = 1.5, 2.0, 1.0, 40
TAIL = 44.0


def kind(token):
    symbol = {number: symbol for symbol, number in synth.SYMBOL_TO_ID.items()}[token]
    value = synth.OWN_LIFTS.get(token)
    return ("s ʃ sˤ" if value is None else "vowel" if symbol[0] in "aiu" else "ʔ b t θ d f k h q x ħ tˤ" if token in synth.LIFTED
            else "n m" if symbol in ("n", "m") else "l r" if symbol in ("l", "ɫ", "r", "rˤ") else "other voiced")


def spoken(session, row, way):
    audio, frames = synth.shaped(session, row["tokens"], row.get("stress"), lift=0.0 if way == OLD else synth.LIFT, voice=int(way != READER))
    if way == OLD:
        knots = synth.lifted(np.array(row["tokens"]), frames, synth.LIFT)
        audio = audio * np.interp(np.arange(len(audio)), np.arange(len(knots)) * synth.HOP, knots).astype(np.float32)
    return synth.room(audio, TAIL), frames


def places(tokens, frames):
    ends, sounds = frames.cumsum(), np.flatnonzero(~np.isin(tokens, synth.PAUSES))
    found = {int(sound): "inside" for sound, _, pause in synth.last_consonants(tokens, frames, synth.SYMBOL_TO_ID.values()) if ends[sound] + pause < ends[-1]}
    found[int(sounds[-1])] = "end"
    return {sound: place for sound, place in found.items() if frames[sound] >= 4}


def quarters(audio, tokens, frames):
    import quality as Q

    size, ends = int(frames.sum()), frames.cumsum()
    power = (audio[:size * synth.HOP].astype(np.float64).reshape(size, synth.HOP) ** 2).mean(axis=1)
    level, steps = Q.db(power[np.repeat(~np.isin(tokens, synth.PAUSES), frames)].mean()), np.abs(np.diff(audio))
    found = {}
    for sound, place in places(tokens, frames).items():
        end, long = int(ends[sound]), int(frames[sound])
        found[sound] = {"kind": kind(int(tokens[sound])), "place": place, "step": float(steps[end * synth.HOP:(end + 4) * synth.HOP].max(initial=0) / steps.max()),
                        "levels": [float((Q.db(power[end - long:end][k * long // 4:(k + 1) * long // 4]) - level).mean()) for k in range(4)]}
    return found


def opened(model):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    ort.set_seed(0)
    return ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])


def level_rows(found):
    rows, good = [], True
    cell = lambda values: "{:+.1f} ± {:.1f}".format(*task5.interval(values))
    for place in ("end", "inside"):
        kinds = [row["kind"] if row["place"] == place else None for row in found[TEACHER]]
        for name in ("all", *sorted(set(kinds) - {None}, key=kinds.count, reverse=True)):
            at = [n for n, kind in enumerate(kinds) if kind and name in ("all", kind)]
            apart = {(way, base): [[found[way][n]["levels"][k] - found[base][n]["levels"][k] for n in at] for k in range(4)]
                     for way, base in ((OLD, TEACHER), (NEW, TEACHER), (NEW, READER))}
            means = [task5.interval(values) for values in apart[NEW, TEACHER][:3 if place == "end" else 4]]
            passed = max(abs(mean) for mean, _ in means) <= ALL_LIMIT if name == "all" else all(abs(mean) - half <= CLASS_LIMIT for mean, half in means)
            if place == "end":
                passed &= np.mean(apart[NEW, READER][3]) <= LAST_LIMIT
            judged = len(at) >= ENOUGH
            good &= bool(passed) or not judged
            for (way, base), values in apart.items():
                result = ("pass" if passed else "FAIL") if judged else "reported"
                rows.append((place, name, len(at), f"{way}, against {base}", *map(cell, values), result if way == NEW and base == TEACHER else ""))
    return rows, good


def write(name, title, lines):
    path = T.RESULTS / f"{name}.md"
    path.write_text("\n".join([f"# {title}", "", *lines, ""]), encoding="utf-8")
    print(path.read_text(encoding="utf-8"))


def levels(model):
    import torch

    rows = random.Random(0).sample([row for row in T.load(TRAIN) if row["speaker"] == T.VOICE_ID], 400)
    session, found = opened(model), {way: [] for way in (TEACHER, OLD, NEW, READER)}
    for row in rows:
        tokens = np.array(row["tokens"])
        wave = torch.load(task5.HOME / "data" / "features" / row["path"], weights_only=True)["wave"].numpy()
        made = [quarters(wave, tokens, np.array(row["durations"])), *(quarters(audio, tokens, frames) for audio, frames in (spoken(session, row, way) for way in (OLD, NEW, READER)))]
        for sound in sorted(set.intersection(*map(set, made))):
            for way, values in zip(found, made):
                found[way].append(values[sound])
    table, good = level_rows(found)
    write("task10-levels", "Task 10: the level of the last sound of voice 1 before a pause", [
        f"Result: {'pass' if good else 'FAIL'}.", "",
        f"{len(rows)} `b1` training texts (the values were tuned on them). Level of the last sound before a pause in dB against the speech of the clip, in four quarters;",
        "each cell is a mean difference ± 95% interval over the places. All model audio has the tail of 44 dB. A place counts if the teacher and each model audio have a pause",
        "of 4 frames or more there (not asked at the clip end) and 4 frames or more for the sound. The limits are in \"Task 10\" of the plan of version 0.2.", "",
        "| Place | Last sound | Places | Compared | Quarter 1 | Quarter 2 | Quarter 3 | Quarter 4 | Result |", "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |",
        *("| " + " | ".join(map(str, row)) + " |" for row in table), "",
        "Largest sample step in the 4 frames after the sound, share of the largest step of the clip, highest value: "
        + ", ".join(f"{way} {max(row['step'] for row in found[way]):.1%}" for way in (OLD, NEW, READER)) + "."])
    return good


def guard(model, device):
    from hadith_tts.phones import SYMBOLS

    rows = [{**row, "ref": T.bare(row["text"])} for row in task5.lines_of("validation")]
    sounds, words = {}, {}
    for way in (OLD, NEW):
        session = opened(model)
        made = [(audio, [SYMBOLS[token] for token in row["tokens"]], frames) for row in rows for audio, frames in (spoken(session, row, way),)]
        sounds[way] = list(task5.acoustic(rows, [(audio.astype(np.float64), symbols, frames) for audio, symbols, frames in made]))
        words[way] = list(task5.heard(rows, made, device))
    gates = [(title, value, "FAIL" if result == "FAIL" else "pass") for title, value, result in task5.sound_gates(sounds[OLD], sounds[NEW], False)[:4]]
    gates += task5.word_gates(words[OLD], words[NEW])
    failed, unclear = ([title for title, _, result in gates if result.startswith(word)] for word in ("FAIL", "not clear"))
    write("task10-guard", "Task 10: the own lift of voice 1, validation texts", [
        f"Result: {'FAIL: ' + '; '.join(failed) if failed else 'not clear: ' + '; '.join(unclear) if unclear else 'pass'}.", "",
        f"{len(rows)} ClArTTS validation texts, voice 1, tail 44 dB on both sides: the lift of voice 0 (8 dB) against the own lift. Whisper on {device}. Read one time.",
        "The limits are in \"Task 10\" of the plan of version 0.2.", "",
        "| Measure | Lift of voice 0 -> own lift | Result |", "| --- | --- | --- |", *("| " + " | ".join(row) + " |" for row in gates), "",
        f"- Model: `{hashlib.sha256(Path(model).read_bytes()).hexdigest()[:12]}`. Date: {time.strftime('%Y-%m-%d')}."])
    return not failed and not unclear


def main():
    parser = argparse.ArgumentParser(description="The own lift of the last sound of voice 1: the level against the teacher, then one guard run on the validation texts.")
    parser.add_argument("step", choices=("levels", "guard"))
    parser.add_argument("--onnx", default=ONNX)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"), help="for Whisper")
    args = parser.parse_args()
    if args.step == "guard" and (T.RESULTS / "task10-guard.md").exists():
        sys.exit("STOP: results/task10-guard.md exists; the guard runs one time")
    sys.exit(0 if (levels(args.onnx) if args.step == "levels" else guard(args.onnx, args.device)) else 1)


if __name__ == "__main__":
    main()
