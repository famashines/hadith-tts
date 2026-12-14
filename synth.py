# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy",
#     "onnxruntime",
#     "soundfile",
# ]
# ///
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from hadith_tts.frontend import PAUSE_SYMBOLS, record
from hadith_tts.hadith import BOOKS, load, source
from hadith_tts.phones import ARABIC, BOS, EOS, SP, SYMBOL_TO_ID

HOP, RATE = 256, 24000
PAUSES = [SYMBOL_TO_ID[symbol] for symbol in (BOS, EOS, SP, *PAUSE_SYMBOLS)]
LIFTED = [SYMBOL_TO_ID[phone.symbol] for phone in ARABIC
          if phone.voiceless and phone.symbol not in ("s", "ʃ", "sˤ") or phone.symbol in ("b", "d")]
LIFT_STOP, LIFT_HOLD, LIFT_FALL = 4, 6, 3


def last_consonants(tokens, frames):
    ends, sounds = frames.cumsum(), np.flatnonzero(~np.isin(tokens, PAUSES))
    for sound, following in zip(sounds, np.r_[sounds[1:], len(tokens)]):
        pause = ends[following - 1] - ends[sound]
        if tokens[sound] in LIFTED and frames[sound] and pause >= LIFT_STOP:
            yield sound, ends[sound], pause


def lifted(tokens, frames, lift):
    knots = np.zeros(frames.sum() + 1)
    for sound, end, pause in last_consonants(tokens, frames):
        hold = end + min(LIFT_HOLD, pause - LIFT_FALL)
        knots[end - frames[sound]:end + 1] = np.linspace(0, lift, frames[sound] + 1)
        knots[end:hold + 1] = lift
        knots[hold:hold + LIFT_FALL + 1] = np.linspace(lift, 0, LIFT_FALL + 1)
    return 10 ** (knots / 20)


def find(first, number=None):
    if first not in BOOKS:
        if number is not None:
            sys.exit("FAIL: put the text in quotation marks")
        return None, None, source(first, (None, None))
    if number is None:
        sys.exit(f"FAIL: give the number of the hadith after the book {first}")
    texts = [row["text"] for row in load(first) if str(row["hadithnumber"]) == number]
    if not texts:
        sys.exit(f"FAIL: the book {first} has no hadith with the number {number}")
    return first, number, source(texts[0], (first, number))


def speak(session, hadith, quiet=0.0, speed=1.0, lift=0.0):
    parts = record(hadith)["parts"]
    if not parts:
        sys.exit("FAIL: the text has no sound")
    audios, durations, seconds, one = [], [], 0.0, np.array([1.0], np.float32)
    for part in parts:
        tokens = np.array([part["tokens"]], np.int64)
        start = time.perf_counter()
        audio, frames = session.run(["audio", "durations"], {
            "tokens": tokens, "stress": np.zeros_like(tokens), "voice": np.array([0], np.int64),
            "speed": one * speed, "pitch_shift": one * 0, "pitch_range": one})
        seconds += time.perf_counter() - start
        assert audio.shape[1] == frames.sum() * HOP, "the audio length is not the sum of the durations times 256"
        pause = np.r_[True, np.repeat(np.isin(tokens[0], PAUSES), frames[0]), True]
        knots = np.where(pause[:-1] & pause[1:], 10 ** (-quiet / 20), 1.0) * lifted(tokens[0], frames[0], lift)
        gain = np.interp(np.arange(audio.shape[1]), np.arange(len(knots)) * HOP, knots)
        audios.append(audio[0] * gain.astype(np.float32))
        durations.append(frames[0].tolist())
    result = record(hadith, durations)
    scale = min(1.0, 0.99 / max(max(np.abs(audio).max() for audio in audios), 1e-9))
    pieces = []
    for audio, part in zip(audios, result["parts"]):
        pieces += [audio * scale, np.zeros(part["silence_samples"], np.float32)]
    joined = np.concatenate(pieces).astype(np.float32)
    assert len(joined) == result["samples"], "the joined audio does not have the length of the timeline"
    return joined, result, seconds


def main():
    parser = argparse.ArgumentParser(description="Write the audio and the word times of one hadith.")
    parser.add_argument("source", nargs="+", help="<book> <number>, or one text in quotation marks")
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--out", type=Path, default=Path("."))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--speed", type=float, default=1.0,
                        help="the speed input of the model: each sound gets its frames divided by this (default 1; 0.9 is slower)")
    parser.add_argument("--quiet-pauses", type=float, default=0.0, metavar="DB",
                        help="make the pause frames of the model this many dB quieter (default 0: no change)")
    parser.add_argument("--lift-ends", type=float, default=8.0, metavar="DB",
                        help="make the last consonant before a pause louder, from 0 dB at its start to this many dB at its end; "
                             "for b, d and the voiceless consonants but s, ʃ, sˤ (default 8; 0: no change)")
    args = parser.parse_args()
    if len(args.source) > 2:
        parser.error("give <book> <number>, or one text in quotation marks")
    if not 0.25 <= args.speed <= 4:
        parser.error("--speed must be from 0.25 to 4")
    if args.quiet_pauses < 0:
        parser.error("--quiet-pauses must be 0 or more")
    if not 0 <= args.lift_ends <= 12:
        parser.error("--lift-ends must be from 0 to 12")
    import onnxruntime as ort
    import soundfile

    book, number, hadith = find(*args.source)
    ort.set_seed(0)
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(args.onnx, options, providers=["CPUExecutionProvider"])
    audio, result, seconds = speak(session, hadith, args.quiet_pauses, args.speed, args.lift_ends)
    name = f"{book}-{number}" if book else "text"
    args.out.mkdir(parents=True, exist_ok=True)
    soundfile.write(args.out / f"{name}.wav", audio, RATE, subtype="PCM_16")
    (args.out / f"{name}.json").write_text(
        json.dumps({"book": book, "number": number, **result, "wav": f"{name}.wav"}, ensure_ascii=False) + "\n", encoding="utf-8")
    length = len(audio) / RATE
    print(f"{args.out / name}.wav: {len(result['parts'])} parts, {length:.2f} s of audio, {seconds:.2f} s of synthesis, "
          f"real-time factor {seconds / length:.3f} with {args.threads} thread(s)")


if __name__ == "__main__":
    main()
