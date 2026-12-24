# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy",
#     "onnx",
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
STOPS = [SYMBOL_TO_ID[symbol] for symbol in (EOS, *PAUSE_SYMBOLS)]
TAIL_SECONDS, TAIL_DECAY = 0.35, 0.3
BAND_PAD = 8192
SPARED = [SYMBOL_TO_ID[symbol] for symbol in ("s", "ʃ", "sˤ", "z", "θ", "ð", "ðˤ", "f", "x", "ħ", "h", "ɣ", "ʕ", "q")]
SOUNDS = [number for number in SYMBOL_TO_ID.values() if number not in PAUSES]
LEVEL = (2.6, -9.9)
TAIL_DRY = (0.0, 10.0)
LIFTED = [SYMBOL_TO_ID[phone.symbol] for phone in ARABIC
          if phone.voiceless and phone.symbol not in ("s", "ʃ", "sˤ") or phone.symbol in ("b", "d")]
LIFT_STOP, LIFT_HOLD, LIFT_FALL = 4, 6, 3
LIFT, OWN_RISE = 8.0, 3
OWN_LIFTS = {SYMBOL_TO_ID[phone.symbol]: (0.0, 2.0) if phone.kind == "vowel" else (2.0, 3.0) if SYMBOL_TO_ID[phone.symbol] in LIFTED else (2.0, 5.0)
             for phone in ARABIC if phone.symbol not in ("s", "ʃ", "sˤ")}


def last_consonants(tokens, frames, lifted=LIFTED):
    ends, sounds = frames.cumsum(), np.flatnonzero(~np.isin(tokens, PAUSES))
    for sound, following in zip(sounds, np.r_[sounds[1:], len(tokens)]):
        pause = ends[following - 1] - ends[sound]
        if tokens[sound] in lifted and frames[sound] and pause >= LIFT_STOP:
            yield sound, ends[sound], pause


def lifted(tokens, frames, lift, voice=0):
    knots = np.zeros(frames.sum() + 1)
    for sound, end, pause in last_consonants(tokens, frames, OWN_LIFTS if voice else LIFTED):
        size = frames[sound]
        if voice:
            top = lift / LIFT * OWN_LIFTS[tokens[sound]][int(end + pause == frames.sum())]
            knots[end - size:end + 1] = np.interp(np.arange(size + 1), [0, min(OWN_RISE, size / 2), size * 3 / 4, size], [0, top, top, 0])
            continue
        hold = end + min(LIFT_HOLD, pause - LIFT_FALL)
        knots[end - size:end + 1] = np.linspace(0, lift, size + 1)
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


def open_model(path, options):
    import onnx
    import onnxruntime as ort

    model = onnx.load(path)
    next(item for item in model.graph.input if item.name == "speed").type.tensor_type.shape.dim[0].dim_param = "tokens"
    return ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])


def speeds(tokens, speed, stretch):
    if stretch == 1:
        return np.array([speed], np.float32)
    found = np.full(len(tokens), speed, np.float32)
    found[[i for i, (sound, following) in enumerate(zip(tokens, tokens[1:])) if sound not in PAUSES and following in STOPS]] /= stretch
    return found


def shaped(session, tokens, stress=None, speed=1.0, quiet=0.0, lift=0.0, stretch=1.0, voice=0):
    tokens, one = np.array([tokens], np.int64), np.array([1.0], np.float32)
    audio, frames = session.run(["audio", "durations"], {
        "tokens": tokens, "stress": np.zeros_like(tokens) if stress is None else np.array([stress], np.int64),
        "voice": np.array([voice], np.int64), "speed": speeds(tokens[0], speed, stretch), "pitch_shift": one * 0, "pitch_range": one})
    assert audio.shape[1] == frames.sum() * HOP, "the audio length is not the sum of the durations times 256"
    return gained(audio[0], tokens[0], frames[0], quiet, lift, voice), frames[0]


def gained(audio, tokens, frames, quiet, lift, voice):
    pause = np.r_[True, np.repeat(np.isin(tokens, PAUSES), frames), True]
    knots = np.where(pause[:-1] & pause[1:], 10 ** (-quiet / 20), 1.0) * lifted(tokens, frames, lift, voice)
    gain = np.interp(np.arange(len(audio)), np.arange(len(knots)) * HOP, knots)
    return audio * gain.astype(np.float32)


def room(audio, tail):
    if not tail:
        return audio
    size = int(TAIL_SECONDS * RATE)
    decay = np.random.default_rng(0).standard_normal(size - 1) * np.exp(-6.9 * np.arange(1, size) / RATE / TAIL_DECAY)
    response, length = np.r_[1.0, decay * 10 ** (-tail / 20)], len(audio) + size - 1
    return np.fft.irfft(np.fft.rfft(audio, length) * np.fft.rfft(response, length), length)[:len(audio)].astype(np.float32)


def peaking(hertz, centre, cut, q):
    w, w0 = 2 * np.pi * np.asarray(hertz) / RATE, 2 * np.pi * centre / RATE
    a, alpha = 10 ** (-cut / 40), np.sin(w0) / (2 * q)
    z = np.exp(-1j * w)
    top = (1 + alpha * a) - 2 * np.cos(w0) * z + (1 - alpha * a) * z ** 2
    bottom = (1 + alpha / a) - 2 * np.cos(w0) * z + (1 - alpha / a) * z ** 2
    return np.abs(top / bottom)


def band(audio, centre, cut, q):
    if not cut:
        return audio
    length = len(audio) + BAND_PAD
    response = peaking(np.fft.rfftfreq(length, 1 / RATE), centre, cut, q)
    return np.fft.irfft(np.fft.rfft(audio, length) * response, length)[:len(audio)].astype(np.float32)


def spared(parts, gaps, ramp, sounds=SPARED):
    weight = np.concatenate([np.r_[np.repeat(np.where(np.isin(tokens, sounds), 0.0, 1.0), np.asarray(frames) * HOP), np.ones(gap)]
                             for (tokens, frames), gap in zip(parts, gaps, strict=True)])
    size = max(1, round(ramp / 2000 * RATE))
    for _ in range(2):
        sums = np.cumsum(np.r_[0.0, np.full(size // 2, weight[0]), weight, np.full(size - 1 - size // 2, weight[-1])])
        weight = (sums[size:] - sums[:-size]) / size
    return weight


def levelled(audio, voice):
    audio = audio * 10 ** (LEVEL[voice] / 20)
    return (audio * min(1.0, 0.99 / max(np.abs(audio).max(), 1e-9))).astype(np.float32)


def finished(audio, tail, cut, voice, weight=None, pauses=None):
    wet = room(audio, tail)
    audio = wet if pauses is None or wet is audio else audio + pauses.astype(np.float32) * (wet - audio)
    done = band(audio, *cut)
    if weight is not None and done is not audio:
        done = audio + weight.astype(np.float32) * (done - audio)
    return levelled(done, voice)


def speak(session, hadith, quiet=0.0, speed=1.0, lift=0.0, stretch=1.0, tail=0.0, voice=0, cut=(0.0, 0.0, 0.0), spare=0.0, dry=0.0):
    parts = record(hadith)["parts"]
    if not parts:
        sys.exit("FAIL: the text has no sound")
    audios, durations, seconds = [], [], 0.0
    for part in parts:
        start = time.perf_counter()
        audio, frames = shaped(session, part["tokens"], None, speed, quiet, lift, stretch, voice)
        seconds += time.perf_counter() - start
        audios.append(audio)
        durations.append(frames.tolist())
    result = record(hadith, durations)
    pieces = []
    for audio, part in zip(audios, result["parts"]):
        pieces += [audio, np.zeros(part["silence_samples"], np.float32)]
    gaps = [part["silence_samples"] for part in result["parts"]]
    timed = [(part["tokens"], frames) for part, frames in zip(parts, durations)]
    weight = spared(timed, gaps, spare) if spare else None
    pauses = spared(timed, gaps, dry, SOUNDS) if tail and dry else None
    joined = finished(np.concatenate(pieces), tail, cut, voice, weight, pauses)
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
                             "for b, d and the voiceless consonants but s, ʃ, sˤ (default 8; 0: no change). "
                             "Voice 1 has its own values at 8, for the middle of the sound: at the end of a part 3 dB for these sounds, 5 dB for "
                             "the other consonants but s, ʃ, sˤ, and 2 dB for a vowel; at other pauses 2 dB for these consonants; another value scales them")
    parser.add_argument("--stretch-ends", type=float, default=1.0, metavar="FACTOR",
                        help="make the last sound before each stop this many times longer (default 1: no change; "
                             "1.12 makes the recogniser worse, see CHANGELOG.md)")
    parser.add_argument("--tail", type=float, default=44.0, metavar="DB",
                        help="add a short room decay of 300 ms: the gain of its response in dB, a larger value is quieter; "
                             "the full tail has about 17 dB less energy than the direct sound at 44 (default 44; 0: no tail)")
    parser.add_argument("--tail-dry", type=float, metavar="MS",
                        help="add the room decay only in the pauses, with a smooth change of this many ms at the edges of the speech "
                             "(default: 0 for voice 0, also under the speech; 10 for voice 1)")
    parser.add_argument("--band", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("HZ", "DB", "Q"),
                        help="a peaking cut after the room tail: centre in Hz, cut in dB, quality Q (default: no cut); "
                             "zero phase, so the word times do not move")
    parser.add_argument("--band-spare", type=float, default=0.0, metavar="MS",
                        help="do not cut the sounds s, ʃ, sˤ, z, θ, ð, ðˤ, f, x, ħ, h, ɣ, ʕ, q, with a smooth change of this many ms "
                             "at their edges (default 0: cut all sounds)")
    parser.add_argument("--voice", type=int, default=0, help="the number of the voice in the model (default 0)")
    args = parser.parse_args()
    if len(args.source) > 2:
        parser.error("give <book> <number>, or one text in quotation marks")
    if args.voice < 0:
        parser.error("--voice must be 0 or more")
    if not 0.25 <= args.speed <= 4:
        parser.error("--speed must be from 0.25 to 4")
    if args.quiet_pauses < 0:
        parser.error("--quiet-pauses must be 0 or more")
    if not 0 <= args.lift_ends <= 12:
        parser.error("--lift-ends must be from 0 to 12")
    if not 1 <= args.stretch_ends <= 1.5:
        parser.error("--stretch-ends must be from 1 to 1.5")
    if args.tail and not 30 <= args.tail <= 80:
        parser.error("--tail must be 0, or from 30 to 80")
    if args.tail_dry is None:
        args.tail_dry = TAIL_DRY[args.voice]
    if args.tail_dry and not 2 <= args.tail_dry <= 50:
        parser.error("--tail-dry must be 0, or from 2 to 50")
    if args.band[1] and not (1000 <= args.band[0] <= 10000 and 0 < args.band[1] <= 30 and 0.5 <= args.band[2] <= 20):
        parser.error("--band needs HZ from 1000 to 10000, DB from 0 to 30 and Q from 0.5 to 20")
    if args.band_spare and not 2 <= args.band_spare <= 50:
        parser.error("--band-spare must be 0, or from 2 to 50")
    import onnxruntime as ort
    import soundfile

    book, number, hadith = find(*args.source)
    ort.set_seed(0)
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    session = open_model(args.onnx, options) if args.stretch_ends != 1 else ort.InferenceSession(
        args.onnx, options, providers=["CPUExecutionProvider"])
    audio, result, seconds = speak(session, hadith, args.quiet_pauses, args.speed, args.lift_ends, args.stretch_ends, args.tail, args.voice, tuple(args.band), args.band_spare, args.tail_dry)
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
