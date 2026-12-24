import bisect

import numpy as np

from hadith_tts.frontend import PAUSE_SYMBOLS
from hadith_tts.phones import ARABIC

RATE, HOP, STEP = 24000, 256, 256 / 24000
VOWELS = frozenset(phone.symbol for phone in ARABIC if phone.kind == "vowel")
SILENT = frozenset((*PAUSE_SYMBOLS, "<bos>", "<eos>", "<sp>"))
VOICELESS = frozenset(("t", "θ", "ħ", "x", "s", "ʃ", "sˤ", "tˤ", "f", "q", "k", "h", "ʔ"))
STOPS = frozenset(("b", "t", "d", "dˤ", "tˤ", "q", "k", "ʔ"))
DEPTH, SHORTEST, LOW = 30.0, 0.12, 2 ** -0.5
CREAK_WINDOW = 0.15


def db(value):
    return 10 * np.log10(np.maximum(value, 1e-12))


def frames(audio, size=HOP):
    return audio[:len(audio) // size * size].reshape(-1, size).astype(np.float64)


def speech_mask(audio):
    power = db((frames(audio) ** 2).mean(1))
    return power > np.percentile(power, 95) - DEPTH


def runs(flags):
    edges = np.flatnonzero(np.diff(np.r_[False, flags, False].astype(int)))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def levels(audio):
    import pyloudnorm
    from scipy.signal import resample_poly

    audio = np.asarray(audio, np.float64)
    speech = speech_mask(audio)
    power = (frames(audio) ** 2).mean(1)
    peak = np.abs(audio).max()
    spectrum = np.abs(np.fft.rfft(frames(audio)[speech] * np.hanning(HOP))) ** 2
    high = int(4000 * HOP / RATE)
    return {"high band": float(db(spectrum[:, high:].sum()) - db(spectrum[:, 1:high].sum())), "peak": 20 * np.log10(peak + 1e-12), "true peak": 20 * np.log10(np.abs(resample_poly(audio, 4, 1)).max() + 1e-12),
            "rms": float(db((audio ** 2).mean())), "speech level": float(db(power[speech].mean())),
            "lufs": float(pyloudnorm.Meter(RATE).integrated_loudness(np.pad(audio, (0, max(0, int(0.45 * RATE) - len(audio)))))),
            "crest": 20 * np.log10(peak + 1e-12) - float(db((audio ** 2).mean())), "clipped": int((np.abs(audio) >= 0.9999).sum()),
            "dc": float(audio.mean()), "floor": float(db(power[speech].mean()) - db(np.median(power[~speech]))) if (~speech).any() else None}


def pauses(audio):
    speech = speech_mask(audio)
    found = [(a, b) for a, b in runs(~speech) if a and b < len(speech) and (b - a) * STEP >= SHORTEST]
    return [(a * STEP, b * STEP) for a, b in found]


def phrases(audio):
    speech = np.flatnonzero(speech_mask(audio))
    edges = [speech[0] * STEP, *(point for pause in pauses(audio) for point in pause), (speech[-1] + 1) * STEP]
    return list(zip(edges[::2], edges[1::2]))


def praat_pitch(audio, low=50.0, high=400.0):
    import parselmouth

    sound = parselmouth.Sound(np.asarray(audio, np.float64), RATE)
    pitch = sound.to_pitch_ac(time_step=STEP, pitch_floor=low, pitch_ceiling=high)
    times = (np.arange(len(audio) // HOP) + 0.5) * STEP
    return np.array([pitch.get_value_at_time(t) for t in times])


def pyin_pitch(audio, low=50.0, high=400.0):
    import librosa
    import soxr

    small = soxr.resample(np.asarray(audio, np.float32), RATE, 12000)
    found, voiced, _ = librosa.pyin(small, fmin=low, fmax=high, sr=12000, frame_length=1024, hop_length=128, center=True, resolution=0.2)
    return np.where(voiced, found, np.nan)[:len(audio) // HOP]


def tones(hertz, base=100.0):
    return 12 * np.log2(np.asarray(hertz, float) / base)


def pitch_facts(audio, both=True):
    one = praat_pitch(audio)
    found = {"praat": one}
    kept = one[np.isfinite(one)]
    result = {"f0 median": float(np.median(kept)), "f0 low": float(np.percentile(kept, 5)), "f0 high": float(np.percentile(kept, 95)),
              "f0 spread": float((np.percentile(tones(kept), 75) - np.percentile(tones(kept), 25)) / 1.349), "voiced": float(np.isfinite(one).mean())} if len(kept) > 20 else {}
    if both:
        two = pyin_pitch(audio)
        size = min(len(one), len(two))
        found["pyin"] = two
        shared = np.isfinite(one[:size]) & np.isfinite(two[:size])
        apart = np.abs(tones(one[:size][shared]) - tones(two[:size][shared]))
        result |= {"f0 agree": float((apart < 1).mean()) if shared.any() else None, "f0 octave": float((apart > 6).mean()) if shared.any() else None}
    return result, found


def contour(hertz, start, end, size=20):
    part = hertz[int(start / STEP):int(end / STEP)]
    known = np.flatnonzero(np.isfinite(part))
    if len(known) < 12:
        return None
    return np.interp(np.linspace(known[0], known[-1], size), known, tones(part[known]))


def prosody(audio, hertz, sounds=None):
    parts, gaps, seconds = phrases(audio), pauses(audio), len(audio) / RATE
    curves = [curve for a, b in parts if (curve := contour(hertz, a, b)) is not None]
    talk = sum(b - a for a, b in parts)
    result = {"seconds": seconds, "phrases": len(parts), "pause share": sum(b - a for a, b in gaps) / seconds,
              "pause ms": float(np.median([1000 * (b - a) for a, b in gaps])) if gaps else None,
              "pause cv": float(np.std([b - a for a, b in gaps]) / np.mean([b - a for a, b in gaps])) if len(gaps) > 2 else None,
              "phrase s": float(np.median([b - a for a, b in parts])), "pauses per minute": 60 * len(gaps) / seconds}
    if sounds:
        result["sounds per s"] = sounds / talk
    if curves:
        x = np.linspace(0, 1, 20)
        result |= {"declination": float(np.median([np.polyfit(x, curve, 1)[0] for curve in curves])), "final fall": float(np.median([curve[-3:].mean() - np.median(curve) for curve in curves])),
                   "phrase range": float(np.median([np.percentile(curve, 95) - np.percentile(curve, 5) for curve in curves]))}
    if len(curves) > 1:
        result["reset"] = float(np.median([after[:3].mean() - before[-3:].mean() for before, after in zip(curves, curves[1:])]))
        result["start spread"] = float(np.std([curve[:3].mean() for curve in curves]))
    if len(curves) > 2:
        shapes = np.array([curve - curve.mean() for curve in curves])
        matrix = np.corrcoef(shapes)
        result["same contour"] = float(np.median(matrix[np.triu_indices(len(matrix), 1)]))
        result["template"] = float(1 - ((shapes - shapes.mean(0)) ** 2).mean() / (shapes ** 2).mean())
    return result


def voice(audio, hertz):
    import parselmouth
    from parselmouth.praat import call

    sound = parselmouth.Sound(np.asarray(audio, np.float64), RATE)
    kept = hertz[np.isfinite(hertz)]
    if len(kept) < 20:
        return {}
    floor = float(np.median(kept)) * LOW
    points = call(sound, "To PointProcess (periodic, cc)", 50, 400)
    harmonic = sound.to_harmonicity_cc(time_step=STEP, minimum_pitch=50).values[0]
    ends = [(max(a, b - CREAK_WINDOW), b) for a, b in phrases(audio)]
    middles = [(a + 0.2 * (b - a), b - 0.25 * (b - a)) for a, b in phrases(audio)]

    def jitter(spans):
        values = [call(points, "Get jitter (local)", a, b, 0.0001, 0.025, 1.6) for a, b in spans]
        values = [value for value in values if np.isfinite(value)]
        return float(np.median(values)) if values else None

    def low(spans):
        values = np.concatenate([hertz[int(a / STEP):int(b / STEP)] for a, b in spans])
        values = values[np.isfinite(values)]
        return float((values < floor).mean()) if len(values) else None

    return {"hnr": float(np.median(harmonic[harmonic > -100])), "jitter": jitter(middles), "jitter end": jitter(ends),
            "shimmer": call([sound, points], "Get shimmer (local)", 0, 0, 0.0001, 0.025, 1.6, 1.6), "low end": low(ends), "low middle": low(middles), "cpp": prominence(audio)}


def prominence(audio):
    speech = speech_mask(audio)
    size = 1024
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(np.asarray(audio, np.float64), (size // 2, size)), size)[::HOP][:len(speech)]
    spectrum = np.abs(np.fft.rfft(windows[speech] * np.hanning(size))) ** 2
    cepstrum = 20 * np.log10(np.abs(np.fft.irfft(db(spectrum))) + 1e-12)[:, RATE // 400:RATE // 60]
    slope, start = np.polyfit(np.arange(cepstrum.shape[1]), cepstrum.T, 1)
    return float(np.median(cepstrum.max(1) - slope * cepstrum.argmax(1) - start))


def describe(audio, sounds=None, both=True):
    audio = np.asarray(audio, np.float64)
    found, curves = pitch_facts(audio, both)
    return {**levels(audio), **found, **prosody(audio, curves["praat"], sounds), **voice(audio, curves["praat"])}


def spans(speech):
    starts = speech.starts / RATE
    return [(symbol, start, start + size * STEP, part) for symbol, start, size, part in zip(speech.symbols, starts, speech.durations, speech.parts)]


def token_pauses(speech, threshold=0.1):
    quiet, found = [], []
    for symbol, start, end, part in spans(speech):
        if symbol in SILENT:
            quiet.append((symbol, start, end, part))
        elif quiet:
            found.append(quiet)
            quiet = []
    result = []
    for group in found[1:] if found and found[0][0][0] == "<bos>" else found:
        length = group[-1][2] - group[0][1]
        names = [name for name, a, b, _ in group if b > a]
        source = ("stop" if speech.gaps[group[0][3]] else "cut") if group[0][3] != group[-1][3] else next((name for name in (",", ".") if name in names), "<sp>")
        if length >= threshold or source in ("stop", "cut"):
            result.append({"start": group[0][1], "end": group[-1][2], "ms": 1000 * length, "source": source})
    return result


def vowel_frames(speech):
    return np.repeat([symbol in VOWELS for symbol in speech.symbols], speech.durations)


def predicted(speech):
    vowel = vowel_frames(speech)
    pitch = np.where(vowel, speech.pitch, np.nan)
    ends = []
    sizes, symbols = speech.durations, speech.symbols
    edges = np.r_[0, np.cumsum(sizes)]
    for k, symbol in enumerate(symbols[:-1]):
        if symbol in VOWELS and sizes[k] and next((s for s in symbols[k + 1:] if s in VOWELS or s in SILENT - {"<sp>"}), ".") in SILENT:
            ends.append(pitch[edges[k]:edges[k + 1]])
    known = pitch[np.isfinite(pitch)]
    last, floor = [float(np.min(end)) for end in ends], float(np.median(known)) * LOW
    return {"own f0 median": float(np.median(known)), "own f0 at floor": float((known <= 70.01).mean()), "own f0 low": float((known < floor).mean()),
            "own low ends": float(np.mean([value < floor for value in last])) if last else None, "own end f0": float(np.median(last)) if last else None}


def lengths(speech):
    table, k, symbols, sizes = [], 0, speech.symbols, speech.durations * 1000 * STEP
    while k < len(symbols):
        if symbols[k] not in SILENT:
            double = k + 1 < len(symbols) and symbols[k + 1] == symbols[k] and symbols[k] not in VOWELS
            after = next((s for s in symbols[k + 1 + double:] if s != "<sp>"), ".")
            table.append({"sound": symbols[k], "double": double, "ms": float(sizes[k:k + 1 + double].sum()), "final": after in SILENT,
                          "kind": ("long" if symbols[k].endswith("ː") else "short") if symbols[k] in VOWELS else "consonant"})
            k += double
        k += 1
    return table


def rhythm(table):
    def middle(keep):
        values = [row["ms"] for row in table if keep(row)]
        return float(np.mean(values)) if values else None

    short, long = middle(lambda r: r["kind"] == "short" and not r["final"]), middle(lambda r: r["kind"] == "long" and not r["final"])
    single, double = middle(lambda r: r["kind"] == "consonant" and not r["double"] and not r["final"]), middle(lambda r: r["kind"] == "consonant" and r["double"] and not r["final"])
    vowels = [row["ms"] for row in table if row["kind"] != "consonant"]
    pairs = [abs(a - b) / ((a + b) / 2) for a, b in zip(vowels, vowels[1:]) if a + b]
    last, rest = middle(lambda r: r["final"]), middle(lambda r: not r["final"])
    ratio = lambda a, b: a / b if a and b else None
    return {"long to short": ratio(long, short), "double to single": ratio(double, single), "final lengthening": ratio(last, rest), "npvi": 100 * float(np.mean(pairs)) if pairs else None}


def endings(speech):
    audio, rows = speech.audio.astype(np.float64), []
    named = spans(speech)
    for k, (symbol, start, end, part) in enumerate(named):
        if symbol in SILENT or end <= start:
            continue
        after = next((s for s, a, b, _ in named[k + 1:] if b > a), ".")
        if after not in SILENT:
            continue
        piece, before = audio[int(start * RATE):int(end * RATE)], audio[max(0, int((start - 0.4) * RATE)):int(start * RATE)]
        if len(before):
            rows.append({"sound": symbol, "db": float(db((piece ** 2).mean()) - db((before ** 2).mean()))})
    return rows


def spectra(speech, wanted):
    audio, rows = speech.audio.astype(np.float64), []
    for symbol, start, end, _ in spans(speech):
        if symbol in wanted and end - start >= 0.03:
            a, b = int((start + 0.2 * (end - start)) * RATE), int((end - 0.2 * (end - start)) * RATE)
            piece = audio[a:b] * np.hanning(b - a)
            power, hertz = np.abs(np.fft.rfft(piece, 4096)) ** 2, np.fft.rfftfreq(4096, 1 / RATE)
            keep = hertz >= 1000
            rows.append({"sound": symbol, "centroid": float((hertz[keep] * power[keep]).sum() / (power[keep].sum() + 1e-12))})
    return rows


EMPHATIC = frozenset(("sˤ", "dˤ", "tˤ", "ðˤ", "q"))
PLAIN = frozenset(("s", "d", "t", "ð", "k"))


def formants(speech):
    import parselmouth

    table = parselmouth.Sound(speech.audio.astype(np.float64), RATE).to_formant_burg(time_step=0.005, maximum_formant=5000)
    rows, named = [], [row for row in spans(speech) if row[0] != "<sp>"]
    for before, (symbol, start, end, _) in zip([("", 0, 0, 0), *named], named):
        if symbol in VOWELS and end > start:
            values = [table.get_value_at_time(k, (start + end) / 2) for k in (1, 2)]
            if np.isfinite(values).all():
                rows.append({"sound": symbol, "before": "emphatic" if before[0] in EMPHATIC else "plain" if before[0] in PLAIN else "other", "f1": values[0], "f2": values[1]})
    return rows


def joints(speech):
    found, at = [], 0
    audio = speech.audio.astype(np.float64)
    vowel = vowel_frames(speech)
    parts = np.repeat(speech.parts, speech.durations)
    level = []
    for part in range(len(speech.gaps)):
        size = int(speech.durations[speech.parts == part].sum()) * HOP
        piece = audio[at:at + size]
        level.append(float(db((frames(piece)[speech_mask(piece)] ** 2).mean())))
        at += size + int(speech.gaps[part])
    for part in range(len(speech.gaps) - 1):
        left, right = speech.pitch[(parts == part) & vowel], speech.pitch[(parts == part + 1) & vowel]
        if len(left) and len(right):
            found.append({"level": level[part + 1] - level[part], "reset": float(tones(np.median(right[:8])) - tones(np.median(left[-8:]))), "median": float(tones(np.median(right)) - tones(np.median(left)))})
    return found


def full(speech, both=True):
    audio = speech.audio
    sounds = sum(symbol not in SILENT for symbol in speech.symbols)
    table = lengths(speech)
    return {**describe(audio, sounds, both), **predicted(speech), **rhythm(table), "token pauses": token_pauses(speech), "endings": endings(speech), "joints": joints(speech),
            "formants": formants(speech), "fricatives": spectra(speech, ("s", "sˤ", "ʃ", "f", "θ", "ħ", "x", "h")), "lengths": table}


NUMBERS = ("peak", "true peak", "rms", "speech level", "lufs", "crest", "floor", "f0 median", "f0 low", "f0 high", "f0 spread", "voiced", "f0 agree", "f0 octave", "seconds", "phrases",
           "pause share", "pause ms", "pause cv", "phrase s", "pauses per minute", "sounds per s", "declination", "final fall", "phrase range", "reset", "start spread", "same contour", "template",
           "hnr", "jitter", "jitter end", "shimmer", "low end", "low middle", "cpp")


WINDOW, BAND, FLANKS = 1024, (3500, 4000), ((2800, 3300), (4200, 4700))
MOST_FRAMES, PERSIST, FINE = 20, 6.0, 100
SAFETY = ("s", "ʃ", "sˤ", "z", "θ", "ð", "ðˤ", "f", "x", "ħ", "h", "ɣ", "ʕ", "q")
HERTZ = np.fft.rfftfreq(WINDOW, 1 / RATE)


def power_frames(audio):
    audio = np.asarray(audio, np.float64)
    count = len(audio) // HOP
    padded = np.pad(audio, (WINDOW // 2 - HOP // 2, WINDOW))
    windows = np.lib.stride_tricks.sliding_window_view(padded, WINDOW)[::HOP][:count]
    return np.abs(np.fft.rfft(windows * np.hanning(WINDOW))) ** 2


def within(low, high):
    return (HERTZ >= low) & (HERTZ < high)


def frame_classes(power):
    total = power[:, within(50, 12000)].sum(1)
    level = db(total)
    speech = level > np.percentile(level, 95) - DEPTH if len(level) else level > 0
    share = power[:, within(80, 1000)].sum(1) / np.maximum(total, 1e-12)
    return speech, speech & (share > 0.6), speech & (share < 0.3)


def band_minus_flanks(spectrum):
    flanks = np.concatenate([spectrum[..., within(*flank)] for flank in FLANKS], -1).mean(-1)
    return db(spectrum[..., within(*BAND)].mean(-1)) - db(flanks)


def prominence_of(power, chosen):
    return float(band_minus_flanks(power[chosen].mean(0))) if chosen.sum() >= MOST_FRAMES else None


def peak(spectrum):
    smooth = np.convolve(db(spectrum), np.ones(5) / 5, "same")
    region = np.flatnonzero(within(3000, 4500))
    top = region[np.argmax(smooth[region])]
    left, right = top, top
    while left > region[0] and smooth[left - 1] >= smooth[top] - 3:
        left -= 1
    while right < region[-1] and smooth[right + 1] >= smooth[top] - 3:
        right += 1
    flanks = db(np.concatenate([spectrum[within(*flank)] for flank in FLANKS]).mean())
    return float(HERTZ[top]), float(HERTZ[right] - HERTZ[left] + HERTZ[1]), float(smooth[top] - flanks)


def coarse(spectrum, top=12000):
    edges = np.arange(0, top + FINE, FINE)
    return [float(db(spectrum[(HERTZ >= a) & (HERTZ < b)].mean())) for a, b in zip(edges, edges[1:])]


def frame_labels(speech, count):
    centres = np.arange(count) * HOP + HOP // 2
    starts = speech.starts
    ends = starts + np.asarray(speech.durations) * HOP
    at = np.clip(np.searchsorted(starts, centres, "right") - 1, 0, len(starts) - 1)
    inside = (centres >= starts[at]) & (centres < ends[at])
    symbols = np.array(speech.symbols, object)
    return np.where(inside, symbols[at], "<gap>"), at, inside


def resonance(audio, speech=None):
    power = power_frames(audio)
    speech_frames, voiced, unvoiced = frame_classes(power)
    found = {"frames": int(len(power)), "voiced frames": int(voiced.sum()), "unvoiced frames": int(unvoiced.sum()),
             "resonance": prominence_of(power, voiced), "resonance unvoiced": prominence_of(power, unvoiced)}
    if voiced.sum() >= MOST_FRAMES:
        spectrum = power[voiced].mean(0)
        own = band_minus_flanks(power[voiced])
        found |= dict(zip(("peak hz", "peak width", "peak db"), peak(spectrum)))
        found |= {"persistence": float((own > PERSIST).mean()), "band share": float(db(spectrum[within(*BAND)].sum()) - db(spectrum[within(50, 12000)].sum())),
                  "ltas voiced": coarse(spectrum)}
    if unvoiced.sum() >= MOST_FRAMES:
        found["ltas unvoiced"] = coarse(power[unvoiced].mean(0))
    if speech is None:
        return found
    labels, token, inside = frame_labels(speech, len(power))
    vowel = np.isin(labels, list(VOWELS))
    fricative = np.isin(labels, list(SAFETY))
    pause = np.isin(labels, [*SILENT, "<gap>"])
    sounding = [k for k, size in enumerate(speech.durations) if size]
    ends = [k for k, after in zip(sounding, sounding[1:] + [None]) if speech.symbols[k] not in SILENT and (after is None or speech.symbols[after] in SILENT)]
    final = inside & np.isin(token, ends)
    found |= {"resonance vowels": prominence_of(power, speech_frames & vowel), "resonance fricatives": prominence_of(power, speech_frames & fricative),
              "resonance ends": prominence_of(power, voiced & final),
              **{f"resonance {name}": prominence_of(power, speech_frames & np.isin(labels, members)) for name, members in (("a", ("a", "aː")), ("i", ("i", "iː")), ("u", ("u", "uː")))}}
    if pause.sum() >= MOST_FRAMES:
        quiet = power[pause].mean(0)
        found |= {"pause band share": float(db(quiet[within(*BAND)].sum()) - db(quiet[within(50, 12000)].sum())),
                  "pause band level": float(db(quiet[within(*BAND)].sum()) - db(power[speech_frames][:, within(50, 12000)].sum(1).mean()))}
    return found


def places(symbols):
    size = len(symbols)
    get = lambda k: symbols[k] if 0 <= k < size else "<bos>" if k < 0 else "<eos>"
    rows = []
    for k, symbol in enumerate(symbols):
        if symbol in SILENT:
            continue
        double, second = get(k + 1) == symbol and symbol not in VOWELS, get(k - 1) == symbol and symbol not in VOWELS
        first, last = k - second, k + double
        stop = next((s for s in symbols[last + 1:] if s != "<sp>"), ".") in SILENT
        vowel = get(last + 1) if get(last + 1) in VOWELS else get(first - 1) if get(first - 1) in VOWELS else None
        rows.append({"at": k, "sound": symbol, "position": "phrase end" if stop else "word end" if get(last + 1) in SILENT else "word start" if get(first - 1) in SILENT else "word middle",
                     "double": double or second, "vowel": vowel, "long vowel": bool(vowel and vowel.endswith("ː"))})
    return rows


def fricatives(speech, wanted=SAFETY):
    audio, named = speech.audio.astype(np.float64), spans(speech)
    where = {row["at"]: row for row in places(list(speech.symbols))}
    vowels = [(k, start, end, part) for k, (symbol, start, end, part) in enumerate(named) if symbol in VOWELS and end - start >= 0.03]
    order = [k for k, *_ in vowels]

    def level(start, end):
        a, b = int((start + 0.2 * (end - start)) * RATE), int((end - 0.2 * (end - start)) * RATE)
        piece = audio[a:b]
        return float(db((piece ** 2).mean())) if len(piece) else None

    rows = []
    for k, (symbol, start, end, part) in enumerate(named):
        if symbol not in wanted or end - start < 0.03:
            continue
        a, b = int((start + 0.2 * (end - start)) * RATE), int((end - 0.2 * (end - start)) * RATE)
        piece = audio[a:b] * np.hanning(b - a)
        power, hertz = np.abs(np.fft.rfft(piece, 4096)) ** 2, np.fft.rfftfreq(4096, 1 / RATE)
        keep = (hertz >= 1000) & (hertz < 11000)
        total = power[keep].sum() + 1e-12
        centroid = float((hertz[keep] * power[keep]).sum() / total)
        at = bisect.bisect_left(order, k)
        near = [level(s, e) for j, s, e, p in vowels[max(0, at - 1):at + 1] if p == part]
        near = [value for value in near if value is not None]
        own = level(start, end)
        rows.append({"sound": symbol, "token": k, "ms": 1000 * (end - start), "centroid": centroid, "spread": float(np.sqrt((((hertz[keep] - centroid) ** 2) * power[keep]).sum() / total)),
                     "band": float(db(power[(hertz >= BAND[0]) & (hertz < BAND[1])].sum()) - db(total)), "high": float(db(power[(hertz >= 2000) & (hertz < 8000)].sum())),
                     "cv": own - float(np.mean(near)) if near and own is not None else None, **{name: value for name, value in where.get(k, {}).items() if name not in ("at", "sound")}})
    return rows


def spectrum(speech):
    return {**resonance(speech.audio, speech), "fricative rows": fricatives(speech), "levels": {name: value for name, value in levels(speech.audio).items() if name in ("peak", "true peak", "lufs", "clipped", "rms")}}


BLOCK, FALL, ENVELOPE = 240, 6, 400
MODULATIONS = np.geomspace(4, 30, 8)
CLICK = 12.0


def erb_centres(low, high, count):
    scale = lambda hertz: 21.4 * np.log10(4.37 * hertz / 1000 + 1)
    return (10 ** (np.linspace(scale(low), scale(high), count) / 21.4) - 1) * 1000 / 4.37


def cochlear(audio, hertz):
    from scipy.signal import gammatone, lfilter

    return lfilter(*gammatone(hertz, "iir", fs=RATE), audio)


def decay(audio):
    found = []
    for hertz in erb_centres(300, 6000, 10):
        level = 10 * np.log10((frames(cochlear(audio, hertz), BLOCK) ** 2).mean(1) + 1e-14)
        if len(level) <= FALL:
            return None
        windows = np.lib.stride_tricks.sliding_window_view(level, FALL)
        falls = windows[(windows[:, 0] > np.percentile(level, 95) - 20) & (np.diff(windows) < 0).all(1)]
        if len(falls) > 4:
            slope = np.arange(FALL) - (FALL - 1) / 2
            found.append(np.percentile(-(falls @ slope) / (slope ** 2).sum() * RATE / BLOCK, 75))
    return float(np.mean(found)) if found else None


def srmr(audio):
    from scipy.fft import next_fast_len
    from scipy.signal import butter, hilbert, resample_poly, sosfilt

    bands = [butter(1, (hertz * 0.78, hertz * 1.28), "band", fs=ENVELOPE, output="sos") for hertz in MODULATIONS]
    power = np.zeros(len(bands))
    for hertz in erb_centres(125, 7000, 16):
        envelope = resample_poly(np.abs(hilbert(cochlear(audio, hertz), next_fast_len(len(audio))))[:len(audio)], 1, RATE // ENVELOPE)
        power += [(sosfilt(band, envelope) ** 2).mean() for band in bands]
    return float(power[:4].sum() / power[4:].sum()) if power[4:].sum() > 0 else None


def after_speech(audio):
    size = BLOCK // 2
    level = db((frames(audio, size) ** 2).mean(1))
    reference = db((10 ** (level[level > np.percentile(level, 95) - DEPTH] / 10)).mean())
    loud = level > reference - 20
    found = [db((10 ** (level[k + 5:k + 13] / 10)).mean()) - reference for k in np.flatnonzero(loud[:-1] & ~loud[1:]) if k + 41 < len(level) and not loud[k + 1:k + 41].any()]
    return float(np.median(found)) if found else None


def clicks(audio, speech):
    peaks = np.abs(np.diff(audio, 2, append=[0, 0]))
    count = 0
    for symbol, start, end, _ in spans(speech):
        inside = frames(peaks[int((start + 0.01) * RATE):int((end - 0.01) * RATE)], BLOCK).max(1) if symbol in VOWELS and end - start >= 0.07 else []
        if len(inside) >= 5:
            count += int((20 * np.log10(np.max(inside) / (np.median(inside) + 1e-9) + 1e-12)) > CLICK)
    return count


def room(speech):
    audio = speech.audio.astype(np.float64)
    return {"decay": decay(audio), "srmr": srmr(audio), "after": after_speech(audio), "clicks": clicks(audio, speech) / (len(audio) / RATE / 60)}
