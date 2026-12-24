import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("numpy is not installed")

from hadith_tts.frontend import record
from hadith_tts.hadith import source
from hadith_tts.phones import SP, SYMBOL_TO_ID
from synth import LIFT, LIFT_FALL, LIFT_HOLD, LIFT_STOP, LIFTED, OWN_RISE, PAUSES, RATE, SPARED, STOPS, band, finished, levelled, lifted, peaking, room, spared, speak


FORCED = ("وَرَوَاهُ الزُّهْرِيُّ عَنْ عُبَيْدِ اللَّهِ بْنِ عَبْدِ اللَّهِ بْنِ عُتْبَةَ عَنِ ابْنِ عَبَّاسٍ عَنْ أُبَىِّ بْنِ كَعْبٍ عَنِ النَّبِيِّ صلى الله عليه وسلم وَقَدْ رَوَاهُ أَبُو إِسْحَاقَ الْهَمْدَانِيُّ عَنْ سَعِيدِ بْنِ جُبَيْرٍ عَنِ ابْنِ عَبَّاسٍ عَنْ أُبَىِّ بْنِ كَعْبٍ عَنِ النَّبِيِّ صلى الله عليه وسلم \u200f.\u200f ")


class Session:
    def __init__(self, extra=0):
        self.calls, self.frames, self.extra = [], [], extra

    def run(self, names, feeds):
        assert names == ["audio", "durations"] and not feeds["stress"].any() and feeds["stress"].shape == feeds["tokens"].shape
        tokens = feeds["tokens"][0].tolist()
        self.calls.append(tokens)
        speed = feeds["speed"] if feeds["speed"].shape == (len(tokens),) else np.repeat(feeds["speed"], len(tokens))
        assert feeds["speed"].shape in ((1,), (len(tokens),))
        frames = np.array([[0 if token == SYMBOL_TO_ID[SP] else round((1 + place % 3) / float(speed[place]))
                            for place, token in enumerate(tokens)]], np.int64)
        self.frames.append(frames[0])
        return [np.full((1, frames.sum() * 256 + self.extra), 2.0 * len(self.calls), np.float32), frames]


def biquad(centre, cut, q, hertz, size=16384):
    w0, a = 2 * np.pi * centre / RATE, 10 ** (-cut / 40)
    alpha = np.sin(w0) / (2 * q)
    b = np.array([1 + alpha * a, -2 * np.cos(w0), 1 - alpha * a]) / (1 + alpha / a)
    d = np.array([1 + alpha / a, -2 * np.cos(w0), 1 - alpha / a]) / (1 + alpha / a)
    x, y = np.zeros(size), np.zeros(size)
    x[0] = 1.0
    for n in range(size):
        y[n] = b[0] * x[n] + (b[1] * x[n - 1] + b[2] * x[n - 2] - d[1] * y[n - 1] - d[2] * y[n - 2] if n >= 2 else b[1] * x[n - 1] - d[1] * y[n - 1] if n else 0.0)
    spectrum = np.abs(np.fft.rfft(y))
    return np.interp(hertz, np.fft.rfftfreq(size, 1 / RATE), spectrum)


class Synth(unittest.TestCase):
    def check(self, raw, speed=1.0):
        hadith, session = source(raw), Session()
        audio, result, seconds = speak(session, hadith, speed=speed)
        parts = result["parts"]
        self.assertEqual(session.calls, [part["tokens"] for part in record(hadith)["parts"]])
        self.assertEqual((len(audio), audio.dtype), (result["samples"], np.float32))
        self.assertNotIn("tokens", parts[0])
        self.assertAlmostEqual(float(np.abs(audio).max()), 0.99, places=5)
        self.assertAlmostEqual(float(audio[0]), 0.99 / len(parts), places=5)
        for part, following in zip(parts, parts[1:]):
            self.assertEqual(part["end_sample"] + part["silence_samples"], following["start_sample"])
            self.assertFalse(audio[part["end_sample"]:following["start_sample"]].any())
        for word in result["words"]:
            part = [part for part in parts if part["first_word"] is not None and part["first_word"] <= word["number"]][-1]
            self.assertTrue(part["start_sample"] <= word["start_sample"] <= word["end_sample"] <= part["end_sample"], word)
        return parts

    def test_parts_joined_with_silences(self):
        parts = self.check("قَالَ‏ النَّبِيُّ : ‏نَعَمْ . " + "الم قَال َ رَجُلٌ يَا رَسُولَ اللَّهِ . " * 3)
        self.assertEqual([part["silence_samples"] for part in parts], [5280, 5280, 0])

    def test_long_text_with_no_marks(self):
        parts = self.check("قَالَ رَجُلٌ يَا رَسُولَ اللَّهِ " * 40)
        self.assertEqual([part["place"] for part in parts], ["breath"] * 9 + ["end"])

    def test_forced_cut_has_no_silence(self):
        parts = self.check(FORCED)
        self.assertEqual([(part["place"], part["silence_samples"]) for part in parts], [("particle", 0), ("breath", 0), ("mark", 0)])

    def test_speed_goes_to_the_model_and_the_timeline_follows(self):
        raw = "قَالَ‏ النَّبِيُّ : ‏نَعَمْ . " + "الم قَال َ رَجُلٌ يَا رَسُولَ اللَّهِ . " * 3
        usual, slow = self.check(raw), self.check(raw, 0.5)
        self.assertEqual([2 * (part["end_sample"] - part["start_sample"]) for part in usual],
                         [part["end_sample"] - part["start_sample"] for part in slow])
        self.assertEqual([part["silence_samples"] for part in usual], [part["silence_samples"] for part in slow])

    def test_quiet_pauses(self):
        hadith, session = source("قَالَ‏ النَّبِيُّ : ‏نَعَمْ . " + "الم قَال َ رَجُلٌ يَا رَسُولَ اللَّهِ . " * 3), Session()
        loud, result, seconds = speak(session, hadith)
        quiet, same, seconds = speak(Session(), hadith, 20)
        self.assertEqual(result, same)
        self.assertTrue(np.array_equal(loud, speak(Session(), hadith, 0)[0]))
        for part, tokens, frames in zip(result["parts"], session.calls, session.frames):
            pause = np.repeat(np.repeat(np.isin(tokens, PAUSES), frames), 256)
            span = slice(part["start_sample"], part["end_sample"])
            gain = quiet[span] / loud[span]
            self.assertTrue(pause[0] and pause[-1] and not pause.all())
            self.assertTrue(np.array_equal(gain[~pause], np.ones((~pause).sum(), np.float32)))
            self.assertAlmostEqual(float(gain[0]), 0.1, places=6)
            self.assertAlmostEqual(float(gain[pause].min()), 0.1, places=6)
            self.assertLess(float(gain[-1]), 0.11)
            self.assertLess(float(np.abs(np.diff(gain)).max()), 1 / 256)

    def test_voice_1_has_its_own_lift(self):
        def gain(sound, voice, frames=8, pause=12, after=()):
            tokens = np.array([SYMBOL_TO_ID[symbol] for symbol in ("b", "i", sound, ".", *after)])
            return 20 * np.log10(lifted(tokens, np.array([5, 7, frames, pause] + [2] * len(after)), LIFT, voice))

        for sound, inside, end in (("t", 2, 3), ("b", 2, 3), ("n", 2, 5), ("r", 2, 5), ("ʕ", 2, 5), ("aː", 0, 2), ("s", 0, 0), ("sˤ", 0, 0)):
            for top, after in ((end, ()), (inside, ("b", "i"))):
                found = gain(sound, 1, after=after)
                self.assertTrue(np.allclose(found[:13], 0) and np.allclose(found[20:], 0), sound)
                self.assertTrue(np.allclose(found[12 + OWN_RISE:19], top), sound)
                self.assertTrue(np.allclose(gain(sound, 0, after=after)[12:21], np.linspace(0, 8, 9) if sound in ("t", "b") else 0), sound)
        self.assertAlmostEqual(float(gain("n", 1, frames=2)[13]), 5)
        self.assertTrue(np.allclose(gain("n", 1, pause=LIFT_STOP - 1), 0))

    def test_lift_ends(self):
        hadith, session = source("قَالَ‏ النَّبِيُّ : ‏نَعَمْ . يَا رَسُولَ اللَّهِ ."), Session()
        plain, result, seconds = speak(session, hadith, speed=0.5)
        loud, same, seconds = speak(Session(), hadith, speed=0.5, lift=6)
        self.assertEqual(result, same)
        self.assertTrue(np.array_equal(plain, speak(Session(), hadith, speed=0.5, lift=0)[0]))
        (tokens,), (frames,) = session.calls, session.frames
        last = max(place for place, token in enumerate(tokens) if token not in PAUSES)
        start, end = (int(frames[:place].sum()) * 256 for place in (last, last + 1))
        gain = loud / plain
        gain /= gain[0]
        self.assertIn(tokens[last], LIFTED)
        self.assertNotIn(tokens[tokens.index(SYMBOL_TO_ID[","]) - 1], LIFTED)
        self.assertGreaterEqual(frames[tokens.index(SYMBOL_TO_ID[","])], LIFT_STOP)
        self.assertTrue(np.allclose(gain[:start + 1], 1, atol=1e-7))
        self.assertTrue((np.diff(gain[start:end + 1]) > 0).all())
        self.assertAlmostEqual(float(gain[end]), 10 ** (6 / 20), places=5)
        self.assertTrue(np.allclose(gain[end + (LIFT_HOLD + LIFT_FALL) * 256:], 1, atol=1e-7))
        self.assertLess(float(np.abs(np.diff(gain)).max()), 1 / 256)

    def test_stretch_ends_and_tail(self):
        hadith, session = source("قَالَ‏ النَّبِيُّ : ‏نَعَمْ . " + "الم قَال َ رَجُلٌ يَا رَسُولَ اللَّهِ . " * 3), Session()
        plain, result, seconds = speak(session, hadith)
        self.assertTrue(np.array_equal(plain, speak(Session(), hadith, stretch=1.0, tail=0.0)[0]))
        longer = Session()
        audio, stretched, seconds = speak(longer, hadith, stretch=1.25)
        self.assertEqual(len(audio), stretched["samples"])
        for tokens, frames, more in zip(session.calls, session.frames, longer.frames):
            last = [i for i, (sound, following) in enumerate(zip(tokens, tokens[1:])) if sound not in PAUSES and following in STOPS]
            self.assertTrue(last)
            self.assertTrue(np.array_equal(more[last], np.round(frames[last] * 1.25)))
            self.assertTrue(np.array_equal(np.delete(more, last), np.delete(frames, last)))
        roomed, same, seconds = speak(Session(), hadith, tail=44)
        self.assertEqual(result, same)
        part = result["parts"][0]
        silence = slice(part["end_sample"], part["end_sample"] + part["silence_samples"])
        self.assertFalse(plain[silence].any())
        self.assertLess(float(np.abs(roomed[silence][-240:]).max()), float(np.abs(roomed[silence][:240]).max()))

    def test_room_response(self):
        impulse = np.zeros(24000, np.float32)
        impulse[100] = 1.0
        self.assertIs(room(impulse, 0), impulse)
        tail = room(impulse, 44)
        self.assertEqual((len(tail), tail.dtype), (len(impulse), np.float32))
        self.assertTrue(np.allclose(tail[:100], 0, atol=1e-7))
        self.assertAlmostEqual(float(tail[100]), 1.0, places=5)
        self.assertAlmostEqual(float(10 * np.log10((tail[101:] ** 2).sum())), -16.9, delta=0.2)

    def test_no_cut_is_the_same_array(self):
        audio = np.random.default_rng(0).standard_normal(5000).astype(np.float32)
        self.assertIs(band(audio, 3750, 0.0, 6), audio)
        hadith = source("قَالَ رَجُلٌ يَا رَسُولَ اللَّهِ . ")
        for voice in (0, 1):
            self.assertTrue(np.array_equal(speak(Session(), hadith, tail=44, voice=voice)[0], speak(Session(), hadith, tail=44, voice=voice, cut=(3750, 0.0, 6))[0]))

    def test_cut_response(self):
        for centre, cut, q in ((3750, 6, 6), (3800, 10, 8), (3750, 10, 7.5), (3750, 20, 1.5)):
            hertz = np.arange(0, RATE / 2, 0.5)
            response = 20 * np.log10(peaking(hertz, centre, cut, q))
            self.assertAlmostEqual(float(hertz[np.argmin(response)]), centre, delta=1)
            self.assertAlmostEqual(float(response.min()), -cut, places=3)
            self.assertTrue(np.allclose(response[::200], 20 * np.log10(biquad(centre, cut, q, hertz[::200])), atol=0.02))
            if q >= 6:
                self.assertLess(float(np.abs(response[hertz < 1000]).max()), 0.05 * cut)
            self.assertLess(float(response.max()), 1e-6)

    def test_cut_has_zero_phase_and_keeps_the_length(self):
        impulse = np.zeros(24000, np.float32)
        impulse[12000] = 1.0
        out = band(impulse, 3750, 10, 6)
        self.assertEqual((len(out), out.dtype), (len(impulse), np.float32))
        self.assertTrue(np.isfinite(out).all())
        self.assertEqual(int(np.argmax(np.abs(out))), 12000)
        self.assertTrue(np.allclose(out[12000 - 300:12000], out[12001:12301][::-1], atol=1e-7))
        self.assertLess(float((out[:12000 - 240] ** 2).sum() + (out[12000 + 241:] ** 2).sum()), 1e-3 * float((out ** 2).sum()))
        tone = np.sin(2 * np.pi * 3750 * np.arange(48000) / RATE).astype(np.float32)
        self.assertAlmostEqual(float(20 * np.log10(np.abs(band(tone, 3750, 8, 6)[12000:36000]).max())), -8.0, delta=0.05)

    def test_word_times_and_lengths_do_not_change_with_the_cut(self):
        hadith = source("قَالَ رَجُلٌ يَا رَسُولَ اللَّهِ . " * 3)
        plain, result, _ = speak(Session(), hadith, lift=8, tail=44, voice=1)
        cut, same, _ = speak(Session(), hadith, lift=8, tail=44, voice=1, cut=(3750, 10, 6))
        self.assertEqual(result, same)
        self.assertEqual(len(plain), len(cut))

    def test_the_evaluation_makes_the_same_audio(self):
        from evaluation import qaala

        hadith = source("قَالَ النَّبِيُّ : نَعَمْ . " + "قَال َ رَجُلٌ يَا رَسُولَ اللَّهِ . " * 3)
        for spare in (0.0, 10.0):
            settings = qaala.Settings(voice=1, lift=8.0, tail=44.0, band_hz=3800, band_db=8, band_q=8, band_spare=spare).check()
            session = Session()
            made, result, _ = speak(session, hadith, lift=8.0, tail=44.0, voice=1, cut=settings.cut, spare=spare)
            again, pieces, parts = Session(), [], []
            for tokens, part in zip(session.calls, result["parts"]):
                audio, frames = again.run(["audio", "durations"], {"tokens": np.array([tokens]), "stress": np.zeros((1, len(tokens)), np.int64), "speed": np.array([1.0], np.float32)})
                pieces += [qaala.processed(audio[0], tokens, frames[0], settings), np.zeros(part["silence_samples"], np.float32)]
                parts.append((tokens, frames[0]))
            weight = spared(parts, [part["silence_samples"] for part in result["parts"]], spare) if spare else None
            self.assertTrue(np.array_equal(made, finished(np.concatenate(pieces), settings.tail, settings.cut, settings.voice, weight)))

    def test_the_spared_sounds_are_not_cut(self):
        s, a = SYMBOL_TO_ID["s"], SYMBOL_TO_ID["a"]
        tokens, frames = [a, s, a, s], np.array([20, 20, 20, 1])
        weight = spared([(tokens, frames)], [100], 10.0)
        hop = 256
        self.assertEqual(len(weight), frames.sum() * hop + 100)
        self.assertTrue(np.allclose(weight[5 * hop:15 * hop], 1) and np.allclose(weight[25 * hop:35 * hop], 0) and np.allclose(weight[45 * hop:55 * hop], 1))
        self.assertTrue(0 <= weight.min() and weight.max() <= 1 + 1e-12)
        self.assertLess(np.abs(np.diff(weight)).max(), 2 / (RATE * 0.01) + 1e-9)
        self.assertTrue(np.all(np.abs(weight[20 * hop - 120:20 * hop + 120] - 0.5) <= 0.5) and abs(weight[20 * hop] - 0.5) < 0.01)
        self.assertEqual(sorted(SPARED), sorted(SYMBOL_TO_ID[name] for name in __import__("evaluation.signal", fromlist=["SAFETY"]).SAFETY))
        audio = (0.01 * np.random.default_rng(0).standard_normal(len(weight))).astype(np.float32)
        cut = finished(audio, 0, (3750, 10, 6), 1)
        mixed = finished(audio, 0, (3750, 10, 6), 1, weight)
        plain = finished(audio, 0, (0, 0, 0), 1)
        self.assertTrue(np.allclose(mixed[5 * hop:15 * hop], cut[5 * hop:15 * hop], atol=1e-7))
        self.assertTrue(np.allclose(mixed[25 * hop:35 * hop], plain[25 * hop:35 * hop], atol=1e-7))
        self.assertTrue(np.array_equal(finished(audio, 0, (0, 0, 0), 1, weight), plain))

    def test_level_of_each_voice(self):
        audio = np.full(10, 0.01, np.float32)
        self.assertAlmostEqual(float(levelled(audio, 0)[0]), 0.01 * 10 ** (2.6 / 20), places=6)
        self.assertAlmostEqual(float(levelled(audio, 1)[0]), 0.01 * 10 ** (-9.9 / 20), places=6)
        self.assertAlmostEqual(float(np.abs(levelled(np.r_[audio, 2.0], 0)).max()), 0.99, places=6)

    def test_wrong_audio_length_stops(self):
        with self.assertRaises(AssertionError):
            speak(Session(extra=1), source("قَالَ النَّبِيُّ"))
