import importlib.util
import unittest

import numpy as np

from evaluation import context, controls, corpus, differential, evaluators, gates, pipeline, qaala, report, score, signal
from hadith_tts import frontend


def has(name):
    return importlib.util.find_spec(name) is not None


def symbols_of(text):
    return list(frontend.cut(text)[0].sounds.symbols)


class Settings(unittest.TestCase):
    def test_a_bad_value_is_an_error(self):
        for change in ({"voice": 2}, {"speed": 9.0}, {"tail": 5.0}, {"limit": 5}):
            with self.assertRaises(ValueError):
                qaala.Settings(**change).check()

    def test_a_semitone_is_a_twelfth_of_an_octave(self):
        self.assertAlmostEqual(np.exp(qaala.log_shift(qaala.Settings(semitones=12.0))), 2.0)

    def test_the_key_changes_with_each_setting(self):
        base = qaala.Settings()
        changes = (base, base._replace(seed=1), base._replace(voice=0), base._replace(lift=0.0), base._replace(tail=0.0), base._replace(band_hz=3750, band_db=8, band_q=6),
                   base._replace(band_hz=3800, band_db=8, band_q=6), base._replace(band_hz=3750, band_db=10, band_q=6), base._replace(band_hz=3750, band_db=8, band_q=8),
                   base._replace(band_hz=3750, band_db=8, band_q=8, band_spare=10.0))
        self.assertEqual(len({qaala.key([[1]], [0], setting, "m") for setting in changes}), len(changes))

    def test_the_raw_key_does_not_change_with_the_processing(self):
        base = qaala.Settings()
        self.assertEqual(len({qaala.raw_key([[1]], setting, "m") for setting in (base, base._replace(tail=0.0, lift=0.0, band_hz=3750, band_db=8, band_q=6))}), 1)
        self.assertNotEqual(qaala.raw_key([[1]], base, "m"), qaala.raw_key([[1]], base._replace(seed=1), "m"))

    def test_a_change_of_the_processing_code_changes_the_key(self):
        from unittest import mock

        before = qaala.processed_key("raw", [0], qaala.Settings())
        with mock.patch.object(qaala, "fingerprint", lambda: "other"):
            self.assertNotEqual(qaala.processed_key("raw", [0], qaala.Settings()), before)

    def test_the_fingerprint_is_the_same_in_each_process(self):
        import os
        import subprocess
        import sys

        found = {subprocess.run([sys.executable, "-c", "from evaluation import qaala; print(qaala.fingerprint())"], capture_output=True, text=True, check=True,
                                env={**os.environ, "PYTHONHASHSEED": seed}).stdout for seed in ("1", "2", "3")}
        self.assertEqual(len(found), 1)

    def test_a_cut_needs_its_values(self):
        for change in ({"band_db": 8.0}, {"band_db": 8.0, "band_hz": 3750.0}, {"band_db": 40.0, "band_hz": 3750.0, "band_q": 6.0}, {"band_spare": 10.0},
                       {"band_hz": 3750.0, "band_db": 8.0, "band_q": 6.0, "band_spare": 1.0}):
            with self.assertRaises(ValueError):
                qaala.Settings(**change).check()
        self.assertEqual(qaala.Settings().cut, (0.0, 0.0, 0.0))
        settings = qaala.Settings(voice=1, tail=0.0, band_hz=3750.0, band_db=8.0, band_q=6.0, band_spare=10.0).check()
        self.assertEqual(settings.released(), qaala.Settings(voice=1))


class Sounds(unittest.TestCase):
    def test_a_pause_is_marked_and_not_joined(self):
        marked = pipeline.marked(["<bos>", "k", "a", "m", ",", "m", "a", "m", "m", "a", ".", "<eos>"])
        self.assertEqual(marked, ["k", "a", "m", "|", "m", "a", "m", "m", "a"])
        self.assertEqual([name for _, name in evaluators.joined(marked)], ["k", "a", "m", "m", "a", "mm", "a"])

    def test_phone_labels_go_back_to_our_sounds(self):
        self.assertEqual(evaluators.fold("SS"), ["sˤ", "sˤ"])
        self.assertEqual(evaluators.fold("AA"), ["aː"])
        self.assertEqual(evaluators.fold("I"), ["i"])

    def test_sound_errors(self):
        self.assertEqual(score.sound_errors("k a t a b a".split(), "k a t a b a".split())["errors"], 0)
        self.assertEqual(score.sound_errors("k a t a b a".split(), "k u t a b a".split())["wrong"], [[1, "a", "u"]])

    def test_an_added_vowel_at_a_pause_is_counted_apart(self):
        found = score.sound_errors("b a j t | q aː l".split(), "b a j t i q aː l a".split())
        self.assertEqual((found["errors"], len(found["finals"])), (0, 2))

    def test_the_long_vowel_before_a_glide_is_the_same_sound(self):
        self.assertEqual(score.sound_errors("ʕ a d u w w u n m".split(), "ʕ a d uː w u n m".split())["errors"], 0)

    def test_a_sound_before_a_pause_keeps_its_place_after_a_long_vowel_and_a_glide(self):
        said = "ʕ a d uː w u n m | q aː l".split()
        self.assertEqual(score.sound_errors(said, "ʕ a d uː w u n m q aː l".split())["errors"], 0)
        found = score.sound_errors(said, "ʕ a d uː w u n b q aː r".split())
        self.assertEqual((found["errors"], [entry[1:] for entry in found["finals"]]), (0, [["m", "b"], ["l", "r"]]))
        found = score.sound_errors("n uː w a h aː".split(), "n uː w a h a".split())
        self.assertEqual(len(found["finals"]), 1)

    def test_rivals(self):
        self.assertIn(("vowel", "u"), evaluators.rivals("a", "a"))
        self.assertIn(("double", "bb"), evaluators.rivals("b", "b"))
        self.assertIn(("contrast", "S"), evaluators.rivals("s", "s"))


@unittest.skipUnless(has("jiwer"), "jiwer is not installed")
class Words(unittest.TestCase):
    def test_counts(self):
        parts = {"names": [1]}
        found = score.word_errors("قال محمد كتب".split(), "قال احمد كتب كتب".split(), parts)
        self.assertEqual((found["substitute"], found["insert"], found["delete"], found["repeat"]), (1, 1, 0, 1))
        self.assertEqual(found["names"], [1, 1])

    def test_spelling_of_hamza_is_not_an_error(self):
        self.assertEqual(score.word_errors("أن إلى".split(), "ان الي".split(), {})["errors"], 0)


class Statistics(unittest.TestCase):
    def rows(self, errors):
        return [{"id": str(k), "cluster": k, "phones": {"errors": value, "sounds": 100}} for k, value in enumerate(errors)]

    def test_no_change_is_not_significant(self):
        rows = self.rows([1, 2, 3, 4, 5, 6, 7, 8])
        found = score.paired(rows, rows, "PER phones")
        self.assertEqual((found["delta"], found["p"]), (0.0, 1.0))

    def test_a_clear_change_is_significant(self):
        before, after = self.rows([2, 3] * 10), self.rows([12, 14] * 10)
        found = score.paired(before, after, "PER phones")
        self.assertAlmostEqual(found["delta"], 0.105)
        self.assertLess(found["p"], 0.01)
        self.assertGreater(found["low"], 0)

    def test_holm(self):
        found = score.holm({"a": {"p": 0.01}, "b": {"p": 0.04}, "c": {"p": 0.03}})
        self.assertEqual([round(found[name]["holm"], 3) for name in "abc"], [0.03, 0.06, 0.06])

    def test_detector(self):
        found = score.detector([1, 2, 3, 4], [-1, -2, 5], 0)
        self.assertEqual((round(found["sensitivity"], 3), found["specificity"]), (0.667, 1.0))
        self.assertEqual(score.separation([1, 2], [0, -1]), 1.0)

    def test_gate_verdicts(self):
        self.assertEqual(gates.verdict({"low": -0.001, "high": 0.002, "delta": 0.0}, 0.005, -1), "pass")
        self.assertEqual(gates.verdict({"low": 0.01, "high": 0.02, "delta": 0.015}, 0.005, -1), "fail")
        self.assertEqual(gates.verdict({"low": -0.01, "high": 0.02, "delta": 0.004}, 0.005, -1), "not clear")
        self.assertEqual(gates.verdict({"low": -0.4, "high": -0.2, "delta": -0.3}, 0.05, 1), "fail")


class Corpus(unittest.TestCase):
    def test_near_equal_hadith_are_one_group(self):
        chain = "حَدَّثَنَا زَيْدٌ عَنْ عَمْرٍو قَالَ "
        matn = "مَنْ كَانَ يُؤْمِنُ بِاللَّهِ وَالْيَوْمِ الْآخِرِ فَلْيَقُلْ خَيْرًا أَوْ لِيَصْمُتْ"
        rows = [("x", "1", chain + matn), ("x", "2", "أَخْبَرَنَا بَكْرٌ عَنْ خَالِدٍ قَالَ " + matn), ("x", "3", chain + "لَا يَدْخُلُ الْجَنَّةَ قَاطِعُ رَحِمٍ أَبَدًا فِي كُلِّ حَالٍ وَاللَّهُ أَعْلَمُ بِذَلِكَ")]
        groups = corpus.clusters(rows)
        self.assertEqual(groups[0], groups[1])
        self.assertNotEqual(groups[0], groups[2])

    def test_two_editions(self):
        self.assertTrue(corpus.agree("وَلاَ", "وَلَا"))
        self.assertFalse(corpus.agree("سَلِمَةَ", "سَلَمَةَ"))
        self.assertIsNone(corpus.agree("مَالِكٌ", "مالك"))


class Differential(unittest.TestCase):
    def test_the_front_end_and_the_reference_agree(self):
        for word, sounds, accepted, _, error in differential.compare("قَالَ رَسُولُ اللَّهِ صَلَّى اللَّهُ عَلَيْهِ وَسَلَّمَ، إِنَّمَا الأَعْمَالُ بِالنِّيَّاتِ."):
            self.assertIsNone(error)
            self.assertIn(sounds, accepted, word)


class Controls(unittest.TestCase):
    row = {"id": "x", "symbols": [symbols_of("قَالَ رَسُولُ اللَّهِ صَلَّى اللَّهُ عَلَيْهِ وَسَلَّمَ إِنَّ الْمُؤْمِنَ لَا يَنْجُسُ.")]}
    row["parts"] = [[controls.ID[sound] for sound in row["symbols"][0]]]

    def test_one_vowel_is_changed_at_the_marked_place(self):
        plain = [s for s in self.row["symbols"][0] if s not in signal.SILENT]
        changed, marks = controls.edited(self.row, "vowel")
        new = [s for s in (controls.SYMBOLS[k] for k in changed["parts"][0]) if s not in signal.SILENT]
        self.assertEqual({k for k, (a, b) in enumerate(zip(plain, new)) if a != b}, {at for _, at in marks})
        self.assertTrue(marks)

    def test_a_doubled_consonant_becomes_single(self):
        changed, marks = controls.edited(self.row, "double")
        self.assertEqual(len(changed["parts"][0]), len(self.row["symbols"][0]) - len(marks))

    def test_word_edits(self):
        size = len(self.row["symbols"][0])
        self.assertLess(len(controls.drop_word(self.row)["parts"][0]), size)
        self.assertGreater(len(controls.repeat_word(self.row)["parts"][0]), size)
        self.assertEqual(len(controls.mix_words(self.row)["parts"][0]), size)


class Signal(unittest.TestCase):
    def tone(self, *seconds):
        pieces = [np.sin(2 * np.pi * 150 * np.arange(int(size * signal.RATE)) / signal.RATE) * (0.5 if k % 2 == 0 else 1e-5) for k, size in enumerate(seconds)]
        return np.concatenate(pieces)

    def test_pauses(self):
        found = signal.pauses(self.tone(0.5, 0.3, 0.5, 0.05, 0.5))
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0][1] - found[0][0], 0.3, delta=0.03)

    def test_rhythm(self):
        table = [{"sound": s, "double": d, "ms": ms, "final": False, "kind": kind} for s, d, ms, kind in (("a", False, 50, "short"), ("aː", False, 100, "long"), ("b", False, 60, "consonant"), ("b", True, 120, "consonant"))]
        found = signal.rhythm(table)
        self.assertEqual((found["long to short"], found["double to single"]), (2.0, 2.0))

    @unittest.skipUnless(has("parselmouth"), "praat-parselmouth is not installed")
    def test_pitch(self):
        found = signal.praat_pitch(controls.pulse_voice())
        self.assertAlmostEqual(float(np.nanmedian(found)), 120, delta=2)


class Context(unittest.TestCase):
    def test_the_place_of_a_pause(self):
        self.assertEqual(context.follows("، ", "قال"), "before a speech verb")
        self.assertEqual(context.follows("، ", "عن"), "before a link of the chain")
        self.assertEqual(context.follows(" . ", "قال"), "at the end of a sentence")
        self.assertEqual(context.follows(' "', "إنما"), "at a quotation mark")
        self.assertEqual(context.follows(" ", "زيد"), "other places")

    def test_stress_rows_leave_out_the_last_word_of_a_phrase(self):
        symbols = symbols_of("كِتَابُنَا كِتَابُنَا كِتَابُنَا.")
        durations = np.array([4] * len(symbols))
        rows = context.stressed(symbols, durations, np.full(durations.sum(), 120.0), np.ones(durations.sum() * signal.HOP) * 0.1)
        self.assertEqual(sum(row["main"] for row in rows), 2)
        self.assertTrue(all(abs(row["st"]) < 1e-9 for row in rows))


class Report(unittest.TestCase):
    rows = [{"id": str(k), "cluster": k, "phones": {"errors": k, "sounds": 100, "stops": 1, "final errors": 0}} for k in range(6)]

    def test_the_worst_texts_come_first(self):
        self.assertEqual(report.worst(self.rows, "PER phones", 2), ["5 (0.0500)", "4 (0.0400)"])

    def test_a_missing_metric_is_shown_as_missing(self):
        self.assertEqual(report.cell(self.rows, "UTMOS"), "-")

    def test_the_page_escapes_text(self):
        page = report.page("# A\n\n| a | b |\n| --- | ---: |\n| `x` | <b> |\n", [("t", "<script>", [])])
        self.assertIn("<td><code>x</code></td><td>&lt;b&gt;</td>", page)
        self.assertNotIn("<script>", page)

    def test_each_fault_names_known_metrics_and_has_the_fields(self):
        for entry in report.defects():
            self.assertIn(entry["severity"], ("P0", "P1", "P2", "-"))
            self.assertIn(entry["class"], report.CLASSES)
            for metric, *_ in entry["measure"]:
                self.assertIn(metric, score.METRICS)
            for field in report.FIELDS:
                self.assertTrue(entry.get(field), f"{entry['id']}: {field}")


class Resonance(unittest.TestCase):
    def test_the_controls_pass(self):
        for row in controls.resonance_controls():
            self.assertTrue(row["passed"], row)

    def test_places_of_sounds(self):
        rows = {row["at"]: row for row in signal.places(["<bos>", "s", "a", "ʃ", "ʃ", "a", "<sp>", "f", "iː", "h", ",", "<eos>"])}
        self.assertEqual(rows[1]["position"], "word start")
        self.assertEqual((rows[3]["position"], rows[3]["double"], rows[4]["double"]), ("word middle", True, True))
        self.assertEqual(rows[7]["position"], "word start")
        self.assertEqual((rows[9]["position"], rows[9]["vowel"], rows[9]["long vowel"]), ("phrase end", "iː", True))


class Deployment(unittest.TestCase):
    def test_the_gate_uses_the_model_of_the_run_and_stops_on_another_file(self):
        import hashlib
        import json
        import tempfile
        from pathlib import Path
        from unittest import mock

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(pipeline, "RUNS", Path(folder)):
            first, second = Path(folder) / "a.onnx", Path(folder) / "b.onnx"
            first.write_bytes(b"one"), second.write_bytes(b"two")

            def run(name, path, sha):
                (Path(folder) / name).mkdir()
                (Path(folder) / name / "run.json").write_text(json.dumps({"model": {"file": Path(path).name, "path": str(path), "sha256": sha}}))

            run("good", second, hashlib.sha256(b"two").hexdigest())
            run("changed", first, hashlib.sha256(b"two").hexdigest())
            run("missing", Path(folder) / "c.onnx", hashlib.sha256(b"two").hexdigest())
            self.assertEqual(gates.artifact("good"), second)
            for name in ("changed", "missing"):
                with self.assertRaises(ValueError):
                    gates.artifact(name)


class Failures(unittest.TestCase):
    def test_a_broken_score_line_is_made_again(self):
        import contextlib
        import io
        import tempfile
        from pathlib import Path
        from unittest import mock

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(evaluators, "HOME", Path(folder)), contextlib.redirect_stderr(io.StringIO()) as said:
            (Path(folder) / "scores").mkdir()
            (Path(folder) / "scores" / "x.jsonl").write_text('{"a": 1}\n{"b": ')
            calls = []
            found = evaluators.Store("x").fill([("a", 0), ("b", 7)], lambda item: calls.append(item) or 2, "x")
            self.assertEqual((found, calls), ([1, 2], [7]))
            self.assertEqual(evaluators.Store("x").rows, {"a": 1, "b": 2})
        self.assertIn("not complete", said.getvalue())

    def test_a_text_with_no_sound_is_an_error(self):
        with self.assertRaises(ValueError):
            qaala.parts_of("...")


if __name__ == "__main__":
    unittest.main()


class Graph(unittest.TestCase):
    @unittest.skipUnless(has("onnx") and qaala.MODEL.exists(), "onnx or the model file is not here")
    def test_the_pitch_and_voicing_nodes_are_found_by_their_form(self):
        import onnx

        clip, voicing = qaala.nodes(onnx.load(qaala.MODEL))
        if "release-0.3.0" in str(qaala.MODEL):
            self.assertEqual((clip.output[0], clip.input[0], voicing.output[0]), ("/Clip_9_output_0", "/Mul_13_output_0", "/Greater_3_output_0"))
        self.assertEqual((clip.op_type, voicing.op_type), ("Clip", "Greater"))


class Parts(unittest.TestCase):
    def test_whisper_hears_each_part_and_the_texts_are_joined_in_order(self):
        def speech(parts):
            durations = np.ones(sum(parts), int)
            return qaala.Speech(audio=np.arange(sum(parts) * signal.HOP + 10 * (len(parts) - 1), dtype=np.float32), raw=None, tokens=None,
                                durations=durations, parts=np.repeat(np.arange(len(parts)), parts), pitch=None, pitch_raw=None, voiced=None,
                                gaps=np.array([10] * (len(parts) - 1) + [0]))
        heard = pipeline.by_parts(lambda audios: [f"{len(audio)}" for audio in audios])([speech([2, 3]), speech([4])])
        self.assertEqual(heard, [f"{2 * signal.HOP} {3 * signal.HOP}", f"{4 * signal.HOP}"])
