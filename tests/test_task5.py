import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import numpy
except ImportError:
    raise unittest.SkipTest("numpy is not installed")

import task4
import task5
from hadith_tts.frontend import g2p

assert numpy


class Training(unittest.TestCase):
    def test_b1_gets_the_whole_number_of_copies_nearest_to_one_third(self):
        self.assertEqual([task5.copies(10.36, hours) for hours in (0.5, 1.0, 2.6, 4.4, 12.0)], [10, 5, 2, 1, 1])

    def test_the_validation_split_is_that_of_the_clartts_step(self):
        self.assertTrue(0 < sum(map(task5.in_validation, map(str, range(5000)))) < 200)
        self.assertEqual(task5.in_validation("قال"), task5.in_validation(" قال "))

    def test_each_row_of_the_name_set_has_its_name_at_its_place(self):
        if not task5.NAMES.exists():
            self.skipTest(f"{task5.NAMES.name} is not in the public copy")
        rows, (names, hadith, _) = task4.load_tsv(task5.NAMES), task4.held()
        self.assertEqual({row["name"] for row in rows}, names)
        self.assertEqual(len({(row["name"], row["id"]) for row in rows}), len(rows))
        trained = {row["id"] for path in (task4.SELECTION, task4.NEXT_SELECTION) for row in task4.load_tsv(path)}
        for row in rows:
            word = row["text"].split()[int(row["word place"])]
            bare = "".join(c for c in word if c.isalpha())
            self.assertTrue(task4.held_name(bare, {row["name"].translate(task4.FOLD)}), row)
            self.assertNotIn(row["id"], trained)
            self.assertNotIn(tuple(row["id"].split("-")[:2]), hadith)
            self.assertTrue(g2p(row["text"]))

    def test_a_new_pause_that_adds_a_hamza_keeps_the_old_label(self):
        def m(before, now):
            return {"before": {"symbols": f"<bos> {before} . <eos>"}, "symbols": f"<bos> {now} . <eos>"}
        added = m("b i h i <sp> r r i dʒ l u", "b i h i , ʔ a r r i dʒ l u")
        self.assertEqual(task5.new_hamzas(added), 1)
        self.assertTrue(task5.unsure(added))
        self.assertEqual(task5.new_hamzas(m("b i h i <sp> b n u <sp> l x u", "b i h , ʔ i b n u , ʔ a l x u")), 2)
        for before, now in (("b i h i <sp> ʔ a b uː", "b i h , ʔ a b uː"), ("b i h i , ʔ a l x u", "b i h i , ʔ a l x u"), ("b i h i <sp> m i n", "b i h , m i n")):
            self.assertEqual(task5.new_hamzas(m(before, now)), 0)

    def test_a_gate_of_the_recogniser_has_three_results(self):
        def result(*ways, limit=0.5):
            return task5.both_ways("WER", [(str(k), "", way) for k, way in enumerate(ways)], limit)[0][2]
        worse, same, better = (True, False, 0.6), (False, False, 0.3), (False, True, -0.1)
        self.assertEqual([result(worse, worse), result(better, better), result(better, same), result(same, same)], ["FAIL", "pass, better", "pass", "pass"])
        self.assertTrue(result(worse, same).startswith("not clear: worse in one way"))
        self.assertTrue(result(same, (False, False, 0.51)).startswith("not clear: a loss of more than 0.5 points"))
        self.assertEqual(result(same, (False, False, 0.51), limit=float("inf")), "pass")
        gates = [("hadith", [("WER", "", result(worse, same)), ("CER", "", "FAIL"), ("UTMOS", "", "pass")])]
        self.assertEqual((task5.failures(gates), task5.failures(gates, "not clear")), (["hadith: CER"], ["hadith: WER"]))

    def test_arm_1_goes_on_only_if_it_is_better_at_both_steps(self):
        def side(utmos, doubts):
            return [{"utmos": utmos + k / 100, "loose": 0, "consonants": [["s", int(k < doubts)]], "vowels": [["a", 0]]} for k in range(20)]

        def order(*steps, failed=((), ())):
            return task5.arm_order([task5.arm_rows(side(*one), side(*two)) for one, two in steps], dict(zip((1, 2), failed)))
        good, small, bad = ((2.6, 0), (2.5, 0)), ((2.54, 0), (2.5, 0)), ((2.6, 10), (2.5, 0))
        self.assertEqual([order(good, good), order(good, small), order(small, small), order(good, bad)], [[1, 2], [2, 1], [2, 1], [2, 1]])
        self.assertEqual([order(small, small, failed=((), ("UTMOS",))), order(good, good, failed=(("UTMOS",), ("UTMOS",)))], [[1], []])

    def test_the_last_state_that_passes_is_chosen_if_no_earlier_state_is_better(self):
        low, high = [0] * 10, [1] * 10
        self.assertIsNone(task5.state_choice({62500: (["UTMOS"], [], low)}))
        self.assertEqual(task5.state_choice({62500: ([], [], low), 65000: ([], [], low), 67500: (["UTMOS"], [], low)}), 65000)
        self.assertEqual(task5.state_choice({62500: ([], [], low), 65000: ([], [], high), 67500: ([], [], high)}), 62500)

    def test_a_state_with_no_single_fail_goes_first(self):
        low, high, single = [0] * 10, [1] * 10, ["Doubtful vowels"]
        self.assertEqual(task5.state_choice({62500: ([], [], high), 65000: ([], single, low), 67500: (single, [], low)}), 62500)
        self.assertEqual(task5.state_choice({62500: ([], [], low), 65000: ([], [], high), 67500: ([], single, low)}), 62500)
        self.assertEqual(task5.state_choice({62500: ([], single, low), 65000: ([], single, low), 67500: (single, [], low)}), 65000)

    def test_a_sound_gate_against_step_55000_fails_only_at_two_states_in_a_row(self):
        zero, one, other = (f"{voice}, ClArTTS validation" for voice in ("Voice 0 against step 55,000", "Voice 1 against step 55,000", "Voice 1 against voice 0"))
        labels, words = "Voice 1 against its teacher clips, b1 validation", "Voice 0 against step 55,000, hadith"

        def results(*titles, gate="Doubtful vowels", before=()):
            return [rows[0][2] for _, rows in task5.two_in_a_row([(title, [(gate, "", "FAIL")]) for title in titles], before)]
        single = [f"{title}: UTMOS" for title in (zero, one)]
        self.assertTrue(all(result.startswith("not clear") for result in results(zero, one, before=single)))
        self.assertTrue(all(result.startswith("FAIL") for result in results(zero, one, before=[f"{title}: Doubtful vowels" for title in (zero, one)])))
        self.assertEqual(results(other, labels, words), ["FAIL"] * 3)
        self.assertEqual([result[:4] for result in results(zero, one, other, gate="UTMOS")], ["not ", "FAIL", "FAIL"])
        self.assertEqual(task5.two_in_a_row([(zero, [("UTMOS", "", "pass")])], [f"{zero}: UTMOS"])[0][1][0][2], "pass")

    def test_the_state_before_is_the_one_2500_steps_earlier(self):
        zero, one = (f"Voice {voice} against step 55,000, ClArTTS validation" for voice in (0, 1))
        vowels = {57500: "FAIL", 60000: "pass", 62500: "FAIL", 65000: "FAIL"}
        tables = lambda step: ([(zero, [("Doubtful vowels", "", vowels[step])]), (one, [("UTMOS", "", "pass, better")])], [])
        with mock.patch.multiple(task5, exported=lambda arm, step: step, validation_tables=tables):
            failed = {step: task5.failures(task5.state_gates(2, step)[0]) for step in vowels}
            unclear = {step: len(task5.failures(task5.state_gates(2, step)[0], "not clear")) for step in vowels}
        self.assertEqual(failed, {57500: [], 60000: [], 62500: [], 65000: [f"{zero}: Doubtful vowels"]})
        self.assertEqual(unclear, {57500: 1, 60000: 0, 62500: 1, 65000: 0})
        self.assertEqual(task5.state_choice({step: (failed[step], [], [0]) for step in (62500, 65000)}), 62500)

    def test_a_single_fail_that_the_next_state_also_has_is_not_chosen(self):
        def states(*bad):
            gate = "Voice 0 against step 55,000, ClArTTS validation"
            with tempfile.TemporaryDirectory() as folder:
                for step in range(57500, 70001, 2500):
                    Path(folder, f"step-{step:08d}.pt").touch()
                with mock.patch.multiple(task5, run_folder=lambda arm: Path(folder), exported=lambda arm, step: step, write=mock.DEFAULT,
                                         validation_tables=lambda step: ([(gate, [("Doubtful vowels", "", "FAIL" if step in bad else "pass")])], []),
                                         measured=lambda *asked: [{"consonants": [], "vowels": [["a", 0]]}]):
                    return task5.states(2)
        self.assertEqual(states(62500, 65000, 67500, 70000), (None, False))
        self.assertEqual(states(62500, 65000), (70000, True))
        self.assertEqual(states(70000), (67500, True))
        found = {67500: (["Voice 1: UTMOS"], [], [0]), 70000: ([], ["Doubtful vowels"], [0])}
        self.assertEqual(task5.state_choice(task5.with_next(found)), 70000)

    def test_the_monitor_has_16_clips_of_each_voice(self):
        size = int(task5.RECIPE[task5.RECIPE.index("--validation-size") + 1])
        self.assertEqual(size, 16 * len(task5.VOICES))
        try:
            from tiny_voca.train import balanced_indices
        except ImportError:
            self.skipTest("tiny_voca is not installed")
        data = mock.Mock(rows=[{"speaker": voice} for voice, clips in zip(task5.VOICES, (168, 22)) for _ in range(clips)])
        self.assertEqual([sum(data.rows[i]["speaker"] == voice for i in balanced_indices(data, size)) for voice in task5.VOICES], [16, 16])

    def test_the_training_stops_at_a_limit(self):
        line = lambda step, grad=12, scale=0.5, **more: {"step": step, "grad_norm": grad, "gan_scale": scale, **more}
        steps = range(55050, 55050 + 50 * task5.WINDOWS, 50)
        self.assertEqual(task5.alarms([line(step) for step in steps]), [])
        self.assertEqual(len(task5.alarms([line(step, grad=1000) for step in steps])), 1)
        self.assertEqual(task5.alarms([line(step, grad=1000) for step in steps][1:]), [])
        self.assertEqual(task5.alarms([line(step, scale=1000) for step in steps] + [line(steps[-1] + 50)]), [])
        at = lambda error: task5.alarms([line(task5.WATCHED, validation_pitch_error_semitones=error)])
        self.assertEqual((at(1.8), len(at(3.0))), ([], 1))
        self.assertEqual(task5.alarms([line(task5.WATCHED, validation_pitch_error_semitones=3.0), line(task5.FIRST)]), [])

    def test_the_sign_test_is_exact(self):
        self.assertEqual(task5.counts([0] * 6, [1] * 6), (6, 0, 0.03125))
        self.assertEqual(task5.counts([0, 1, 1], [1, 0, 1]), (1, 1, 1.0))

    def test_the_rate_is_over_all_words_and_the_unit_is_the_hadith(self):
        base, new = ([{"errors": e, "words": 10} for e in errors] for errors in ((1, 2, 3, 0), (2, 3, 4, 1)))
        mean, half, old, now = task5.rate_change(base, new, "errors", "words")
        self.assertEqual((round(mean, 6), half, old, now), (10.0, 0.0, 15.0, 25.0))


if __name__ == "__main__":
    unittest.main()
