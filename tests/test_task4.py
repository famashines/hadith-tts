import unittest
from unittest import mock

try:
    import task4
except ImportError:
    raise unittest.SkipTest("numpy is not installed")

from hadith_tts.frontend import cut, g2p


class TeacherText(unittest.TestCase):
    def test_each_word_has_marks(self):
        text = "حَدَّثَنَا مَالِكٌ ح وَحَدَّثَنَا أَنَسٌ رضى الله عنه أَنَّ النَّبِيَّ صلى الله عليه وسلم قَرَأَ الم تَنْزِيلُ."
        said = list(task4.spoken(text))
        self.assertEqual([part for part, _ in said], cut(text))
        for part, teacher in said:
            self.assertEqual(task4.unmarked(teacher), [])
            self.assertEqual(g2p(teacher), list(part.sounds.symbols[1:-1]))
        self.assertEqual(task4.unmarked("قَالَ، ح عَنْ."), ["ح"])

    def test_held_names(self):
        names = {"معمر", "نوح", "جعد", "مليح", "مملوك", "تمر", "الضيف", "الكوفي"}
        for word in ("معمر", "ومعمر", "معمرا", "نوحا", "جعدا", "مليحا", "مملوكا", "تمرا", "للمملوك", "للضيف", "وللضيف", "الكوفى"):
            self.assertTrue(task4.held_name(word, names), word)
        for word in ("معمرة", "نو", "الضيفان", "تمري"):
            self.assertFalse(task4.held_name(word, names), word)

    def test_allah_question_is_two_words(self):
        self.assertEqual(task4.two_words("قلت آلله قال الله"), "قلت آل الله قال الله")

    def test_helping_vowel_after_a_tanwin(self):
        text = "سَعِيدٍ الْخُدْرِيِّ قَالَ"
        symbols = ["<bos>", *g2p(text), ".", "<eos>"]
        last = [task4.groups(symbols)[k][-1] for k in range(3)]
        said = [[0, "i", -3.0, 0, 1], [0, "i", -2.0, 0, 0], [1, "i", -4.0, 0, 1], [2, "a", 0.5, 0, 0]]
        self.assertEqual([symbols[i] for i in last[:2]], ["i", "i"])
        self.assertEqual(task4.doubtful_vowels(said, text, " ".join(symbols)), said[1:3])
        self.assertFalse(task4.helping_vowel("سَعِيدٍ", "i", 1, "."))

    def test_stock_runs_come_in_many_hadith(self):
        stock, body = "قال ابو عيسي هذا حديث".split(), "اذا شرب احدكم فلا يتنفس".split()
        often, few = task4.STOCK_HADITH, task4.STOCK_HADITH - 1
        found = task4.stock_runs({tuple(stock), tuple(body)}, [stock + stock] * often + [body] * few)
        self.assertEqual(found, {tuple(stock): often})

    def test_the_vowel_before_a_tanwin_is_a_word_end(self):
        said = [[0, "a", -2.0, 0, False], [0, "i", -2.0, 0, False], [1, "a", -2.0, 0, False]]
        self.assertEqual([task4.at_word_end(said, "كَبِيرٍ قَالَ", vowel) for vowel in said], [False, True, False])

    def test_ya_with_a_mark_is_a_ya_for_the_teacher(self):
        self.assertEqual(task4.for_teacher("شَىْءٌ عَلَىَّ إِلَىَّ أَىْ حُيَىٍّ"), "شَيْءٌ عَلَيَّ إِلَيَّ أَيْ حُيَيٍّ")
        for same in ("غِنًى بِمِنًى ضُحًى", "مَتَىً", "رَأَىٰ", "عَلَى مُوسَى."):
            self.assertEqual(task4.for_teacher(same), same)

    def test_the_silent_waw_of_amr_is_not_in_the_teacher_text(self):
        self.assertEqual(task4.for_teacher("عَنْ عَمْرٍو، وَعَمْرُو بْنُ لِعَمْرِو."), "عَنْ عَمْرٍ، وَعَمْرُ بْنُ لِعَمْرِ.")
        for same in ("عُمَرُ وَقَالَ عَمْرَةَ عَمْرًا", "لَعَمْرُ اللَّهِ", "عُمِّرُوا"):
            self.assertEqual(task4.for_teacher(same), same)

    def test_a_clip_of_an_old_teacher_text_is_not_kept(self):
        row = lambda teacher, seconds: {"part": "a-1-0", "teacher": teacher, "status": "kept", "kept": {"id": "a-1-0-s2"}, "kept seconds": seconds}
        old, new = row("شَىْءٌ", 2.0), row("شَيْءٌ", 3.0)
        texts = {"a-1-0": "شَيْءٌ"}
        self.assertEqual(task4.with_list_text([new], texts, {}), [new])
        self.assertEqual(task4.with_list_text([old], texts, {"a-1-0": new}), [new])
        for again in ({}, {"a-1-0": old}):
            found = task4.with_list_text([old], texts, again)[0]
            self.assertEqual((found["kept"], found["kept seconds"], found["status"]), (None, 0.0, "old teacher text"))

    def test_a_vowel_on_silence_needs_a_pause_in_the_label(self):
        symbols = "<bos> q aː l a <sp> m a n <sp> h u , <eos>".split()
        durations = [10, 5, 14, 5, 30, 0, 5, 9, 5, 0, 5, 30, 20, 5]
        quiet = {2: -30.0, 4: -30.0, 7: -30.0, 11: -30.0}
        self.assertEqual(task4.silent_vowels(symbols, durations, quiet), [4])
        self.assertEqual(task4.silent_vowels(symbols, [15] * 14, quiet), [2, 4, 7])
        self.assertEqual(task4.silent_vowels(symbols, durations, dict.fromkeys(quiet, -19.0)), [])

    def test_only_the_vowel_before_the_ya_of_alayhi_is_left_out(self):
        said = [[0, "a", -2.0, 0, 0], [0, "a", -2.0, 0, 0], [0, "i", -2.0, 0, 1]]
        found = task4.other_doubt({"text": "عَلَيْهِ", "symbols": "<bos> ʕ a l a j h i . <eos>", "said": said})
        self.assertEqual([said.index(vowel) for vowel in found], [0, 2])

    def test_a_long_pause_at_a_repaired_place_is_a_comma(self):
        symbols = "<bos> q aː l <sp> n a ʕ a m . <eos>".split()
        segments = [["قَالَ", True, "<sp>"], ["نَعَمْ", True]]
        durations = lambda pause: [9, 5, 9, 5, pause, 5, 5, 5, 5, 5, 0, 9]
        self.assertEqual(task4.long_marks(segments, symbols, durations(task4.LONG_PAUSE)), [["قَالَ", True], ["نَعَمْ", True]])
        self.assertEqual(task4.long_marks(segments, symbols, durations(task4.LONG_PAUSE - 1)), segments)

    def test_the_first_vowel_of_amr_is_found_after_a_prefix(self):
        said = [[0, "a", 1.0, 0, 0], [0, "a", -9.0, 0, 0], [0, "u", 1.0, 0, 1], [1, "u", 1.0, 0, 1]]
        m = {"text": "وَعَمْرُو هُ", "symbols": "<bos> w a ʕ a m r u <sp> h u . <eos>", "said": said}
        with mock.patch.object(task4, "book_texts", return_value={}):
            self.assertEqual(task4.amr_first_vowels(m), [said[1]])

    def test_a_silence_must_be_on_the_frames_of_a_pause(self):
        symbols = "<bos> q aː l a <sp> m a n , l a . <eos>".split()
        durations = [10, 5, 14, 40, 8, 0, 5, 9, 30, 0, 5, 9, 9, 0]
        at = lambda *frames: [tuple(frame * 256 / task4.RATE for frame in frames)]
        self.assertEqual(task4.loose_silences(symbols, durations, at(35, 68)), [(35, 68, 5, False)])
        self.assertEqual(task4.loose_silences(symbols, durations, at(98, 119)), [(98, 119, 9, True)])
        moved = task4.move_silence(durations, 9, 98, 119)
        self.assertEqual(moved, [10, 5, 14, 40, 8, 0, 5, 9, 7, 23, 5, 9, 9, 0])
        self.assertEqual(sum(moved), sum(durations))
        self.assertEqual(task4.loose_silences(symbols, moved, at(98, 119)), [])
        self.assertEqual(task4.loose_silences(symbols, moved, at(80, 96) + at(98, 119)), [(80, 96, None, False)])

    def test_a_sound_after_the_silence_goes_before_the_pause(self):
        self.assertEqual(task4.move_silence([10, 5, 50, 4, 0, 6, 9, 0], 4, 22, 63), [10, 5, 4, 3, 47, 6, 9, 0])

    def test_the_word_on_the_other_side_of_a_silence_keeps_its_border(self):
        self.assertEqual(task4.move_silence([10, 5, 40, 0, 6, 9, 0], 3, 20, 59), [10, 5, 5, 35, 6, 9, 0])
        self.assertEqual(task4.move_silence([10, 5, 9, 0, 40, 9, 0], 3, 20, 59), [10, 5, 9, 35, 5, 9, 0])

    def test_the_fatha_goes_before_the_alef(self):
        self.assertEqual(task4.marks_first("عَنْ زَيْدٍ قَالاَ حَدَّثَنَا لاَ", task4.QALA), "عَنْ زَيْدٍ قَالَا حَدَّثَنَا لاَ")
        self.assertEqual(task4.marks_first("فَقَالاَ، قَالَ", task4.QALA), "فَقَالَا، قَالَ")
        self.assertEqual(task4.marks_first("الصَّلاَةِ قَالاَ", task4.LATE_MARK), "الصَّلَاةِ قَالاَ")

    def test_a_silence_inside_a_word_is_a_closure_only_in_a_short_stop(self):
        symbols, durations = "<bos> ħ a t t aː . <eos>".split(), [10, 5, 9, 30, 5, 20, 5, 0]
        inner = lambda kind, stop: list(task4.inner_silences([kind if s == "t" else s for s in symbols], durations, [(26, stop, None, False)]))
        self.assertEqual(inner("t", 42), [])
        self.assertEqual(inner("l", 42), [(26, 42)])
        self.assertEqual(inner("t", 50), [(26, 50)])

    def test_the_new_pauses_of_a_label(self):
        before = {"symbols": "<bos> q aː l a <sp> n a ʕ a m <sp> h u . <eos>"}
        m = {"symbols": "<bos> q aː l , n a ʕ a m , h u . <eos>", "segments": [["a", True], ["b", False], ["c", True]], "before": before}
        self.assertEqual(list(task4.new_pauses(m)), [([1, 2, 3, 4], [1, 2, 3], True), ([6, 7, 8, 9, 10], [5, 6, 7, 8, 9], False)])

    def test_an_added_hamza_must_be_said(self):
        text = "قَالَ بْنُ أَبِي اقْرَأْ"
        symbols = "<bos> q aː l , ʔ i b n u , ʔ a b iː <sp> ʔ i q r a ʔ . <eos>".split()
        self.assertEqual(task4.added_hamzas(text, symbols), [5])
        symbols[symbols.index("<sp>")] = ","
        self.assertEqual(task4.added_hamzas(text, symbols), [5, 16])
        m = {"text": "قَالَ بْنُ", "symbols": "<bos> q aː l , ʔ i b n u . <eos>"}
        for frames, margin, bad in ((3, 2.0, True), (4, 2.0, False), (13, -0.1, True)):
            with mock.patch.object(task4, "hamza_margin", return_value=margin):
                self.assertEqual(bool(list(task4.hamza_faults({**m, "durations": [5, 5, 5, 5, 20, 3, frames, 5, 5, 5, 9, 0]}))), bad)

    def test_the_long_vowel_of_a_doubled_lam_inside_a_word(self):
        self.assertEqual(task4.lam_vowels("سَلاَّمٍ", "<bos> s a l l aː m . <eos>".split()), [5])
        self.assertEqual(task4.lam_vowels("صَلاَّهُمَا", "<bos> sˤ a l l aː h u m aː . <eos>".split()), [5])
        self.assertEqual(task4.lam_vowels("خَلَّادُ", "<bos> x a l l aː d . <eos>".split()), [5])
        self.assertEqual(task4.lam_vowels("إِلاَّ غُلاَمٌ", "<bos> ʔ i l l aː <sp> ɣ u l aː m . <eos>".split()), [])

    def test_a_new_pause_takes_the_better_form(self):
        segments = [["قَالَ نَعَمْ", True, "<sp>"], ["هُوَ", True]]
        full = lambda plan: -sum(segment[1] for segment in plan)
        self.assertEqual(task4.with_pause(segments, 1, full), [["قَالَ", False], ["نَعَمْ", True, "<sp>"], ["هُوَ", True]])
        self.assertEqual(task4.with_pause(segments, 2, full), [["قَالَ نَعَمْ", True], ["هُوَ", True]])


if __name__ == "__main__":
    unittest.main()
