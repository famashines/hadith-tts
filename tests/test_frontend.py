import unittest

from hadith_tts.frontend import cut, g2p, phonemize, places, record, silences, symbol_ranges, timeline, word_times
from hadith_tts.hadith import source
from hadith_tts.phones import SYMBOLS

CASES = {
    "بِسْمِ اللَّهِ الرَّحْمَنِ الرَّحِيمِ": "b i s m i <sp> l l aː h i <sp> r r a ħ m aː n i <sp> r r a ħ iː m",
    "الْحَمْدُ لِلَّهِ": "ʔ a l ħ a m d u <sp> l i l l aː h",
    "قَالَ النَّبِيُّ": "q aː l a <sp> n n a b i j j",
    "حَدَّثَنَا عَبْدُ اللَّهِ بْنُ يُوسُفَ": "ħ a d d a θ a n aː <sp> ʕ a b d u <sp> ɫ ɫ aː h i <sp> b n u <sp> j uː s u f",
    "وَاللَّهِ": "w a ɫ ɫ aː h",
    "بِاللَّهِ": "b i l l aː h",
    "فِي الْبَيْتِ": "f i <sp> l b a j t",
    "قَالُوا": "q aː l uː",
    "اقْبَلُوا الْبُشْرَى": "ʔ i q b a l u <sp> l b u ʃ r aː",
    "ادْخُلُوا": "ʔ u d x u l uː",
    "عَنِ ابْنِ عُمَرَ": "ʕ a n i <sp> b n i <sp> ʕ u m a r",
    "عَنْ": "ʕ a n",
    "رَأَوْا": "r a ʔ a w",
    "مُحَمَّدٌ الأَمِينُ": "m u ħ a m m a d u n i <sp> l ʔ a m iː n",
    "كِتَابًا": "k i t aː b aː",
    "هُدًى": "h u d aː",
    "رَحْمَةٌ": "r a ħ m a h",
    "الصَّلاَةَ وَالسَّلاَمَ": "ʔ a sˤ sˤ a l aː t a <sp> w a s s a l aː m",
    "لاَ إِلَهَ إِلاَّ اللَّهُ": "l aː <sp> ʔ i l aː h a <sp> ʔ i l l a <sp> ɫ ɫ aː h",
    "هَذَا ذَلِكَ لَكِنَّ": "h aː ð aː <sp> ð aː l i k a <sp> l aː k i n n",
    "أُولَئِكَ": "ʔ u l aː ʔ i k",
    "عَمْرُو بْنُ دَاوُدَ": "ʕ a m r u <sp> b n u <sp> d aː w uː d",
    "صلى الله عليه وسلم": "sˤ a l l a <sp> ɫ ɫ aː h u <sp> ʕ a l a j h i <sp> w a s a l l a m",
    "رضى الله عنهما": "r a dˤ i j a <sp> ɫ ɫ aː h u <sp> ʕ a n h u m aː",
    "لأَنَّ": "l i ʔ a n n",
    "لأَرَى": "l a ʔ a r aː",
    "لأَهْلِ الْبَيْتِ": "l i ʔ a h l i <sp> l b a j t",
    "لأَخْرُجَنَّ": "l a ʔ a x r u dʒ a n n",
    "فِي الأَرْضِ": "f i <sp> l ʔ a r dˤ",
    "اللأْمَةَ": "ʔ a l l a ʔ m a h",
    "لِلنَّاسِ": "l i n n aː s",
    "قَالَ: «نَعَمْ» (١٢) 12.": "q aː l , n a ʕ a m .",
    "مَـــنْ قَالَ، ثُمَّ قَالَ؟": "m a n <sp> q aː l , θ u m m a <sp> q aː l .",
    "إلَى الْعِلْم": "ʔ i l a <sp> l ʕ i l m",
    "بِاَللَّهِ": "b i l l aː h",
    "فِي نَفْسِهِ وَالِاخْتِلَالِ": "f iː <sp> n a f s i h i <sp> w a l i x t i l aː l",
    "الْاِشْتِغَالُ": "ʔ a l i ʃ t i ɣ aː l",
    "وَاِتَّخِذْ": "w a t t a x i ð",
    "فَاتَّخَذَ": "f a t t a x a ð",
    "وَاتَّقُوا": "w a t t a q uː",
    "فَاطَّلَعَ": "f a tˤ tˤ a l a ʕ",
    "لاَتَّخَذْتُ": "l a t t a x a ð t",
    "فَاذَّةً": "f aː ð ð a h",
    "وَادٍّ": "w aː d d",
    "الطَّالْقَانِيُّ": "ʔ a tˤ tˤ aː l q aː n i j j",
    "تَاللَّهِ": "t a ɫ ɫ aː h",
    "وَتَوَادِّهِمْ": "w a t a w aː d d i h i m",
    "وَالِدٌ": "w aː l i d",
    "وَالَّذِي نَفْسِي بِيَدِهِ": "w a l l a ð iː <sp> n a f s iː <sp> b i j a d i h",
    "ضَالَّتِي": "dˤ aː l l a t iː",
    "فَأَلْقَوا": "f a ʔ a l q a w",
    "قال رَجُلٌ": "q aː l a <sp> r a dʒ u l",
    "مِنْ الْعِلْمِ لَا": "m i n a <sp> l ʕ i l m i <sp> l aː",
    "شَيْءٍ طَيِّبٍ": "ʃ a j ʔ i n <sp> tˤ a j j i b",
    "ضَرَبَ ظَالِمًا": "dˤ a r a b a <sp> ðˤ aː l i m aː",
    "خَرَجَ غَدًا": "x a r a dʒ a <sp> ɣ a d aː",
}


class FrontEnd(unittest.TestCase):
    def test_sounds(self):
        for text, expected in CASES.items():
            with self.subTest(text=text):
                result = phonemize(text)
                self.assertEqual(" ".join(result.symbols[1:-1]), expected)
                self.assertEqual(result.problems, ())

    def test_ids_and_limits(self):
        result = phonemize("قَالَ النَّبِيُّ.")
        self.assertEqual((result.symbols[0], result.symbols[-1]), ("<bos>", "<eos>"))
        self.assertEqual([SYMBOLS[i] for i in result.ids], list(result.symbols))
        self.assertEqual([source for source, _ in result.words], ["قَالَ", "النَّبِيُّ", "."])

    def test_no_pause_forms(self):
        self.assertEqual(" ".join(phonemize("كِتَابًا", pausal=False).symbols[1:-1]), "k i t aː b a n")
        self.assertEqual(" ".join(phonemize("رَحْمَةٌ", pausal=False).symbols[1:-1]), "r a ħ m a t u n")

    def test_no_joining(self):
        self.assertEqual(" ".join(phonemize("قَالَ النَّبِيُّ", wasl=False).symbols[1:-1]),
                         "q aː l a <sp> ʔ a n n a b i j j")

    def test_mark_order(self):
        self.assertEqual(g2p("إِن\u0651\u064e"), g2p("إِن\u064e\u0651"))
        self.assertEqual(g2p("إِن\u0651\u064e رَب\u064f\u0651كَ"), "ʔ i n n a <sp> r a b b u k".split())

    def test_pause_at_a_word(self):
        self.assertEqual(g2p("قَالَ رَجُلٌ مِنَ الْقَوْمِ"), "q aː l a <sp> r a dʒ u l u n <sp> m i n a <sp> l q a w m".split())
        self.assertEqual(g2p("قَالَ رَجُلٌ، مِنَ الْقَوْمِ"), "q aː l a <sp> r a dʒ u l , m i n a <sp> l q a w m".split())
        self.assertEqual(g2p("أَحَدٌ وَ"), "ʔ a ħ a d u n <sp> w a".split())

    def test_salutation_ends_in_pause_form(self):
        self.assertEqual(g2p("النَّبِيُّ صلى الله عليه وسلم إِنَّمَا الأَعْمَالُ")[11:],
                         "sˤ a l l a <sp> ɫ ɫ aː h u <sp> ʕ a l a j h i <sp> w a s a l l a m <sp> ʔ i n n a m a <sp> l ʔ a ʕ m aː l".split())
        self.assertEqual(g2p("عَلَيْهِ وَسَلَّمَ الْقَمِيصُ"), "ʕ a l a j h i <sp> w a s a l l a m <sp> ʔ a l q a m iː sˤ".split())
        self.assertEqual(g2p("دَخَلَ وَسَلَّمَ عَلَيْهِ"), "d a x a l a <sp> w a s a l l a m a <sp> ʕ a l a j h".split())
        self.assertEqual(g2p("عليه وسلم قَالَ", pausal=False)[8:], "w a s a l l a m a <sp> q aː l a".split())

    def test_cut(self):
        text = "قَالَ النَّبِيُّ، نَعَمْ. قَالَ رَجُلٌ مِنَ الْقَوْمِ يَا رَسُولَ اللَّهِ فَقَالَ لَهُ"
        full = phonemize(text)
        whole = cut(text)
        self.assertEqual([(part.start, part.place, part.mark) for part in whole], [(0, "end", "")])
        self.assertEqual(" ".join(whole[0].sounds.symbols), " ".join(full.symbols[:-1]).replace(".", ",") + " . <eos>")
        self.assertEqual([word for word in whole[0].words if word[1][0] in ",."], [(",", (",",)), (".", (",",))])
        parts = cut(text, 30)
        self.assertEqual([" ".join(part.sounds.symbols[1:-1]) for part in parts], [
            "q aː l a <sp> n n a b i j j , n a ʕ a m .",
            "q aː l a <sp> r a dʒ u l u n <sp> m i n a <sp> l q a w m .",
            "j aː <sp> r a s uː l a <sp> ɫ ɫ aː h i <sp> f a q aː l a <sp> l a h .",
        ])
        self.assertEqual([(part.start, part.place, part.forced, part.mark) for part in parts],
                         [(0, "mark", False, "."), (5, "clause", True, ""), (9, "end", False, "")])
        self.assertEqual([source for part in parts for source, _ in part.words], [source for source, _ in full.words])
        self.assertEqual([full.words[part.start][0] for part in parts], ["قَالَ", "قَالَ", "يَا"])

    def test_cut_with_no_clause_start(self):
        text = "رَأَيْتُ رَجُلاً كَرِيمًا عَظِيمًا جَمِيلاً طَوِيلاً"
        self.assertEqual([part.place for part in cut(text, 30)], ["end"])
        self.assertEqual([(part.place, " ".join(part.sounds.symbols[1:-1])) for part in cut(text, 30, 30)], [
            ("word", "r a ʔ a j t u <sp> r a dʒ u l a n <sp> k a r iː m aː ."),
            ("end", "ʕ a ðˤ iː m a n <sp> dʒ a m iː l a n <sp> tˤ a w iː l aː ."),
        ])

    def test_cut_makes_no_short_part(self):
        text = "قَالَ قَالَ رَأَيْتُ رَجُلاً كَرِيمًا عَظِيمًا جَمِيلاً طَوِيلاً"
        self.assertEqual([(part.place, len(part.sounds.symbols)) for part in cut(text, 40, 80)], [("end", 59)])
        self.assertEqual([(part.place, len(part.sounds.symbols)) for part in cut(text, 40, 40)], [("word", 27), ("end", 33)])
        after = "نَعَمْ، " + text
        self.assertEqual([(part.place, " ".join(part.sounds.symbols[1:-1])) for part in cut(after, 40, 80)][0],
                         ("clause", "n a ʕ a m , q aː l ."))

    def test_each_part_ends_with_a_full_stop(self):
        text = "قَالَ لاَ. ثُمَّ خَرَجَ الرَّجُلُ مِنْ بَيْتِهِ إِلَى السُّوقِ، فَقَالَ لَهُ صَاحِبُهُ مَا تُرِيدُ الْيَوْمَ؟ قَالَ نَعَمْ"
        parts = cut(text)
        self.assertEqual([(part.place, part.mark, " ".join(part.sounds.symbols[1:-1])) for part in parts], [
            ("end", "", "q aː l a <sp> l aː , θ u m m a <sp> x a r a dʒ a <sp> r r a dʒ u l u <sp> m i n <sp> b a j t i h i <sp> ʔ i l a <sp> s s uː q , "
                        "f a q aː l a <sp> l a h u <sp> sˤ aː ħ i b u h u <sp> m aː <sp> t u r iː d u <sp> l j a w m , q aː l a <sp> n a ʕ a m ."),
        ])
        self.assertEqual([word for word in parts[0].words if word[1][0] in ",."], [(".", (",",)), (",", (",",)), ("?", (",",))])
        self.assertEqual([(part.mark, part.sounds.symbols[-2:], "." in part.sounds.symbols[:-2]) for part in cut(text, 60)],
                         [(",", (".", "<eos>"), False), ("?", (".", "<eos>"), False), ("", (".", "<eos>"), False)])

    def test_commas_in_a_long_stretch(self):
        short = "خَرَجَ الرَّجُلُ مِنْ بَيْتِهِ إِلَى السُّوقِ فَقَالَ لَهُ صَاحِبُهُ"
        self.assertNotIn(",", cut(short)[0].sounds.symbols)
        text = short + " مَا تُرِيدُ الْيَوْمَ"
        self.assertNotIn(",", cut(text, most=0)[0].sounds.symbols)
        part, = cut(text)
        self.assertEqual(" ".join(part.sounds.symbols[1:-1]),
                         "x a r a dʒ a <sp> r r a dʒ u l u <sp> m i n <sp> b a j t i h i <sp> ʔ i l a <sp> s s uː q , "
                         "f a q aː l a <sp> l a h u <sp> sˤ aː ħ i b u h u <sp> m aː <sp> t u r iː d u <sp> l j a w m .")
        self.assertEqual(part.sounds.words[5:8], (("السُّوقِ", ("s", "s", "uː", "q")), ("", (",",)), ("فَقَالَ", tuple("faq") + ("aː", "l", "a"))))
        self.assertEqual((part.place, [word for word, _ in part.words]), ("end", text.split()))
        hadith = source(text)
        times = word_times(hadith, [part], [[0 if symbol == "<sp>" else 1 for symbol in part.sounds.symbols]])
        self.assertEqual([(text[time.start:time.end], time.number, time.start_ms, time.end_ms) for time in times][4:8],
                         [("إِلَى", 4, 256, 299), ("السُّوقِ", 5, 299, 341), ("فَقَالَ", 6, 352, 416), ("لَهُ", 7, 416, 459)])
        inner = "مَا رَأَيْتُ الْيَوْمَ رَجُلاً كَرِيمًا يَمْشِي مُسْرِعًا إِلَى بَيْتِهِ إِلاَّ وَهُوَ يَذْكُرُ رَبَّهُ"
        self.assertNotIn(",", cut(inner)[0].sounds.symbols)
        longer = inner.replace("كَرِيمًا", "كَرِيمًا عَظِيمًا") + " كَثِيرًا"
        sounds = ("m aː <sp> r a ʔ a j t u <sp> l j a w m a <sp> r a dʒ u l a n <sp> k a r iː m a n <sp> ʕ a ðˤ iː m a n <sp> j a m ʃ iː <sp> "
                  "m u s r i ʕ a n , ʔ i l aː <sp> b a j t i h i <sp> ʔ i l l aː <sp> w a h u w a <sp> j a ð k u r u <sp> r a b b a h u <sp> k a θ iː r aː .")
        self.assertEqual(" ".join(cut(longer)[0].sounds.symbols[1:-1]), sounds)
        self.assertEqual([(part.place, part.forced, " ".join(part.sounds.symbols[1:-1])) for part in cut(longer, 70)],
                         [("particle", True, sounds.split(" , ")[0] + " ."), ("end", False, sounds.split(" , ")[1])])
        closed = "كَانَ رَسُولُ اللَّهِ صلى الله عليه وسلم يُقَدِّمُ ضُعَفَاءَ أَهْلِهِ بِغَلَسٍ عَظِيمٍ"
        self.assertIn("w a s a l l a m , j u q a d d i m u", " ".join(cut(closed)[0].sounds.symbols))
        asked = "خَرَجَ الرَّجُلُ مِنْ بَيْتِهِ إِلَى السُّوقِ {} قَالَ لَهُ صَاحِبُهُ مَا تُرِيدُ"
        self.assertIn("l j a w m , q aː l a", " ".join(cut(asked.format("الْيَوْمَ"))[0].sounds.symbols))
        for word in ("كَيْفَ", "فَكَيْفَ", "مَتَى", "وَ", "فَ"):
            self.assertNotIn(", q aː l a", " ".join(cut(asked.format("الْيَوْمَ " + word))[0].sounds.symbols), word)
        self.assertIn("l j a w m , f a k a j f a <sp> q aː l a", " ".join(cut(asked.format("الْيَوْمَ فَكَيْفَ"))[0].sounds.symbols))

    def test_places_and_symbol_ranges(self):
        text = "قَالَ النَّبِيُّ، نَعَمْ"
        full = phonemize(text)
        self.assertEqual([text[start:end] for start, end in places(text)], ["قَالَ", "النَّبِيُّ", "،", "نَعَمْ"])
        self.assertEqual([full.symbols[first:last + 1] for first, last in symbol_ranges(full)], [phones for _, phones in full.words])

    def test_word_times(self):
        raw = "قَـالَ\u200f النَّبِيُّ : \u200fنَعَمْ . الم قَال َ رَجُلٌ ـ مِنَ الْقَوْمِ يَا رَسُولَ اللَّهِ"
        hadith = source(raw, table={("*", "*"): {"رَجُلٌ": ""}})
        parts = cut(hadith.text, 30)
        self.assertEqual([part.place for part in parts], ["mark", "clause", "clause", "end"])
        durations = [[2 if symbol in ("<bos>", "<eos>") else 0 if symbol == "<sp>" else 1 for symbol in part.sounds.symbols]
                     for part in parts]
        times = word_times(hadith, parts, durations)
        self.assertEqual([(raw[time.start:time.end], time.number, time.count, time.start_ms, time.end_ms) for time in times], [
            ("قَـالَ", 0, 1, 21, 64),
            ("النَّبِيُّ", 1, 1, 64, 139),
            ("نَعَمْ", 2, 1, 149, 203),
            ("الم", 3, 1, 256, 373),
            ("قَال َ", 4, 2, 427, 469),
            ("رَجُلٌ", 6, 1, 469, 469),
            ("مِنَ", 7, 1, 469, 512),
            ("الْقَوْمِ", 8, 1, 512, 565),
            ("يَا", 9, 1, 619, 640),
            ("رَسُولَ", 10, 1, 640, 704),
            ("اللَّهِ", 11, 1, 704, 747),
        ])
        self.assertEqual(times[-1].end_ms + 32, round(sum(map(sum, durations)) * 256 * 1000 / 24000))
        self.assertTrue(all(before.end_ms <= after.start_ms for before, after in zip(times, times[1:])))
        with self.assertRaises(ValueError):
            word_times(hadith, parts, [lengths[:-1] for lengths in durations])
        frames = [sum(lengths) * 256 for lengths in durations]
        joined = timeline(hadith, parts, durations)
        self.assertEqual([(time.start_ms, time.end_ms) for time in joined.words],
                         [(time.start_ms + 220 * (time.number > 2), time.end_ms + 220 * (time.number > 2)) for time in times])
        self.assertEqual([(time.start_sample, time.end_sample) for time in joined.words[2:4]],
                         [(3584, 4864), (frames[0] + 5280 + 512, frames[0] + 5280 + 512 + 2816)])
        self.assertEqual(joined.parts[:2], [(0, frames[0], 5280), (frames[0] + 5280, frames[0] + 5280 + frames[1], 0)])
        self.assertEqual((joined.parts[-1][1:], joined.samples), ((sum(frames) + 5280, 0), sum(frames) + 5280))
        self.assertEqual(timeline(hadith, parts, durations, stop=0, forced=100).samples, sum(frames) + 2 * 2400)
        self.assertEqual((silences(parts), silences(parts, stop=405), silences([])), ([5280, 0, 0, 0], [9720, 0, 0, 0], []))
        marks = cut("قَالَ النَّبِيُّ، نَعَمْ يَا رَسُولَ اللَّهِ: لاَ", 25)
        self.assertEqual((silences(marks), silences(marks, comma=160)), ([0, 0, 0], [3840, 3840, 0]))

    def test_record_of_one_hadith(self):
        raw = "قَالَ\u200f النَّبِيُّ : \u200fنَعَمْ . " + "الم قَال َ رَجُلٌ يَا رَسُولَ اللَّهِ . " * 3
        hadith = source(raw)
        parts = cut(hadith.text, 150)
        first = record(hadith)
        self.assertEqual(list(first), ["text", "rate", "parts", "words"])
        self.assertEqual((first["text"], first["rate"]), (raw, 24000))
        self.assertEqual([{name: value for name, value in part.items() if name != "first_word"} for part in first["parts"]],
                         [{"place": part.place, "mark": part.mark, "silence_samples": gap, "tokens": list(part.sounds.ids)}
                          for part, gap in zip(parts, silences(parts))])
        self.assertEqual([part["first_word"] for part in first["parts"]], [0, 10, 17])
        self.assertEqual([first["words"][number]["word"] for number in (10, 17)], ["الم", "الم"])
        self.assertEqual(first["words"][1], {"number": 1, "start": 7, "end": 17, "word": "النَّبِيُّ"})
        self.assertEqual(len(first["words"]), len(hadith.words))
        durations = [[1] * len(part["tokens"]) for part in first["parts"]]
        second = record(hadith, durations)
        self.assertEqual(list(second), ["text", "rate", "parts", "samples", "ms", "words"])
        size, gap = len(durations[0]) * 256, silences(parts)[0]
        self.assertEqual(second["parts"][0], {"first_word": 0, "place": "mark", "mark": ".", "silence_samples": gap, "start_sample": 0, "end_sample": size})
        self.assertEqual([part["first_word"] for part in second["parts"]], [0, 10, 17])
        self.assertEqual(second["parts"][1]["start_sample"], size + gap)
        self.assertEqual((second["samples"], second["ms"]), (second["parts"][2]["end_sample"], round(second["samples"] / 24)))
        self.assertEqual(second["words"][1], {"number": 1, "count": 1, "start": 7, "end": 17, "start_ms": 64, "end_ms": 139,
                                              "start_sample": 1536, "end_sample": 3328, "word": "النَّبِيُّ"})
        self.assertEqual(second["words"][4]["count"], 2)
        with self.assertRaises(ValueError):
            record(hadith, durations[:1])

    def test_only_two_pause_symbols(self):
        result = phonemize("قَالَ: نَعَمْ؛ ثُمَّ قَالَ؟ نَعَمْ! قَالَ - نَعَمْ")
        self.assertEqual(" ".join(result.symbols[1:-1]),
                         "q aː l , n a ʕ a m , θ u m m a <sp> q aː l . n a ʕ a m . q aː l , n a ʕ a m")
        self.assertEqual([word for word in result.words if word[1][0] in ",."],
                         [(":", (",",)), (";", (",",)), ("?", (".",)), ("!", (".",)), (",", (",",))])

    def test_problems(self):
        damaged = phonemize("قَا�َ")
        self.assertIn("<unk>", damaged.symbols)
        self.assertEqual(damaged.problems[0][1], "damaged")
        self.assertEqual(phonemize("كتب").problems, (("كتب", "no vowel"),))
        self.assertEqual(phonemize("لأَدَعَ").problems, (("لأَدَعَ", "lam before hamza"),))


if __name__ == "__main__":
    unittest.main()
