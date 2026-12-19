import unittest

from evaluation import phonetics as P


def said(*words, stops=None):
    return [[" ".join(form) for form in forms] for forms in P.read(words, stops or [False] * len(words))]


class Rules(unittest.TestCase):
    def one(self, text, *forms, stop=False, at=-1):
        words = text.split()
        self.assertEqual(said(*words, stops=[False] * (len(words) - 1) + [stop])[at], list(forms))

    def test_short_vowels(self):
        self.one("كَتَبَ مِنْ", "k a t a b a", at=0)
        self.one("كُتِبَ مِنْ", "k u t i b a", at=0)

    def test_pause_drops_the_case_vowel(self):
        self.one("كَتَبَ", "k a t a b")
        self.one("الْكِتَابُ", "ʔ a l k i t aː b")

    def test_long_vowels(self):
        self.one("قَالُوا مَا", "q aː l uː", at=0)
        self.one("فِيهِ مَا", "f iː h i", at=0)
        self.one("مُوسَى قَالَ", "m uː s aː", at=0)

    def test_glides(self):
        self.one("بَيْتٌ مِنْ", "b a j t u n", at=0)
        self.one("يَوْمٌ مِنْ", "j a w m u n", at=0)
        self.one("أَوْلَى مِنْ", "ʔ a w l aː", at=0)

    def test_shadda_is_two_sounds(self):
        self.one("كَتَّبَ مِنْ", "k a t t a b a", at=0)

    def test_tanwin_and_its_pause(self):
        self.one("عَلِيمًا مِنْ", "ʕ a l iː m a n", at=0)
        self.one("عَلِيمًا", "ʕ a l iː m aː")
        self.one("عَلِيمٌ", "ʕ a l iː m")

    def test_ta_marbuta(self):
        self.one("رَحْمَةُ مَنْ", "r a ħ m a t u", at=0)
        self.one("رَحْمَةٌ", "r a ħ m a h")

    def test_article(self):
        self.one("مَا الشَّمْسُ", "m a", at=0)
        self.one("الشَّمْسُ مَا", "ʔ a ʃ ʃ a m s u", at=0)
        self.one("الْقَمَرُ مَا", "ʔ a l q a m a r u", at=0)

    def test_wasl_after_a_prefix(self):
        for text, form in (("وَالْقَمَرُ", "w a l q a m a r u"), ("فَاسْتَيْقَظَ", "f a s t a j q a ðˤ a"), ("بِاسْمِ", "b i s m i"),
                           ("وَالَّذِي", "w a l l a ð iː"), ("فَوَالَّذِي", "f a w a l l a ð iː")):
            self.one(text + " مَا", form, at=0)

    def test_wasl_before_an_assimilated_letter(self):
        for text, form in (("فَاتَّخَذَ", "f a t t a x a ð a"), ("وَاتَّقِ", "w a t t a q i"), ("وَادَّخِرُوا", "w a d d a x i r uː"),
                           ("فَاطَّلَعَ", "f a tˤ tˤ a l a ʕ a"), ("لَاتَّخَذْتُ", "l a t t a x a ð t u")):
            self.one(text + " مَا", form, at=0)

    def test_a_real_long_vowel_before_a_double_consonant_stays(self):
        self.one("فَاذَّةً مِنْ", "f aː ð ð a t a n", at=0)
        self.one("وَادٍّ مِنْ", "w aː d d i n", at=0)
        self.one("الضَّالِّينَ مِنْ", "ʔ a dˤ dˤ aː l l iː n a", at=0)

    def test_wasl_vowel_at_a_start(self):
        self.one("اسْتَيْقَظَ مَا", "ʔ i s t a j q a ðˤ a", at=0)
        self.one("اكْتُبْ مَا", "ʔ u k t u b", at=0)
        self.one("ابْنُ مَا", "ʔ i b n u", at=0)

    def test_helping_vowel(self):
        self.one("مِنَ الْبَيْتِ", "m i n a", at=0)
        self.one("عَنِ ابْنِ", "ʕ a n i", at=0)
        self.assertIn("m i n a", said("مِنْ", "الْبَيْتِ")[0])

    def test_hidden_long_vowels(self):
        for text, form in (("هَذَا", "h aː ð aː"), ("ذَلِكَ", "ð aː l i k a"), ("لَكِنْ", "l aː k i n"), ("الرَّحْمَنِ", "ʔ a r r a ħ m aː n i")):
            self.one(text + " مَا", form, at=0)

    def test_the_name_of_god(self):
        self.one("اللَّهُ مَا", "ʔ a ɫ ɫ aː h u", at=0)
        self.one("لِلَّهِ مَا", "l i l l aː h i", at=0)
        self.one("رَسُولُ اللَّهِ مَا", "ɫ ɫ aː h i", at=1)
        self.one("بِسْمِ اللَّهِ مَا", "l l aː h i", at=1)

    def test_silent_letters(self):
        self.one("أُولَئِكَ مَا", "ʔ u l aː ʔ i k a", at=0)
        self.one("عَمْرٌو مَا", "ʕ a m r u n", at=0)

    def test_a_missing_mark_keeps_the_alternatives(self):
        forms = said("لأَبِي", "مَا")[0]
        self.assertIn("l i ʔ a b iː", forms)
        self.assertIn("lam before hamza with no mark", P.word("لأَبِي").notes)

    def test_unreadable_is_an_error(self):
        for text in ("َقَالَ", "abc"):
            with self.assertRaises(P.Unreadable):
                P.Word(text)


class Syllables(unittest.TestCase):
    def test_split_and_weight(self):
        self.assertEqual([P.weight(s) for s in P.syllables("k a t a b a".split())], [1, 1, 1])
        self.assertEqual(["".join(s) for s in P.syllables("m u d a r r i s u n".split())], ["mu", "dar", "ri", "sun"])
        self.assertEqual([P.weight(s) for s in P.syllables("k i t aː b".split())], [1, 3])

    def test_stress(self):
        for sounds, place in (("k a t a b a", 0), ("k i t aː b", 1), ("m u d a r r i s u n", 1), ("ʔ i s t a j q a ðˤ a", 1)):
            self.assertEqual(P.stress(sounds.split()), place, sounds)


if __name__ == "__main__":
    unittest.main()
