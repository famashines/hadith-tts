import collections
import functools
import itertools
import re
import sys
import unicodedata
from pathlib import Path
from typing import NamedTuple

from .phones import (ARABIC_PHONES, BOS, DAGGER_ALEF, DAMAGED, DAMMA, DAMMATAN, EOS, FATHA, FATHATAN, KASRA, KASRATAN,
                     LETTERS, MARKS, PAUSES, SHADDA, SP, SPACES, SUKUN, SYMBOL_TO_ID, UNK)

VOWELS = {FATHA: "a", DAMMA: "u", KASRA: "i"}
TANWIN = {FATHATAN: "a", DAMMATAN: "u", KASRATAN: "i"}
LONG = {"a": "aː", "i": "iː", "u": "uː"}
SHORT = {long: short for short, long in LONG.items()}
SOUNDED = frozenset(VOWELS) | frozenset(TANWIN) | {SUKUN}
HAMZAS = "أإآؤئء"
JOINED = frozenset("ـ‎‏")
STRONG = frozenset(".?!")
PAUSE_SYMBOLS = frozenset(PAUSES.values())
ALLAH_LAM = "L"
COMMA = ("pause", "", ",")
BREATH = ("pause", "", "")
STOP = ("pause", "", ".")
ADDED = (("", (",",)), ("", (".",)))
STARTS = frozenset("""
ثم قال قالت قالوا قالا قلت قلنا يقول تقول يقولون يا حتى إذا إذ بل لكن أو أما لو لولا
حدثنا حدثني أخبرنا أخبرني أنبأنا سمعت
""".split())
BOUND = frozenset("""
ثم إلا حتى قبل بعد على من إلى ما ألا غير لا لو عن في مع عند بين أو بل لكن إذا إذ أما يا لم لن قد هل لولا
إنما كأن لأن لعل ليت دون منذ كان كانت كل أي كما مما عما فيما بما لما الذي التي الذين حين لقد سوف كي لكي حيث أشهد
""".split())
HOLD = frozenset("كيف ماذا لماذا متى أين كم بم مم فيم إلام أيكم أيهم أيهما أيها أيتها أيما".split())
NOT_STARTS = frozenset("""
وسلم وجل وتعالى وبركاته وبحمده وسعديك ومأجوج والإكرام وعشرين وعشرون وثلاثين وثلاثون وأربعين وأربعون وخمسين وخمسون
وستين وستون وسبعين وسبعون وثمانين وثمانون وتسعين وتسعون
وهب وكيع وكيعا واحد واحدة واحدا وجه وجهه وجهي وجهك وجهها وجهت وائل واقد وقاص وحده وحدك وجد وجدت وجدنا وجدتم
وجدته وجده وجدناه وجدوا وجدها ولد ولده ولدها ولدت ولدك ولدته ولدا ولدي وضع وضعت وضعها وضعه وضعنا واضع واضعا
وضوء وضوءا وضوئه وقع وقعت وقعة واصل وراء وراءه وراءنا ورائه ورائي ورائها وقت وقتها وجب وجبت واجب وفد وقف
وقفت واقف واقفا ورق ورقة ورقها ورقاء وليها وليه ولى ولي وليدة وليمة ولاءها ولاؤك وسط وسطها وسطا واثلة ويل
ويلك ويلكم ويحك وعد وعده وعدني وعدتني وزن وزنا واديا وادي واد واسع واسعا وسع وحش وحشي وحشيا وبيص وافق وجع
وجعه وردان وراد وفاة وفاته وفاء وفى وددت والد والده والدي والديه وسق وسقا وصية وصف وارث ورث ورثتك وبرة وبر
ولغ وعلة ورس وطأتك وابصة وداعة وقيذ وديعة وازرة وحيا وعثاء واشق وتر وزير وثاب وضلع
فاطمة فعل فعلت فعلوا فعله فعلنا فعلن فعلته فعلتم فاعلا فوق فوقها فوقه فوقكم فرغ فرغنا فرغت فرغتن فرغوا فضالة
فضل فضله فضلك فضلا فضلي فارس فتح فتحنا فتحها فروخ فروة فرض فريضة فرائض فرس فرسه فرسا فرسي فخذ فخذه فخذي
فخذيه فخذك فلان فرجه فرج فرجها فرق فرقا فريق فارق فرقد فاه فم فمه فمي فيح فاجر فصه فرحا فرح فرحتان فزع فزعا
فزارة فقدت فقدها فىء فائد فتى فتاه فقير فقيرا فيروز فخر فطر فردا فرطكم فرط فاتحة فاتته فاتكم فسر فترة فارا
فر فدك فرع فلق فواسق فقهوا فاحشة فأرة فجوة فالق
""".split())
THAT = re.compile("أن(?:ه|ها|هم|هما|هن|ك|كم|ي|ني|نا|ما)?|إن(?:ه|ها|هم|هما|هن|ك|كم|ي|ني|نا|ا|ما)?")
REVIEW = Path(__file__).with_name("front-end-review.tsv")
PREFIX = "[وفبكلأ]{0,2}"
SALUTATION = tuple(unicodedata.normalize("NFKC", word) for word in ("عَلَيْهِ", "وَسَلَّمَ"))

FORMULAS = {
    "صلى الله": "صَلَّى اللَّهُ",
    "رضى الله": "رَضِيَ اللَّهُ",
    "رضي الله": "رَضِيَ اللَّهُ",
    "عليه السلام": "عَلَيْهِ السَّلَامُ",
    "عز وجل": "عَزَّ وَجَلَّ",
    "صلى": "صَلَّى",
    "رضى": "رَضِيَ",
    "رضي": "رَضِيَ",
    "عليه": "عَلَيْهِ",
    "وسلم": "وَسَلَّمَ",
    "وآله": "وَآلِهِ",
    "عنه": "عَنْهُ",
    "عنها": "عَنْهَا",
    "عنهما": "عَنْهُمَا",
    "عنهم": "عَنْهُمْ",
    "عنهن": "عَنْهُنَّ",
    "تعالى": "تَعَالَى",
    "تبارك": "تَبَارَكَ",
    "قال": "قَالَ",
    "و": "وَ",
    "في": "فِي",
    "فى": "فِي",
    "عن": "عَنْ",
    "ب": "بِ",
    "هذا": "هَذَا",
    "ح": "حَا",
    "ق": "قَافْ",
    "ص": "صَادْ",
    "ك": "كَافْ",
    "ف": "فَا",
    "ر": "رَا",
    "الم": "أَلِفْ لَامْ مِيمْ",
    "حم": "حَا مِيمْ",
    "يس": "يَا سِينْ",
    "المص": "أَلِفْ لَامْ مِيمْ صَادْ",
    "طسم": "طَا سِينْ مِيمْ",
}
FORMULA_WORDS = {tuple(bare.split()): tuple(full.split()) for bare, full in FORMULAS.items()}
LONGEST_FORMULA = max(map(len, FORMULA_WORDS))

LONG_VOWELS = tuple((re.compile(PREFIX + pattern), mark, after) for pattern, mark, after in (
    ("(?P<x>ه)ذ(?:ا|ه|ان|ين|ي)", FATHA, None),
    ("(?P<x>ه)ؤلاء", FATHA, None),
    ("(?P<x>ه)كذا", FATHA, None),
    ("(?P<x>ذ)لك(?:م|ما|ن)?", FATHA, None),
    ("(?P<x>ل)كن.{0,3}", FATHA, KASRA),
    ("(?:ال)?إ(?P<x>ل)ه.{0,3}", FATHA, None),
    ("(?:ال|لل?)?رح(?P<x>م)ن", FATHA, None),
    ("(?:ال|لل?)?س(?P<x>م)وات", FATHA, None),
    ("دا(?P<x>و)د", DAMMA, None),
    ("طا(?P<x>و)س", DAMMA, None),
))
ALLAH = re.compile("(?:[وفبتكأ]{0,2}ال|آل|[وفأ]{0,2}ل)لهم?")
THOSE = re.compile(PREFIX + "أ(?P<w>و)(?P<l>ل)(?:ئك.{0,2}|و|ي|ى|ات)")
AMR = re.compile(PREFIX + "عمر(?P<w>و)")
JOINING_I = re.compile("ابن|اسم|امر[ؤئأ]|اثن")
PRONOUN = re.compile("(?:هما|كما|هم|هن|كم|كن|ها|ه)$")
LAM_A = frozenset(unicodedata.normalize("NFKC", """
لأَرْجُو لأَرَى لأَبَرَّهُ لأَتَوْهُمَا لأُعْطِي لأَرَاكُمْ لأَرَاهُ لأُنْذِرُكُمُوهُ لأَرَاكَ لأَحَبَّ لأُحِبُّكَ لأُصَلِّي
لأُقَبِّلُكَ لأُرَاهُ لأَرْقِي لأَعْطَيْتُكَ لأَحْصَاهُ لأُرَى لأَخَذَهَا لأَجْزَأَ لأَوْشَكَ لأَجَبْتُكَ لأَبْصَرَنَا لأَحَبَّهُمْ
لأَحَبَّهُ لأَجَابَ لأَسْقِي لأَظُنُّكَ لأَصْبَحَ لأَمْشِي لأَرْهَقَ لأَجْزَأَكَ لأَقْوَى لأَعْطَى لآمَنَ لأَخْشَاكُمْ لأَبُو
لأَتْقَاكُمْ لأُحَدِّثُكَ لأَفْلَحَ لأَخْرَجَنِي لأُرَاكَ لأَمَ لأَتَيْتُمُوهُمَا لأَهَلاَّ لأَضَاءَتَا لأَكَبَّهُمُ لأَبْغَضَ
لأُبْرِزَ لأُرِيتَهُ لأَعُدُّكَ لأَخْشَى لأَتَيْتُكَ لأَهَابُكَ لأَنْهَاكُمْ لأَعْنَتَكُمْ لأَنْبَأْتُكُمُوهُ لأَمَرَهُ لأَتَلَقَّاهَا
وَلأَقَامَهُ لآتٍ
""").split())
LAM_SUKUN = frozenset(unicodedata.normalize("NFKC", """
فَلأُصَلِّ فَلأُحَدِّثْكَ فَلأُبَايِعْكَ مَلأَى مَلآنَ مَلآنُ بِمَلآنَ مِلأَةً
""").split())


class Word(NamedTuple):
    onset: tuple
    stem: tuple
    ending: tuple
    pausal: tuple
    problems: tuple


class Part(NamedTuple):
    start: int
    place: str
    sounds: "Phonemized"

    @property
    def forced(self):
        return self.place in ("clause", "particle", "word")

    @property
    def words(self):
        return tuple(word for word in self.sounds.words if word not in ADDED)

    @property
    def mark(self):
        return self.sounds.words[-1][0]


class Phonemized(NamedTuple):
    symbols: tuple
    ids: tuple
    words: tuple
    problems: tuple
    tokens: tuple = ()


class WordTime(NamedTuple):
    number: int
    count: int
    start: int
    end: int
    start_ms: int
    end_ms: int
    start_sample: int
    end_sample: int


class Timeline(NamedTuple):
    words: list
    parts: list
    samples: int


def units(word):
    result = []
    for char in word:
        if char in MARKS:
            if result and char not in result[-1][1]:
                result[-1][1].append(char)
        else:
            result.append(["و" if char == "ۥ" else char, []])
    return result


def sounded(marks):
    return sum(mark in SOUNDED for mark in marks)


def joins(us, i):
    if i + 1 >= len(us) - 1:
        return False
    (letter, marks), after = us[i + 1], us[i + 2]
    oath = i and us[i - 1][0] == "ت" and letter == "ل"
    if not all(prefix in "وفبكلأ" for prefix, _ in us[:i - 1 if oath else i]):
        return False
    relative = SHADDA in marks and after[0] in "ذت"
    eighth = SHADDA in marks and letter in "تطدذثظصض" and after[0] != "ة" and not any(mark in TANWIN for mark in marks)
    return SUKUN in marks or eighth or not marks and letter == "ل" or letter == "ل" and (
        relative or KASRA in marks and after == ["ا", []])


def prepare(us, skeleton):
    for i in range(1, len(us)):
        (letter, marks), before = us[i], us[i - 1][1]
        if letter not in "اى" or not marks or us[i - 1][0] in "اآ":
            continue
        moved = {FATHA, FATHATAN, SHADDA, KASRA} if letter == "ا" else {FATHATAN}
        if not sounded(before) and set(marks) <= moved:
            before += [mark for mark in marks if mark not in before]
            marks.clear()
        elif FATHA in before and marks == [FATHATAN]:
            before.remove(FATHA)
            before.append(FATHATAN)
            marks.clear()
        elif FATHA in before and marks == [FATHA] and letter == "ا":
            marks.clear()
    for i in range(len(us) - 1):
        letter, marks = us[i]
        silent = letter == "و" and i + 2 == len(us) and i and (DAMMA in us[i - 1][1] or FATHA in us[i - 1][1])
        if us[i + 1] == ["ا", []] and letter not in "اآ" and not sounded(marks) and not silent:
            if not joins(us, i + 1) or (i == 0 and letter in "وفك"):
                marks.append(FATHA)
            elif i == 0 and letter == "ب":
                marks.append(KASRA)
    match = THOSE.fullmatch(skeleton)
    if match:
        w, l = match.start("w"), match.start("l")
        if DAMMA in us[w - 1][1] and not us[w][1] and (FATHA not in us[l][1] or skeleton[l + 1] in "ئا"):
            if skeleton[l + 1] == "ئ":
                us[l][1].append(DAGGER_ALEF)
            del us[w]
            return
    match = AMR.fullmatch(skeleton)
    if match and not us[match.start("w")][1] and SUKUN not in us[match.start("w") - 1][1]:
        del us[match.start("w")]
        return
    for pattern, mark, after in LONG_VOWELS:
        match = pattern.fullmatch(skeleton)
        if match and mark in us[match.start("x")][1] and SHADDA not in us[match.start("x")][1]:
            if after is None or after in us[match.start("x") + 1][1]:
                us[match.start("x")][1].append(DAGGER_ALEF)
                return


def lam_vowel(us, i, word):
    rest = us[i + 1:]
    skeleton = "".join(letter for letter, _ in rest)
    if word in LAM_SUKUN or word in LAM_A:
        return ("" if word in LAM_SUKUN else "a"), "table"
    if skeleton == "أن" and SUKUN in rest[1][1]:
        return "a", "default"
    if skeleton[:2] == "أن" and SHADDA in rest[1][1]:
        return "i", "rule"
    if skeleton in ("أنا", "أنت", "أنتم", "أنتما", "أنتن", "ئن"):
        return "a", "rule"
    if any(letter == "ن" and SHADDA in marks and FATHA in marks and FATHA in rest[j - 1][1]
           for j, (letter, marks) in enumerate(rest) if j > 1):
        return "a", "rule"
    if rest[-1] == ["ا", []] and FATHATAN in rest[-2][1]:
        return "a", "rule"
    match = PRONOUN.search(skeleton)
    stem = rest[:match.start()] if match and match.start() > 2 else rest
    marks = stem[-1][1]
    before = stem[-2][1] if len(stem) > 1 else []
    if stem[-1] == ["ا", []] and stem[-2][0] in "ون" and len(stem) > 3:
        if stem[-2][0] == "و":
            return "a", "rule"
        marks, before = [SUKUN, "past"] if SUKUN in stem[-3][1] else stem[-3][1], []
    if stem[-1][0] == "م" and SUKUN in marks and stem[-2][0] == "ت" and DAMMA in before and SUKUN in stem[-3][1]:
        return "a", "rule"
    if "past" in marks or DAMMA in marks or DAMMATAN in marks or FATHATAN in marks or (
            stem[-1][0] == "ت" and (SUKUN in marks or (SUKUN in before and KASRA not in marks))):
        return "a", "rule"
    if us[0][0] in "وف" and SUKUN in marks:
        return "", "rule"
    if KASRA in marks or KASRATAN in marks:
        return "i", "rule"
    return "i", "default"


def joining_vowel(us, skeleton):
    if JOINING_I.match(skeleton):
        return "i"
    return "u" if len(us) > 2 and DAMMA in us[2][1] else "i"


@functools.lru_cache(maxsize=None)
def convert(word):
    us = units(word)
    skeleton = "".join(letter for letter, _ in us)
    allah = skeleton.rindex("ل") if ALLAH.fullmatch(skeleton) else -1
    if allah >= 0:
        us[allah][1][:] = [SHADDA, FATHA, DAGGER_ALEF]
    prepare(us, skeleton)
    count = len(us)
    onset, phones, problems, tail = (), [], [], None

    for i, (letter, marks) in enumerate(us):
        following = us[i + 1] if i + 1 < count else None
        vowel = next((VOWELS[mark] for mark in marks if mark in VOWELS), None)
        tanwin = next((TANWIN[mark] for mark in marks if mark in TANWIN), None)
        double, long = SHADDA in marks, DAGGER_ALEF in marks
        bare = not sounded(marks)
        last = phones[-1] if phones else None
        final = i == count - 1
        after_tanwin = i > 0 and any(mark in TANWIN for mark in us[i - 1][1])
        size = len(phones)
        if sounded(marks) > 1:
            problems.append("two vowel marks")
        if tanwin and not final and us[i + 1:] not in ([["ا", []]], [["ى", []]]):
            problems.append("tanwin inside a word")

        if letter == DAMAGED:
            phones.append(UNK)
            problems.append("damaged")

        elif letter == "آ":
            phones += ["ʔ", "aː"]

        elif letter == "ا" and i == 0:
            article = following and following[0] == "ل" and (
                not any(mark in VOWELS for mark in following[1]) or SHADDA in following[1]
                or us[2:3] == [["ا", []]]) and not (
                SUKUN in following[1] and count > 2 and us[2][0] == "ت" and SHADDA not in us[2][1])
            if article:
                onset = ("ʔ", vowel or "a")
            elif following and SHADDA in following[1]:
                onset = ("ʔ", vowel or ("u" if DAMMA in following[1] else "i"))
            elif following and SUKUN in following[1]:
                onset = ("ʔ", vowel or joining_vowel(us, skeleton))
            else:
                phones += ["ʔ", vowel or "a"]
                if not vowel:
                    problems.append("alef with no hamza")

        elif letter == "ا":
            if vowel and following and (SUKUN in following[1] or SHADDA in following[1] or following == ["ل", []]):
                if last not in SHORT and last not in LONG:
                    phones.append(vowel)
            elif marks:
                problems.append("mark on alef")
                if vowel:
                    phones += ["ʔ", vowel]
            elif after_tanwin or last in ("i", "u"):
                pass
            elif last == "a":
                if not joins(us, i):
                    phones[-1], tail = "aː", None
            elif not (us[i - 1][0] == "و" and last in ("uː", "w") and final):
                phones.append("aː")
                problems.append("alef after a letter with no vowel")

        elif letter in "ويى" and not vowel and not tanwin and not double and not long:
            if after_tanwin and final and letter in "وى":
                pass
            elif (letter, last) in (("و", "u"), ("ي", "i"), ("ى", "i")) or (letter == "ى" and last == "a" and bare):
                phones[-1], tail = LONG[last], None
            elif last in ("a", "i", "u"):
                phones.append("w" if letter == "و" else "j")
            else:
                phones.append("w" if letter == "و" else "aː" if letter == "ى" and i else "j")
                if not final or count == 1:
                    problems.append("no vowel")

        elif letter == "ة" and final:
            if bare:
                phones.append("h")
            else:
                tail = (len(phones), ("h",))
                phones += ["t"] + ([vowel] if vowel else [tanwin, "n"] if tanwin else [])

        elif letter == "ل" and bare and not double and following and SHADDA in following[1] and i and us[i - 1][0] in "الآ":
            pass

        else:
            sound = ALLAH_LAM if i == allah else "j" if letter in "يى" else LETTERS[letter][0]
            if i == 0 and SUKUN in marks:
                onset = ("ʔ", "i")
            phones.append(sound)
            if double:
                phones.append(sound)
            if tanwin:
                tail = (len(phones), ("aː",) if tanwin == "a" else ())
                phones += [tanwin, "n"]
            elif long:
                phones.append(LONG[vowel or "a"])
            elif vowel:
                tail = (len(phones), ())
                phones.append(vowel)
            elif not bare or (final and count > 1):
                pass
            elif letter == "إ":
                phones.append("i")
            elif letter == "ل" and i and us[i - 1] == ["ا", []]:
                pass
            elif letter == "ل" and following and following[0] in HAMZAS and SUKUN in following[1]:
                phones.append("a")
            elif letter == "ل" and i and us[i - 1][0] == "ل" and i < 4 and following[0] in HAMZAS:
                pass
            elif letter == "ل" and following and following[0] in HAMZAS:
                if i == 0 or (i == 1 and us[0][0] in "وف"):
                    sound, basis = lam_vowel(us, i, word)
                else:
                    sound, basis = ("" if word in LAM_SUKUN else "a"), ("table" if word in LAM_SUKUN else "default")
                if basis == "default":
                    problems.append("lam before hamza")
                phones += [sound] if sound else []
            elif "no vowel" not in problems:
                problems.append("no vowel")

        if tail and tail[0] < size < len(phones):
            tail = None

    stem, ending, pausal = phones, (), ()
    if re.fullmatch("[وف]?أنا", skeleton) and phones[-3:] == ["a", "n", "aː"]:
        stem, ending, pausal = phones[:-1], ("a",), ("aː",)
    elif tail and 0 < tail[0] < len(phones):
        stem, ending, pausal = phones[:tail[0]], tuple(phones[tail[0]:]), tail[1]
    if len(stem) == 1:
        pausal = ending
    return Word(onset, tuple(stem), ending, pausal, tuple(dict.fromkeys(problems)))


def tokenize(text, spans=None):
    tokens, word, spaced, begin, end = [], [], False, 0, 0
    spans = [] if spans is None else spans

    def flush():
        if word:
            tokens.append(("word", "".join(word)))
            spans.append((begin, end))
            word.clear()

    for index, char in enumerate(unicodedata.normalize("NFKC", text)):
        if char in MARKS and not word and spaced and tokens[-1][0] == "word":
            tokens[-1] = ("word", tokens[-1][1] + char)
            spans[-1] = (spans[-1][0], index + 1)
        elif char in LETTERS or char in MARKS or char == DAMAGED:
            if not word:
                begin = index
            word.append(char)
            end = index + 1
        elif char not in JOINED:
            spaced = char in SPACES and bool(word or spaced)
            flush()
            if char in PAUSES and tokens:
                pause = PAUSES[char]
                if tokens[-1][0] == "word":
                    tokens.append(("pause", pause))
                    spans.append((index, index + 1))
                elif pause in STRONG and tokens[-1][1] not in STRONG:
                    tokens[-1] = ("pause", pause)
                    spans[-1] = (index, index + 1)
    flush()
    return tokens


def formulas(tokens, origin=None):
    result, i = [], 0
    origin = [] if origin is None else origin
    while i < len(tokens):
        kind, text = tokens[i]
        match = None
        if kind == "word" and not any(char in MARKS for char in text):
            for size in range(LONGEST_FORMULA, 0, -1):
                key = tuple(value for kind, value in tokens[i:i + size] if kind == "word")
                if len(key) == size and key in FORMULA_WORDS:
                    match = key
                    break
        if match:
            full = FORMULA_WORDS[match]
            sources = match if len(match) == len(full) else match + ("",) * (len(full) - 1)
            result += [("word", source, part) for source, part in zip(sources, full)]
            origin += [i + k if len(match) == len(full) else i for k in range(len(full))]
            i += len(match)
        else:
            result.append((kind, text, text))
            origin.append(i)
            i += 1
    return result


def helping_vowel(before, onset):
    skeleton = "".join(char for char in before[0] if char not in MARKS)
    if skeleton == "من" and onset[1] == "a":
        return "a"
    if skeleton.endswith(("هم", "كم", "تم")) and before[1][-2:] == ["u", "m"]:
        return "u"
    return "i"


@functools.lru_cache(maxsize=4096)
def render(tokens, pausal=True, wasl=True):
    words, problems, before, kept = [], [], None, []
    for index, (kind, source, full) in enumerate(tokens):
        if kind == "pause":
            words.append((source, ["." if full in STRONG else ","]))
            kept.append(index)
            before = None
            continue
        word = convert(full)
        problems += [(source or full, problem) for problem in word.problems]
        closes = pausal and index and (tokens[index - 1][2], full) == SALUTATION
        at_pause = closes or index == len(tokens) - 1 or tokens[index + 1][0] == "pause" and tokens[index + 1] != BREATH
        phones = list(word.stem) + list(word.pausal if pausal and at_pause else word.ending)
        if word.onset:
            if before is None or not wasl:
                phones = list(word.onset) + phones
            elif before[1][-1] in SHORT:
                before[1][-1] = SHORT[before[1][-1]]
            elif before[1][-1] not in LONG:
                before[1].append(helping_vowel(before, word.onset))
        for i, phone in enumerate(phones):
            if phone == ALLAH_LAM:
                previous = phones[i - 1] if i else before[1][-1] if before else None
                phones[i] = previous if previous in ("l", "ɫ") else "l" if previous in ("i", "iː") else "ɫ"
        if phones:
            before = None if closes else (full, phones)
            words.append((source, phones))
            kept.append(index)
    symbols = [BOS]
    for source, phones in words:
        if symbols[-1] not in PAUSE_SYMBOLS and symbols[-1] != BOS and phones[0] not in PAUSE_SYMBOLS:
            symbols.append(SP)
        symbols += phones
    symbols.append(EOS)
    return Phonemized(tuple(symbols), tuple(SYMBOL_TO_ID[symbol] for symbol in symbols),
                      tuple((source, tuple(phones)) for source, phones in words), tuple(problems), tuple(kept))


@functools.lru_cache(maxsize=8)
def analysed(text):
    spans, origin = [], []
    tokens = formulas(tokenize(text, spans), origin)
    return tuple(tokens), tuple(spans[i] for i in origin)


def tokens_of(text):
    return analysed(text)[0]


def places(text):
    tokens, spans = analysed(text)
    return tuple(spans[i] for i in render(tokens).tokens)


def symbol_ranges(sounds):
    ranges, at = [], 1
    for _, phones in sounds.words:
        at += sounds.symbols[at] == SP
        ranges.append((at, at + len(phones) - 1))
        at += len(phones)
    return ranges


def links(source, parts):
    spans = places(source.text)
    for index, part in enumerate(parts):
        k = 0
        for (text, phones), symbols in zip(part.sounds.words, symbol_ranges(part.sounds)):
            if phones[0] not in PAUSE_SYMBOLS:
                yield index, k, *symbols, *source.numbers(*spans[part.start + k])
            k += (text, phones) not in ADDED


def word_times(source, parts, durations, hop=256, rate=24000, gaps=None):
    if len(parts) != len(durations) or any(len(part.sounds.symbols) != len(lengths) for part, lengths in zip(parts, durations)):
        raise ValueError("durations must have one list for each part, with one number for each symbol of the part")
    ends, at = [], 0
    for lengths, gap in zip(durations, gaps or itertools.repeat(0)):
        ends.append(list(itertools.accumulate((int(length) * hop for length in lengths), initial=at)))
        at = ends[-1][-1] + gap
    groups = []
    for index, _, first, last, low, high in links(source, parts):
        if low > high:
            continue
        if groups and low <= groups[-1][1]:
            groups[-1][1], groups[-1][3] = max(groups[-1][1], high), ends[index][last + 1]
        else:
            groups.append([low, high, ends[index][first], ends[index][last + 1]])

    def item(low, high, start, end):
        return WordTime(low, high - low + 1, source.words[low][0], source.words[high][1],
                        round(start * 1000 / rate), round(end * 1000 / rate), start, end)

    times, at, now = [], 0, 0
    for low, high, start, end in groups:
        times += [item(number, number, now, now) for number in range(at, low)] + [item(low, high, start, end)]
        at, now = high + 1, end
    return times + [item(number, number, now, now) for number in range(at, len(source.words))]


def silences(parts, comma=0, stop=220, forced=0, rate=24000):
    return [round((forced if part.forced else stop if part.mark in STRONG else comma) * rate / 1000)
            for part in parts[:-1]] + [0][:len(parts)]


def timeline(source, parts, durations, comma=0, stop=220, forced=0, hop=256, rate=24000):
    gaps = silences(parts, comma, stop, forced, rate)
    words = word_times(source, parts, durations, hop, rate, gaps)
    spans, at = [], 0
    for lengths, gap in zip(durations, gaps):
        spans.append((at, at + sum(map(int, lengths)) * hop, gap))
        at = spans[-1][1] + gap
    return Timeline(words, spans, at)


def phonemize(text, pausal=True, wasl=True):
    return render(tokens_of(text), pausal, wasl)


@functools.lru_cache(maxsize=65536)
def skeleton(word):
    return "".join(letter for letter, _ in units(word))


def starts_clause(word):
    us, letters = units(word), skeleton(word)
    if letters in ("لما", "أن"):
        return SHADDA in us[1][1]
    if letters in STARTS or THAT.fullmatch(letters):
        return True
    return len(us) > 1 and us[0][0] in "وف" and FATHA in us[0][1] and letters not in NOT_STARTS


def bound(word):
    letters = skeleton(word)
    return letters in BOUND or bool(THAT.fullmatch(letters)) or letters[:1] in "وف" and letters[1:] in BOUND


def holds(word):
    letters = skeleton(word)
    return bound(word) or len(letters) == 1 or letters in HOLD or letters[:1] in "وف" and letters[1:] in HOLD


def weak(word):
    letters = skeleton(word)
    return (letters[:1] == "و") + (letters[:3] in ("وال", "ولل"))


@functools.lru_cache(maxsize=65536)
def rank(word):
    letters = skeleton(word)
    if starts_clause(word) and not THAT.fullmatch(letters):
        return int(letters in STARTS or letters == "لما" or letters[:3] in ("وال", "ولل"))
    return 2 if bound(word) and letters != "إلا" else None


def breaths(tokens, most, last=13):
    words = [k for k, token in enumerate(tokens) if token[0] == "word"]
    ranks = {}
    for n, k in enumerate(words[1:], 1):
        _, source, full = tokens[k]
        closed = n > 1 and (tokens[words[n - 2]][2], tokens[k - 1][2]) == SALUTATION
        level = 0 if closed else rank(full)
        if source == full and (closed or not convert(full).onset) and not holds(tokens[k - 1][2]) and level is not None:
            ranks[n] = level
    added = []

    def split(low, high):
        size = high - low
        if size > most:
            parts = -(-size // most)
            target = low + size / parts * round(parts / 2)
            inside = [n for n in range(low + 2, high - 1) if n in ranks]
            places = [n for n in inside if ranks[n] < 2] or size > last and inside
            if places:
                n = min(places, key=lambda n: abs(n - target) + ranks[n])
                added.append(words[n])
                split(low, n)
                split(n, high)

    start = 0
    for n in range(1, len(words) + 1):
        if n == len(words) or words[n] - words[n - 1] > 1:
            split(start, n)
            start = n
    result = list(tokens)
    for k in sorted(added, reverse=True):
        result.insert(k, COMMA if ranks[words.index(k)] < 2 or starts_clause(tokens[k][2]) else BREATH)
    return tuple(result)


def pieces(tokens, limit, hard, filled, pausal, wasl):
    sounds = render(tokens, pausal, wasl)
    if len(sounds.symbols) <= limit:
        return [(sounds, "mark")]
    words = [k for k in range(1, len(tokens)) if tokens[k][0] == tokens[k - 1][0] == "word" and tokens[k][1]]
    formula = {k for k in words if tokens[k][1] != tokens[k][2]}
    joined = {k for k in words if convert(tokens[k][2]).onset}
    held = {k for k in words if holds(tokens[k - 1][2])}
    sizes = [len(convert(full).stem) + len(convert(full).ending) + 1 if kind == "word" else 1 for kind, _, full in tokens]
    before = [0]
    for size in sizes:
        before.append(before[-1] + size)
    target = before[-1] / -(-len(sounds.symbols) // limit)
    clause = [k for k in words if k not in formula | joined | held and starts_clause(tokens[k][2])]

    def near(k):
        return abs(before[k] - target)

    def cost(k):
        return near(k) + limit * ((k in formula) + (k in held) / 2 + (k in joined) / 4)

    def head(k):
        return render(tokens[:k] + (COMMA,) * (tokens[k - 1][0] == "word"), pausal, wasl)

    def first(places, key):
        for k in sorted(places, key=key):
            if before[k] <= limit + 8:
                size = len(head(k).symbols)
                if size <= limit and size + (filled if filled + size <= limit else 0) >= limit / 5:
                    return k

    k, place = first(clause, lambda k: near(k) + limit / 6 * weak(tokens[k][2])), "clause"
    if k is None:
        k, place = first([k for k in range(1, len(tokens)) if tokens[k - 1] == BREATH], near), "particle"
    if k is None:
        if len(sounds.symbols) <= hard:
            return [(sounds, "mark")]
        k, place = first(words, cost), "word"
    if k is None:
        return [(sounds, "mark")]
    return [(head(k), place)] + pieces(tokens[k:], limit, hard, 0, pausal, wasl)


def cut(text, limit=150, hard=200, pausal=True, wasl=True, most=10):
    tokens = breaths(tokens_of(text), most) if most else tokens_of(text)
    if tokens and tokens[-1][0] != "pause":
        tokens += (STOP,)
    groups, first = [], 0

    def filled():
        if not groups or groups[-1][1] not in ("mark", "breath"):
            return 0
        group, _, size = groups[-1]
        return size if group[-1].symbols[-2] != "." or size + 2 < limit / 5 else 0

    for index, token in enumerate(tokens):
        if token[0] == "pause" and token != BREATH:
            for piece, place in pieces(tokens[first:index + 1], limit, hard, filled(), pausal, wasl):
                if place == "mark" and not token[1]:
                    place = "end" if token == STOP else "breath"
                size = len(piece.symbols) - 2
                if filled() and filled() + size + 2 <= limit:
                    groups[-1] = (groups[-1][0] + [piece], place, groups[-1][2] + size)
                else:
                    groups.append(([piece], place, size))
            first = index + 1
    joined = []
    for group, place, size in groups:
        if joined and joined[-1][1] in ("mark", "breath") and size + 2 < limit / 5 and joined[-1][2] + size + 2 <= limit:
            joined[-1] = (joined[-1][0] + group, place, joined[-1][2] + size)
        else:
            joined.append((group, place, size))
    parts, start = [], 0
    for group, place, _ in joined:
        symbols, words = [BOS], []
        for n, piece in enumerate(group, 1):
            symbol = "." if n == len(group) else ","
            symbols += piece.symbols[1:-2] + (symbol,)
            words += piece.words[:-1] + ((piece.words[-1][0], (symbol,)),)
        symbols.append(EOS)
        sounds = Phonemized(tuple(symbols), tuple(SYMBOL_TO_ID[symbol] for symbol in symbols), tuple(words),
                            tuple(problem for piece in group for problem in piece.problems))
        parts.append(Part(start, place, sounds))
        start += len(parts[-1].words)
    return parts


def g2p(text, pausal=True, wasl=True):
    return list(phonemize(text, pausal, wasl).symbols[1:-1])


def cut_errors(parts, limit, hard, full):
    words, free = [], set()
    for part in parts:
        for word in part.sounds.words:
            if word in ADDED:
                free.add(len(words) - 1)
            else:
                words.append(word)
    free |= {part.start for part, before in zip(parts[1:], parts) if before.place in ("clause", "word")}
    return [
        [source for source, _ in words] != [source for source, _ in full.words],
        any(word != same and word[1][0] not in PAUSE_SYMBOLS for k, (word, same) in enumerate(zip(words, full.words)) if k not in free),
        any(full.words[part.start][0] != part.words[0][0] for part in parts),
        any(len(part.sounds.symbols) > hard for part in parts),
        any(part.sounds.symbols[-2] != "." or "." in part.sounds.symbols[:-2] for part in parts),
        any(symbol in PAUSE_SYMBOLS - {",", "."} for sounds in (full, *(part.sounds for part in parts)) for symbol in sounds.symbols),
        any(part.forced and len(part.sounds.symbols) > limit and part.place == "word" for part in parts),
    ]


def position_errors(source, parts):
    from .hadith import JOINED as removed
    raw, words, count = source.raw, source.words, collections.Counter()

    def clean(start, end):
        return "".join(unicodedata.normalize("NFKC", raw[start:end]).translate(removed).split())

    def fixed(start, end):
        return [right for low, high, _, right in source.fixed if low < end and start < high]

    durations = [[1 + k % 3 if symbol in ARABIC_PHONES else k % 2 for k, symbol in enumerate(part.sounds.symbols)]
                 for part in parts]
    times, spans, samples = timeline(source, parts, durations, comma=160, stop=405)
    total = round(samples / 24)
    stops = sum(part.place == "mark" and part.mark in STRONG for part in parts[:-1])
    commas = sum(part.place in ("mark", "breath") for part in parts[:-1]) - stops
    errors = [
        unicodedata.normalize("NFKC", source.text) != source.text,
        [time.number for time in times] != list(itertools.accumulate((time.count for time in times[:-1]), initial=0))
        or sum(time.count for time in times) != len(words),
        any((time.start, time.end) != (words[time.number][0], words[time.number + time.count - 1][1]) for time in times),
        any(before.end > after.start or before.end_ms > after.start_ms for before, after in zip(times, times[1:])),
        any(time.start_ms > time.end_ms or time.end_ms > total for time in times),
        samples != sum(map(sum, durations)) * 256 + 24 * (405 * stops + 160 * commas),
        spans[0][0] != 0 or spans[-1][1] != samples or any(end + gap != start for (_, end, gap), (start, _, _) in zip(spans, spans[1:])),
        any(time.start_sample < end + gap and end < time.end_sample for _, end, gap in spans if gap for time in times),
        any((time.start_ms, time.end_ms) != (round(time.start_sample / 24), round(time.end_sample / 24)) for time in times),
    ]
    errors += ["".join(wrong.split()) != clean(start, end) for start, end, wrong, _ in source.fixed]
    count["words that a correction changed, the raw text is the wrong word of the table"] = len(source.fixed)
    groups, previous, spans, said = collections.Counter(), (-1, -1), places(source.text), []
    for index, k, first, last, low, high in links(source, parts):
        sounds = parts[index].sounds
        text, phones = parts[index].words[k]
        start, end = source.span(*spans[parts[index].start + k])
        errors += [
            low > high or low < previous[0] or high < previous[1],
            sounds.symbols[first:last + 1] != phones,
            bool(text) and not fixed(start, end) and clean(start, end) != text,
        ]
        said = said[-3:] + [(skeleton(text), low, high)]
        if [letters for letters, _, _ in said] == ["صلى", "الله", "عليه", "وسلم"]:
            own = [number for _, *numbers in said for number in numbers] == [n for n in range(low - 3, low + 1) for _ in "ab"]
            count["salutation: " + ("own position for each of the four words" if own else "shared position")] += 1
        groups[low] += 1
        previous = low, high
    for part in parts:
        runs = [tuple(run) for sound, run in itertools.groupby(part.sounds.symbols, ARABIC_PHONES.__contains__) if sound]
        errors.append(runs != [phones for _, phones in part.sounds.words if phones[0] not in PAUSE_SYMBOLS])
    for time in times:
        rights = fixed(time.start, time.end)
        change = "a correction" if rights else None
        text = clean(time.start, time.end)
        if time.start_ms == time.end_ms:
            count["no sound: " + (change and "removed by a correction" or "marks only")] += 1
            errors.append(any(right.strip() for right in rights) if rights else any(char in LETTERS for char in text))
        elif time.count > 1:
            count["two or more source words, one item: " + (change or "a mark after a space")] += 1
            errors.append(not rights and any(raw[start] not in MARKS for start, _ in words[time.number + 1:time.number + time.count]))
        elif groups[time.number] > 1:
            count["one source word, two or more sound groups: " + (change or "letter names")] += 1
            errors.append(not any(" " in right for right in rights) if rights else len(FORMULA_WORDS.get((text,), "")) < 2)
        count["damaged"] += "\ufffd" in raw[time.start:time.end]
    count["source words"] = len(words)
    return errors, count


def record(source, durations=None):
    raw, parts, first = source.raw, cut(source.text), {}
    for index, _, _, _, low, high in links(source, parts):
        if low <= high:
            first.setdefault(index, low)
    result = {"text": raw, "rate": 24000,
              "parts": [{"first_word": first.get(index), "place": part.place, "mark": part.mark, "silence_samples": gap}
                        for index, (part, gap) in enumerate(zip(parts, silences(parts)))]}
    if durations is None:
        for item, part in zip(result["parts"], parts):
            item["tokens"] = list(part.sounds.ids)
        result["words"] = [{"number": number, "start": start, "end": end, "word": raw[start:end]}
                           for number, (start, end) in enumerate(source.words)]
    else:
        line = timeline(source, parts, durations)
        for item, (start, end, _) in zip(result["parts"], line.parts):
            item.update(start_sample=start, end_sample=end)
        result.update(samples=line.samples, ms=round(line.samples / 24))
        result["words"] = [{**time._asdict(), "word": raw[time.start:time.end]} for time in line.words]
    return result


def show(args):
    import json
    from .hadith import BOOKS, load, source
    book, number, rest = None, None, args[1:]
    if args[0] in BOOKS:
        if not rest:
            sys.exit(f"FAIL: give the number of the hadith after the book {args[0]}")
        book, number, rest = args[0], rest[0], rest[1:]
        texts = [row["text"] for row in load(book) if str(row["hadithnumber"]) == number]
        if not texts:
            sys.exit(f"FAIL: the book {book} has no hadith with the number {number}")
    else:
        texts = args[:1]
    try:
        durations = json.load(sys.stdin if rest[0] == "-" else open(rest[0], encoding="utf-8")) if rest else None
        result = record(source(texts[0], (book, number)), durations)
    except (OSError, ValueError, TypeError) as error:
        sys.exit(f"FAIL: {error}")
    print(json.dumps({"book": book, "number": number, **result}, ensure_ascii=False))


def main():
    if [arg for arg in sys.argv[1:] if arg != "--write"]:
        return show(sys.argv[1:])
    from .hadith import sources
    counts, first, total, words, unknown = collections.Counter(), {}, 0, 0, 0
    cuts, longest, limit, hard, most = collections.Counter(), 0, 150, 200, 10
    stretches = []
    positions, wrong = collections.Counter(), 0
    for book, number, source in sources():
        text = source.text
        result = phonemize(text)
        total += 1
        parts = cut(text, limit, hard, most=most)
        errors, cases = position_errors(source, parts)
        wrong += any(errors)
        positions += cases
        longest = max([longest] + [len(part.sounds.symbols) for part in parts])
        cuts.update(errors=sum(cut_errors(parts, limit, hard, result)), parts=len(parts), rows=len(parts) > 1,
                    over=sum(len(part.sounds.symbols) > limit for part in parts),
                    short=sum(part.forced and len(part.sounds.symbols) < limit / 5 for part in parts),
                    stops=sum(part.sounds.symbols[-2:] == (".", EOS) for part in parts),
                    inner=sum("." in part.sounds.symbols[:-2] for part in parts),
                    turned=sum(source in STRONG and sound == (",",) for part in parts for source, sound in part.sounds.words),
                    added=sum(word in ADDED for part in parts for word in part.sounds.words),
                    **{place: sum(part.place == place for part in parts) for place in ("clause", "particle", "word", "end")})
        words += sum(phones[0] not in PAUSE_SYMBOLS for _, phones in result.words)
        for part in parts:
            stretches += [len(list(run)) for word, run in itertools.groupby(part.sounds.words, lambda w: w[1][0] not in PAUSE_SYMBOLS) if word]
        unknown += UNK in result.symbols
        for word, problem in result.problems:
            counts[problem, word] += 1
            first.setdefault((problem, word), f"{book} {number}")
    lines = ["problem\tword\tsounds\tcount\tfirst row"]
    for (problem, word), count in sorted(counts.items(), key=lambda item: (item[0][0], -item[1], item[0][1])):
        sounds = " ".join(convert(word).stem + convert(word).ending).replace(ALLAH_LAM, "ɫ")
        lines.append(f"{problem}\t{word}\t{sounds}\t{count}\t{first[problem, word]}")
    if "--write" in sys.argv:
        REVIEW.write_text("\n".join(lines) + "\n", encoding="utf-8")
    reviewed = set(REVIEW.read_text(encoding="utf-8").splitlines()) if REVIEW.exists() else set()
    print(f"rows {total}, words {words}, rows with an unknown symbol {unknown}")
    for problem in sorted({problem for problem, _ in counts}):
        kind = [count for (name, _), count in counts.items() if name == problem]
        print(f"{problem}: {len(kind)} words, {sum(kind)} times")
    forced = cuts["clause"] + cuts["particle"] + cuts["word"]
    stretches.sort()
    print(f"commas added in a stretch of more than {most} words: {cuts['added'] - cuts['end'] - cuts['clause'] - cuts['word']}; words between two pauses: "
          + ", ".join(f"{name} {stretches[int(len(stretches) * share)]}" for name, share in (("median", .5), ("90%", .9), ("99%", .99)))
          + f", longest {stretches[-1]}")
    print(f"limit {limit}, hard limit {hard}: {cuts['parts']} parts, {cuts['rows']} rows with more than one part, "
          f"{forced} cuts by the limit, {cuts['clause']} of them at a clause start, {cuts['particle']} at an added comma before a particle, "
          f"{cuts['over']} parts longer than {limit}, longest part {longest}, "
          f"{cuts['short']} parts shorter than {limit // 5} that end at a cut by the limit, "
          f"{cuts['end']} full stops added at the end, errors {cuts['errors']}")
    print(f"parts that end with . {EOS}: {cuts['stops']} of {cuts['parts']}, parts with a full stop inside {cuts['inner']}, "
          f"full stops of the source that are a comma inside a part {cuts['turned']}")
    if cuts["errors"]:
        sys.exit(f"FAIL: {cuts['errors']} lists of parts do not agree with the full text or the limits")
    print(f"source words {positions.pop('source words')}, each one has one position and one time on the joined audio "
          f"with the silence between the parts; rows with a position error {wrong}")
    for case, number in sorted(positions.items()):
        print(f"  {case}: {number}")
    if wrong:
        sys.exit(f"FAIL: {wrong} rows with a position error")
    new = [line for line in lines if line not in reviewed]
    if unknown or new:
        sys.exit(f"FAIL: {unknown} rows with an unknown symbol, {len(new)} words that are not in {REVIEW.name}\n"
                 + "\n".join(new[:20]))
    print(f"PASS: no unknown symbol, each word with a problem is in {REVIEW.name}, the parts agree with the full text, "
          "each source word has one position")


if __name__ == "__main__":
    main()
