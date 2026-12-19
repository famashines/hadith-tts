import functools
import re
import unicodedata

VOWEL = {"َ": "a", "ُ": "u", "ِ": "i"}
NUNATION = {"ً": "a", "ٌ": "u", "ٍ": "i"}
SHADDA, SUKUN, DAGGER = "ّ", "ْ", "ٰ"
MARKS = frozenset((*VOWEL, *NUNATION, SHADDA, SUKUN, DAGGER))
LENGTHEN = {"a": "aː", "i": "iː", "u": "uː"}
SHORTEN = {long: short for short, long in LENGTHEN.items()}
CONSONANT = dict(zip("ءأإؤئبتثجحخدذرزسشصضطظعغفقكلمنهوي", (
    "ʔ", "ʔ", "ʔ", "ʔ", "ʔ", "b", "t", "θ", "dʒ", "ħ", "x", "d", "ð", "r", "z", "s", "ʃ", "sˤ", "dˤ", "tˤ", "ðˤ", "ʕ", "ɣ", "f", "q", "k", "l", "m", "n", "h", "w", "j")))
OPEN = "*"
SUN = frozenset("تثدذرزسشصضطظلن")
ASSIMILATED = frozenset("تطدذثظصض")
CLITICS = re.compile("أ?[وف]{0,2}[بلك]?(?:ال|(?<=ل)ل)?")
WASL_I = re.compile("(?:ابن|اسم|اثن|امر[أؤئ])")
SUFFIX = "(?:ه|ها|هم|هما|هن|ك|كم|كما|كن|ي|نا)?"
HIDDEN = tuple((re.compile(pattern), letter) for pattern, letter in (
    ("(?:هذا|هذه|هذى|هذي|هذان|هذين|هؤلاء|هكذا|ههنا)", "ه"), ("ذلك(?:م|ما|ن)?", "ذ"), (f"لكن(?:ما|ا|ن?{SUFFIX})", "ل"),
    (f"(?:ال)?إله(?:ا|ة|ان|ين|{SUFFIX})", "ل"), ("(?:ال|ل)?رحمن", "م"), ("(?:ال|ل)?سموات", "م"), ("أولئك(?:م)?", "ل")))
ALLAH = re.compile("(?P<before>[أآوفبتك]*)(?:ال|ل|(?<=آ)ل)ل(?P<rest>ه|هم)")
LONG_W = re.compile("(?:[وفبلك]*)(?:داود|طاوس|الطاوس|راوس|هاون)")


class Unreadable(ValueError):
    pass


def units(word):
    found = []
    for char in unicodedata.normalize("NFKC", word).replace("ـ", "").replace("ٱ", "ا"):
        if char in MARKS:
            if not found:
                raise Unreadable("a mark with no letter")
            found[-1][1].add(char)
        elif char == "ۥ":
            found.append(["و", set()])
        elif char in CONSONANT or char in "آاةى":
            found.append([char, set()])
        else:
            raise Unreadable(f"the character U+{ord(char):04X}")
    return found


def bare(word):
    return "".join(char for char in unicodedata.normalize("NFKC", word) if char not in MARKS and char != "ـ")


def vowel_of(marks):
    short = [VOWEL[mark] for mark in marks if mark in VOWEL]
    nunated = [NUNATION[mark] for mark in marks if mark in NUNATION]
    if len(short) + len(nunated) > 1:
        raise Unreadable("two vowels on one letter")
    return (short or [None])[0], (nunated or [None])[0]


def hidden(us, skeleton):
    for size in range(min(4, len(skeleton))):
        if all(char in "وفبلكأ" for char in skeleton[:size]):
            for pattern, letter in HIDDEN:
                if pattern.fullmatch(skeleton, size) and not (letter == "ل" and skeleton[size:size + 3] == "لكن" and "\u0650" not in us[size + 1][1]):
                    return size + (skeleton[size:].rindex(letter) if skeleton.startswith(("ال", "أو"), size) else skeleton[size:].index(letter))
    return None


def wasl_vowel(us, skeleton):
    if WASL_I.match(skeleton):
        return ("i",)
    root_lam = len(us) > 2 and SUKUN in us[1][1] and us[2][0] in SUN and SHADDA not in us[2][1]
    if skeleton.startswith("ال") and not root_lam:
        return ("a",)
    third = next((vowel for vowel, _ in (vowel_of(marks) for _, marks in us[2:3])), None)
    if SHADDA in us[1][1]:
        return ("u",) if vowel_of(us[1][1])[0] == "u" else ("i",)
    return ("u", "i") if third == "u" and skeleton[-1:] in ("وا", "ا") else ("u",) if third == "u" else ("i",)


def moved(us):
    for k in range(1, len(us)):
        (letter, marks), (before, own) = us[k], us[k - 1]
        if letter == "ا" and before == "ل" and k > 1 and us[k - 2][0] == "ا" and "\u0650" in marks:
            continue
        if letter in "اى" and marks and before not in "اآ" and not (letter == "ى" and (SHADDA in marks or marks & set(VOWEL) or any(mark in VOWEL for mark in own) and SUKUN in marks)):
            if not any(mark in VOWEL or mark in NUNATION or mark == SUKUN for mark in own):
                own |= marks - {DAGGER}
                marks -= own
            elif marks & set(NUNATION) and len(own & set(VOWEL)) == 1:
                own -= set(VOWEL)
                own |= marks
                marks.clear()
            elif marks == own & marks:
                marks.clear()
    return us


class Word:
    def __init__(self, text):
        us, skeleton = units(text), bare(text).replace("ٱ", "ا")
        self.text, self.notes = text, []
        self.onset, self.sounds, self.case, self.kind = (), [], None, "plain"
        name = ALLAH.fullmatch(skeleton)
        if name:
            return self.name_of_god(us, name)
        us, sound = moved(us), self.sounds
        if SUKUN in us[0][1] and len(us) > 1:
            self.onset = ("i",)
            self.notes.append("starts with two consonants")
        long_at = hidden(us, skeleton)
        silent_waw = re.fullmatch("[وفبلك]*أول(?:ئك|ئكم|و|وا|ي|ى|ات)", skeleton)
        silent_waw = silent_waw and "\u064f" in us[skeleton.index("أو")][1]
        amr = re.fullmatch("[وفبلك]*عمرو", skeleton) and not us[-1][1] - {SUKUN} and SUKUN not in us[-2][1]
        wide = LONG_W.fullmatch(skeleton)
        last = len(us) - 1
        for k, (letter, marks) in enumerate(us):
            vowel, nunated = vowel_of(marks)
            before, after = us[k - 1] if k else None, us[k + 1] if k < last else None
            closed = after and (SUKUN in after[1] or SHADDA in after[1])
            if letter == "آ":
                sound += ["ʔ", "aː"]
            elif letter == "ا":
                self.alef(us, k, skeleton, vowel, closed)
            elif letter == "ى" and not marks - {DAGGER}:
                if sound and sound[-1] == "i":
                    sound[-1] = "iː"
                elif sound and sound[-1] == "a":
                    sound[-1] = "aː"
                elif not (before and before[1] & set(NUNATION)):
                    raise Unreadable("alef maqsura with no vowel before it")
            elif amr and k == last:
                self.notes.append("silent waw")
            elif silent_waw and letter == "و" and k == skeleton.index("أو") + 1 and not marks:
                self.notes.append("silent waw")
            elif letter in "وي" and not vowel and not nunated and SHADDA not in marks and DAGGER not in marks and sound and sound[-1] == {"و": "u", "ي": "i"}[letter] and not (after and after[0] == "ا" and k + 1 < last and not after[1]):
                sound[-1] = LENGTHEN[sound[-1]]
            elif letter == "ة":
                if k != last:
                    raise Unreadable("ta marbuta inside a word")
                self.kind, self.case = "ta", (vowel or "", nunated)
                return
            else:
                base = "j" if letter == "ى" else CONSONANT[letter]
                article = letter == "ل" and not vowel and SUKUN not in marks and SHADDA not in marks and before and (before[0] in "اآ" or before[0] == "ل" and k <= 3) and after and SHADDA in after[1] and after[0] in SUN
                if article:
                    self.notes.append("sun letter")
                    continue
                sound += [base] * (2 if SHADDA in marks else 1)
                if letter == "ل" and after and after[0] in "أإآؤئ" and not vowel and SUKUN not in marks and SHADDA not in marks and not (before and before[0] == "ا"):
                    self.notes.append("lam before hamza with no mark")
                    sound.append(OPEN)
                    continue
                if nunated:
                    if k != last and not (k == last - 1 and us[last][0] in "اىو" and not us[last][1] - {SUKUN}):
                        raise Unreadable("tanwin inside a word")
                    self.kind, self.case = "nunated", nunated
                    return
                if DAGGER in marks or k == long_at and vowel in ("a", None) and not (after and after[0] == "ا" and not after[1]):
                    sound.append("aː")
                elif wide and letter == "و" and vowel == "u":
                    sound.append("uː")
                elif vowel and k and (k == last or amr and k == last - 1):
                    self.kind, self.case = "vowel", vowel
                elif vowel:
                    sound.append(vowel)
                elif letter == "إ":
                    sound.append("i")
                elif k < last and SUKUN not in marks and not (letter in "وي" and sound[-2:-1] == ["a"]) and not (letter == "ل" and before and before[0] == "ا") and not (after and after[0] == "ا" and not after[1]):
                    self.notes.append("no vowel mark")

    def name_of_god(self, us, match):
        text = match["before"]
        for k, char in enumerate(text):
            self.sounds += [CONSONANT.get(char, "ʔ"), vowel_of(us[k][1])[0] or "a"]
        lams = [k for k, (letter, _) in enumerate(us) if letter == "ل"]
        if text == "آ":
            self.sounds[:] = ["ʔ", "aː"]
        elif us[len(text)][0] == "ا" and not text:
            self.onset = ("a",)
        elif us[len(text)][0] == "ل":
            self.sounds += ["l", vowel_of(us[lams[0]][1])[0] or "i"] if not text or text[-1] not in "ل" else []
        self.sounds += ["L", "L", "aː", "h"]
        if match["rest"] == "هم":
            self.sounds += ["u", "m", "m"]
        vowel = vowel_of(us[-1][1])[0]
        if vowel:
            self.kind, self.case = "vowel", vowel

    def alef(self, us, k, skeleton, vowel, closed):
        sound, last = self.sounds, len(us) - 1
        after = us[k + 1] if k < last else None
        if k == 0:
            if vowel is None and after and (closed or after[0] == "ل") or vowel and closed:
                self.onset = (vowel,) if vowel else wasl_vowel(us, skeleton)
            else:
                sound += ["ʔ", vowel or "a"]
                self.notes.append("alef with no hamza")
            return
        before = us[k - 1]
        if before[0] == "و" and k == last and len(sound) and sound[-1] in ("uː", "w"):
            return
        if before[1] & set(NUNATION):
            return
        prefix = skeleton[:k]
        clitic = bool(CLITICS.fullmatch(prefix))
        eighth = k + 2 <= last and after[0] in ASSIMILATED and SHADDA in after[1] and us[k + 2][0] != "ة" and not after[1] & set(NUNATION)
        wasl = clitic and k + 2 <= last and not vowel and (SUKUN in after[1] or after[0] == "ل" and not after[1] or eighth)
        if vowel and clitic and closed:
            wasl = True
        if clitic and after and after[0] == "ل" and SHADDA in after[1] and k + 2 <= last and us[k + 2][0] in "ذتي":
            wasl = True
        if wasl:
            self.notes.append("joined wasl")
            if sound and sound[-1] not in SHORTEN and not before[1]:
                sound.append("i" if before[0] in "بل" else "a")
            return
        if after and SUKUN in after[1]:
            self.notes.append("long vowel before a closed consonant")
        if sound and sound[-1] == "a":
            sound[-1] = "aː"
        elif sound and sound[-1] in ("i", "u"):
            self.notes.append("silent alef")
        elif sound and sound[-1] not in LENGTHEN.values():
            sound.append("aː")
            self.notes.append("alef with no vowel before it")

    def ending(self, stop):
        if self.kind == "ta":
            vowel, nunated = self.case
            connected = ["t", *([nunated, "n"] if nunated else [vowel] if vowel else [])]
            return ["h"] if stop or connected == ["t"] else connected
        if self.kind == "nunated":
            return (["aː"] if self.case == "a" else []) if stop else [self.case, "n"]
        if self.kind == "vowel":
            return [] if stop else [self.case]
        return []


@functools.lru_cache(maxsize=None)
def word(text):
    return Word(text)


def helping(sounds, text, article):
    skeleton = bare(text)
    if skeleton in ("من", "ومن", "فمن") and sounds[-2:] == ["i", "n"]:
        return ("a", "i") if article else ("i",)
    if re.search("(?:هم|كم|تم)$", skeleton) and sounds[-2:-1] in (["u"], ["i"]):
        return ("u", "i") if sounds[-2] == "u" else ("u", "i")
    if skeleton in ("مذ", "منذ"):
        return ("u", "i")
    if sounds[-2:] == ["a", "w"]:
        return ("u", "i")
    return ("i",)


def heavy(sounds, previous):
    found = []
    for k, sound in enumerate(sounds):
        if sound == "L":
            vowel = next((other for other in reversed([*previous, *sounds[:k]]) if other in SHORTEN or other in LENGTHEN), None)
            sound = "l" if vowel in ("i", "iː") else "ɫ"
        found.append(sound)
    return found


def opened(form):
    if OPEN not in form:
        return [form]
    at = form.index(OPEN)
    return [choice for vowel in (["i"], ["a"], []) for choice in opened([*form[:at], *vowel, *form[at + 1:]])]


def read(texts, stops):
    words, result = [word(text) for text in texts], []
    start = True
    previous = []
    for k, (found, stop) in enumerate(zip(words, stops, strict=True)):
        last = k == len(words) - 1
        body = [*found.sounds, *found.ending(stop or last)]
        onsets = [["ʔ", vowel] for vowel in found.onset] if start and found.onset else [[]]
        forms = [[*onset, *body] for onset in onsets]
        if found.text and bare(found.text) in ("أنا", "وأنا", "فأنا") and not (stop or last):
            forms = [[*form[:-1], "a"] if form[-1] == "aː" else form for form in forms] + forms
        if not (stop or last) and words[k + 1].onset:
            joined = []
            for form in forms:
                if form[-1] in SHORTEN:
                    joined.append([*form[:-1], SHORTEN[form[-1]]])
                elif form[-1] not in LENGTHEN:
                    joined += [[*form, vowel] for vowel in helping(form, found.text, words[k + 1].onset == ("a",))]
                else:
                    joined.append(form)
            forms = joined
        forms = [choice for form in forms for choice in opened(form)]
        forms = [heavy(form, previous) for form in forms]
        result.append(forms)
        previous, start = [] if stop else forms[0], stop
    return result


def optional(form, stop, following):
    found = []
    if stop:
        if form[-2:] in (["j", "j"], ["w", "w"]) and form[-3:-2] in (["i"], ["u"]):
            found.append(("glide pair as a long vowel at a stop", [*form[:-3], LENGTHEN[form[-3]]]))
        if len(form) > 2 and form[-1] == form[-2]:
            found.append(("doubled last consonant said one time at a stop", form[:-1]))
        if form[-1:] == ["aː"]:
            found.append(("short a for long a at a stop", [*form[:-1], "a"]))
    elif following:
        if form[-2:] in (["h", "u"], ["h", "i"]) and form[-3:-2] and form[-3] in LENGTHEN:
            found.append(("long pronoun vowel", [*form[:-1], LENGTHEN[form[-1]]]))
        if form[-1] == "n" and following[0] in ("r", "l", "m", "w", "j"):
            found.append(("assimilated n", [*form[:-1], following[0]]))
        if form[-1] == "n" and following[0] == "b":
            found.append(("n as m before b", [*form[:-1], "m"]))
    return found


def syllables(sounds):
    vowels = [k for k, sound in enumerate(sounds) if sound in LENGTHEN or sound in SHORTEN]
    if not vowels:
        return [list(sounds)]
    starts = [0] + [k - 1 if k - 1 > before else k for before, k in zip(vowels, vowels[1:])]
    return [list(sounds[a:b]) for a, b in zip(starts, [*starts[1:], len(sounds)])]


def weight(syllable):
    nucleus = next((k for k, sound in enumerate(syllable) if sound in LENGTHEN or sound in SHORTEN), None)
    if nucleus is None:
        return 0
    size = (2 if syllable[nucleus] in SHORTEN else 1) + len(syllable) - nucleus - 1
    return min(size, 3)


def stress(sounds):
    sizes = [weight(syllable) for syllable in syllables(sounds)]
    if len(sizes) == 1 or sizes[-1] == 3:
        return len(sizes) - 1
    if sizes[-2] >= 2 or len(sizes) == 2:
        return len(sizes) - 2
    return len(sizes) - 3


def stress_any_distance(sounds):
    sizes = [weight(syllable) for syllable in syllables(sounds)]
    if len(sizes) == 1 or sizes[-1] == 3:
        return len(sizes) - 1
    return next((k for k in range(len(sizes) - 2, -1, -1) if sizes[k] >= 2), 0)
