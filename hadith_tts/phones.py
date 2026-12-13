import collections
import json
import sys
import unicodedata
from typing import NamedTuple

PAD, BOS, EOS, SP, UNK = "<pad>", "<bos>", "<eos>", "<sp>", "<unk>"

ENGLISH = (
    PAD, BOS, EOS, SP, UNK,
    ",", ".", "?", "!", ";", ":", '"', "'", "(", ")", "—", "…",
    "p", "b", "t", "d", "k", "ɡ", "f", "v", "θ", "ð", "s", "z", "ʃ", "ʒ", "h",
    "m", "n", "ŋ", "l", "ɹ", "j", "w", "tʃ", "dʒ", "ɾ", "ʔ",
    "ə", "ɐ", "ɚ", "ᵻ", "ɪ", "i", "iː", "ɛ", "æ", "ʌ", "ɑː", "ɔ", "ɔː", "ʊ", "uː", "ɜː",
    "eɪ", "aɪ", "ɔɪ", "oʊ", "aʊ", "iə", "oː",
    "ɑːɹ", "ɔːɹ", "oːɹ", "ɪɹ", "ɛɹ", "ʊɹ", "aɪɚ", "aɪə", "əl", "n̩",
)


class Phone(NamedTuple):
    symbol: str
    kind: str
    voiceless: bool
    aligner: tuple
    sound: str


ARABIC_FROM_ENGLISH = (
    Phone("ʔ", "consonant", True, ("ʔ",), "hamza"),
    Phone("b", "consonant", False, ("b",), "ba"),
    Phone("t", "consonant", True, ("t",), "ta"),
    Phone("θ", "consonant", True, ("θ",), "tha"),
    Phone("dʒ", "consonant", False, ("dʒ",), "jim"),
    Phone("d", "consonant", False, ("d",), "dal"),
    Phone("ð", "consonant", False, ("ð",), "dhal"),
    Phone("z", "consonant", False, ("z",), "zay"),
    Phone("s", "consonant", True, ("s",), "sin"),
    Phone("ʃ", "consonant", True, ("ʃ",), "shin"),
    Phone("f", "consonant", True, ("f",), "fa"),
    Phone("k", "consonant", True, ("k",), "kaf"),
    Phone("l", "consonant", False, ("l",), "lam"),
    Phone("m", "consonant", False, ("m",), "mim"),
    Phone("n", "consonant", False, ("n",), "nun"),
    Phone("h", "consonant", True, ("h",), "ha"),
    Phone("w", "consonant", False, ("w",), "waw"),
    Phone("j", "consonant", False, ("j",), "ya"),
    Phone("i", "vowel", False, ("i",), "kasra"),
    Phone("iː", "vowel", False, ("iː", "i"), "long kasra"),
    Phone("uː", "vowel", False, ("uː",), "long damma"),
)

ARABIC_NEW = (
    Phone("r", "consonant", False, ("r", "ɹ"), "ra"),
    Phone("q", "consonant", True, ("q",), "qaf"),
    Phone("x", "consonant", True, ("χ", "x"), "kha"),
    Phone("ɣ", "consonant", False, ("ɣ", "q"), "ghayn"),
    Phone("ħ", "consonant", True, ("ħ",), "hah, pharyngeal"),
    Phone("ʕ", "consonant", False, ("ʕ", "ʔ"), "ayn, pharyngeal"),
    Phone("sˤ", "consonant", True, ("s",), "sad, emphatic"),
    Phone("dˤ", "consonant", False, ("ð",), "dad, emphatic"),
    Phone("tˤ", "consonant", True, ("t", "t̪"), "tah, emphatic"),
    Phone("ðˤ", "consonant", False, ("ð", "v"), "zah, emphatic"),
    Phone("ɫ", "consonant", False, ("l",), "heavy lam of the name Allah"),
    Phone("a", "vowel", False, ("a",), "fatha"),
    Phone("aː", "vowel", False, ("aː",), "long fatha"),
    Phone("u", "vowel", False, ("u",), "damma"),
)

ARABIC = ARABIC_FROM_ENGLISH + ARABIC_NEW
SYMBOLS = ENGLISH + tuple(p.symbol for p in ARABIC_NEW)
SYMBOL_TO_ID = {symbol: index for index, symbol in enumerate(SYMBOLS)}
ARABIC_PHONES = frozenset(p.symbol for p in ARABIC)

FATHATAN, DAMMATAN, KASRATAN = "ً", "ٌ", "ٍ"
FATHA, DAMMA, KASRA = "َ", "ُ", "ِ"
SHADDA, SUKUN, DAGGER_ALEF = "ّ", "ْ", "ٰ"

MARKS = {
    FATHA: ("a",),
    DAMMA: ("u",),
    KASRA: ("i",),
    FATHATAN: ("a", "n"),
    DAMMATAN: ("u", "n"),
    KASRATAN: ("i", "n"),
    DAGGER_ALEF: ("aː",),
    SUKUN: (),
    SHADDA: (),
}

LETTERS = {
    "ء": ("ʔ",),
    "أ": ("ʔ",),
    "إ": ("ʔ",),
    "ؤ": ("ʔ",),
    "ئ": ("ʔ",),
    "آ": ("ʔ", "aː"),
    "ا": ("aː", "ʔ"),
    "ب": ("b",),
    "ت": ("t",),
    "ة": ("t", "h"),
    "ث": ("θ",),
    "ج": ("dʒ",),
    "ح": ("ħ",),
    "خ": ("x",),
    "د": ("d",),
    "ذ": ("ð",),
    "ر": ("r",),
    "ز": ("z",),
    "س": ("s",),
    "ش": ("ʃ",),
    "ص": ("sˤ",),
    "ض": ("dˤ",),
    "ط": ("tˤ",),
    "ظ": ("ðˤ",),
    "ع": ("ʕ",),
    "غ": ("ɣ",),
    "ف": ("f",),
    "ق": ("q",),
    "ك": ("k",),
    "ل": ("l", "ɫ"),
    "م": ("m",),
    "ن": ("n",),
    "ه": ("h",),
    "و": ("w", "uː"),
    "ي": ("j", "iː"),
    "ى": ("aː", "iː", "j"),
    "ۥ": ("uː",),
}

PAUSES = {
    "،": ",", ",": ",", "-": ",", "–": ",", "*": ",",
    ".": ".",
    "؟": "?", "?": "?",
    "!": "!",
    "؛": ";", ";": ";",
    ":": ":",
}

SPACES = frozenset(" \t")
DROPPED = frozenset("ـ‎‏\"«»(){}[]0123456789\\$_v￼")
DAMAGED = "�"


def char_class(char):
    return ("letter" if char in LETTERS else "mark" if char in MARKS else "pause" if char in PAUSES
            else "space" if char in SPACES else "dropped" if char in DROPPED
            else "damaged" if char == DAMAGED else None)


def check(paths):
    assert len(ENGLISH) == 76 and len(set(SYMBOLS)) == len(SYMBOLS)
    assert all(p.symbol in ENGLISH for p in ARABIC_FROM_ENGLISH)
    sounds = [s for group in (*LETTERS.values(), *MARKS.values()) for s in group]
    assert set(sounds) == ARABIC_PHONES, set(sounds) ^ ARABIC_PHONES
    assert all(pause in ENGLISH for pause in PAUSES.values())
    counts = collections.Counter()
    for path in paths:
        with open(path, encoding="utf-8") as file:
            for hadith in json.load(file)["hadiths"]:
                counts.update(hadith["text"])
    classes, unmapped = collections.Counter(), []
    for char, count in counts.items():
        name = char_class(char)
        if name is None:
            unmapped.append(f"U+{ord(char):04X} {unicodedata.name(char, '?')} {count}")
        classes[name] += count
    for name in ("letter", "mark", "pause", "space", "dropped", "damaged"):
        kinds = sum(1 for char in counts if char_class(char) == name)
        print(f"{name:8} {kinds:3} code points {classes[name]:9} characters")
    print(f"symbols  {len(SYMBOLS)} = {len(ENGLISH)} English + {len(ARABIC_NEW)} Arabic")
    if unmapped or not counts:
        sys.exit("FAIL: no text\n" if not counts else "FAIL: no class for\n" + "\n".join(unmapped))
    print("PASS: each letter and each mark maps to a sound")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python3 -m hadith_tts.phones data/hadith/*.min.json")
    check(sys.argv[1:])
