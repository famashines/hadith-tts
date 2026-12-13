import bisect
import functools
import hashlib
import json
import os
import re
import sys
import unicodedata
import urllib.request
from pathlib import Path
from typing import NamedTuple

COMMIT = "df57907be35291c91ad6a6691180e22ca9920784"
URL = "https://cdn.jsdelivr.net/gh/fawazahmed0/hadith-api@{commit}/editions/ara-{book}.min.json"
CORRECTIONS = Path(__file__).with_name("corrections.tsv")
WORD = re.compile("[\u0621-\u063a\u0641-\u0652\u0670\u06e5\ufffd]+")
JOINED = str.maketrans("", "", "\u0640\u200e\u200f")
REMOVED = re.compile("[\u0640\u200e\u200f]")
SOURCE_WORD = re.compile("\u0640*[\u0621-\u063a\u0641-\u0652\u06e5\ufffd][\u0621-\u0652\u06e5\ufffd]*"
                         "(?:[\u200e\u200f]+[\u0621-\u0652\u06e5\ufffd]+)*")
DATA = Path(os.environ.get("HADITH_TTS_DATA") or Path(__file__).resolve().parent.parent / "data" / "hadith")


class Pin(NamedTuple):
    sha256: str
    size: int
    rows: int
    empty: int


BOOKS = {
    "bukhari": Pin("f887d8724f75fb6e1d5d29342a173af5346ad9b933173c85e6e3cb570063ea33", 9409647, 7589, 9),
    "muslim": Pin("2cb296f3455ff8a3da9f6a0ca3de75da675788b2fb446ad316df297838e48217", 8329204, 7563, 203),
    "abudawud": Pin("30dd3792ea65abe7fd0be8d568809d4eac04e38cbbd588b9c6055218fe43675f", 6623115, 5274, 2),
    "tirmidhi": Pin("22b7ffbbca9beb5d4f108cc0389a3cd16917876b3ceb32993c46e1554afd871b", 6583667, 3998, 74),
    "nasai": Pin("18294d8da9ec9a735719f26709858ac30657c1122f6a39d179f128bfc59ecb80", 6447219, 5765, 86),
    "ibnmajah": Pin("495fcccdea5f2d157794d2b1bd1eaa0e0a5ff5aeb6be2d7817de8f25e3b3349c", 4971752, 4343, 5),
}


def path(book):
    return DATA / f"ara-{book}.min.json"


def load(book):
    if not path(book).exists():
        sys.exit(f"FAIL: {path(book)} is missing. Run: python3 -m hadith_tts.hadith")
    data = path(book).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != BOOKS[book].sha256:
        sys.exit(f"FAIL: {path(book)} has SHA-256 {digest}, the pin is {BOOKS[book].sha256}")
    return json.loads(data)["hadiths"]


def corrections():
    table = {}
    for line in unicodedata.normalize("NFKC", CORRECTIONS.read_text(encoding="utf-8")).splitlines():
        book, number, wrong, right = (line.split("\t") + [""])[:4]
        table.setdefault((book, number), {})[wrong] = right
    return table


def replace(text, edits):
    out, table, at, size = [], [], 0, 0
    for start, end, new in edits:
        out += [text[at:start], new]
        size += start - at
        table.append((size, size + len(new), start, end))
        size, at = size + len(new), end
    out.append(text[at:])
    return "".join(out), table


def before(table, start, end):
    def point(x, last):
        k = bisect.bisect_right(table, x, key=lambda row: row[0]) - 1
        if k < 0:
            return x
        _, out_end, in_start, in_end = table[k]
        if x >= out_end:
            return x + in_end - out_end
        return in_end - 1 if last else in_start

    return point(start, False), point(end - 1, True) + 1


class Source:
    def __init__(self, raw, text, removed):
        self.raw, self.text, self.fixed = raw, text, []
        self._removed, self._steps = removed, []

    @functools.cached_property
    def words(self):
        return tuple(match.span() for match in SOURCE_WORD.finditer(self.raw))

    def edit(self, edits):
        if edits:
            self.fixed += [(*self.span(start, end), self.text[start:end], new) for start, end, new in edits]
            self.text, step = replace(self.text, edits)
            self._steps.append(step)

    def span(self, start, end):
        for table in reversed(self._steps):
            start, end = before(table, start, end)
        return start + bisect.bisect_right(self._removed, start), end + bisect.bisect_right(self._removed, end - 1)

    def numbers(self, start, end):
        start, end = self.span(start, end)
        first = bisect.bisect_right(self.words, start, key=lambda word: word[1])
        return first, bisect.bisect_left(self.words, end, key=lambda word: word[0]) - 1


def source(raw, row=None, table=None, used=None):
    table = corrections() if table is None else table
    local, common = table.get(row, {}), table.get(("*", "*"), {})
    norm = unicodedata.normalize("NFKC", raw)
    found = Source(raw, norm.translate(JOINED), [match.start() - k for k, match in enumerate(REMOVED.finditer(norm))])
    for wrong, right in local.items():
        if " " in wrong and wrong in found.text:
            edits, at = [], found.text.find(wrong)
            while at >= 0:
                edits.append((at, at + len(wrong), right))
                at = found.text.find(wrong, at + len(wrong))
            found.edit(edits)
            if used is not None:
                used.add((*row, wrong))
    edits = []
    for match in WORD.finditer(found.text):
        for key, fixes in ((row, local), (("*", "*"), common)):
            if match[0] in fixes:
                if used is not None:
                    used.add((*key, match[0]))
                edits.append((match.start(), match.end(), fixes[match[0]]))
                break
    found.edit(edits)
    return found


def sources(used=None):
    table = corrections()
    for book in BOOKS:
        for hadith in load(book):
            if hadith["text"].strip():
                yield book, hadith["hadithnumber"], source(hadith["text"], (book, str(hadith["hadithnumber"])), table, used)


def rows(used=None):
    for book, number, found in sources(used):
        yield book, number, found.text


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    total = empty = 0
    print(f"{'book':9} {'rows':>6} {'empty':>6} {'with text':>9}  sha256")
    for book, pin in BOOKS.items():
        if not path(book).exists():
            with urllib.request.urlopen(URL.format(commit=COMMIT, book=book), timeout=300) as response:
                path(book).write_bytes(response.read())
        hadiths = load(book)
        blank = sum(1 for hadith in hadiths if not hadith["text"].strip())
        numbers = {hadith["hadithnumber"] for hadith in hadiths}
        if (len(hadiths), blank, len(numbers)) != (pin.rows, pin.empty, pin.rows):
            sys.exit(f"FAIL: {book} has {len(hadiths)} rows, {blank} empty, {len(numbers)} numbers")
        total, empty = total + pin.rows, empty + pin.empty
        print(f"{book:9} {pin.rows:6} {pin.empty:6} {pin.rows - pin.empty:9}  {pin.sha256}")
    print(f"{'total':9} {total:6} {empty:6} {total - empty:9}")
    used = set()
    for _ in rows(used):
        pass
    unused = {(*key, wrong) for key, fixes in corrections().items() for wrong in fixes} - used
    if unused:
        sys.exit(f"FAIL: {len(unused)} corrections match no word: {sorted(unused)}")
    print(f"corrections {len(used)}, each one matches a word")
    print("PASS: six books, hashes and row counts agree with the pins")


if __name__ == "__main__":
    main()
