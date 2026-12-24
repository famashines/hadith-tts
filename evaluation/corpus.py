import ast
import bisect
import collections
import csv
import difflib
import functools
import hashlib
import itertools
import json
import math
import random
import re
import subprocess
from pathlib import Path

from evaluation import phonetics
from evaluation.differential import compare, phrases
from evaluation.qaala import CACHE, HOME
from hadith_tts import frontend, hadith
from hadith_tts.phones import MARKS as MARK_NAMES

VERSION, SEED = 1, 2026
MARKS = frozenset(MARK_NAMES)
ROOT = Path(__file__).resolve().parent.parent
FOLDER = HOME / "corpus"
MANIFEST = FOLDER / "manifest.jsonl"
SOURCES = HOME / "sources"
OPEN_DATA = ("https://github.com/mhashim6/Open-Hadith-Data", "1515f6cb", "ODbL 1.0, contents DbCL 1.0")
LK = ("https://github.com/ShathaTm/LK-Hadith-Corpus", "c45fa64a", "no licence in the repository: local checks only")
OPEN_FILES = {"bukhari": "sahih_al-bukhari", "muslim": "sahih_muslim", "abudawud": "sunan_abu-dawud", "tirmidhi": "sunan_al-tirmidhi",
              "nasai": "sunan_al-nasai", "ibnmajah": "sunan_ibn-maja"}
SIZES = {"smoke": 40, "development": 300, "regression": 1000, "final": 1000, "long": 100}
LENGTHS = {"smoke": (8, 60), "development": (8, 90), "regression": (8, 90), "final": (8, 90), "long": (120, 400)}
GRAM, RARE, SHARED = 5, 40, 0.5
LEAK_GRAM = 6
COMMENT = re.compile("(?:^| )(?:[وف]?قال أبو (?:عيسى|داود|عبد الرحمن|عبد الله)|هذا حديث (?:حسن|صحيح|غريب))")
PASSED = re.compile("[وف]?(?:حدثنا|حدثني|أخبرنا|أخبرني|أنبأنا|سمعت|عن|قال|حدثناه|حدثه|أنه|أن|بن|ابن|أبي|أبو)")
CARRIER = "قَالَ {} أَمْسِ."
CONTRASTS = (
    ("s and sˤ", "سَيْفٌ", "صَيْفٌ"), ("s and sˤ", "سَارَ", "صَارَ"), ("s and sˤ", "نَسْرٌ", "نَصْرٌ"), ("s and sˤ", "سُورَةٌ", "صُورَةٌ"), ("s and sˤ", "عَسِيرٌ", "عَصِيرٌ"),
    ("t and tˤ", "تِينٌ", "طِينٌ"), ("t and tˤ", "تَابَ", "طَابَ"), ("t and tˤ", "سَتَرَ", "سَطَرَ"), ("t and tˤ", "فَتَرَ", "فَطَرَ"),
    ("d and dˤ", "دَرْبٌ", "ضَرْبٌ"), ("d and dˤ", "دَلَّ", "ضَلَّ"), ("d and dˤ", "بَعْدَ", "بَعْضَ"), ("d and dˤ", "عَدَّ", "عَضَّ"),
    ("ð and ðˤ", "ذَلِيلٌ", "ظَلِيلٌ"), ("ð and ðˤ", "نَذِيرٌ", "نَظِيرٌ"), ("ð and ðˤ", "مَحْذُورٌ", "مَحْظُورٌ"), ("ð and z", "ذَلَّ", "زَلَّ"), ("ð and z", "ذُبَابٌ", "زُبَابٌ"),
    ("θ and s", "ثَوْرٌ", "سَوْرٌ"), ("θ and s", "أَثَرَ", "أَسَرَ"), ("θ and s", "حَرَثَ", "حَرَسَ"), ("θ and s", "ثَمِينٌ", "سَمِينٌ"),
    ("q and k", "قَلْبٌ", "كَلْبٌ"), ("q and k", "قَالَ", "كَالَ"), ("q and k", "رَقِيقٌ", "رَكِيكٌ"), ("q and k", "شَقَّ", "شَكَّ"),
    ("ħ and h", "حَرَمٌ", "هَرَمٌ"), ("ħ and h", "حَمَلَ", "هَمَلَ"), ("ħ and h", "نَحْرٌ", "نَهْرٌ"), ("ħ and h", "أَحَلَّ", "أَهَلَّ"), ("ħ and x", "حَالٌ", "خَالٌ"), ("ħ and x", "نَحَلَ", "نَخَلَ"),
    ("ʕ and ʔ", "عَلِيمٌ", "أَلِيمٌ"), ("ʕ and ʔ", "عَمَلٌ", "أَمَلٌ"), ("ʕ and ʔ", "سَعَلَ", "سَأَلَ"), ("ʕ and ɣ", "عَرَبٌ", "غَرَبٌ"), ("ʕ and ɣ", "بَعَى", "بَغَى"),
    ("x and ɣ", "خَابَ", "غَابَ"), ("x and ɣ", "خَيْرٌ", "غَيْرٌ"), ("ʃ and s", "شَهِدَ", "سَهِدَ"), ("ʃ and s", "شَاهِدٌ", "سَاهِدٌ"), ("ʃ and s", "رَشَا", "رَسَا"),
    ("dʒ and ʃ", "جَرَى", "شَرَى"), ("dʒ and ʃ", "جَاعَ", "شَاعَ"), ("b and m", "بَالَ", "مَالَ"), ("b and m", "بَنَى", "مَنَى"), ("n and m", "نَالَ", "مَالَ"), ("l and r", "لَامَ", "رَامَ"), ("l and r", "قَلْبٌ", "قَرْبٌ"),
    ("f and θ", "فَوْرٌ", "ثَوْرٌ"), ("d and t", "دَاءٌ", "تَاءٌ"), ("d and t", "وَدَدَ", "وَتَدَ"),
    ("a and aː", "كَتَبَ", "كَاتَبَ"), ("a and aː", "قَتَلَ", "قَاتَلَ"), ("a and aː", "سَبَقَ", "سَابَقَ"), ("a and aː", "عَمِلَ", "عَامِلٌ"), ("a and aː", "جَمَلٌ", "جَمَالٌ"), ("a and aː", "بَرَكَ", "بَارَكَ"),
    ("i and iː", "فِرَقٌ", "فِيرَقٌ"), ("i and iː", "كَبِرٌ", "كَبِيرٌ"), ("i and iː", "سَمِعَ", "سَمِيعٌ"), ("i and iː", "مَلِكٌ", "مَلِيكٌ"),
    ("u and uː", "رُسُلٌ", "رَسُولٌ"), ("u and uː", "قُتِلَ", "قُوتِلَ"), ("u and uː", "كُتِبَ", "كُوتِبَ"), ("u and uː", "صُوَرٌ", "صُورٌ"),
    ("single and double", "دَرَسَ", "دَرَّسَ"), ("single and double", "فَرَقَ", "فَرَّقَ"), ("single and double", "كَذَبَ", "كَذَّبَ"), ("single and double", "حَمَامٌ", "حَمَّامٌ"),
    ("single and double", "بَلَغَ", "بَلَّغَ"), ("single and double", "نَزَلَ", "نَزَّلَ"), ("single and double", "أَمَرَ", "أَمَّرَ"), ("single and double", "بَشَرَ", "بَشَّرَ"),
    ("aj and iː", "بَيْنَ", "بِينَ"), ("aj and iː", "دَيْنٌ", "دِينٌ"), ("aw and uː", "قَوْلٌ", "قُولٌ"), ("aw and uː", "نَوْرٌ", "نُورٌ"),
)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def bare(text):
    return phonetics.bare(text)


FOLD = str.maketrans("أإآٱىةؤئ", "ااااي" + "هوي")


def plain_words(text):
    kept = "".join(char if "ء" <= char <= "ي" else "" if char in MARKS or char in "ـ‏‎" else " " for char in text.replace("ٱ", "ا"))
    return kept.translate(FOLD).split()


def grams(words, size=GRAM):
    return {" ".join(words[k:k + size]) for k in range(len(words) - size + 1)}


def body(words):
    last = 0
    for k, word in enumerate(words[:120]):
        if word in ("حدثنا", "اخبرنا", "حدثني", "اخبرني", "انبانا", "سمعت", "عن"):
            last = k + 1
    return words[min(last + 2, len(words)):] if len(words) - last >= 8 else words


@functools.cache
def raws():
    return {(book, str(number)): source.raw for book, number, source in hadith.sources()}


def books():
    return [(book, str(number), text) for book, number, text in hadith.rows()]


def trained():
    texts, rows = [], set()
    for path in (*sorted((CACHE / "task5" / "data").glob("arm-*/*.jsonl")), CACHE / "task4" / "task5-input.jsonl"):
        for line in path.open(encoding="utf-8"):
            row = json.loads(line)
            texts.append(row["text"])
            name = row["id"].split("-")
            if name[0] in hadith.BOOKS:
                rows.add((name[0], name[1]))
    return texts, rows


def opened():
    table = csv.DictReader((ROOT / "results" / "hadith-test.tsv").open(encoding="utf-8"), delimiter="\t")
    return {(row["book"], row["number"]) for row in table}


def clusters(rows):
    contents = [body(plain_words(text)) for _, _, text in rows]
    index, parent = collections.defaultdict(list), list(range(len(rows)))
    sets = [grams(words) or {" ".join(words)} for words in contents]
    for k, found in enumerate(sets):
        for gram in found:
            index[gram].append(k)

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    shared = collections.Counter()
    for members in index.values():
        if 1 < len(members) <= RARE:
            shared.update(itertools.combinations(members, 2))
    for (a, b), count in shared.items():
        if count >= SHARED * min(len(sets[a]), len(sets[b])):
            parent[root(a)] = root(b)
    first = {}
    return [first.setdefault(root(k), k) for k in range(len(rows))]


def leaks(rows):
    texts, named = trained()
    taught = collections.Counter(gram for text in texts for gram in grams(plain_words(text), LEAK_GRAM))
    spread = collections.Counter()
    found = [grams(plain_words(text), LEAK_GRAM) for _, _, text in rows]
    for own in found:
        spread.update(own & taught.keys())
    return [(row[0], row[1]) in named or sum(gram in taught and spread[gram] <= RARE for gram in own) >= 1 for row, own in zip(rows, found)], len(named)


def facts(text):
    sounds, features, words = [], set(), 0
    for group in phrases(text):
        stops = [k == len(group) - 1 for k in range(len(group))]
        words += len(group)
        for (word, spoken), stop in zip(group, stops):
            sounds += spoken
            features |= {f"pair {a} {b}" for a, b in zip(spoken, spoken[1:])}
            features |= {f"end {spoken[-1]}"} if stop else set()
            try:
                found = phonetics.word(word)
                features |= {f"rule {note}" for note in found.notes} | {f"ending {found.kind}{' at a pause' if stop else ''}"}
                features |= {f"syllables {''.join(map(str, map(phonetics.weight, phonetics.syllables(spoken))))}"}
            except phonetics.Unreadable:
                features.add("unreadable")
    return words, len(sounds), sorted(features)


def greedy(candidates, size, weights, used):
    chosen, covered, pool = [], collections.Counter(), list(candidates)
    by_book = collections.defaultdict(list)
    for item in pool:
        by_book[item["book"]].append(item)
    names = sorted(by_book)
    picker = random.Random(f"{SEED}:{size}")
    while len(chosen) < size and any(by_book.values()):
        for book in names:
            options = [item for item in by_book[book] if item["cluster"] not in used]
            by_book[book] = options
            if not options or len(chosen) >= size:
                continue
            sample = options if len(options) <= 60 else picker.sample(options, 60)
            best = max(sample, key=lambda item: (math.fsum(weights[feature] / (1 + covered[feature]) for feature in item["features"]) / (20 + item["words"]), item["book"], item["number"]))
            chosen.append(best)
            used.add(best["cluster"])
            covered.update(best["features"])
    return chosen


def open_texts():
    csv.field_size_limit(10 ** 9)
    found = {}
    for book, name in OPEN_FILES.items():
        path = next((SOURCES / "open-hadith-data").glob(f"*/{name}_ahadith_mushakkala_mufassala*.csv"))
        found[book] = [row[1] for row in csv.reader(path.open(encoding="utf-8")) if len(row) > 1]
    return found


def marked_words(text):
    kept = "".join(char if "ء" <= char <= "ي" or char in MARKS else "" if char in "ـ‏‎" else " " for char in text.replace("ٱ", "ا"))
    return [word for word in kept.split() if word.strip("".join(MARKS))]


class OtherEdition:
    def __init__(self):
        self.texts = open_texts()
        self.index = {}
        for book, texts in self.texts.items():
            index = collections.defaultdict(list)
            for k, text in enumerate(texts):
                for gram in grams(plain_words(text)):
                    index[gram].append(k)
            self.index[book] = index

    def compare(self, book, text):
        ours = marked_words(text)
        folded = [word.translate(FOLD) for word in map(bare, ours)]
        votes = collections.Counter(k for gram in grams(folded) for k in self.index[book].get(gram, ())[:200])
        if not votes:
            return None
        theirs = marked_words(self.texts[book][votes.most_common(1)[0][0]])
        matched = difflib.SequenceMatcher(None, folded, [bare(word).translate(FOLD) for word in theirs], autojunk=False).get_matching_blocks()
        same, conflicts, unknown = 0, [], 0
        for a, b, size in matched:
            for k in range(size):
                verdict = agree(ours[a + k], theirs[b + k])
                same += verdict is True
                unknown += verdict is None
                if verdict is False:
                    conflicts.append((ours[a + k], theirs[b + k]))
        return {"words": len(ours), "matched": sum(size for *_, size in matched), "same": same, "unknown": unknown, "conflicts": conflicts}


@functools.lru_cache(maxsize=None)
def agree(ours, theirs):
    if bare(theirs) == bare(ours) and not set(theirs) & MARKS:
        return None
    try:
        a, b = (phonetics.read([word], [False])[0] + [phonetics.word(word).sounds] for word in (ours, theirs))
    except phonetics.Unreadable:
        return None
    if {"no vowel mark", "lam before hamza with no mark"} & {*phonetics.word(ours).notes, *phonetics.word(theirs).notes}:
        return None
    if phonetics.word(theirs).kind == "plain" != phonetics.word(ours).kind or phonetics.word(ours).kind == "plain" != phonetics.word(theirs).kind:
        return None
    return any(x == y for x in a for y in b)


def lexical(ours, theirs):
    a, b = phonetics.word(ours), phonetics.word(theirs)
    return a.sounds != b.sounds


def normal_input(text):
    words = []
    for kind, _, full in frontend.tokens_of(text):
        words.append(full if kind == "word" else {",": "،"}.get(full, full))
    return " ".join(words).replace(" ،", "،").replace(" .", ".")


def entry(tier, book, number, text, cluster, words, sounds, features, other):
    source = hadith.source(raws()[book, number], (book, number)) if book in hadith.BOOKS else hadith.source(text)
    assert source.text == text, f"{book} {number}: the source gives another text"
    parts = frontend.cut(source.text)
    bare_text = " ".join(bare(word) for word in source.text.split())
    plain = " ".join(plain_words(text))
    comment = COMMENT.search(bare_text)
    conflicts = (other or {}).get("conflicts", [])
    return {
        "id": f"{book}-{number}", "tier": tier, "book": book, "number": number, "cluster": cluster, "words": words, "sounds": sounds,
        "original": source.raw, "text": source.text, "bare": bare_text, "folded": plain, "input": normal_input(source.text),
        "parts": [list(part.sounds.ids) for part in parts], "gaps": frontend.silences(parts),
        "symbols": [list(part.sounds.symbols) for part in parts],
        "problems": [list(problem) for part in parts for problem in part.sounds.problems],
        "comment at": len(bare_text[:comment.start()].split()) if comment else None,
        "alternatives": alternatives(source.text), "features": features,
        "other edition": {**{name: value for name, value in (other or {}).items() if name != "conflicts"}, "conflicts": conflicts, "lexical": sum(lexical(*pair) for pair in conflicts)} if other else None,
        "source": {"dataset": "hadith-api", "revision": "df57907be35291c91ad6a6691180e22ca9920784", "licence": "Unlicense"} if book in hadith.BOOKS
        else {"dataset": "linguistic test material of this repository, not hadith", "revision": f"corpus.py {VERSION}", "licence": "repository"},
        "sha256": sha(source.raw),
    }


def alternatives(text):
    found, at = [], 0
    for word, sounds, accepted, _, error in compare(text):
        if accepted is None:
            found.append({"word": at, "unreadable": error})
        elif len(accepted) > 1 or sounds not in accepted:
            found.append({"word": at, "front end": " ".join(sounds), "accepted": [" ".join(form) for form in accepted]})
        at += 1
    return found


def challenge(weights, rows, used, size=500):
    tree = ast.parse((ROOT / "teachers.py").read_text(encoding="utf-8"))
    groups = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "GROUPS")
    items = [(f"v{g:02d}-{w}", "short vowels", CARRIER.format(word), [CARRIER.format(other) for other in group if other != word])
             for g, group in enumerate(groups) for w, word in enumerate(group)]
    items += [(f"c{k:02d}-{w}", name, CARRIER.format(pair[w]), [CARRIER.format(pair[1 - w])]) for k, (name, *pair) in enumerate(CONTRASTS) for w in (0, 1)]
    covered = collections.Counter(feature for _, _, text, _ in items for feature in facts(text)[2])
    words = collections.Counter(word for _, _, text in rows for group in phrases(text) for word, _ in group)
    pool = [word for word, uses in words.items() if uses >= 3 and len(bare(word)) >= 3]
    known = {word: facts(CARRIER.format(word))[2] for word in sorted(pool)}
    best = [(math.fsum(weights.get(f, 0) / (1 + covered[f]) for f in features), word) for word, features in known.items()]
    best.sort()
    chosen = 0
    while len(items) < size and best:
        _, word = best.pop()
        score = math.fsum(weights.get(f, 0) / (1 + covered[f]) for f in known[word])
        if best and score < best[-1][0]:
            bisect.insort(best, (score, word))
            continue
        items.append((f"w{chosen:03d}", "rare sound pairs", CARRIER.format(word), []))
        covered.update(known[word])
        chosen += 1
    return items


def available(rows, group, progress, out=()):
    leaked, named = leaks(rows)
    blocked = {cluster for cluster, flag in zip(group, leaked) if flag}
    seen = opened() | set(out)
    blocked |= {cluster for cluster, (book, number, _) in zip(group, rows) if (book, number) in seen}
    progress(f"{len(set(group))} clusters; {sum(leaked)} hadith share text with the training set; {len(blocked)} clusters are out")
    free, counts = [], collections.Counter()
    for cluster, (book, number, text) in zip(group, rows):
        if cluster in blocked:
            continue
        size = len(plain_words(text))
        if 8 <= size <= 400:
            words, sounds, features = facts(text)
            counts.update(features)
            free.append({"book": book, "number": number, "text": text, "cluster": cluster, "words": size, "sounds": sounds, "features": features})
    weights = {feature: 1 / (count + 5) ** 0.5 for feature, count in counts.items()}
    progress(f"{len(free)} hadith are free for the suites; {len(counts)} features")
    return free, weights, {"leaked": sum(leaked), "named": named, "blocked": len(blocked), "free": len(free), "features": len(counts)}


def pick(tier, size, lengths, free, weights, other, used, progress):
    low, high = lengths
    options = [item for item in free if low <= item["words"] <= high and "unreadable" not in item["features"]]
    entries, quarantine = [], []
    for item in greedy(options, int(size * 1.4) + 5, weights, set(used)):
        if len(entries) == size:
            break
        checked = other.compare(item["book"], item["text"])
        made = entry(tier, item["book"], item["number"], item["text"], item["cluster"], item["words"], item["sounds"], item["features"], checked)
        used.add(item["cluster"])
        if checked and made["other edition"]["lexical"] or made["problems"]:
            quarantine.append({**made, "tier": "quarantine", "reason": "the two editions have other vowels in one word or more" if not made["problems"] else "a word without its marks"})
        else:
            entries.append(made)
    progress(f"{tier}: {len(entries)} hadith")
    return entries, quarantine


def build(progress=print):
    rows = books()
    progress(f"{len(rows)} hadith with text")
    group = clusters(rows)
    free, weights, facts_ = available(rows, group, progress)
    other, used, entries, quarantine = OtherEdition(), set(), [], []
    for tier in ("final", "regression", "development", "smoke", "long"):
        kept, put_aside = pick(tier, SIZES[tier], LENGTHS[tier], free, weights, other, used, progress)
        entries += kept
        quarantine += put_aside
    for name, topic, text, rivals in challenge(weights, rows, used):
        words, sounds, features = facts(text)
        entries.append({**entry("challenge", "linguistic", name, text, None, words, sounds, features, None), "topic": topic, "rivals": rivals})
    save(entries + quarantine)
    return {"rows": len(rows), "clusters": len(set(group)), **facts_}


def blind(progress=print):
    old = load()
    tier = f"release-{1 + max((int(row['tier'].split('-')[1]) for row in old if row['tier'].startswith('release-')), default=1)}"
    rows = books()
    free, weights, _ = available(rows, clusters(rows), progress, {(row["book"], row["number"]) for row in old})
    kept, put_aside = pick(tier, SIZES["final"], LENGTHS["final"], free, weights, OtherEdition(), set(), progress)
    if len(kept) < SIZES["final"]:
        raise ValueError(f"only {len(kept)} hadith are free for {tier}, a suite needs {SIZES['final']}")
    save(old + kept + put_aside)
    return tier


def save(rows):
    FOLDER.mkdir(parents=True, exist_ok=True)
    partial = MANIFEST.with_suffix(".tmp")
    partial.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    partial.rename(MANIFEST)


def refresh(progress=print):
    old = load()
    rows = [{**row, **entry(row["tier"], row["book"], row["number"], hadith.source(raws()[row["book"], row["number"]], (row["book"], row["number"])).text if row["book"] in hadith.BOOKS else row["text"],
                            row["cluster"], row["words"], row["sounds"], row["features"], row["other edition"])} for row in old]
    save(rows)
    changed = collections.Counter(row["tier"] for row, before in zip(rows, old) if row["symbols"] != before["symbols"])
    progress(f"{sum(changed.values())} texts have other sounds: {dict(changed)}")
    return {"rows": len(rows), "changed": dict(changed)}


def fetch(progress=print):
    for name, (url, commit, _) in (("open-hadith-data", OPEN_DATA), ("lk-hadith", LK)):
        folder = SOURCES / name
        if not folder.exists():
            subprocess.run(["git", "clone", "--quiet", "--no-checkout", url, str(folder)], check=True)
            subprocess.run(["git", "-C", str(folder), "checkout", "--quiet", commit], check=True)
        found = subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        if not found.startswith(commit):
            raise ValueError(f"{folder} is at {found}, the pin is {commit}")
        progress(f"{name}: {found}")


def load(tier=None):
    rows = [json.loads(line) for line in MANIFEST.open(encoding="utf-8")]
    return [row for row in rows if tier is None or row["tier"] in (tier if isinstance(tier, tuple) else (tier,))]
