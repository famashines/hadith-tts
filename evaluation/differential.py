import collections
import re

from evaluation import phonetics
from hadith_tts import frontend, hadith

ASSIMILATED = re.compile("^([wfl]|k|b) aː (t t|d d|tˤ tˤ|ð ð|θ θ|ðˤ ðˤ|sˤ sˤ|dˤ dˤ)")


def kind(word, ours, reference, stop):
    if ASSIMILATED.match(ours) and not ASSIMILATED.match(reference):
        return "wasl before an assimilated letter (Form VIII)"
    if reference.replace("aː", "a") == ours.replace("aː", "a"):
        return "long or short a"
    return "other"


def phrases(text):
    tokens = frontend.tokens_of(text)
    found = frontend.render(tokens)
    group = []
    for index, (_, sounds) in zip(found.tokens, found.words, strict=True):
        if tokens[index][0] == "pause":
            if group:
                yield group
            group = []
        else:
            group.append((tokens[index][2], list(sounds)))
    if group:
        yield group


def compare(text):
    for group in phrases(text):
        words = [word for word, _ in group]
        stops = [k == len(words) - 1 or k > 0 and (words[k - 1], words[k]) == frontend.SALUTATION for k in range(len(words))]
        try:
            forms = phonetics.read(words, stops)
        except phonetics.Unreadable as error:
            yield from ((word, sounds, None, stop, str(error)) for (word, sounds), stop in zip(group, stops))
            continue
        yield from ((word, sounds, accepted, stop, None) for (word, sounds), accepted, stop in zip(group, forms, stops))


def all_rows(progress=None):
    total, unread, bad, where = 0, collections.Counter(), collections.Counter(), collections.defaultdict(set)
    for n, (book, number, text) in enumerate(hadith.rows()):
        for word, sounds, accepted, stop, error in compare(text):
            total += 1
            if accepted is None:
                unread[error] += 1
            elif sounds not in accepted:
                entry = (kind(word, " ".join(sounds), " ".join(accepted[0]), stop), word, " ".join(sounds), " ".join(accepted[0]), stop)
                bad[entry] += 1
                where[entry].add((book, number))
        if progress and n % 5000 == 0:
            progress(f"front end: {n} rows")
    return {"words": total, "unread": unread, "bad": bad, "where": where}


def report(found, third=None):
    bad, where, classes = found["bad"], found["where"], collections.defaultdict(lambda: [0, 0, set()])
    for entry, uses in bad.items():
        row = classes[entry[0]]
        row[0] += 1
        row[1] += uses
        row[2] |= where[entry]
    lines = [
        "# Front end against the independent reference",
        "",
        f"- Words of the six books: {found['words']:,}. The sounds of the front end are in the accepted set of the reference for "
        f"{1 - sum(bad.values()) / found['words']:.4%} of them.",
        f"- Not read by the reference: {sum(found['unread'].values())} words ({', '.join(f'{name}: {count}' for name, count in found['unread'].items())}). "
        "These words are in a phrase with a damaged word.",
        "",
        "| Class | Forms | Uses | Hadith |",
        "| --- | ---: | ---: | ---: |",
        *(f"| {name} | {forms} | {uses} | {len(rows)} |" for name, (forms, uses, rows) in sorted(classes.items(), key=lambda item: -item[1][1])),
        "",
        "A difference is not a verdict. The reference and the front end have different authors' rules, but one person's knowledge of Arabic",
        "stands behind both checks of a class. The class `Form VIII` has a clear rule: the alef of اتّخذ is a joining alef, so no long",
        "vowel is there after و, ف or ل.",
        "",
        "| Class | Word | Pause | Front end | Reference | " + ("Third front end | " if third else "") + "Uses |",
        "| --- | --- | --- | --- | --- | " + ("--- | " if third else "") + "---: |",
    ]
    for (name, word, ours, theirs, stop), uses in bad.most_common():
        other = f"{third(word, stop)} | " if third else ""
        lines.append(f"| {name} | {word} | {'yes' if stop else ''} | {ours} | {theirs} | {other}{uses} |")
    return "\n".join(lines) + "\n"


def write(found, out=None):
    from pathlib import Path

    import eval as E

    module = E.arabic_frontend()
    path = out or Path(__file__).resolve().parent.parent / "results" / "evaluation" / "frontend.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report(found, lambda word, stop: other(module, word, stop)), encoding="utf-8")
    print(path)


def other(module, word, stop):
    try:
        return " ".join(sound for part in module.word_phones(word, False, stop)[0] for sound in ([part[:-1]] * 2 if part.endswith("ː") and part[:-1] in module.SINGLES else [part]))
    except Exception as error:
        return type(error).__name__
