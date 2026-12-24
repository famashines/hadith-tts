import collections
import json

from evaluation import corpus
from evaluation.qaala import HOME

OUT = corpus.ROOT / "results" / "evaluation"
GROUPS = ("pair", "ending", "rule", "syllables", "end")


def table(head, rows):
    return ["", "| " + " | ".join(head) + " |", "| " + " | ".join("---:" if k else "---" for k in range(len(head))) + " |", *("| " + " | ".join(map(str, row)) + " |" for row in rows), ""]


def write():
    rows = corpus.load()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "corpus.tsv").write_text("id\ttier\tcluster\twords\tsounds\tsha256 of the source text\n" + "".join(
        f"{row['id']}\t{row['tier']}\t{row['cluster'] if row['cluster'] is not None else ''}\t{row['words']}\t{row['sounds']}\t{row['sha256']}\n" for row in rows), encoding="utf-8")
    made = json.loads((HOME / "corpus.json").read_text(encoding="utf-8"))["result"]
    tiers = collections.defaultdict(list)
    for row in rows:
        tiers[row["tier"]].append(row)
    everything = {feature for row in rows for feature in row["features"]}
    order = [tier for tier in ("smoke", "development", "challenge", "regression", "final", "long", *sorted(tier for tier in tiers if tier.startswith("release-")), "quarantine") if tier in tiers]
    checked = [row for row in rows if row["tier"] != "challenge" and row["other edition"]]
    words, same, unknown, differ = (sum(value(row["other edition"]) for row in checked) for value in (
        lambda o: o["words"], lambda o: o["same"], lambda o: o["unknown"], lambda o: len(o["conflicts"])))
    reasons = collections.Counter(row.get("reason") for row in tiers["quarantine"])
    pairs = collections.Counter(tuple(pair) for row in tiers["quarantine"] if row["other edition"] for pair in row["other edition"]["conflicts"])
    lines = [
        "# The evaluation corpus", "",
        f"Built by `uv run evaluate.py corpus build`, seed {corpus.SEED}. The text and the manifest stay in `{corpus.MANIFEST.relative_to(HOME.parent)}` in the cache folder.",
        "`corpus.tsv` has the references, the tiers and the hashes. It has no hadith text.", "",
        "## Sources",
        *table(("Source", "Revision", "Licence", "Use"), [
            ("hadith-api (six books)", "df57907b", "Unlicense", "the text of each suite"),
            ("Open-Hadith-Data", corpus.OPEN_DATA[1], corpus.OPEN_DATA[2], "a second edition: it checks the vowel marks"),
            ("LK Hadith Corpus", corpus.LK[1], corpus.LK[2], "read and counted only; it is not in a suite and no text is copied"),
            ("ClArTTS test recordings", "2f6e820a", "CC BY 4.0", "the real reader for the checks of the evaluators")]),
        "## Selection", "",
        f"- Hadith with text: {made['rows']:,}. Groups of near-equal hadith (same matn): {made['clusters']:,}. A suite takes one hadith from a group, and a group is in one suite only.",
        f"- Hadith that share 6 words in a row with the training texts (a run that is in {corpus.RARE} hadith or fewer): {made['leaked']:,}. These groups, the groups of the {made['named']:,} hadith of the training set "
        f"and the groups of the published 204-hadith test are out: {made['blocked']:,} groups.",
        f"- Hadith that stay free: {made['free']:,}. The choice is greedy on rare sounds in a row, rules, endings and syllable forms, in turn from each book.",
        f"- The suite `final` was opened for version 0.3.0. The suites `release-2` and later are blind: `evaluate.py release` uses each one for one version only.",
        *table(("Suite", "Texts", "Words", "Sounds", "Features", "Share of all features"), [
            (tier, len(tiers[tier]), f"{sum(row['words'] for row in tiers[tier]):,}", f"{sum(row['sounds'] for row in tiers[tier]):,}", len(found := {f for row in tiers[tier] for f in row["features"]}), f"{len(found) / len(everything):.0%}") for tier in order]),
        "The suite `challenge` is linguistic test material of this repository (minimal pairs and words in a carrier sentence). It is not hadith.", "",
        *table(("Suite", "Sound pairs", "Word endings", "Rules", "Syllable forms", "Sounds before a pause"), [
            (tier, *(sum(f.startswith(f"{group} ") for f in {f for row in tiers[tier] for f in row["features"]}) for group in GROUPS)) for tier in order]),
        *table(("Suite", *corpus.OPEN_FILES), [(tier, *(sum(row["book"] == book for row in tiers[tier]) for book in corpus.OPEN_FILES)) for tier in order if tier != "challenge"]),
        "## Does a second edition have the same vowels?", "",
        f"- Hadith found in Open-Hadith-Data: {len(checked):,}, {words:,} words. Same reading: {same:,}. Not comparable (no marks in one edition): {unknown:,}. Another reading: {differ:,}.",
        f"- In quarantine: {len(tiers['quarantine'])} hadith ({', '.join(f'{name}: {count}' for name, count in reasons.items())}). The program does not choose between two readings, and it does not change the text.",
        f"- This is {len(tiers['quarantine']) / max(1, len(tiers['quarantine']) + sum(len(tiers[t]) for t in order if t not in ('challenge', 'quarantine'))):.0%} of the hadith that were candidates. "
        "Thus a part of the vowels of any hadith text is a question for a scholar, not for a speech model.", "",
        "The most frequent differences in quarantine (hadith-api | Open-Hadith-Data):",
        *table(("hadith-api", "Open-Hadith-Data", "Uses"), [(*pair, count) for pair, count in pairs.most_common(25)]),
        "## Limits", "",
        "- The group of near-equal hadith is a machine rule: half of the 5-word runs after the chain. A hadith with the same meaning in other words can be in two suites.",
        "- The chain of most hadith has names that the training set has. The leak rule looks at rare runs of words, not at names.",
        "- A vowel mark that is wrong in the two editions stays.", ""]
    (OUT / "corpus.md").write_text("\n".join(lines), encoding="utf-8")
    print(OUT / "corpus.md")
