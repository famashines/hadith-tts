# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
import argparse
import json
from pathlib import Path

import numpy as np

MEASURES = (("UTMOS", "UTMOS"), ("SIG", "SIG"), ("BAK", "BAK"), ("OVRL", "OVRL"), ("cpp", "CPP vowels, dB"))


def main():
    parser = argparse.ArgumentParser(description="Per-clip differences from one column of a quality.py run.")
    parser.add_argument("--clips", type=Path, default=Path.home() / ".cache/hadith-tts/quality/clips.json",
                        help="per-clip values that quality.py wrote in its last run")
    parser.add_argument("--base", required=True)
    args = parser.parse_args()
    found = json.loads(args.clips.read_text())
    base = found[args.base]
    print(f"Difference from `{args.base}` on the same {len(base)} texts, mean ± 95% interval.\n")
    print("| Column | " + " | ".join(title for _, title in MEASURES) + " |")
    print("| --- |" + " ---: |" * len(MEASURES))
    for name, rows in found.items():
        if name in (args.base, "reader", "tiny-voca-ar 7001"):
            continue
        cells = []
        for key, _ in MEASURES:
            values = np.array([row[key] - theirs[key] for row, theirs in zip(rows, base, strict=True) if key in row and key in theirs])
            cells.append(f"{values.mean():+.3f} ± {1.96 * values.std(ddof=1) / np.sqrt(len(values)):.3f}")
        print(f"| {name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
