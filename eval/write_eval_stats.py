#!/usr/bin/env python3
"""
Rewrite eval/eval_stats.txt from the current eval/eval_dataset.json.

eval/create_eval_set.py writes eval_stats.txt only together with a new
train/test split and a new evaluation set. After the December 2026 data
corrections (DATASHEET.md, section 8) some entries of eval_dataset.json were
rebuilt in place, and the statistics file still described the set as it was
in May 2026 (for example 18 floods instead of 16). This script recomputes the
statistics from the entries as they are, with the same text layout
(create_eval_set.render_stats) and the same seeded robustness computation;
it does not read the database for the reference and does not change the
split, the entries, eval_dataset.json's metadata or robustness_report.json.

Usage:
  python3 eval/write_eval_stats.py [--eval-set PATH] [--out PATH] [--date YYYY-MM-DD]
"""
import argparse
import datetime as dt
import json
import os
import sqlite3
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from eval.create_eval_set import CrisisAspectExtractor, render_stats  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Rewrite eval_stats.txt from eval_dataset.json.")
    ap.add_argument("--eval-set", default=os.path.join(ROOT, "eval", "eval_dataset.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "eval", "eval_stats.txt"))
    ap.add_argument("--date", default=dt.date.today().isoformat())
    args = ap.parse_args()

    data = json.load(open(args.eval_set))
    meta, crises = data["metadata"], data["crises"]
    # compute_robustness_metrics does not read the database; give it an in-memory one.
    extractor = CrisisAspectExtractor(":memory:")
    try:
        robustness = extractor.compute_robustness_metrics(crises)
    finally:
        extractor.close()
    created = (f"{args.date} (rewritten from eval_dataset.json by eval/write_eval_stats.py; "
               f"split and entries unchanged)")
    text = render_stats(crises, meta["version"], created, meta["source_db"], meta["source_db_total_rows"],
                        meta["train_count"], robustness)
    with open(args.out, "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
