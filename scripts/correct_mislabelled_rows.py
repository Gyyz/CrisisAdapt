#!/usr/bin/env python3
"""
Correct mislabelled rows of CrisisDB-619 and rebuild the test entries they feed.

Audit fix D2 (December 2026). Each correction was checked against the row's own
fields (name, description, root cause and dates); the Oroville dates were
checked against the USGS water alert of 14 February 2017. DATASHEET.md, section 8, lists every
change with its reason, the human-caused events that keep their labels, and
the errors noticed but not corrected.

What the script does:
  1. Sets name, type, crisis_category, start_date or end_date of the rows in
     CORRECTIONS. A field that already holds the corrected value is left
     alone; a field that holds neither the expected old value nor the new one
     stops the script before anything is written, so it never overwrites data
     it does not know.
  2. Re-derives the two columns computed from the category, caps_subtype and
     a_t, for the re-categorised rows (scripts/derive_caps_aspects.derive).
     a_u, a_c and a_g are not touched: a_c and a_g carry web evidence that the
     derivation script would discard.
  3. Rebuilds the entries of eval/eval_dataset.json whose rows were corrected,
     with the reference rules of eval/create_eval_set.py
     (CrisisAspectExtractor.extract_aspects and classify_difficulty_tier),
     field for field as create_eval_set.main() builds them. The train/test
     split is kept: create_eval_set.main() is not run, because it re-splits.

Usage:
  python3 scripts/correct_mislabelled_rows.py              # apply (idempotent)
  python3 scripts/correct_mislabelled_rows.py --dry-run    # list pending changes, write nothing
"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.create_eval_set import CrisisAspectExtractor  # noqa: E402
from scripts.derive_caps_aspects import derive  # noqa: E402

CORRECTED_ON = "2026-12-12"


class Correction(NamedTuple):
    crisis_id: int
    field: str
    before: str
    after: str
    reason: str


_OUTBREAK_TYPE = "outbreak recorded with type 'Natural Disaster'; its category is already Epidemic"

CORRECTIONS: List[Correction] = [
    # Categories
    Correction(222, "crisis_category", "Flood", "Tsunami", "tsunami of the 1960 Chile earthquake"),
    Correction(225, "crisis_category", "Flood", "Cyclone", "1970 Bhola cyclone and its storm surge"),
    Correction(230, "crisis_category", "Flood", "Famine", "1980s Ethiopian famine (drought and civil war)"),
    Correction(250, "crisis_category", "Flood", "Tsunami", "tsunami of the 2009 Samoa earthquake"),
    Correction(252, "crisis_category", "Flood", "Heatwave", "2010 Russian heat wave; the deaths were heat-related"),
    Correction(253, "crisis_category", "Flood", "Wildfire", "peat and forest fires of the 2010 Russian heat wave"),
    Correction(254, "crisis_category", "Flood", "Mudslide", "rain-triggered debris flow at Zhouqu"),
    Correction(287, "crisis_category", "Heatwave", "Severe Storm", "a blizzard, not a heatwave"),
    # Types
    *[Correction(i, "type", "Natural Disaster", "Epidemic", _OUTBREAK_TYPE)
      for i in (553, 554, 555, 556, 557, 558, 594, 595, 596, 597)],
    # Names and dates
    Correction(24, "name", "1959 Vajont Dam Disaster", "1963 Vajont Dam Disaster",
               "the disaster happened on 9 October 1963; the stored date was already right"),
    Correction(25, "name", "1968 Oroville Dam Spillway Crisis", "2017 Oroville Dam Spillway Crisis",
               "the spillway crisis happened in February 2017"),
    Correction(25, "start_date", "1968-02-05", "2017-02-12",
               "evacuation order of 12 February 2017"),
    Correction(25, "end_date", "1968-02-10", "2017-02-14",
               "evacuation order lifted on 14 February 2017; changed with the start date so that "
               "the row does not end before it starts"),
    Correction(548, "name", "2020 Henan China Summer Floods", "2021 Henan China Summer Floods",
               "the floods happened in July 2021; the stored date was already right"),
]

_FIELDS = ("name", "type", "crisis_category", "start_date", "end_date")


def pending_corrections(con: sqlite3.Connection) -> List[Correction]:
    """The corrections not yet applied. Raises ValueError if a field holds
    neither the expected old value nor the corrected one."""
    pending, unexpected = [], []
    for c in CORRECTIONS:
        assert c.field in _FIELDS, c
        row = con.execute(f"SELECT {c.field} FROM crises WHERE id = ?", (c.crisis_id,)).fetchone()
        current = row[0] if row else None
        if current == c.after:
            continue
        if row is None or current != c.before:
            unexpected.append(f"crisis {c.crisis_id} {c.field}: expected {c.before!r}, found {current!r}")
            continue
        pending.append(c)
    if unexpected:
        raise ValueError("unexpected database state, nothing written:\n  " + "\n  ".join(unexpected))
    return pending


def apply_corrections(db_path: str, dry_run: bool = False) -> List[Correction]:
    """Apply the pending corrections in one transaction and re-derive the
    category-derived columns of the re-categorised rows."""
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        pending = pending_corrections(con)
        if dry_run or not pending:
            return pending
        with con:
            for c in pending:
                con.execute(f"UPDATE crises SET {c.field} = ? WHERE id = ?", (c.after, c.crisis_id))
            for cid in sorted({c.crisis_id for c in pending if c.field == "crisis_category"}):
                row = dict(con.execute("SELECT * FROM crises WHERE id = ?", (cid,)).fetchone())
                d = derive(row)
                con.execute("UPDATE crises SET caps_subtype = ?, a_t = ? WHERE id = ?",
                            (d["_subtype"], d["a_t"], cid))
        return pending
    finally:
        con.close()


def build_eval_entry(extractor: CrisisAspectExtractor, crisis: Dict[str, Any]) -> Dict[str, Any]:
    """One evaluation entry, field for field as eval/create_eval_set.py main()
    builds it. ``crisis`` is a row as CrisisAspectExtractor.load_crises returns it."""
    aspects = extractor.extract_aspects(crisis)
    gt_aspects = {
        "universal": aspects["universal"],
        "type_shared": aspects["type_shared"],
        "crisis_specific": aspects["crisis_specific"],
        "gap": aspects["gap"],
    }
    difficulty = CrisisAspectExtractor.classify_difficulty_tier(gt_aspects, crisis.get("severity") or 3)
    return {
        "crisis_id": crisis["id"],
        "name": crisis["name"],
        "type": crisis["type"],
        "location": crisis.get("location") or "Unknown",
        "crisis_category": crisis.get("crisis_category") or "Other",
        "severity": crisis.get("severity") or 3,
        "fatalities": crisis.get("fatalities") or 0,
        "displaced": crisis.get("displaced") or 0,
        "ground_truth_aspects": gt_aspects,
        "all_aspect_ids": aspects["all_aspect_ids"],
        "top_5_aspects": aspects["top_5_aspects"],
        "total_aspects": aspects["total_aspects"],
        "difficulty_tier": difficulty,
        "caps_meta": extractor.caps_metadata(crisis),
    }


def corrected_test_ids(split_path: Path) -> List[int]:
    """Test crises whose rows are corrected here."""
    test_ids = set(json.loads(split_path.read_text())["test_ids"])
    return sorted({c.crisis_id for c in CORRECTIONS} & test_ids)


def rebuild_eval_entries(db_path: str, eval_path: Path, crisis_ids: List[int]) -> List[int]:
    """Replace the given entries of the evaluation set, in place, with entries
    rebuilt from the database. Returns the ids whose entry changed."""
    data = json.loads(eval_path.read_text())
    extractor = CrisisAspectExtractor(db_path)
    try:
        rows = {c["id"]: c for c in extractor.load_crises()}
        position = {e["crisis_id"]: i for i, e in enumerate(data["crises"])}
        changed = []
        for cid in crisis_ids:
            entry = build_eval_entry(extractor, rows[cid])
            if data["crises"][position[cid]] != entry:
                data["crises"][position[cid]] = entry
                changed.append(cid)
    finally:
        extractor.close()
    fields = {str(i): [c.field for c in CORRECTIONS if c.crisis_id == i] for i in crisis_ids}
    note = {
        "id": "D2",
        "date": CORRECTED_ON,
        "script": "scripts/correct_mislabelled_rows.py",
        "rebuilt_entries": list(crisis_ids),
        "corrected_fields": fields,
        "note": ("Entries rebuilt from the corrected database rows with the reference rules of "
                 "eval/create_eval_set.py; the train/test split is unchanged. robustness_metrics and "
                 "iaa_metrics above, eval/eval_stats.txt and eval/robustness_report.json describe the "
                 "set before this correction. See DATASHEET.md, section 8."),
    }
    meta = data["metadata"]
    notes = [n for n in meta.get("label_corrections", []) if n.get("id") != "D2"]
    if notes + [note] != meta.get("label_corrections") or changed:
        meta["label_corrections"] = notes + [note]
        # Same serialisation as create_eval_set.main(), so unchanged entries keep their bytes.
        eval_path.write_text(json.dumps(data, indent=2))
    return changed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--db", default=str(ROOT / "data" / "crises_caps.db"))
    ap.add_argument("--eval-set", default=str(ROOT / "eval" / "eval_dataset.json"))
    ap.add_argument("--split", default=str(ROOT / "eval" / "train_test_split.json"))
    ap.add_argument("--dry-run", action="store_true", help="list pending changes, write nothing")
    args = ap.parse_args()

    try:
        pending = apply_corrections(args.db, dry_run=args.dry_run)
    except ValueError as e:
        sys.exit(str(e))
    verb = "pending" if args.dry_run else "applied"
    print(f"{len(pending)} field correction(s) {verb}:")
    for c in pending:
        print(f"  {c.crisis_id:4d} {c.field:15s} {c.before!r} -> {c.after!r}")
    ids = corrected_test_ids(Path(args.split))
    if args.dry_run:
        print(f"test entries to rebuild: {ids}")
        return
    changed = rebuild_eval_entries(args.db, Path(args.eval_set), ids)
    print(f"test entries rebuilt: {ids}; changed: {changed}")


if __name__ == "__main__":
    main()
