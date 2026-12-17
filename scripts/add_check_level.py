#!/usr/bin/env python3
"""
Add the column check_level to data/crises_caps.db and make verification_status
and data_sources_json say how much each row was checked.

Audit fix of December 2026 (round-2 audit, finding 4). In April 2026,
verification_status was set to 'verified' for 515 rows, but only 352 had their
impact figures checked against a cited page (field-level entries in
verification_log, 22-23 April 2026). The other 163 rows were inserted on
23 April 2026 by scripts/verify/do_expansion.py with one cited source each,
'verified' was written at insertion, and their data_sources_json claimed that
the source supports all five impact fields. 104 rows are 'unverified'.

check_level:
  checked              at least one impact figure was checked against a cited
                       page (a field-level verification_log entry), not
                       counting the checks listed in
                       scripts/correct_figures.py INVALID_CHECKS (a page about
                       another event, a list page with no matching event, or a
                       value not on the page);
  entered_with_source  the 163 rows inserted on 2026-04-23 with one source
                       and no separate check;
  unchecked            the 104 'unverified' rows, and the 6 rows whose only
                       checks are invalid (6, 90, 107, 133, 192, 263).

verification_status follows check_level: 'verified' for checked rows,
'entered_with_source' for the 163, 'unverified' for unchecked rows. Every use
of the column was read first: core/similarity.is_curated treats any non-NULL
value as a row of the compiled database, so retrieval is unchanged (all 619
rows stay non-NULL); scripts/verify/auto_verify.py would select the
'unverified' rows that have no duplicate link if it were run again;
scripts/export_dataset.py lists the allowed values in its schema (its enum
needs 'entered_with_source', a change for the release step); the web pages and
the tests do not read it.

data_sources_json: for the 163 rows, fields_verified becomes the fields whose
stored value the cited snippet states next to a word for that field
(BULK_FIELDS_VERIFIED; [] when it states none). For the rows of
INVALID_CHECKS, the invalid fields are removed from fields_verified and from
the provenance column (which names the source of each checked field).
verification_log is left as it was: it records what was done in April 2026.

Each change states the value it expects to find; the script stops before
writing if a row holds something else. The first version of this script
(commit c5e396c) counted row 90's check; PREVIOUS_LEVELS lists that old
check_level, which is accepted and replaced. Run it after
scripts/correct_figures.py. Running it again changes nothing.

Usage:
  python3 scripts/add_check_level.py [--db PATH] [--dry-run]
"""
import argparse
import json
import os
import sqlite3
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scripts.correct_figures import INVALID_CHECKS  # noqa: E402

ALL_FIVE = ["fatalities", "injured", "displaced", "affected_population", "economic_loss_usd"]
# check_level written by the first version of this script (commit c5e396c) for
# rows whose level has changed since; accepted as an expected old value.
PREVIOUS_LEVELS = {90: "checked"}

STATUS_OF = {"checked": "verified", "entered_with_source": "entered_with_source", "unchecked": "unverified"}

# Rows whose verification_status was 'unverified' in April 2026.
UNVERIFIED_ROWS = (
    8, 9, 16, 18, 22, 32, 33, 35, 37, 42, 45, 56, 64, 82, 84, 92, 98, 99, 102, 111, 114, 117, 118,
    122, 124, 125, 127, 134, 140, 141, 144, 155, 156, 159, 161, 163, 164, 165, 168, 171, 172, 173,
    174, 175, 176, 178, 179, 180, 183, 186, 189, 190, 191, 194, 195, 197, 200, 203, 207, 222, 228,
    232, 237, 248, 253, 259, 267, 289, 290, 291, 294, 323, 335, 342, 346, 350, 351, 352, 356, 372,
    373, 375, 377, 378, 379, 380, 381, 387, 388, 390, 391, 403, 405, 406, 410, 413, 425, 428, 434,
    440, 441, 443, 445, 449,
)

# Fields that the cited snippet of each of the 163 rows supports (stored value next to a word for the field).
BULK_FIELDS_VERIFIED = {
    457: ["fatalities", "injured"],
    458: ["fatalities"],
    459: ["fatalities"],
    460: ["fatalities"],
    461: ["fatalities"],
    462: [],
    463: ["fatalities"],
    464: ["fatalities"],
    465: [],
    466: ["fatalities"],
    467: ["fatalities"],
    468: ["fatalities"],
    469: ["fatalities"],
    470: [],
    471: ["fatalities"],
    472: ["fatalities"],
    473: ["fatalities"],
    474: ["fatalities"],
    475: ["fatalities"],
    476: ["fatalities"],
    477: ["fatalities"],
    478: [],
    479: ["fatalities"],
    480: ["fatalities"],
    481: ["fatalities"],
    482: ["fatalities"],
    483: ["fatalities"],
    484: ["fatalities"],
    485: ["fatalities"],
    486: [],
    487: [],
    488: ["fatalities"],
    489: ["fatalities", "displaced"],
    490: ["fatalities"],
    491: ["fatalities"],
    492: ["fatalities"],
    493: ["fatalities"],
    494: ["fatalities"],
    495: ["fatalities"],
    496: ["fatalities"],
    497: ["fatalities"],
    498: ["fatalities", "displaced"],
    499: [],
    500: ["fatalities"],
    501: ["fatalities"],
    502: ["fatalities"],
    503: ["fatalities"],
    504: ["fatalities"],
    505: ["fatalities"],
    506: ["fatalities"],
    507: ["fatalities"],
    508: ["fatalities"],
    509: ["fatalities"],
    510: ["fatalities"],
    511: ["economic_loss_usd"],
    512: ["fatalities"],
    513: [],
    514: ["fatalities", "injured"],
    515: ["fatalities"],
    516: ["fatalities"],
    517: ["fatalities"],
    518: ["fatalities"],
    519: ["fatalities"],
    520: ["fatalities", "economic_loss_usd"],
    521: ["fatalities"],
    522: ["fatalities", "economic_loss_usd"],
    523: ["fatalities", "economic_loss_usd"],
    524: ["fatalities"],
    525: ["fatalities"],
    526: ["fatalities", "displaced"],
    527: ["fatalities"],
    528: ["fatalities"],
    529: ["fatalities"],
    530: ["fatalities"],
    531: ["fatalities", "displaced"],
    532: ["fatalities"],
    533: ["fatalities", "displaced"],
    534: ["fatalities"],
    535: ["fatalities"],
    536: ["fatalities"],
    537: ["fatalities", "displaced"],
    538: ["fatalities"],
    539: ["fatalities", "displaced"],
    540: ["fatalities", "displaced"],
    541: ["fatalities"],
    542: ["fatalities"],
    543: ["fatalities", "displaced"],
    544: ["fatalities"],
    545: ["fatalities"],
    546: ["fatalities"],
    547: ["fatalities", "economic_loss_usd"],
    548: ["fatalities"],
    549: ["fatalities"],
    550: ["fatalities"],
    551: ["fatalities"],
    552: ["fatalities"],
    553: ["fatalities"],
    554: ["fatalities"],
    555: ["fatalities"],
    556: ["fatalities"],
    557: ["fatalities"],
    558: ["fatalities"],
    559: ["fatalities"],
    560: ["fatalities"],
    561: ["fatalities", "injured", "displaced"],
    562: ["fatalities", "injured"],
    563: ["fatalities"],
    564: ["fatalities"],
    565: ["fatalities", "displaced"],
    566: ["fatalities"],
    567: ["fatalities", "injured"],
    568: ["fatalities", "displaced", "economic_loss_usd"],
    569: ["fatalities"],
    570: ["fatalities"],
    571: ["fatalities", "displaced"],
    572: ["fatalities"],
    573: ["fatalities", "injured"],
    574: [],
    575: ["fatalities"],
    576: ["fatalities"],
    577: [],
    578: ["fatalities", "economic_loss_usd"],
    579: ["fatalities"],
    580: ["fatalities", "displaced", "economic_loss_usd"],
    581: ["fatalities"],
    582: ["fatalities", "economic_loss_usd"],
    583: ["fatalities"],
    584: ["fatalities", "displaced"],
    585: ["fatalities"],
    586: ["fatalities"],
    587: ["fatalities"],
    588: ["fatalities"],
    589: ["fatalities"],
    590: ["fatalities", "economic_loss_usd"],
    591: ["fatalities"],
    592: ["fatalities", "displaced"],
    593: ["fatalities"],
    594: ["fatalities"],
    595: ["fatalities"],
    596: ["fatalities"],
    597: ["fatalities"],
    598: ["fatalities", "injured"],
    599: ["fatalities"],
    600: ["fatalities"],
    601: ["fatalities", "displaced"],
    602: ["fatalities"],
    603: ["fatalities"],
    604: ["fatalities"],
    605: ["fatalities"],
    606: ["fatalities", "displaced", "economic_loss_usd"],
    607: ["fatalities"],
    608: [],
    609: ["fatalities"],
    610: ["fatalities", "displaced"],
    611: ["fatalities"],
    612: ["fatalities"],
    613: ["fatalities"],
    614: ["fatalities"],
    615: ["fatalities"],
    616: ["fatalities", "economic_loss_usd"],
    617: ["fatalities"],
    618: ["fatalities"],
    619: ["fatalities"],
}


def _cols(con):
    return {r[1] for r in con.execute("PRAGMA table_info(crises)")}


def plan(con):
    """Pending changes {row: {column: new value}}; raises ValueError on unexpected values."""
    unexpected = []
    rows = {r[0]: r[1:] for r in con.execute(
        "SELECT id, verification_status, data_sources_json, provenance"
        + (", check_level" if "check_level" in _cols(con) else ", NULL") + " FROM crises")}
    bulk = {r[0] for r in con.execute(
        "SELECT DISTINCT crisis_id FROM verification_log WHERE field_name = 'bulk_insert'")}
    checks = {}
    for cid, field in con.execute(
            "SELECT crisis_id, field_name FROM verification_log WHERE field_name <> 'bulk_insert'"):
        checks.setdefault(cid, set()).add(field)
    if bulk != set(BULK_FIELDS_VERIFIED):
        unexpected.append("the rows with a bulk_insert log entry are not the 163 of BULK_FIELDS_VERIFIED")
    if bulk & set(checks):
        unexpected.append(f"rows with both a bulk_insert and a field check: {sorted(bulk & set(checks))}")
    unverified = set(UNVERIFIED_ROWS)
    if unverified & (bulk | set(checks)):
        unexpected.append(f"'unverified' rows with log entries: {sorted(unverified & (bulk | set(checks)))}")
    invalid_rows = {cid for cid, _ in INVALID_CHECKS}
    pending = {}
    for cid, (status, sources, prov, level) in rows.items():
        valid = {f for f in checks.get(cid, ()) if (cid, f) not in INVALID_CHECKS
                 and not (f == "fatalities_issue" and (cid, "fatalities") in INVALID_CHECKS)}
        if valid:
            new_level = "checked"
        elif cid in bulk:
            new_level = "entered_with_source"
        elif cid in unverified or cid in invalid_rows:
            new_level = "unchecked"
        else:
            unexpected.append(f"row {cid}: no log entry and not in UNVERIFIED_ROWS")
            continue
        old_status = "unverified" if cid in unverified else "verified"
        new_status = STATUS_OF[new_level]
        change = {}
        if level != new_level:
            if level is not None and PREVIOUS_LEVELS.get(cid) != level:
                unexpected.append(f"row {cid}: check_level is {level!r}, expected NULL or {new_level!r}")
            change["check_level"] = new_level
        if status != new_status:
            if status != old_status:
                unexpected.append(f"row {cid}: verification_status is {status!r}, expected {old_status!r}")
            change["verification_status"] = new_status
        new_prov = _new_provenance(cid, prov, unexpected)
        if new_prov is not _UNCHANGED and new_prov != prov:
            change["provenance"] = new_prov
        new_sources = _new_sources(cid, sources, unexpected)
        if new_sources is not None and new_sources != sources:
            change["data_sources_json"] = new_sources
        if change:
            pending[cid] = change
    if unexpected:
        raise ValueError("nothing written; unexpected values:\n  " + "\n  ".join(unexpected))
    return pending


_UNCHANGED = object()


def _new_provenance(cid, prov, unexpected):
    """provenance (JSON {field: source name}) without the fields of invalid checks; NULL when empty."""
    invalid = {f for (c, f) in INVALID_CHECKS if c == cid}
    if not invalid:
        return _UNCHANGED
    d = json.loads(prov) if prov else {}
    if not isinstance(d, dict):
        unexpected.append(f"row {cid}: provenance is {prov!r}")
        return _UNCHANGED
    for f in invalid:
        d.pop(f, None)
    return json.dumps(d, ensure_ascii=False) if d else None


def _new_sources(cid, sources, unexpected):
    """data_sources_json after the change, or None when the row is not touched."""
    invalid = {f for (c, f) in INVALID_CHECKS if c == cid}
    if cid not in BULK_FIELDS_VERIFIED and not invalid:
        return None
    entries = json.loads(sources or "[]")
    for e in entries:
        fv = e.get("fields_verified")
        if cid in BULK_FIELDS_VERIFIED:
            target = BULK_FIELDS_VERIFIED[cid]
            if fv not in (ALL_FIVE, target):
                unexpected.append(f"row {cid}: fields_verified is {fv!r}, expected the five fields or {target!r}")
                return None
            e["fields_verified"] = target
        else:
            if not isinstance(fv, list):
                unexpected.append(f"row {cid}: fields_verified is {fv!r}")
                return None
            e["fields_verified"] = [f for f in fv if f not in invalid]
    if cid in BULK_FIELDS_VERIFIED and len(entries) != 1:
        unexpected.append(f"row {cid}: {len(entries)} source entries, expected 1")
        return None
    return json.dumps(entries, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=os.path.join(ROOT, "data", "crises_caps.db"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    con = sqlite3.connect(args.db)
    try:
        pending = plan(con)
    except ValueError as e:
        sys.exit(str(e))
    by_col = {}
    for change in pending.values():
        for col in change:
            by_col[col] = by_col.get(col, 0) + 1
    has_col = "check_level" in _cols(con)
    print(f"{len(pending)} rows to update {by_col}; column check_level {'present' if has_col else 'to add'}")
    if not args.dry_run and (pending or not has_col):
        with con:
            if not has_col:
                con.execute("ALTER TABLE crises ADD COLUMN check_level TEXT")
            for cid, change in pending.items():
                sets = ", ".join(f"{col} = ?" for col in change)
                con.execute(f"UPDATE crises SET {sets} WHERE id = ?", (*change.values(), cid))
    if not args.dry_run:
        print("check_level:", dict(con.execute("SELECT check_level, COUNT(*) FROM crises GROUP BY 1")))
        print("verification_status:", dict(con.execute(
            "SELECT verification_status, COUNT(*) FROM crises GROUP BY 1")))
    con.close()


if __name__ == "__main__":
    main()
