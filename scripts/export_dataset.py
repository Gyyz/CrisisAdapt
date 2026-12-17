#!/usr/bin/env python3
"""
Export the released part of CrisisDB-619 (data/crises_caps.db).

The release keeps exactly the fields that DATASHEET.md, section 9, marks as
released, and nothing else:

* dropped columns: lessons, complaints and their _original and _provenance
  copies (filled from fixed template sentences, not observations), a_g and a_c
  (search-engine snippets credited to the wrong pages, and phrases matched in
  the template text), a_u and a_t (copies of the taxonomy in
  core/aspect_taxonomy.py), llm_assisted_fields (wrong in every row), columns
  that are empty in every row, and the application's runtime columns;
* dropped tables: field_quarantine (template sentences), crosswalk_log
  (matching notes that describe EM-DAT records), alerts and knowledge_base
  (application tables, empty in the release);
* text written in Chinese (audit notes in verification_log, snippets in
  data_sources_json, one source name) is withheld: the cell, or the string
  inside the JSON value, becomes null. No translation is attempted.

Two things are written:

1. ``export(db, out_dir)``: the files of data/release/ (each released table as
   Parquet, JSONL and CSV, plus schema.json, README.md and MANIFEST.txt with
   the sha256 of every file the exporter writes). The output is deterministic:
   rerunning the exporter on the same database gives byte-identical files (no
   timestamps; the source database is identified by its sha256).
2. ``write_release_db(db, dest)``: a cleaned SQLite copy for the application
   (used by scripts/build_release.py). It holds the released columns and
   tables, plus the columns the application writes when a user enters a
   scenario of their own (empty in every compiled row) and the two empty
   application tables, so that the demonstration runs on it unchanged.

Every column and table of the source database must be listed below as
released, runtime or dropped; the exporter stops on any column it does not
know, so a new column cannot be released by accident.

Input. The exporter runs on the full working database (data/crises_caps.db in
the source repository, after the correction scripts of
scripts/README_corrections.md), which is not released. It cannot run on the
cleaned copy that the release ships as data/crises_caps.db (that copy lacks
the dropped columns and tables), and stops with a message if given it. The
sha256 of the database an export was made from is written to schema.json.

Usage
-----
    python3 scripts/export_dataset.py [--db PATH] [--out DIR]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

DEFAULT_DB = os.path.join(REPO_ROOT, "data", "crises_caps.db")
DEFAULT_OUT = os.path.join(REPO_ROOT, "data", "release")
SCHEMA_VERSION = "2.0.0"

# Labels for the origin of each released field (DATASHEET.md, section 9).
ENTERED = "entered by the author from English-language web references, with the help of a language model"
MODEL = "written with the help of a language model; not checked against a source"
FIGURE = "impact figure; see check_level for how far it was checked"
SYSTEM = "computed by the project's scripts"

NULL_SEMANTICS = (
    "Null means unknown, not recorded, or withheld (see the column notes). "
    "Empty strings and empty JSON lists also occur for 'not recorded'."
)

# ---------------------------------------------------------------------------
# crises: released columns, in output order
# ---------------------------------------------------------------------------
CRISES_RELEASED: Dict[str, Dict[str, Any]] = {
    "id": {"type": "integer", "primary_key": True, "origin": SYSTEM, "description": "Row id"},
    "name": {"type": "string", "origin": ENTERED, "description": "Event name, starting with its year"},
    "type": {"type": "string", "origin": ENTERED,
             "enum": ["Natural Disaster", "Epidemic", "Infectious Disease", "Industrial Disaster"],
             "description": "Broad type"},
    "crisis_category": {"type": "string", "origin": ENTERED, "description": "One of 17 categories"},
    "caps_subtype": {"type": "string", "origin": SYSTEM,
                     "description": "Subtype used by the taxonomy, derived from crisis_category"},
    "start_date": {"type": "string", "format": "date", "origin": ENTERED,
                   "note": "Dates ending in -01-01 may stand for an unknown day and month (38 rows)"},
    "end_date": {"type": "string", "format": "date", "nullable": True, "origin": ENTERED},
    "location": {"type": "string", "nullable": True, "origin": ENTERED},
    "geographic_scope": {"type": "string", "nullable": True, "origin": ENTERED},
    "affected_countries": {"type": "string", "nullable": True, "origin": ENTERED,
                           "warning": "Encoded inconsistently (JSON list or comma-separated text); "
                                      "use the crisis_country table"},
    "severity": {"type": "integer", "minimum": 1, "maximum": 5,
                 "origin": "assigned with the help of a language model, without a codebook",
                 "description": "Severity on a 1-5 scale"},
    "fatalities": {"type": "integer", "nullable": True, "origin": FIGURE,
                   "note": "9 cells held text in the database and are null in the export"},
    "fatalities_num": {"type": "integer", "nullable": True, "origin": FIGURE,
                       "description": "Numeric copy of fatalities"},
    "injured": {"type": "integer", "nullable": True, "origin": FIGURE},
    "displaced": {"type": "integer", "nullable": True, "origin": FIGURE},
    "affected_population": {"type": "integer", "nullable": True, "origin": FIGURE,
                            "note": "3 cells held text in the database and are null in the export"},
    "economic_loss_usd": {"type": "string", "nullable": True, "origin": FIGURE,
                          "warning": "Free text mixing value, currency and year"},
    "economic_loss_usd_num": {"type": "number", "nullable": True, "origin": SYSTEM,
                              "description": "Number parsed from economic_loss_usd (USD)"},
    "economic_loss_usd_year": {"type": "integer", "nullable": True, "origin": SYSTEM,
                               "description": "Year parsed from economic_loss_usd"},
    "economic_loss_value": {"type": "number", "nullable": True, "origin": SYSTEM,
                            "description": "Same as economic_loss_usd_num"},
    "economic_loss_currency": {"type": "string", "nullable": True, "origin": SYSTEM, "enum": ["USD", None]},
    "economic_loss_ref_year": {"type": "integer", "nullable": True, "origin": SYSTEM,
                               "description": "Same as economic_loss_usd_year"},
    "fatalities_original": {"type": "string", "nullable": True, "origin": ENTERED,
                            "description": "Value before the April 2026 check, where the check changed it"},
    "injured_original": {"type": "string", "nullable": True, "origin": ENTERED,
                         "description": "Value before the April 2026 check"},
    "displaced_original": {"type": "string", "nullable": True, "origin": ENTERED,
                           "description": "Value before the April 2026 check"},
    "economic_loss_usd_original": {"type": "string", "nullable": True, "origin": ENTERED,
                                   "description": "Value before the April 2026 check"},
    "description": {"type": "string", "origin": MODEL, "description": "One- or two-sentence summary"},
    "detailed_narrative": {"type": "string", "nullable": True, "origin": MODEL},
    "root_cause": {"type": "string", "nullable": True, "origin": MODEL, "note": "Empty in 163 rows"},
    "resolution_summary": {"type": "string", "nullable": True, "origin": MODEL, "note": "Empty in 163 rows"},
    "long_term_impact": {"type": "string", "nullable": True, "origin": MODEL, "note": "Empty in 163 rows"},
    "response_organizations": {"type": "string", "nullable": True, "origin": MODEL,
                               "description": "Free text; see the crisis_organization table"},
    "prepared_items": {"type": "string", "encoding": "json", "nullable": True,
                       "origin": "generated with the help of a language model; not observed",
                       "description": "Supplies grouped by heading; '[]' in 163 rows"},
    "data_sources": {"type": "string", "nullable": True, "origin": ENTERED,
                     "description": "Free-text list of sources; 166 of the 376 non-empty cells contain a URL "
                                    "(the 163 rows entered on 2026-04-23 and 3 others), the others name "
                                    "sources without one. Use data_sources_json for structured sources"},
    "data_sources_json": {"type": "string", "encoding": "json-array-of-objects", "nullable": True,
                          "origin": "author's notes on the cited page",
                          "description": "[{tier, name, url, accessed_date, fields_verified, raw_snippet}]",
                          "note": "raw_snippet (and one name) written in Chinese is null; source pages keep "
                                  "their own licences"},
    "provenance": {"type": "string", "encoding": "json", "nullable": True,
                   "origin": "author's notes", "description": "Source named for each checked field"},
    "check_level": {"type": "string", "origin": SYSTEM,
                    "enum": ["checked", "entered_with_source", "unchecked"],
                    "description": "checked: at least one impact figure was checked against a cited page "
                                   "(a valid verification_log entry); entered_with_source: inserted on "
                                   "2026-04-23 with one cited source and no separate check; unchecked: no check"},
    "verification_status": {"type": "string", "origin": SYSTEM,
                            "enum": ["verified", "entered_with_source", "unverified"],
                            "description": "Follows check_level (verified = checked)"},
    "verification_date": {"type": "string", "nullable": True, "origin": SYSTEM},
    "known_issue": {"type": "string", "nullable": True, "origin": "December 2026 audit",
                    "description": "A doubt about the row that was recorded instead of guessed"},
    "is_duplicate_of": {"type": "integer", "nullable": True, "origin": "author's review, corrected December 2026",
                        "description": "Row chosen to represent the same event; null for that row"},
    "emdat_disno": {"type": "string", "nullable": True,
                    "origin": "automatic match on year, type and country, reviewed December 2026",
                    "description": "EM-DAT event number (DisNo), an identifier only; no EM-DAT data are included"},
    "emdat_match": {"type": "string", "nullable": True, "origin": SYSTEM, "enum": ["checked", "automatic", None],
                    "description": "checked: compared with the EM-DAT record and found to be the same event; "
                                   "automatic: not confirmed; null: no identifier"},
}

# Columns the application writes for a scenario entered by a user. They are
# kept, empty, in the SQLite copy for the application only (write_release_db),
# and are not part of the exported files.
CRISES_RUNTIME = {
    "status": "constant 'completed' for compiled rows",
    "analysis_result": "empty in every compiled row",
    "summary": "empty in every compiled row",
    "predicted_aspects": "'{}' in every compiled row",
    "matched_aspects": "'{}' in every compiled row",
    "adaptation_result": "'{}' in every compiled row",
    "created_at": "time the row was written to the database",
    "updated_at": "time the row was last written",
    "lessons": "null in every compiled row of the copy (the content is not released)",
    "complaints": "null in every compiled row of the copy (the content is not released)",
}
# Runtime columns whose compiled-row content is removed in the copy.
RUNTIME_NULLED = ("lessons", "complaints")

CRISES_DROPPED = {
    "lessons": "filled by scripts/verify/update_lessons_complaints.py from fixed sentences per category",
    "complaints": "filled by scripts/verify/update_lessons_complaints.py from fixed sentences per category",
    "lessons_original": "earlier template text",
    "complaints_original": "earlier template text",
    "lessons_provenance": "quarantine flag of the template text",
    "complaints_provenance": "quarantine flag of the template text",
    "a_g": "copied from the template complaints, and search-engine snippets credited to the wrong pages",
    "a_c": "search-engine snippets credited to the wrong pages, and phrases matched in the template text",
    "a_u": "copy of the universal aspects of core/aspect_taxonomy.py",
    "a_t": "copy of the type-shared template of core/aspect_taxonomy.py",
    "llm_assisted_fields": "says 'lessons,complaints' in every row, which is wrong (see DATASHEET.md, section 9)",
    "economic_loss_adj_year": "empty in every row",
    "economic_loss_ci_low": "empty in every row",
    "economic_loss_ci_high": "empty in every row",
    "glide_number": "empty in every row",
    "narrative_variants": "empty in every row (see crisis_narrative_variant)",
    "figure_uncertainty_low": "empty in every row",
    "figure_uncertainty_high": "empty in every row",
    "dual_authority_tolls": "empty in every row",
}
# Columns that must be empty in every row before they are dropped as empty.
MUST_BE_EMPTY = ("economic_loss_adj_year", "economic_loss_ci_low", "economic_loss_ci_high", "glide_number",
                 "narrative_variants", "figure_uncertainty_low", "figure_uncertainty_high", "dual_authority_tolls")

# ---------------------------------------------------------------------------
# Other tables
# ---------------------------------------------------------------------------
VERIFICATION_LOG_RELEASED: Dict[str, Dict[str, Any]] = {
    "id": {"type": "integer", "primary_key": True},
    "crisis_id": {"type": "integer", "foreign_key": "crises.id"},
    "verified_at": {"type": "string", "format": "date-time"},
    "field_name": {"type": "string",
                   "note": "'bulk_insert' marks the insertion of the 163 rows entered on 2026-04-23; "
                           "it is not a check"},
    "counts_as_check": {"type": "boolean", "origin": SYSTEM, "derived": True,
                        "description": "True if check_level counts this entry as a check: not a bulk_insert "
                                       "entry and not one of the checks that used a page about another event "
                                       "(scripts/correct_figures.py, INVALID_CHECKS)"},
    "source_tier": {"type": "string", "enum": ["A", "B", "C"],
                    "warning": "364 of the 650 tier-A entries cite an English Wikipedia page, not the agency"},
    "source_name": {"type": "string", "nullable": True},
    "source_url": {"type": "string", "nullable": True},
    "domain": {"type": "string", "nullable": True},
    "url_pinning_status": {"type": "string", "enum": ["live_page", "wikipedia_unpinned", "static_doc"],
                           "note": "Wikipedia links are not pinned to a revision"},
    "db_value_before": {"type": "string", "nullable": True},
    "source_value": {"type": "string", "nullable": True, "note": "null where the value was written in Chinese"},
    "adopted_value": {"type": "string", "nullable": True},
    "action": {"type": "string", "enum": ["confirmed", "overwritten", "flagged"]},
    "notes": {"type": "string", "nullable": True,
              "note": "The author's notes; null where they were written in Chinese"},
}
VERIFICATION_LOG_DROPPED = {"content_hash": "empty in every row", "archive_url": "empty in every row"}

CRISIS_COUNTRY: Dict[str, Dict[str, Any]] = {
    "id": {"type": "integer", "primary_key": True},
    "crisis_id": {"type": "integer", "foreign_key": "crises.id"},
    "iso3": {"type": "string", "nullable": True},
    "country_name": {"type": "string"},
    "role": {"type": "string", "enum": ["primary", "affected"]},
}
CRISIS_ORGANIZATION: Dict[str, Dict[str, Any]] = {
    "id": {"type": "integer", "primary_key": True},
    "crisis_id": {"type": "integer", "foreign_key": "crises.id"},
    "name": {"type": "string", "origin": "split from response_organizations"},
    "role": {"type": "string", "nullable": True},
}
CRISIS_SOURCE: Dict[str, Dict[str, Any]] = {
    "id": {"type": "integer", "primary_key": True},
    "crisis_id": {"type": "integer", "foreign_key": "crises.id"},
    "source_url": {"type": "string"},
    "tier": {"type": "string", "nullable": True, "enum": ["A", "B", "C", None]},
    "accessed_at": {"type": "string", "nullable": True},
    "domain": {"type": "string", "nullable": True},
}
CRISIS_NARRATIVE_VARIANT: Dict[str, Dict[str, Any]] = {
    "id": {"type": "integer", "primary_key": True},
    "crisis_id": {"type": "integer", "foreign_key": "crises.id"},
    "jurisdiction": {"type": "string"},
    "language": {"type": "string", "nullable": True},
    "source_url": {"type": "string", "nullable": True},
    "summary": {"type": "string", "nullable": True, "note": "Empty: placeholders, never filled by a model"},
    "fatality_low": {"type": "integer", "nullable": True},
    "fatality_high": {"type": "integer", "nullable": True},
    "status": {"type": "string", "enum": ["pending_research"]},
    "rationale": {"type": "string", "nullable": True, "origin": "author's note on why the event is contested"},
    "created_at": {"type": "string"},
    "updated_at": {"type": "string"},
}

# table -> (released columns, columns dropped with reason, purpose)
RELEASED_TABLES: Dict[str, Tuple[Dict[str, Dict[str, Any]], Dict[str, str], str]] = {
    "crises": (CRISES_RELEASED, CRISES_DROPPED, "one row per compiled crisis; some events have several linked rows"),
    "verification_log": (VERIFICATION_LOG_RELEASED, VERIFICATION_LOG_DROPPED,
                         "the April 2026 checks of impact figures, one entry per field and source"),
    "crisis_country": (CRISIS_COUNTRY, {}, "countries of each crisis"),
    "crisis_organization": (CRISIS_ORGANIZATION, {}, "responding organisations of each crisis"),
    "crisis_source": (CRISIS_SOURCE, {}, "source URLs of each crisis"),
    "crisis_narrative_variant": (CRISIS_NARRATIVE_VARIANT, {},
                                 "empty placeholders for per-jurisdiction accounts of 37 rows (8 contested events; "
                                 "28 of the rows are national COVID-19 rows)"),
}
DROPPED_TABLES = {
    "field_quarantine": "template sentences removed from lessons and complaints",
    "crosswalk_log": "notes of the EM-DAT matching, which describe EM-DAT records",
}
APP_TABLES = {"alerts": "application table; emptied", "knowledge_base": "application table; empty"}
SQLITE_INTERNAL = {"sqlite_sequence"}

_INT_COLS = {"id", "crisis_id", "severity", "fatalities", "injured", "displaced", "affected_population",
             "fatalities_num", "economic_loss_usd_year", "economic_loss_ref_year", "is_duplicate_of",
             "fatality_low", "fatality_high"}
_FLOAT_COLS = {"economic_loss_usd_num", "economic_loss_value"}

_CJK = re.compile(r"[　-〿㐀-䶿一-鿿豈-﫿＀-￯]")
# Text columns whose cell is nulled when it contains Chinese text.
_TEXT_WITHHELD = {"verification_log": ("notes", "source_value", "source_name")}
# JSON columns in which Chinese strings are replaced by null.
_JSON_WITHHELD = {"crises": ("data_sources_json", "provenance")}


def has_cjk(text: Any) -> bool:
    return isinstance(text, str) and bool(_CJK.search(text))


def _strip_cjk(value: Any) -> Tuple[Any, int]:
    """JSON value with every string containing Chinese text replaced by None."""
    if isinstance(value, str):
        return (None, 1) if has_cjk(value) else (value, 0)
    if isinstance(value, list):
        out, n = [], 0
        for v in value:
            v2, k = _strip_cjk(v)
            out.append(v2)
            n += k
        return out, n
    if isinstance(value, dict):
        out, n = {}, 0
        for key, v in value.items():
            v2, k = _strip_cjk(v)
            out[key] = v2
            n += k
        return out, n
    return value, 0


def _columns(con: sqlite3.Connection, table: str) -> List[str]:
    return [r[1] for r in con.execute(f"PRAGMA table_info({table})")]


RELEASE_COPY_MESSAGE = (
    "{path} is the cleaned release copy of the database (it has no {missing}). "
    "This script runs only on the full working database, which is not released; "
    "see scripts/README_corrections.md and DATASHEET.md, Q4.3.")


def is_release_copy(con: sqlite3.Connection) -> Optional[str]:
    """Name of a dropped table or column that is absent if ``con`` is the cleaned
    release copy written by write_release_db, else None."""
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if "crises" not in tables:
        return None
    for table in DROPPED_TABLES:
        if table not in tables:
            return f"table {table}"
    cols = set(_columns(con, "crises"))
    for col in CRISES_DROPPED:
        if col not in cols:
            return f"column crises.{col}"
    return None


def check_classification(con: sqlite3.Connection, path: str = "the database") -> None:
    """Stop unless every table and column of the database is classified above."""
    missing = is_release_copy(con)
    if missing:
        raise SystemExit(RELEASE_COPY_MESSAGE.format(path=path, missing=missing))
    problems = []
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    known = set(RELEASED_TABLES) | set(DROPPED_TABLES) | set(APP_TABLES) | SQLITE_INTERNAL
    problems += [f"table {t} is not classified" for t in sorted(tables - known)]
    problems += [f"table {t} is missing" for t in sorted(set(RELEASED_TABLES) - tables)]
    for table, (released, dropped, _) in RELEASED_TABLES.items():
        if table not in tables:
            continue
        cols = set(_columns(con, table))
        derived = {c for c, spec in released.items() if spec.get("derived")}
        runtime = set(CRISES_RUNTIME) if table == "crises" else set()
        unknown = cols - (set(released) - derived) - set(dropped) - runtime
        problems += [f"{table}.{c} is not classified" for c in sorted(unknown)]
        problems += [f"{table}.{c} is missing" for c in sorted((set(released) - derived) - cols)]
    for col in MUST_BE_EMPTY:
        n = con.execute(f"SELECT COUNT(*) FROM crises WHERE {col} IS NOT NULL AND {col} <> ''").fetchone()[0]
        if n:
            problems.append(f"crises.{col} is dropped as empty but has {n} values")
    if problems:
        raise SystemExit("export stopped:\n  " + "\n  ".join(problems))


def _counts_as_check(crisis_id: int, field: str) -> bool:
    from scripts.correct_figures import INVALID_CHECKS
    if field == "bulk_insert":
        return False
    if (crisis_id, field) in INVALID_CHECKS:
        return False
    if field == "fatalities_issue" and (crisis_id, "fatalities") in INVALID_CHECKS:
        return False
    return True


def write_release_db(src: str, dest: str) -> Dict[str, int]:
    """Write the cleaned SQLite copy (released tables and columns, runtime columns
    emptied, Chinese text withheld) to ``dest``. Returns counts of what was removed."""
    if os.path.abspath(src) == os.path.abspath(dest):
        raise SystemExit("write_release_db: destination is the source database")
    src_con = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
    try:
        check_classification(src_con, src)
    finally:
        src_con.close()
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    if os.path.exists(dest):
        os.remove(dest)
    shutil.copyfile(src, dest)
    counts: Dict[str, int] = {}
    con = sqlite3.connect(dest)
    try:
        with con:
            for table in DROPPED_TABLES:
                con.execute(f"DROP TABLE IF EXISTS {table}")
            for table in APP_TABLES:
                counts[f"{table}_rows_removed"] = con.execute(f"DELETE FROM {table}").rowcount
            for col in RUNTIME_NULLED:
                counts[f"crises.{col}_nulled"] = con.execute(
                    f"UPDATE crises SET {col} = NULL WHERE {col} IS NOT NULL").rowcount
            for table, cols in _TEXT_WITHHELD.items():
                for col in cols:
                    rows = [(rid, v) for rid, v in con.execute(f"SELECT id, {col} FROM {table}") if has_cjk(v)]
                    for rid, _ in rows:
                        con.execute(f"UPDATE {table} SET {col} = NULL WHERE id = ?", (rid,))
                    counts[f"{table}.{col}_withheld"] = len(rows)
            for table, cols in _JSON_WITHHELD.items():
                for col in cols:
                    n_cells = n_strings = 0
                    for rid, v in list(con.execute(f"SELECT id, {col} FROM {table}")):
                        if not has_cjk(v):
                            continue
                        stripped, k = _strip_cjk(json.loads(v))
                        con.execute(f"UPDATE {table} SET {col} = ? WHERE id = ?",
                                    (json.dumps(stripped, ensure_ascii=False), rid))
                        n_cells += 1
                        n_strings += k
                    counts[f"{table}.{col}_cells_with_withheld_text"] = n_cells
                    counts[f"{table}.{col}_strings_withheld"] = n_strings
            for table, (_, dropped, _) in RELEASED_TABLES.items():
                for col in dropped:
                    if table == "crises" and col in CRISES_RUNTIME:
                        continue
                    con.execute(f"ALTER TABLE {table} DROP COLUMN {col}")
        con.execute("VACUUM")
        leftover = cjk_cells(con)
        if leftover:
            raise SystemExit(f"Chinese text left in the copy: {leftover[:10]}")
    finally:
        con.close()
    return counts


def cjk_cells(con: sqlite3.Connection) -> List[Tuple[str, str, Any]]:
    """(table, column, row id) of every text cell that contains Chinese text."""
    found = []
    for (table,) in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall():
        for col in _columns(con, table):
            for rid, v in con.execute(f"SELECT rowid, [{col}] FROM [{table}]"):
                if has_cjk(v):
                    found.append((table, col, rid))
    return found


def _read_released(con: sqlite3.Connection, table: str) -> pd.DataFrame:
    released = RELEASED_TABLES[table][0]
    stored = [c for c, spec in released.items() if not spec.get("derived")]
    df = pd.read_sql_query(f"SELECT {', '.join(stored)} FROM {table} ORDER BY id", con)
    if table == "verification_log":
        df.insert(stored.index("field_name") + 1, "counts_as_check",
                  [_counts_as_check(int(c), f) for c, f in zip(df["crisis_id"], df["field_name"])])
    for col in df.columns:
        if col in _INT_COLS or col in _FLOAT_COLS:
            kind = "Int64" if col in _INT_COLS else "Float64"
            coerced = pd.to_numeric(df[col], errors="coerce").astype(kind)
            lost = int(df[col].notna().sum() - coerced.notna().sum())
            if lost:
                print(f"    {table}.{col}: {lost} non-numeric value(s) exported as null")
            df[col] = coerced
    return df[list(released)]


def _py(v: Any) -> Any:
    """Plain Python value for JSON: None for missing values, int/float/bool for numpy scalars."""
    if v is None or v is pd.NA:
        return None
    if isinstance(v, float) and v != v:
        return None
    if hasattr(v, "item"):
        return v.item()
    return v


def _write_jsonl(df: pd.DataFrame, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for record in df.to_dict(orient="records"):
            clean = {k: _py(v) for k, v in record.items()}
            f.write(json.dumps(clean, ensure_ascii=False, sort_keys=True))
            f.write("\n")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def export(db_path: str, out_dir: str) -> List[str]:
    """Write the release files to ``out_dir``; returns their paths (MANIFEST.txt last)."""
    if not os.path.exists(db_path):
        raise SystemExit(f"Database not found: {db_path}")
    src_con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        check_classification(src_con, db_path)  # before anything is written
    finally:
        src_con.close()
    os.makedirs(out_dir, exist_ok=True)
    source_sha = _sha256(db_path)
    artifacts: List[str] = []
    rows: Dict[str, int] = {}
    with tempfile.TemporaryDirectory() as tmp:
        clean_db = os.path.join(tmp, "clean.db")
        withheld = write_release_db(db_path, clean_db)
        con = sqlite3.connect(clean_db)
        try:
            for table in RELEASED_TABLES:
                df = _read_released(con, table)
                rows[table] = len(df)
                for ext in ("parquet", "jsonl", "csv"):
                    path = os.path.join(out_dir, f"{table}.{ext}")
                    if ext == "parquet":
                        df.to_parquet(path, index=False, engine="pyarrow", compression="snappy")
                    elif ext == "jsonl":
                        _write_jsonl(df, path)
                    else:
                        df.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)
                    artifacts.append(path)
                print(f"  {table}: {len(df):>5d} rows, {len(df.columns)} columns -> parquet/jsonl/csv")
        finally:
            con.close()

    schema_path = os.path.join(out_dir, "schema.json")
    with open(schema_path, "w", encoding="utf-8") as f:
        json.dump(_schema_doc(source_sha, rows), f, indent=2, sort_keys=True, ensure_ascii=False)
        f.write("\n")
    artifacts.append(schema_path)

    readme_path = os.path.join(out_dir, "README.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(render_readme(rows, withheld))
    artifacts.append(readme_path)

    manifest_path = os.path.join(out_dir, "MANIFEST.txt")
    lines = [
        "# CrisisDB-619 release manifest (written by scripts/export_dataset.py)",
        f"# Source database: data/crises_caps.db, sha256 {source_sha}",
        "# sha256  bytes  file",
    ]
    for path in sorted(artifacts):
        lines.append(f"{_sha256(path)}  {os.path.getsize(path):>9d}  {os.path.relpath(path, out_dir)}")
    with open(manifest_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    artifacts.append(manifest_path)
    print(f"Wrote {len(artifacts)} files to {out_dir}")
    for key, n in sorted(withheld.items()):
        print(f"  {key}: {n}")
    return artifacts


def _schema_doc(source_sha: str, rows: Dict[str, int]) -> Dict[str, Any]:
    return {
        "dataset": "CrisisDB-619",
        "version": SCHEMA_VERSION,
        "source_database_sha256": source_sha,
        "null_semantics": NULL_SEMANTICS,
        "provenance": "DATASHEET.md, section 9, gives the origin of every field and the fields not released",
        "tables": {
            table: {
                "purpose": purpose,
                "rows": rows[table],
                "columns": {c: spec for c, spec in released.items()},
                "not_released": dropped,
            }
            for table, (released, dropped, purpose) in RELEASED_TABLES.items()
        },
        "tables_not_released": dict(DROPPED_TABLES, **APP_TABLES),
    }


def render_readme(rows: Dict[str, int], withheld: Dict[str, int]) -> str:
    n_notes = withheld.get("verification_log.notes_withheld", 0)
    n_snip = withheld.get("crises.data_sources_json_strings_withheld", 0)
    table_lines = "\n".join(
        f"| `{t}` | {rows[t]} | {RELEASED_TABLES[t][2]} |" for t in RELEASED_TABLES)
    return f"""# CrisisDB-619: released files

Generated by `scripts/export_dataset.py` from the full working database
(`data/crises_caps.db` of the source repository, after the corrections of
`scripts/README_corrections.md`; its sha256 is in `schema.json`). That
database is not released. The `data/crises_caps.db` of the release is the
cleaned copy written from it by `scripts/build_release.py`, holding only the
released fields; the exporter and the correction scripts cannot be rerun on
it. Each table is given as Parquet, JSONL and CSV with the same content. `schema.json` lists
every column with its type and origin, and the columns that are not released;
`MANIFEST.txt` gives the sha256 of every file written by the exporter.

| Table | Rows | Content |
|---|---:|---|
{table_lines}

```python
import pandas as pd
crises = pd.read_parquet("data/release/crises.parquet")
```

## Read before use

* The data were compiled by the author from English-language web references
  (mostly English Wikipedia) with the help of a language model. Narratives,
  severity and `prepared_items` were written or assigned with model help and
  were not checked. `check_level` says how far the impact figures of each row
  were checked; `known_issue` records doubts that were not resolved.
* Some events have several rows: `is_duplicate_of` links each of them to the
  row that represents the event (the rows with no link are one per event).
* `emdat_disno` holds EM-DAT event numbers as identifiers only, with
  `emdat_match` saying whether the match was checked. No EM-DAT data are
  included; obtain EM-DAT under its own licence (EM-DAT, CRED / UCLouvain,
  Brussels, Belgium, www.emdat.be).
* Not released: the `lessons` and `complaints` columns and every column
  derived from them. They were filled from fixed template sentences and are
  not observations.
* Text written in Chinese is withheld (null): {n_notes} notes of
  `verification_log` and {n_snip} snippets in `data_sources_json`, among
  others (see DATASHEET.md, section 9).
* Sources are mostly English, large events are over-represented, and minor
  events are missing. See DATASHEET.md for the known errors and their
  corrections.

## Licence

See LICENSE, section B, and the attribution notes in the top-level README.
The pages listed in `data_sources_json` and `crisis_source` keep their own
licences.
"""


def main() -> int:
    ap = argparse.ArgumentParser(description="Export the released part of CrisisDB-619.")
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    export(args.db, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
