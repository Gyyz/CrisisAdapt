#!/usr/bin/env python3
"""
Write the counts that the documents (DATASHEET.md, README, paper) state about
data/crises_caps.db to data/audits/counts_2026-12.json, each with the SQL that
measures it. Run it after the correction scripts listed in
scripts/README_corrections.md. Read-only on the database.

    python3 scripts/db_counts.py [--db PATH] [--out PATH]
"""
import argparse
import json
import os
import sqlite3
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# (key, what it measures, SQL). Queries returning one value give a number,
# two columns give a {key: value} mapping.
QUERIES = [
    ("rows", "rows in crises", "SELECT COUNT(*) FROM crises"),
    ("columns_crises", "columns of the crises table",
     "SELECT COUNT(*) FROM pragma_table_info('crises')"),
    ("categories", "distinct crisis_category values",
     "SELECT COUNT(DISTINCT crisis_category) FROM crises"),
    ("rows_per_category", "rows per crisis_category",
     "SELECT crisis_category, COUNT(*) FROM crises GROUP BY crisis_category ORDER BY COUNT(*) DESC, crisis_category"),
    ("types", "distinct type values", "SELECT COUNT(DISTINCT type) FROM crises"),
    ("rows_per_type", "rows per type",
     "SELECT type, COUNT(*) FROM crises GROUP BY type ORDER BY COUNT(*) DESC, type"),
    ("severity_distribution", "rows per severity (1-5)",
     "SELECT severity, COUNT(*) FROM crises GROUP BY severity ORDER BY severity"),
    ("severity_4_or_5", "rows with severity 4 or 5",
     "SELECT COUNT(*) FROM crises WHERE severity >= 4"),
    ("start_year_periods", "rows by start year: before 1970, 1970-2024, 2025 or later",
     "SELECT CASE WHEN CAST(substr(start_date, 1, 4) AS INTEGER) < 1970 THEN 'before 1970' "
     "WHEN CAST(substr(start_date, 1, 4) AS INTEGER) <= 2024 THEN '1970-2024' ELSE '2025 or later' END AS p, "
     "COUNT(*) FROM crises GROUP BY p ORDER BY p"),
    ("earliest_start_date", "earliest start_date", "SELECT MIN(start_date) FROM crises"),
    ("linked_rows", "rows linked to another row of the same event (is_duplicate_of set)",
     "SELECT COUNT(*) FROM crises WHERE is_duplicate_of IS NOT NULL"),
    ("events", "distinct events: rows with no link (each event has exactly one such row, "
               "checked by scripts/correct_duplicate_links.py)",
     "SELECT COUNT(*) FROM crises WHERE is_duplicate_of IS NULL"),
    ("events_with_several_rows", "events described by two or more rows",
     "WITH RECURSIVE r(id, root) AS (SELECT id, id FROM crises WHERE is_duplicate_of IS NULL "
     "UNION ALL SELECT c.id, r.root FROM crises c JOIN r ON c.is_duplicate_of = r.id) "
     "SELECT COUNT(*) FROM (SELECT root FROM r GROUP BY root HAVING COUNT(*) > 1)"),
    ("check_level", "rows per check_level",
     "SELECT COALESCE(check_level, 'NULL'), COUNT(*) FROM crises GROUP BY 1 ORDER BY 1"),
    ("verification_status", "rows per verification_status",
     "SELECT COALESCE(verification_status, 'NULL'), COUNT(*) FROM crises GROUP BY 1 ORDER BY 1"),
    ("rows_with_data_sources_json", "rows with a non-empty data_sources_json",
     "SELECT COUNT(*) FROM crises WHERE data_sources_json IS NOT NULL AND data_sources_json NOT IN ('', '[]')"),
    ("rows_with_known_issue", "rows with a known_issue note",
     "SELECT COUNT(*) FROM crises WHERE known_issue IS NOT NULL"),
    ("emdat_identifiers", "rows with an EM-DAT event number", "SELECT COUNT(emdat_disno) FROM crises"),
    ("emdat_distinct", "distinct EM-DAT event numbers", "SELECT COUNT(DISTINCT emdat_disno) FROM crises"),
    ("emdat_match", "rows per emdat_match",
     "SELECT COALESCE(emdat_match, 'NULL'), COUNT(*) FROM crises GROUP BY 1 ORDER BY 1"),
    ("emdat_removed_on_review", "EM-DAT identifiers removed by scripts/correct_emdat_ids.py (crosswalk_log)",
     "SELECT COUNT(*) FROM crosswalk_log WHERE external_system = 'EM-DAT' AND action = 'rejected_on_review'"),
    ("glide_numbers", "rows with a GLIDE number", "SELECT COUNT(glide_number) FROM crises"),
    ("verification_log_rows", "rows in verification_log", "SELECT COUNT(*) FROM verification_log"),
    ("verification_log_by_field", "verification_log rows per field_name",
     "SELECT field_name, COUNT(*) FROM verification_log GROUP BY field_name ORDER BY field_name"),
    ("verification_log_tier_a", "verification_log rows with source_tier 'A'",
     "SELECT COUNT(*) FROM verification_log WHERE source_tier = 'A'"),
    ("verification_log_tier_a_wikipedia", "tier-A verification_log rows whose URL is a Wikipedia page (English or Simple English)",
     "SELECT COUNT(*) FROM verification_log WHERE source_tier = 'A' AND source_url LIKE '%wikipedia.org%'"),
    ("verification_log_wikipedia_unpinned", "verification_log rows with url_pinning_status 'wikipedia_unpinned'",
     "SELECT COUNT(*) FROM verification_log WHERE url_pinning_status = 'wikipedia_unpinned'"),
    ("field_quarantine_cells", "cells in field_quarantine", "SELECT COUNT(*) FROM field_quarantine"),
    ("fatalities_text_cells", "fatalities cells holding text rather than a number",
     "SELECT COUNT(*) FROM crises WHERE typeof(fatalities) = 'text'"),
    ("affected_population_text_cells", "affected_population cells holding text rather than a number",
     "SELECT COUNT(*) FROM crises WHERE typeof(affected_population) = 'text'"),
    ("narrative_variants", "rows in crisis_narrative_variant", "SELECT COUNT(*) FROM crisis_narrative_variant"),
    ("narrative_variant_events", "rows of crises with a narrative variant",
     "SELECT COUNT(DISTINCT crisis_id) FROM crisis_narrative_variant"),
    ("crisis_source_rows", "rows in crisis_source", "SELECT COUNT(*) FROM crisis_source"),
    ("crisis_country_rows", "rows in crisis_country", "SELECT COUNT(*) FROM crisis_country"),
    ("crisis_organization_rows", "rows in crisis_organization", "SELECT COUNT(*) FROM crisis_organization"),
    ("crosswalk_log_actions", "crosswalk_log rows per action",
     "SELECT action, COUNT(*) FROM crosswalk_log GROUP BY action ORDER BY action"),
    ("lessons_distinct", "distinct non-NULL lessons values",
     "SELECT COUNT(DISTINCT lessons) FROM crises"),
    ("complaints_distinct", "distinct non-NULL complaints values",
     "SELECT COUNT(DISTINCT complaints) FROM crises"),
]


def _value(con, sql):
    rows = con.execute(sql).fetchall()
    if len(rows) == 1 and len(rows[0]) == 1:
        return rows[0][0]
    return {str(k): v for k, v in rows}


def split_counts(con, split_path):
    """Test/pool sizes and how many test rows share an event with a pool row."""
    split = json.loads(open(split_path).read())
    test = set(split["test_ids"])
    from core.similarity import expand_with_duplicates  # the expansion retrieval uses
    links = dict(con.execute("SELECT id, is_duplicate_of FROM crises"))
    root = {}
    for i in links:
        j, seen = i, set()
        while links[j] is not None and j not in seen:
            seen.add(j)
            j = links[j]
        root[i] = j
    events_of_test = {root[i] for i in test}
    pool_rows_in_test_events = sorted(i for i in links if i not in test and root[i] in events_of_test)
    return {
        "test_crises": len(test),
        "pool_rows": len(links) - len(test),
        "test_events": len(events_of_test),
        "pool_rows_excluded_as_same_event_as_a_test_crisis": len(pool_rows_in_test_events),
        "excluded_rows_by_expand_with_duplicates": len(set(expand_with_duplicates(test)) - test),
        "how": "eval/train_test_split.json test_ids; events by following is_duplicate_of to the row with no "
               "link; core.similarity.expand_with_duplicates gives the rows held out with the test crises",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=os.path.join(ROOT, "data", "crises_caps.db"))
    ap.add_argument("--split", default=os.path.join(ROOT, "eval", "train_test_split.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "audits", "counts_2026-12.json"))
    args = ap.parse_args()
    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if "crises" in tables and "crosswalk_log" not in tables:
        sys.exit(f"{args.db} is the cleaned release copy of the database (it has no table crosswalk_log). "
                 "db_counts.py measures the full working database, which is not released; see "
                 "scripts/README_corrections.md and DATASHEET.md, Q4.3.")
    counts = {key: {"what": what, "sql": sql, "value": _value(con, sql)} for key, what, sql in QUERIES}
    os.environ.setdefault("CRISISADAPT_DB", os.path.abspath(args.db))
    counts["split"] = {"what": "evaluation split", "value": split_counts(con, args.split)}
    con.close()
    out = {
        "database": os.path.relpath(os.path.abspath(args.db), ROOT),
        "measured_after": ["scripts/correct_mislabelled_rows.py", "scripts/correct_duplicate_links.py",
                           "scripts/correct_figures.py", "scripts/correct_emdat_ids.py",
                           "scripts/add_check_level.py"],
        "generated_by": "scripts/db_counts.py",
        "counts": counts,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
