# Corrections to CrisisDB-619 (December 2026)

The scripts below, applied in this order to the April 2026 working
database, give the corrected working database (`data/crises_caps.db` in the
source repository). That full database is not released: the release holds a
cleaned copy written from it by `scripts/build_release.py` (released tables
and columns only, Chinese text withheld), and in the release folder
`data/crises_caps.db` is that cleaned copy. The scripts, `scripts/db_counts.py`
and `scripts/export_dataset.py` read columns and tables that the cleaned copy
does not have, so they run only on the full working database; they are
released so that each correction can be read and audited, not rerun on the
released copy (the exporter and `db_counts.py` stop with a message if given
it).

The scripts are applied in this order. Each script states the value it
expects in every cell it changes and stops without writing if it finds
something else; running a script again changes nothing. Scripts 1 and 3 also
rebuild the affected entries of `eval/eval_dataset.json` (the train/test split
is not changed).

| Order | Script | What it corrects |
|---|---|---|
| 1 | `scripts/correct_mislabelled_rows.py` | Category, type, name or dates of 21 mislabelled rows (D2); rebuilds test entries 253, 254, 548, 554, 558 |
| 2 | `scripts/correct_duplicate_links.py` | Duplicate-event links (`is_duplicate_of`): wrong links removed, loops broken, rows of the same event linked; checks that every event keeps exactly one row without a link |
| 3 | `scripts/correct_figures.py` | Rows whose text and figures described different events (round-2 audit, finding 5), misdated names and dates; adds the column `known_issue`; lists the invalid April 2026 checks (`INVALID_CHECKS`, rows 6, 90, 107, 133, 192, 263); rebuilds test entries 84 and 431 (101 and 411 are checked and unchanged) |
| 4 | `scripts/correct_emdat_ids.py` | EM-DAT event numbers: 44 that point to another event are removed (logged in `crosswalk_log`); adds the column `emdat_match` |
| 5 | `scripts/add_check_level.py` | Adds the column `check_level`; sets `verification_status` to match it; corrects `fields_verified` in `data_sources_json` (and `provenance`) for the 163 rows inserted on 2026-04-23 and for the checks that used a page about another event or a list page with no matching event. Result: 346 checked, 163 entered_with_source, 110 unchecked. Imports `INVALID_CHECKS` from script 3 |
| 6 | `scripts/refresh_derived_aspects.py` | Regenerates the derived columns `a_u` and `a_t` from the current taxonomy (`scripts/derive_caps_aspects.derive`): 619 `a_u` cells and 617 `a_t` cells on the committed database, 611 `a_t` cells on a rebuild (the six rows of script 1 already hold the current output). States the expected hash of every cell before and after, and stops if the taxonomy has changed since |

Then `scripts/db_counts.py` writes the counts the documents use, with their
SQL, to `data/audits/counts_2026-12.json` (read-only on the database).

```
python3 scripts/correct_mislabelled_rows.py --db DB --eval-set EVAL
python3 scripts/correct_duplicate_links.py  --db DB
python3 scripts/correct_figures.py          --db DB --eval-set EVAL
python3 scripts/correct_emdat_ids.py        --db DB
python3 scripts/add_check_level.py          --db DB
python3 scripts/refresh_derived_aspects.py  --db DB
python3 scripts/db_counts.py                --db DB
```

Checked on 2026-12-13: the six scripts, run in this order on a copy of the
April 2026 database (sha256 01bfa1b8...85290) and on a copy of the
evaluation set before the corrections, give a database whose ten tables are
identical, row by row, to the committed `data/crises_caps.db`, and an
`eval/eval_dataset.json` identical to the committed one.

The release is built from the corrected working database by
`scripts/build_release.py` (allowlist `scripts/release_allowlist.txt`),
which writes the cleaned copy of the database and the exported files of
`scripts/export_dataset.py`; neither changes the working database.

Every script accepts `--dry-run`.

Notes

- Script 1 recomputes `a_t` for its re-categorised rows with the current
  `scripts/derive_caps_aspects.derive`. Code merged after the D2 commit
  changed that function's output, so the `a_t` cells of rows 222, 225, 230,
  250, 253 and 254 in the committed database are stale: they hold the output
  of the D2-era code. A rebuild from the April database today gives
  `urgency` 'critical' where the committed database has 'high' (one entry
  each in rows 222, 225, 250 and 254: coastal_evacuation, storm_surge,
  coastal_evacuation, slope_stabilization), and some aspect names and
  sub-aspect labels differ (rows 225, 230 and 253). The rebuild, that is the
  scripts, gives the current `derive()` output, which is the intended
  result. Script 6 regenerates the `a_t` (and `a_u`) cells of every row,
  so after it the committed database and a rebuild agree. No other cell
  differs, and `eval/eval_dataset.json` is identical either way.
- Scripts 2 and 3 are independent of each other; script 5 must run after
  script 3; script 6 runs last (it checks the subtype of every row).
