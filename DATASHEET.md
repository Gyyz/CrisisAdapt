# Datasheet for CrisisDB-619

This datasheet follows the questions of *Datasheets for Datasets* (Gebru et
al., 2021, Communications of the ACM 64(12)). It states the limitations and
known errors of the data, so that users do not have to find them out
themselves. Section 8 lists the errors found and corrected in December 2026,
and section 9 gives the origin of every field and whether it is released.

All counts below were measured with SQL on the corrected database
(`data/crises_caps.db`); `data/audits/counts_2026-12.json` holds the counts
and the SQL that produced them.

---

## 1. Motivation

**Q1.1. For what purpose was the dataset created?**
CrisisDB-619 is the database of past crises behind the **CrisisAdapt**
demonstration, a web application that turns a short crisis description into
a ranked preparedness checklist. The application retrieves similar past
crises from this database, and the evaluation uses 120 of its rows as test
crises. The dataset is not a general disaster database: EM-DAT (CRED,
UCLouvain) covers that role far better.

**Q1.2. Who created the dataset and on behalf of which entity?**
Yuze Gao, for the CrisisAdapt demonstration paper (authors: Yuze Gao, Yuchen
Zhang, Bin Chen and Farah Benamara).

**Q1.3. Who funded the creation of the dataset?**
The DesCartes project in A*STAR.

**Q1.4. Any other comments?**
The dataset was not collected from primary sources. The author entered
events and fields from English-language web references (mostly English
Wikipedia, also Britannica, NOAA, USGS, WHO and ReliefWeb pages) with the
help of a language model, using the scripts in `scripts/`. Section 3
describes the checking done in April 2026, section 8 the corrections of
December 2026, and section 9 the origin of every field.

---

## 2. Composition

**Q2.1. What do the instances represent?**
Each row describes a past crisis: an earthquake, flood, epidemic, pandemic,
hurricane, cyclone, typhoon, drought, industrial accident, volcanic
eruption, dam failure, heatwave, severe storm, mudslide, famine, tsunami or
wildfire. A row holds the event's name, type, category, dates, place,
severity, impact figures (deaths, injured, displaced, affected, economic
loss), short narrative fields and the sources the author cited.

**Q2.2. How many instances are there in total?**
619 rows in 17 categories and 4 types. Some events have several rows (for
example a national row and a "focused" row of the same flood): the 619 rows
describe 457 distinct events, and 101 of these events have two or more rows
(Q2.7).

| Category | Rows | Category | Rows |
|---|---:|---|---:|
| Earthquake | 110 | Industrial Accident | 31 |
| Flood | 85 | Heatwave | 24 |
| Epidemic | 82 | Volcanic Eruption | 24 |
| Hurricane | 46 | Drought | 18 |
| Wildfire | 41 | Dam Failure | 14 |
| Typhoon | 40 | Severe Storm | 12 |
| Pandemic | 38 | Mudslide | 11 |
| Cyclone | 31 | Tsunami | 7 |
| | | Famine | 5 |

Types: Natural Disaster 463, Infectious Disease 65, Epidemic 55, Industrial
Disaster 36.

**Q2.3. Is the dataset a sample of a larger set?**
Yes, and the sample is biased:

* Source bias: only events with substantial English-language web coverage
  are included. Comparable events in regions and languages that English
  Wikipedia covers poorly (much of sub-Saharan Africa, smaller South-East
  Asian states, Lusophone and Francophone Africa) are missing.
* Severity truncation: 414 of the 619 rows (66.9%) have severity 4 or 5 on
  a 1-5 scale that was assigned with the help of a language model, without
  a codebook. The corpus is a sample of major events.
* Survivorship bias: events with large political consequences are
  over-represented relative to events that the English-language press
  quickly forgot.

**Q2.4. What data does each instance consist of?**
The SQLite table `crises` has 70 columns; the released table has the 43
columns listed in `data/release/schema.json` and in section 9. The released
columns are:

* identity: `id`, `name`, `type`, `crisis_category`, `caps_subtype`,
  `start_date`, `end_date`, `location`, `geographic_scope`,
  `affected_countries`;
* severity: `severity` (1-5);
* impact: `fatalities`, `injured`, `displaced`, `affected_population`,
  `economic_loss_usd` (free text) and the numbers parsed from them
  (`fatalities_num`, `economic_loss_usd_num`, `economic_loss_usd_year`,
  `economic_loss_value`, `economic_loss_currency`,
  `economic_loss_ref_year`), plus the values before the April 2026 check
  (`fatalities_original`, `injured_original`, `displaced_original`,
  `economic_loss_usd_original`);
* narrative: `description`, `detailed_narrative`, `root_cause`,
  `resolution_summary`, `long_term_impact`, `response_organizations`,
  `prepared_items`;
* sources and checks: `data_sources`, `data_sources_json`, `provenance`,
  `check_level`, `verification_status`, `verification_date`,
  `known_issue`;
* links: `is_duplicate_of`, `emdat_disno`, `emdat_match`.

Five more tables are released: `verification_log` (746 entries: the April
2026 checks), `crisis_country` (1,108 rows), `crisis_organization` (1,684
rows), `crisis_source` (522 rows) and `crisis_narrative_variant` (209 empty
placeholders, Q2.15).

**Q2.5. Is there a label or target associated with each instance?**
Not in the supervised-learning sense. The reference checklist of each of
the 120 test crises (`eval/eval_dataset.json`) is derived by rules in
`eval/create_eval_set.py` from `fatalities`, `displaced`,
`affected_population`, `crisis_category`, `severity`, `root_cause`,
`long_term_impact` and `complaints`. The reference therefore shares input
fields and vocabulary with the system it scores; the paper discusses this.
From `complaints` the rules derive one gap item in 39 of the 120 references
(response_timeliness 30, resource_equity 6, psychological_support_gap 3).
The `complaints` column is not released (Q2.6), so the reference cannot be
rebuilt from the released data; the reference itself is released.

**Q2.6. Is any information missing from individual instances?**
Yes:

* The `lessons` and `complaints` columns are not observations and are not
  released. Every cell was filled by `scripts/verify/update_lessons_complaints.py`
  (not in the release) from a fixed list of sentences per category, with
  the event's name, place and year inserted; all 619 cells of each column
  equal that script's output (84 of them, 33 `lessons` and 51 `complaints`
  cells repeated in 3 or more rows, were later moved to `field_quarantine`
  and are NULL in the column). Some of these sentences attribute failures to
  named governments, agencies or companies without any source. The earlier
  boilerplate in `lessons_original` and `complaints_original` (47 and 46
  distinct values over 619 rows), the quarantine table `field_quarantine`
  (84 cells), and every column derived from these texts (`a_g`, `a_c`) are
  not released either.
* `root_cause`, `resolution_summary` and `long_term_impact` are empty, and
  `prepared_items` is `[]`, in the 163 rows added on 2026-04-23.
* `data_sources` is free text: 166 of its 376 non-empty cells contain a
  URL (the 163 rows entered on 2026-04-23 and 3 others), the rest name
  sources without one. Use `data_sources_json` (present in 515 rows) and
  `crisis_source` for structured sources.
* EM-DAT event numbers (DisNo) are present for 220 rows (181 distinct
  numbers). They were found by automatic matching on start year, disaster
  type and country, and reviewed one by one in December 2026: 44 that
  pointed to another event were removed, 218 are confirmed
  (`emdat_match = 'checked'`) and 2 are kept unconfirmed (`'automatic'`);
  section 8.7 gives the details. The numbers are identifiers only. EM-DAT,
  the Emergency Events Database (CRED, UCLouvain, Brussels, Belgium,
  www.emdat.be); no EM-DAT data are included. There are no GLIDE numbers.
* Text that the author wrote in Chinese (audit notes in `verification_log`
  and snippets in `data_sources_json`) is withheld from the release
  (section 9.3).

**Q2.7. Are relationships between individual instances made explicit?**
Partly. `is_duplicate_of` links a row to the row chosen to represent the
same event. 115 rows were linked in April 2026; after the corrections of
section 8.5, 162 rows are linked, and every event has exactly one row
without a link, so the 619 rows describe 457 events. Rows of one compound
event (an earthquake and its tsunami, a typhoon and the floods of its
remnants) and the national rows and waves of one epidemic or pandemic are
treated as one event. `data/audits/duplicates.json` is an earlier automatic
pass (not released) and is superseded by the column. There are no
causal-chain links between different events.

**Q2.8. Are there recommended data splits?**
Yes. `eval/train_test_split.json` holds out 120 test crises, stratified by
severity and then by category (seed 42, drawn in May 2026); the other 499
rows form the retrieval pool. The 120 test crises belong to 106 events. At
evaluation time, the pool rows of a test crisis's own event are also held
out (74 rows; `core.similarity.expand_with_duplicates`), so a crisis never
retrieves another row of itself. The split was not changed by the
corrections.

**Q2.9. Are there any errors, sources of noise, or redundancies?**
Yes. Section 8 lists those found and corrected. Remaining:

* 9 `fatalities` and 3 `affected_population` cells hold text (for example
  "No official death count"); they are null in the exported files.
* `economic_loss_usd` mixes value, currency and year in one text field; the
  parsed columns are partial.
* `affected_countries` is encoded inconsistently (JSON list or
  comma-separated text); use `crisis_country`.
* 38 start dates end in `-01-01`; for some of them the day and month are
  unknown.
* Severity was assigned with model help, without a codebook.
* Narratives were written with model help and were not checked against a
  source. The December 2026 audit found 24 rows whose text gave a death
  toll that disagreed with `fatalities`: 21 were corrected and 3 carry a
  `known_issue` note. A further 6 rows had wrong names, dates or narrative
  details and were corrected (section 8.6). Others may remain.
* 20 rows carry a `known_issue` note: a doubt that the December 2026 audit
  could not resolve from the row's own sources (section 8.6).
* 364 of the 650 tier-A entries of `verification_log` cite an English
  Wikipedia page rather than the agency named in `source_name`, and
  Wikipedia links are not pinned to a revision (435 entries).

**Q2.10. Is the dataset self-contained, or does it rely on external
resources?**
Self-contained: no lookups are needed at run time. The URLs in
`data_sources_json`, `crisis_source` and `verification_log` point to
external pages that may change or disappear; they are not archived.

**Q2.11. Does the dataset contain data that might be considered
confidential?**
No. All events are public, and the data are at event level.

**Q2.12. Does the dataset contain data that might be offensive, insulting,
threatening, or might otherwise cause anxiety?**
Narratives describe deaths and suffering. They mention criticism of
governments and agencies that appears in public reporting. The template
`complaints` column, which attached invented criticism to named
authorities, is not released.

**Q2.13. Does the dataset identify any sub-populations?**
Only at country level (`affected_countries`, `crisis_country`). There is
no demographic breakdown.

**Q2.14. Is it possible to identify individuals?**
No individual victims are named. One `data_sources_json` note names a
company executive convicted in connection with a mine disaster, a matter of
public record.

**Q2.15. Does the dataset contain data that might be considered
sensitive?**
Some events are politically contested (for example the 1970 Bhola cyclone,
pandemics of debated origin, conflict famines). A single figure per field
reflects whichever source dominates English-language reporting. The table
`crisis_narrative_variant` holds 209 placeholders for per-jurisdiction
accounts of 37 rows (the Bhola cyclone rows of 1970 and 1979, Hurricane
Maria, Bhopal, 28 COVID-19 rows, the Mariana and Derna dam failures and
the Tigray famine), all with `status = 'pending_research'` and no account
text: none was written by a model. Until they are filled, treat any single
death or displacement count as one of several plausible figures.

---

## 3. Collection process

**Q3.1. How was the data associated with each instance acquired?**
In four phases:

1. Entry and enrichment (March 2026): about 200 crises taken from English
   Wikipedia and similar references were entered, and structured fields
   (severity, figures, narratives, `prepared_items`, `lessons`,
   `complaints`) were generated with a language model prompted with the
   event name (`scripts/enrich_crises.py`, `scripts/enrich_crises_v2.py`).
2. Expansion (March to April 2026): further batches
   (`scripts/import_batch_*.py`, `scripts/import_more_cases.py`) brought
   the total to 456 rows.
3. Checking (2026-04-22 and 2026-04-23): the author, assisted by a language
   model, checked the impact figures of 352 rows against one cited web page
   per field, overwriting figures that disagreed, and logged each decision
   in `verification_log`. In December 2026, 7 of these checks were found to
   have used a page about another event or a list page with no matching
   event; the 6 rows concerned count as unchecked (section 8.8), leaving 346
   checked rows. 163 further rows were added on 2026-04-23
   (`scripts/verify/do_expansion.py`) with one cited source each and were
   not checked separately. 110 rows are unchecked. Separately, the
   `lessons` and `complaints` cells of all rows were refilled from fixed
   template sentences (`scripts/verify/update_lessons_complaints.py`).
4. Quarantine (2026-04-26): 84 `lessons` and `complaints` cells whose value
   was repeated verbatim in 3 or more rows were moved to `field_quarantine`.
   Because the inserted names make most template sentences unique, this
   removed only a small part of the template text; that is why neither
   column is released.

**Q3.2. What mechanisms or procedures were used to collect the data?**
Python scripts in `scripts/` (the build, enrichment and checking scripts are
kept in the project repository and are not part of the release). They are
kept for transparency and do not reproduce the current database: for
example, most row ids in `scripts/enrich_crises_v2.py` no longer match the
names in the database. No crawler or commercial dataset was used. The
corrections of December 2026 are made by the scripts listed in
`scripts/README_corrections.md`, which are released.

**Q3.3. What was the sampling strategy?**
Convenience sampling on English-language web coverage.

**Q3.4. Who was involved in the data collection process?**
The author alone, with a language model. There were no paid annotators and
no expert panel.

**Q3.5. Over what timeframe was the data collected?**
March to April 2026, with corrections in December 2026. Of the 619 rows, 570
start between 1970 and 2024, 39 earlier (the earliest in 1347) and 10 in
2025.

**Q3.6. Were any ethical review processes conducted?**
No. The data describe public events, not human subjects. The template
`complaints` column attached the same invented criticism to many real
governments and organisations; it is not released (Q2.6).

**Q3.7. Did the individuals in question consent?**
Not applicable: the instances are events, not people.

**Q3.8. Is there a mechanism to revoke consent?**
Not applicable.

---

## 4. Preprocessing, cleaning and labelling

**Q4.1. Was any preprocessing, cleaning or labelling done?**
Yes:

* Model-assisted generation of severity, narratives, `prepared_items`,
  `lessons` and `complaints` (Q3.1). These fields are generated, not
  observed.
* Parsing of numbers from text (`fatalities_num`, `economic_loss_usd_num`,
  `economic_loss_usd_year` and the typed economic-loss columns).
* Duplicate marking (`is_duplicate_of`, Q2.7).
* Quarantine of repeated template cells (Q3.1, phase 4).
* The corrections of December 2026 (section 8).
* At export: columns and tables that are not released are dropped, text
  cells of numeric columns become null (12 cells), and text written in
  Chinese is withheld (section 9.3).

**Q4.2. Was the raw data saved in addition to the cleaned data?**
Partly. `fatalities_original`, `injured_original`, `displaced_original` and
`economic_loss_usd_original` keep the values that the April 2026 check
replaced, and `verification_log` records each check. Every December 2026
correction states the old and the new value in its script.

**Q4.3. Is the software used to preprocess the data available?**
The correction scripts, `scripts/db_counts.py` and the exporter
(`scripts/export_dataset.py`) are released so that every correction and
every release step can be read; the earlier build scripts are not (Q3.2).
These scripts run on the full working database (all 70 columns, the tables
`field_quarantine` and `crosswalk_log`, the Chinese notes), which is not
released. They cannot be rerun on the released `data/crises_caps.db`, the
cleaned copy that holds only the released fields: the exporter and
`scripts/db_counts.py` stop with a message saying so. The sha256 of the
working database each export was made from is in
`data/release/schema.json`.

---

## 5. Uses

**Q5.1. Has the dataset been used for any tasks already?**
Yes: as the retrieval pool and the 120-crisis test set of the CrisisAdapt
demonstration. Every reported number comes from
`experiments/postreview/run_online_eval.py`, summarised by
`experiments/postreview/analyse_online_eval.py`.

**Q5.2. Is there a repository that links to any or all papers or systems
that use the dataset?**
The CrisisAdapt demonstration paper (COLING 2027 submission) is the only
known consumer.

**Q5.3. What (other) tasks could the dataset be used for?**
Retrieval evaluation for crisis question answering, prompting benchmarks
for crisis-specific reasoning, and teaching examples. Not recommended:
operational deployment, fatality forecasting, insurance pricing and
real-time response decisions (see LICENSE).

**Q5.4. Is there anything about the composition of the dataset or the way it
was collected that might impact future uses?**
The English-language bias means that models built on this dataset will
work worse for disasters in under-represented regions. The figures of 273
rows were not checked (`check_level` other than `checked`), and the
narratives of all rows were not checked.

**Q5.5. Are there tasks for which the dataset should not be used?**
Yes; see LICENSE, section B: insurance or re-insurance pricing, military
targeting, immigration enforcement, attempts to identify individuals,
automated humanitarian aid decisions without human review, presenting any
field as established criticism of a named government, organisation or
person, and operational deployment without a documented validation.

---

## 6. Distribution

**Q6.1. Will the dataset be distributed to third parties?**
Yes, as part of the CrisisAdapt release: `data/crises_caps.db` (a cleaned
SQLite copy holding only the released fields, which the application reads)
and the exported files in `data/release/`.

**Q6.2. How will the dataset be distributed?**
Parquet, JSONL and CSV in `data/release/`, with a sha256 for every file in
`data/release/MANIFEST.txt`. The release is at
https://github.com/Gyyz/CrisisAdapt.

**Q6.3. When will the dataset be distributed?**
With the CrisisAdapt demonstration paper.

**Q6.4. Will the dataset be distributed under a copyright or other
intellectual property license?**
Yes: LICENSE, section B, a responsible-use licence modelled on OpenRAIL-D
(use restrictions on top of a permissive grant). The code is under the MIT
licence (LICENSE, section A).

**Q6.5. Have any third parties imposed IP-based or other restrictions on the
data?**
The dataset contains no text copied from third-party works: the narratives
are paraphrase (for 71 rows compared with the text of the English Wikipedia
article they cite, no field shares a sequence of 8 or more words with the
article; the longest shared run is 6 words). Facts and figures were taken
from the public sources listed per row, and those pages keep their own
licences. EM-DAT event numbers are identifiers only: EM-DAT, CRED /
UCLouvain, Brussels, Belgium, www.emdat.be (accessed 2026-04-27). No
EM-DAT data are redistributed; obtain EM-DAT under its own licence.

**Q6.6. Do any export controls or other regulatory restrictions apply?**
None known.

---

## 7. Maintenance

**Q7.1. Who will be supporting, hosting and maintaining the dataset?**
Yuze Gao, the single maintainer.

**Q7.2. How can the owner, curator or manager of the dataset be contacted?**
Through the issue tracker of the release repository.

**Q7.3. Is there an erratum?**
Yes: section 8. Future corrections will be added there, each made by a
script that states the old and the new value.

**Q7.4. Will the dataset be updated?**
Possibly, at irregular intervals. Each release carries a `MANIFEST.txt`
with sha256 sums; pin to them for reproducibility.

**Q7.5. Are there applicable limits on the retention of the data?**
No.

**Q7.6. Will older versions of the dataset continue to be supported?**
Earlier versions are not released.

**Q7.7. If others want to extend, augment, build on or contribute to the
dataset, is there a mechanism for them to do so?**
Contributions are welcome through the repository. A new row must cite at
least one source URL per figure in `data_sources_json`; narratives without
a verifiable source will not be accepted.

---

## 8. Known errors and their corrections

Audits of the data in December 2026 found the errors below. Each correction
is made by a script that states, for every cell it changes, the value it
expects to find, stops without writing if a row holds something else, and
changes nothing when run again. `scripts/README_corrections.md` gives the
order of the scripts; run on the April 2026 database, they reproduce the
corrected database exactly. The train/test split was not changed.

### 8.1 Corrected labels

An audit of the labels found rows with a wrong category, type, name or
dates. They were corrected on
2026-12-12 by `scripts/correct_mislabelled_rows.py`. Each correction was
checked against the row's own fields (name, description, root cause and
dates).

| id | name (corrected) | field | before | after | reason |
|---|---|---|---|---|---|
| 222 | 1960 Great Chilean Earthquake Tsunami | category | Flood | Tsunami | tsunami of the 1960 Chile earthquake |
| 225 | 1970 Bangladesh Cyclone Floods | category | Flood | Cyclone | the 1970 Bhola cyclone and its storm surge |
| 230 | 1984 Ethiopia Famine Drought | category | Flood | Famine | the Ethiopian famine of the 1980s |
| 250 | 2009 Samoa Tsunami Floods | category | Flood | Tsunami | tsunami of the 2009 Samoa earthquake |
| 252 | 2010 Russia Heat Wave Wildfires | category | Flood | Heatwave | the deaths were heat-related |
| 253 | 2010 Russia Wildfire and Floods | category | Flood | Wildfire | peat and forest fires of the 2010 heat wave |
| 254 | 2010 Zhouqu China Mudslide | category | Flood | Mudslide | rain-triggered debris flow |
| 287 | 1968 Great Blizzard North America | category | Heatwave | Severe Storm | a blizzard, not a heatwave |
| 553–558, 594–597 | ten outbreaks (below) | type | Natural Disaster | Epidemic | outbreaks; their category was already Epidemic |
| 24 | 1963 Vajont Dam Disaster | name | 1959 Vajont Dam Disaster | 1963 Vajont Dam Disaster | the disaster was on 9 October 1963; the stored date was right |
| 25 | 2017 Oroville Dam Spillway Crisis | name | 1968 Oroville Dam Spillway Crisis | 2017 Oroville Dam Spillway Crisis | the spillway crisis was in February 2017 |
| 25 | | start_date | 1968-02-05 | 2017-02-12 | evacuation order of 12 February 2017 |
| 25 | | end_date | 1968-02-10 | 2017-02-14 | evacuation order lifted on 14 February 2017 |
| 548 | 2021 Henan China Summer Floods | name | 2020 Henan China Summer Floods | 2021 Henan China Summer Floods | the floods were in July 2021; the stored date was right |

The ten outbreaks are 553 2022 Uganda Ebola Outbreak, 554 2023 Marburg
Equatorial Guinea, 555 2023 Tanzania Marburg Outbreak, 556 2024 Rwanda
Marburg Outbreak, 557 2024 H5N1 US Dairy Cattle Outbreak, 558 2014
Chikungunya Americas Outbreak, 594 2019 Dengue Asia Outbreak, 595
2017-18 Yellow Fever Brazil (focused), 596 2022-23 Malawi Cholera
Outbreak and 597 2019-20 DRC Measles Epidemic (focused). With the
corrected type, the parts of the pipeline that read the type (retrieval
scores type matches; some discovery rules test it) treat them as
outbreaks.

The end date of row 25 was not in the audit's list. It was changed
together with the start date, so that the row does not end 49 years
before it starts. Source: USGS Water Alert of 14 February 2017
(<https://water.usgs.gov/alerts/2017/item_2017-02-14_20:36:06.html>):
the mandatory evacuation order "was lifted today around 1:30 pm PST",
and the area "had been under evacuation order since Sunday evening"
(12 February).

### 8.2 Derived columns

* `caps_subtype` and `a_t` are computed from the category
  (`scripts/derive_caps_aspects.py`) and were re-derived for the eight
  re-categorised rows; for example, 254 is now `landslide`.
* `a_u` and `a_t` (copies of the taxonomy's universal aspects and of the
  type-shared template of each row's subtype) had not been regenerated
  since May 2026, and the taxonomy changed in December 2026: eight
  type-shared aspects had become `critical` but the copies still said
  `high` (for example `storm_surge` in 117 typhoon, cyclone and hurricane
  rows), the typhoon template still listed "Candle" as a lighting item,
  the epidemic and infectious-disease templates still held identifiers the
  taxonomy no longer has, and two universal aspects had their old names.
  `scripts/refresh_derived_aspects.py` regenerated both columns in all 619
  rows (617 `a_t` cells changed; the other two were already current).
  Nothing in the application or the evaluation reads these columns, and
  neither is released.
* The exported files in `data/release/` were regenerated from the corrected
  database. The Excel snapshot `data/crisisadapt_database.xlsx` and the
  older `data/crises.db` (neither released) were not updated.

### 8.3 Effect on the evaluation set

Nine of the 120 test crises are corrected rows (253, 254, 548, 554 and 558
in section 8.1; 84, 101, 411 and 431 in section 8.6). Their entries in
`eval/eval_dataset.json` were rebuilt from the corrected rows with the
reference rules of `eval/create_eval_set.py`; seven entries changed, the
other entries are unchanged, and no crisis moved between the retrieval pool
and the test set.

* 253 is now a wildfire: its type-shared reference is the Wildfire list
  (`air_quality`, `evacuation_routes`, `wildlife_habitat`,
  `ember_spread`) instead of the Flood list.
* 254 is now a mudslide. The reference has no type-shared list for
  mudslides, so its four Flood identifiers were removed, and every
  type-shared item a system outputs for it counts as wrong. Tsunami,
  severe storm, mudslide and famine have no type-shared list; together
  they now cover 11 test crises (10 before).
* 548, 554 and 558 keep their reference aspects (name and type are not
  inputs of the reference rules); the systems receive the corrected name
  or type.
* 84 (2007 Japan Niigata Earthquake): `fatalities` 2,500 became 11
  (section 8.6), which changes the impact-based part of its reference.
* 431 (2017 Mount Agung Indonesia Alert): the name's year changed from
  2016; the systems receive the corrected name.
* 101 (2012 Sumatra Earthquake): its description and narrative were
  corrected, and 411 (2016 Typhoon Meranti): its narrative. Their entries
  hold none of these fields and are unchanged; the systems read the
  corrected description of 101 from the database.

Corrected rows of the retrieval pool also change which crises are
retrieved for some test crises. For example, the tornado outbreaks 515
and 518 retrieved the Ebola, yellow fever and cholera outbreaks 553, 595
and 596 while those carried type `Natural Disaster`, and no longer do.

`eval/eval_stats.txt` was rewritten from the corrected entries by
`eval/write_eval_stats.py` (for example, 16 floods instead of 18; the
stability scores of the noisy perturbation change from 0.845 to 0.847,
type-shared layer 0.853 to 0.858, crisis-specific layer 0.282 to 0.287).
The robustness block in the metadata of `eval/eval_dataset.json` and
`eval/robustness_report.json` still describe the set of May 2026.

### 8.4 Human-caused events with a natural-hazard label

These rows describe events caused, or made far worse, by people. They
keep type `Natural Disaster` and their category, so that the
type-shared layer (the famine or flood template) still applies. Users
who need natural hazards only should exclude them.

| id | name | category | human cause, as recorded in the row |
|---|---|---|---|
| 211 | 2011 Somalia Famine | Famine | drought combined with conflict ("Severe drought, conflict, and weak governance") |
| 217 | 1938 Yellow River Dike Sabotage | Flood | dikes breached deliberately by Chinese forces in 1938 to stop the Japanese advance |
| 508 | 2011 Somalia Famine (focused) | Famine | drought and the al-Shabaab blockade |
| 509 | 2017-2019 Yemen Famine Crisis | Famine | the Saudi-led war and blockade |
| 510 | 2020-2023 Tigray Famine Ethiopia | Famine | war-induced famine |

Row 230 (1984 Ethiopia Famine Drought) also names civil war as a cause
in its `root_cause` field ("Severe drought and civil war disrupting food
systems").

The dam failures 24 (1963 Vajont Dam Disaster) and 25 (2017 Oroville
Dam Spillway Crisis) also carry type `Natural Disaster` (category
`Dam Failure`), although the hazard acted on built infrastructure. In 24
a landslide fell into the dam's reservoir and the surge overtopped the
dam ("Landslide into reservoir causing overflow"); in 25 the dam's own
spillway failed ("Spillway erosion threatening dam integrity"). They
keep their labels as well.

### 8.5 Duplicate-event links

`scripts/correct_duplicate_links.py` reviewed every link, every pair of rows
sharing an EM-DAT number, rows starting on the same day, and rows whose
names share an event or place name within one year. Of the 115 links of
April 2026:

* 14 linked different events and were removed (for example Cyclone Amphan,
  2020, linked to Cyclone Tracy, 1974; the 1994 floods in Georgia, USA,
  linked to the 1931 China floods; four different dengue and respiratory
  outbreaks linked to one 2023 dengue row), and 2 were redirected to the
  right event (35 and 295);
* 4 formed loops or a self-link (84 and 85, 118 and 119, 403 and 404, and
  303 linked to itself), which left their events without a representative
  row; they were broken.

65 rows of an event already in the database were linked, for example the
2025 Myanmar earthquake (569 and 614), the 2018 Kilauea eruption (432, 494
and 120), the Rana Plaza collapse (345 and 567), the 2011 Somalia famine
(211 and 508, now part of the 2011-2012 East Africa drought), the 2010
Russian heat wave (252 and 461), yellow fever in Brazil (187 and 595),
measles in DR Congo (193 and 597), and 20 national COVID-19 rows (now linked
to row 354). Result: 162 linked rows and 457 events, each with exactly one
row without a link (the script checks this before it writes). Distinct
outbreaks of the same disease (the 2018 Equateur and Kivu Ebola outbreaks;
Nipah in Kerala in 2018 and 2019) stay separate events. The script lists
every change with its reason.

### 8.6 Text and figures that described different events

The December 2026 audit listed 27 rows whose description or narrative gave
a death toll that differed more than threefold from `fatalities` (rows 6,
13, 79, 84, 101, 103, 107, 113, 133, 135, 138, 192, 202, 222, 263, 276,
279, 288, 309, 329, 331, 369, 408, 411, 416, 417, 523). In most of them,
the April 2026 check had overwritten a figure with one from a page about
another event. Three of these 27 were not contradictions (222: the 61
deaths are those in Hawaii; 288: the 15,000 are those in France; 523: the
13 are those in New York City). Of the other 24, 21 were corrected, and 3
(276, 279, 417) could not be resolved from the row's own sources and only
received a `known_issue` note.

`scripts/correct_figures.py` decided for each row which event it
describes, from its own fields, its cited source and, where they disagree,
the English Wikipedia article it cites, and then made text and figures
agree. It also corrects names and dates that contradict the row's own
source. The set of rows it changes is therefore not the audit's list: it
changes 43 short fields and 21 text cells in 27 rows, namely 22 rows of the
audit's list (the 21 corrected contradictions and row 222, whose narrative
placed the 1960 earthquake in the Sumatra-Andaman subduction zone) and 5
rows whose names or dates were wrong (10, 283, 431, 601, 602):

| id | name (corrected) | what changed |
|---|---|---|
| 6 | 2000 Cyclone Connie | `fatalities` 70 (not on the cited page) set back to 322; known_issue |
| 10 | 2007 Cyclone Sidr | name and dates 2008 → 2007 (Sidr struck in November 2007) |
| 13 | 2008 Cyclone Nisha | name and dates 2010 → 2008; narrative year and toll |
| 79 | 2005 Sumatra Earthquake | narrative described the 2004 earthquake and tsunami; rewritten for the March 2005 Nias earthquake; known_issue |
| 84 | 2007 Japan Niigata Earthquake | `fatalities` 2,500 → 11 (its description and row 85); narrative |
| 101 | 2012 Sumatra Earthquake | description and narrative: tolls and date of the cited page |
| 103 | 2012 Philippines Earthquake | dates, location, description and narrative: the 31 August 2012 Samar earthquake, not the February Negros one; known_issue |
| 107 | 2015 Nepal Gorkha Earthquake | name and dates 2014 → 2015; `fatalities` 156 (the 2014 Jure landslide) → 8,800; injured and displaced from row 110; known_issue |
| 113 | 2016 Japan Kumamoto Earthquake | description and narrative: 50 direct and 277 total deaths |
| 133 | 2020 Samos Greece Earthquake | name and dates 2021 → 2020; `fatalities` 1 (a 2021 Crete earthquake) set back to 30; linked to row 130; known_issue |
| 135 | 2022 Paktika Afghanistan Earthquake | name, location, description and narrative: the June 2022 Paktika earthquake |
| 138 | 2023 Afghanistan Earthquakes | description: magnitude and toll of the cited page |
| 192 | 2018 Congo Ebola (Second) | `fatalities` 29 and `affected_population` 53 (the Equateur outbreak) → 2,287 and 1,000,000; narrative; known_issue |
| 202 | 2022 Monkeypox | narrative toll |
| 222 | 1960 Great Chilean Earthquake Tsunami | narrative placed the earthquake in the Sumatra-Andaman subduction zone |
| 263 | 2015 South India Floods (Chennai) | name and dates; `fatalities` 100 (the 2015 Assam floods) set back to 500; linked to row 264; known_issue |
| 283 | 2024 Rio Grande do Sul Floods Brazil | name, dates and narrative 2023 → 2024 (a copy of row 286) |
| 309 | 2003 Hurricane Isabel | narrative tolls and damage |
| 329 | 2019 Hurricane Dorian | narrative toll |
| 331 | 2023 Hurricane Idalia | description toll 38 → 5 |
| 369 | 2020 New Zealand COVID-19 | narrative states the period of the figure; known_issue |
| 408 | 2015 Typhoon Chan-hom | narrative toll |
| 411 | 2016 Typhoon Meranti | narrative toll |
| 416 | 2020 Typhoon Vongfong | dates (those of Typhoon Goni), description and narrative toll |
| 431 | 2017 Mount Agung Indonesia Alert | name 2016 → 2017; narrative |
| 601 | 2023 Jakarta Fuel Storage Fire Indonesia | name 2019 → 2023 |
| 602 | 2023 Indonesia Morowali Nickel Smelter Explosion | name: Morowali, December 2023 |

Where the right value was not certain from the row's own sources, nothing
was guessed: the new column `known_issue` holds a note
(20 rows: 6, 11, 79, 90, 103, 107, 132, 133, 157, 192, 201, 258, 263, 276,
279, 286, 369, 395, 417, 446). Row 90 (2008 Acheh Earthquake) may not
describe a real event: no matching earthquake was found. Rows 157 and 446
are test crises whose text and figures still disagree; their descriptions,
which the systems read, were not changed.

### 8.7 EM-DAT event numbers

The 264 EM-DAT numbers of April 2026 were set by matching start year,
disaster type and country only. `scripts/correct_emdat_ids.py` compared each
with its record in the EM-DAT public table (start date, type, country,
location, death toll) and with the row. 44 pointed to another event and
were removed (rows 5, 8, 10, 13, 70, 90, 132, 139, 149, 151, 173, 175, 184,
196, 246, 251, 254, 275, 283, 284, 311, 318, 340, 395, 415, 417, 438, 444,
445, 450, 454, 466, 499, 500, 507, 525, 545, 546, 548, 555, 566, 571, 586,
613); for example, Hurricane Helene (525) pointed to a 2025 winter storm in
Georgia, the country. 218 were confirmed (`emdat_match = 'checked'`): the
record is the row's event, the row's event in one of its countries (EM-DAT
keeps one record per country), or a record that contains it. 2 are kept
unconfirmed (`'automatic'`: rows 6 and 510, whose own descriptions are
unclear). For 7 of the removed rows a record of the right event was seen
during the review; it was not assigned, because assigning new numbers is a
decision for the author (the script lists them).

### 8.8 Check levels

In April 2026, `verification_status` was set to `verified` for 515 rows, but
only 352 of them had their figures checked (Q3.1). `scripts/add_check_level.py`
adds the column `check_level`:

* `checked` (346 rows): at least one impact figure was checked against a
  cited page, not counting 7 checks on 6 rows (6, 90, 107, 133, 192, 263)
  that used a page about another event, a list page with no matching event,
  or a value not on the page;
* `entered_with_source` (163 rows): inserted on 2026-04-23 with one cited
  source and no separate check;
* `unchecked` (110 rows): the 104 rows marked `unverified` in April 2026
  and the 6 rows whose only checks are invalid.

`verification_status` now follows it (`verified`, `entered_with_source`,
`unverified`). In `data_sources_json`, the 163 inserted rows had claimed
that their source supports all five impact fields; `fields_verified` now
lists only the fields whose stored value the cited snippet states (151 rows
name `fatalities`; 11 rows name none). The invalid checks were removed from
`fields_verified` and `provenance`. `verification_log` itself still records
what was done in April 2026; in the export, its column `counts_as_check`
says which entries `check_level` counts.

### 8.9 Release cleaning

The export (`scripts/export_dataset.py`, run on the full working
database) drops the template text and the columns derived from it, the
search-engine snippets, the empty and runtime columns, and withholds text
written in Chinese (section 9). The released `data/crises_caps.db` is the
cleaned copy that `scripts/build_release.py` writes from the same database
(Q4.3).

### 8.10 Errors noticed but not corrected

* Narratives still carry wrong years: the `detailed_narrative` of 24 dates
  the disaster "October 9, 1959", and that of 25 places the crisis in
  February 1969.
* The rows with a `known_issue` note (section 8.6).
* There is no winter-storm template. The blizzard 287, now in category
  `Severe Storm`, gets the severe-storm template, which was written for
  convective storms: of its three items (`wind_hail_damage`,
  `lightning_safety`, `localised_flash_flood`), only the wind damage fits a
  blizzard.
* 364 of the 650 tier-A entries of `verification_log` cite an English
  Wikipedia page while `source_name` names an agency; the tier labels were
  not recomputed.
* In the unreleased `lessons`, `complaints` and `a_g` columns, the eight
  re-categorised rows of section 8.1 still follow the template of their old
  category. The application reads these columns only when
  `CRISISADAPT_USE_HISTORY=true`; the reference of the test crises 253 and
  254 is not affected (no warning theme matches their complaints).

### 8.11 Sample check of December 2026

50 of the 457 events, stratified by category, nine fields each
(`data/audits/gold_sample/sheet.csv`, `scripts/gold_sample.py`). A language
model opened the cited pages and proposed a label with a quotation; one author
then decided every value with those labels in view.

* Author: 39 of 418 values wrong (9.3%), 26 not supported by the source.
  Model: 68 of 257 wrong (26.5%), 139 not stated on the cited page; it could
  open a cited page for 44 events only.
* The author used a lenient criterion. Of the values the author accepted, 40
  were labelled wrong by the model, 101 were not found on the cited page and
  49 had a cited page that could not be opened; no other source was recorded.
  The author's rate is a judgement of plausibility, not a rate of agreement
  with the cited sources.
* The cited Wikipedia page of rows 36, 150, 215, 446 and 588 does not exist.
  Four of the five have `check_level` = `checked`, so that column overstates
  what was verified.
* Row 215, "1925 Santa Clara Floods", describes the failure of the St. Francis
  Dam in March 1928. The year is wrong. It is not corrected, because the
  evaluation was run on this version of the database.
* The page cited by row 555 (Marburg, Tanzania) is about avian influenza in
  Chile; the WHO notice on this outbreak is 2023-DON451.

---

## 9. Field provenance and release

Origin labels: **entered** = entered by the author from English-language
web references, with the help of a language model; **model** = written or
assigned with the help of a language model, not checked against a source;
**checked** = see `check_level`; **system** = computed by the project's
scripts. `data/release/schema.json` gives the same information per column.

### 9.1 Table `crises`

| Field(s) | Origin | Released | Notes |
|---|---|---|---|
| `id` | system | yes | |
| `name`, `type`, `crisis_category`, `start_date`, `end_date`, `location`, `geographic_scope`, `affected_countries` | entered | yes | labels, names and dates corrected in sections 8.1 and 8.6; 38 start dates end in `-01-01` |
| `caps_subtype` | system (from `crisis_category`) | yes | |
| `severity` | model, no codebook | yes | 414 of 619 rows are 4 or 5 |
| `fatalities`, `injured`, `displaced`, `affected_population`, `economic_loss_usd` | entered; checked in 346 rows | yes | 9 + 3 text cells are null in the export; see `known_issue` |
| `fatalities_num`, `economic_loss_usd_num`, `economic_loss_usd_year`, `economic_loss_value`, `economic_loss_currency`, `economic_loss_ref_year` | system (parsed) | yes | |
| `fatalities_original`, `injured_original`, `displaced_original`, `economic_loss_usd_original` | entered | yes | value before the April 2026 check |
| `description`, `detailed_narrative`, `root_cause`, `resolution_summary`, `long_term_impact` | model (paraphrase) | yes | no 8-word run shared with the cited Wikipedia article in the 71 rows compared; description or narrative corrected in 22 rows (8.6) |
| `response_organizations` | model | yes | also split into `crisis_organization` |
| `prepared_items` | model, generated, not observed | yes | `[]` in 163 rows; the application reads it when comparing past crises |
| `data_sources` | entered | yes | free text; 166 of the 376 non-empty cells contain a URL (the 163 `entered_with_source` rows and 3 others); use `data_sources_json` for structured sources |
| `data_sources_json`, `provenance` | the author's notes | yes | Chinese text withheld; `fields_verified` corrected (8.8) |
| `check_level`, `verification_status`, `verification_date`, `known_issue` | system and December 2026 audit | yes | section 8.8 |
| `is_duplicate_of` | the author's review, corrected | yes | section 8.5 |
| `emdat_disno`, `emdat_match` | automatic match, reviewed | yes, as identifiers only | section 8.7; EM-DAT citation in Q6.5 |
| `lessons`, `complaints` | template script | no | null in every row of the SQLite copy (the columns stay so that the application can store a user's own scenarios) |
| `lessons_original`, `complaints_original`, `lessons_provenance`, `complaints_provenance` | template text and its flags | no | |
| `a_g` | 1,704 entries copied from `complaints` (1,636 of them marked `templated = false`) and 413 search-engine snippets | no | snippets credited to the first search result: of the 313 whose text occurs in a stored result, 293 name another page |
| `a_c` | 1,289 search-engine snippets and 146 phrases matched partly in the template `lessons` | no | snippets credited to the first search result: of the 770 whose text occurs in a stored result, 710 name another page |
| `a_u`, `a_t` | system (copies of the taxonomy) | no | regenerated (8.2); `core/aspect_taxonomy.py` holds the same content |
| `llm_assisted_fields` | system | no | says `lessons,complaints` in every row, which understates the model's part (this section) |
| `economic_loss_adj_year`, `economic_loss_ci_low`, `economic_loss_ci_high`, `glide_number`, `narrative_variants`, `figure_uncertainty_low`, `figure_uncertainty_high`, `dual_authority_tolls` | | no | empty in every row |
| `status`, `analysis_result`, `summary`, `predicted_aspects`, `matched_aspects`, `adaptation_result`, `created_at`, `updated_at` | application | in the SQLite copy only | runtime columns, empty or constant for compiled rows |

### 9.2 Other tables

| Table | Origin | Released | Notes |
|---|---|---|---|
| `verification_log` (746) | the April 2026 checks | yes | 163 `bulk_insert` entries record insertions, not checks; `counts_as_check` added; Chinese notes withheld; `content_hash` and `archive_url` (empty) dropped |
| `crisis_country` (1,108) | split from `affected_countries` | yes | |
| `crisis_organization` (1,684) | split from `response_organizations` | yes | |
| `crisis_source` (522) | URLs of the checks | yes | |
| `crisis_narrative_variant` (209) | the author's placeholders | yes | no account text (Q2.15) |
| `field_quarantine` (84) | template cells | no | |
| `crosswalk_log` (663) | notes of the EM-DAT matching | no | the notes describe EM-DAT records |
| `alerts`, `knowledge_base` | application | in the SQLite copy only, empty | 5 test rows of `alerts` removed |

### 9.3 Withheld text

Text that the author wrote in Chinese is not translated; it is withheld
(null) in the release: 392 of the 746 `notes` of `verification_log`, 5
`source_value` cells and 1 `source_name`; 127 strings (126 `raw_snippet`
values and 1 source name) in the `data_sources_json` of 125 rows; and 1
value of `provenance`.

### 9.4 Attribution

Facts and figures were compiled from the pages listed in
`data_sources_json`, `crisis_source` and `verification_log`; those pages keep
their own licences. EM-DAT event numbers are cited as: EM-DAT, the Emergency
Events Database, CRED / UCLouvain, Brussels, Belgium, www.emdat.be. No
EM-DAT data are included.

---

## References

Gebru, T., Morgenstern, J., Vecchione, B., Wortman Vaughan, J., Wallach, H.,
Daumé III, H., and Crawford, K. (2021). Datasheets for Datasets.
Communications of the ACM, 64(12), 86-92.

Problems with the data were found in internal audits by the author, some of
them assisted by language models.
