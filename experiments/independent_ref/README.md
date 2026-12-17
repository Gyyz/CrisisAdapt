# Independent sector reference

A second reference for the 120 test crises that the authors did not write and that is not built from the
system's identifiers: the sectors that responders actually planned or funded for the event.

* **IFRC**: planned sectors of the matched IFRC emergency appeal or DREF (per-sector budget where the planning
  document gives one), from the IFRC GO platform and the appeal documents.
* **OCHA FTS plan**: requirements by IASC global cluster of the matched humanitarian response plan or flash
  appeal, from OCHA's Financial Tracking Service.
* **OCHA FTS funding**: funding by cluster of the matched FTS emergency (reported, not used as the main
  reference).

Retrieved on 2026-12-12. Matching is by country, hazard and date, with a confidence level per crisis
(`matches.json`: high 32, medium 13, low 13, none 62). Only high and medium matches are scored. 38 of the 120
test crises have sector data (33 IFRC, 14 FTS plan, 12 FTS funding); the 62 without a match are mostly
domestic responses in high-income countries, events without an international appeal and events before 1990.

## Files

* `reference.json`: per test crisis, the sectors (with budgets where available) of each source, the
  appeal or plan codes and the quality of the IFRC source. This is a derived list: no IFRC or OCHA document,
  operational-learning text or API dump is included.
* `matches.json`: the match of each test crisis, with the appeal codes, plan ids, confidence and evidence.
* `mapping_table.csv`: how system identifiers reach sectors, and `mapping_universal_judgement.csv`: a
  judgement of each link of the eight universal aspects (agree, partly, doubtful).
* `score_independent.py`: the scorer. Run
  `python3 -I experiments/independent_ref/score_independent.py RESULT.json [...] --mapping lenient,strict,no_wash --refs ifrc,fts_plan`
  on result files of `experiments/postreview/run_online_eval.py`.

## Mapping

The mapping from aspect identifiers to sectors is author-written (from each aspect's own title and
description), so it is a choice that decides absolute coverage. Three variants are reported: `lenient`
(every sector the aspect's description names), `strict` (only the sector its title names) and `no_wash`
(strict, and drinking water alone does not count as WASH). Identifiers added after the first scoring
(`A2S_EXT` in the scorer) were mapped by the same rule before the final result files were scored. 51
of the 137 mapped identifiers, among them search and rescue, evacuation and power, have no humanitarian sector, so this
reference cannot see them.

## What it measures

Which sectors an agency planned or funded, filtered by its mandate and donors, for internationally appealed
events, mostly after 2005 and in low- and middle-income countries. It is not a list of needs and cannot test
the content of actions or warnings. IFRC and OCHA agree only partly on the 10 crises that have both (Jaccard
0.18 to 0.50).

## Attribution and terms

IFRC GO data are used for non-commercial research under the IFRC GO terms; the same appeals data are on HDX
under CC BY-IGO. OCHA FTS data are under CC BY-IGO. Cite: IFRC GO (https://go.ifrc.org) and OCHA Financial
Tracking Service (https://fts.unocha.org), accessed 2026-12-12. Each entry of `reference.json` and
`matches.json` names its appeal code or plan id. ReliefWeb was not used.
