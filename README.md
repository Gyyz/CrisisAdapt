# CrisisAdapt

CrisisAdapt is a web application that turns a short description of a crisis
into a layered planning checklist and an action plan. It runs without any
language model: every step that can use a model also has a rule-based
fallback, and every item on the page says where it came from. The output is a
planning aid and must be reviewed by a qualified person before any
operational use.

This repository accompanies the paper *CrisisAdapt: A Crisis Preparedness
Checklist Generator that Still Works Without a Language Model* (Yuze Gao,
Yuchen Zhang, Bin Chen, Farah Benamara). Video: https://youtu.be/w4k786Ktk8A

## What it does

From a crisis type (natural disaster, infectious disease, epidemic or
industrial disaster), an optional subtype, a date, a place, a severity from
1 to 5 and a few sentences of description, it builds:

- **Layer 1, universal aspects**: eight aspects that nearly every crisis needs
  (life safety, medical care, shelter, food and water, communication,
  transport, groups at risk, energy). Fixed template.
- **Layer 2, type-shared aspects**: aspects shared by crises of the detected
  type (for example vector control for a dengue outbreak). Fixed template.
- **Layer 3, crisis-specific aspects**: proposed for this crisis only.
- **Warnings** (blind spots): problems that are easy to overlook, each with
  its evidence (a sentence of the description, or, when past-crisis records
  are switched on, a problem recorded for a similar past crisis).
- A **comparison** with the most similar past crises in the database.
- A **ranking** of all items and an **action plan** in four time columns
  (0-24 hours, 1-7 days, 1-4 weeks, 1-6 months from the alert or onset).

The pipeline has four stages (`agents/aspect_adapter.py`):

1. **Stage 1** builds Layers 1 and 2 from the fixed templates in
   `core/aspect_taxonomy.py`. It uses no model. The five most similar past
   crises are then retrieved from the database (`core/similarity.py`).
2. **Stage 2a (discover)** proposes the Layer 3 aspects and the warnings
   (`agents/aspect_discoverer.py`).
3. **Stage 2b (differentiate)** compares the profile with the retrieved
   crises (`agents/aspect_differentiator.py`).
4. **Stage 3 (prioritise)** ranks the items and builds the action plan
   (`agents/aspect_prioritizer.py`).

Stages 2a, 2b and 3 use a language model if one is reachable and their rules
otherwise. If the model is unreachable, times out, or returns output that cannot be
parsed, that stage alone uses its rules and the run continues. Each item
carries a provenance tag, shown as a badge: **Template** (fixed layers),
**Rule** (rule fallback) or **Model** (proposed by the model; review before
use). The action plan marks each entry the same way, so model text written
under a template item is shown as Model. A line above the checklist says
which stages used the model.

The checklist is shown in layer order by default (universal, type-shared,
crisis-specific, warnings). The ranking of the priority stage can be selected
instead; each of its rows says whether the model or the rules ranked it.

Records of past crises in the database (lessons and complaints) were filled by
a script from template sentences and are unverified. They are off by default: the
pipeline does not read them and the API never returns them. Set
`CRISISADAPT_USE_HISTORY=true` to let the pipeline read them.

## Install

Tested with Python 3.11.

```bash
pip install -r requirements.txt
```

The web demo needs only `flask`, `requests` and `python-dateutil`; `numpy` and
`scipy` are for the statistics scripts, `pytest` for the tests.

## Run the demo

```bash
python app.py
```

Then open http://127.0.0.1:5001. The server listens on the local machine only;
set `CRISISADAPT_HOST=0.0.0.0` to serve on the network.

**Without a model (rules only).** Nothing else is needed: if no model server
answers, every stage runs on its rules and a result returns in a fraction of
a second. The page then shows "No model connected: rules only". The form and
the checklist page also have a **Rules only** box, and the API takes
`"use_model": false`, to skip the model even when one is connected.

**With a model (optional).** Any OpenAI-compatible server works; the default is
vLLM with Qwen 2.5 7B Instruct on port 8100. The command used for the paper's
runs with this model:

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen2.5-7B-Instruct --port 8100 --dtype bfloat16 \
    --max-model-len 16384 --structured-outputs-config.backend xgrammar \
    --structured-outputs-config.disable_any_whitespace true
export LLM_BASE_URL=http://localhost:8100/v1
export LLM_MODEL=Qwen/Qwen2.5-7B-Instruct
python app.py
```

Without `disable_any_whitespace`, constrained decoding pads its JSON with
whitespace until the token limit and the stages fall back to rules. Keep the
context at 16,384 tokens or more: the client reserves 4,096 output tokens, and
with 8,192 long prompts of some models are rejected and the stage silently falls
back to rules. The paper's runs used vLLM 0.31.0; the server settings of every
run are stored next to its result in `eval/results_v4/*.server.json`.
Ollama also works (`LLM_BASE_URL=http://localhost:11434`, `LLM_MODEL=qwen2.5:7b`).

A run with a 7B model takes one to two minutes. For the demo, each model call
times out after 90 seconds (`CRISISADAPT_LLM_TIMEOUT`) and is not retried, and
the server is checked before each run, so a model server that is down or hung
cannot hold the page for long: the run continues on rules. These demo
settings do not apply to the evaluation scripts.

Crises entered in the demo are saved beside the compiled rows and are retrieved
as past cases for later crises; the page marks them as entered and unchecked.
Each can be deleted on the *Stored crises* page, and *Remove all entered
crises* there returns the database to its compiled rows.
`CRISISADAPT_RETRIEVE_ENTERED=false` retrieves compiled rows only. The
evaluation scripts use the compiled rows only.

Other settings (environment variables): `CRISISADAPT_DB` (database file; by
default `data/crises_caps.db`; point it to a copy so that nothing entered in
the demo reaches the file the evaluation reads), `LLM_TIMEOUT` and
`LLM_MAX_RETRIES` (evaluation), `LLM_SEED` (fixed sampling seed),
`CRISISADAPT_LEGACY_API=true` (re-enables older endpoints that are not part of
the demonstration: free-text analysis, media monitoring, knowledge base).

## API

| Method and path | Purpose |
| --- | --- |
| `GET /api/crises` | Stored crises (the compiled database and those entered in the demo) |
| `POST /api/crises` | Store a crisis: `name`, `type`, `start_date` (YYYY-MM-DD), optional `crisis_category`, `location`, `severity` (1-5), `description` (at most 5,000 characters) |
| `GET`, `PUT`, `DELETE /api/crises/<id>` | One crisis; rows of the compiled database are read-only |
| `POST /api/crises/reset` | Delete every crisis entered in the demo; the compiled database stays as it is |
| `POST /api/aspects/intelligent` | The checklist for `{"crisis_id": <id>}` or `{"crisis": {...}}` (not stored); optional `"use_model": false` |
| `GET /api/health` | Server status and whether a model server answers |

The reply of `/api/aspects/intelligent` holds the profile (the layers and
warnings), the comparison, the ranking and action plan, the provenance of
every stage, `display` (the checklist in layer order and in ranking order,
and the origin of every action-plan entry) and `model_status`.

## Reproduce the paper's numbers

The evaluation runs on the 120 held-out test crises and does not use the web
server. Without a model (all stages on rules), on a CPU in a few seconds:

```bash
HF_HUB_OFFLINE=1 LLM_BASE_URL=http://127.0.0.1:9 python3 experiments/postreview/run_online_eval.py \
    --out eval/results_offline.json --systems crisisadapt,fema7,tfidf,keyword,universal8
```

With Qwen 2.5 7B (server started as above), once per seed 1, 2 and 3:

```bash
LLM_SEED=1 LLM_BASE_URL=http://localhost:8100/v1 LLM_MODEL=Qwen/Qwen2.5-7B-Instruct LLM_TIMEOUT=900 \
    python3 experiments/postreview/run_online_eval.py --out eval/results_online_seed1.json --workers 8
```

Summaries and statistics (one file per seed; several files are averaged):

```bash
python3 experiments/postreview/analyse_online_eval.py eval/results_online_seed1.json eval/results_online_seed2.json eval/results_online_seed3.json
python3 experiments/postreview/stats_online_eval.py eval/results_offline.json
```

Other models: `experiments/postreview/run_model_sweep.sh <gpus> <port> <hf_model_id>[:<seed>] ...`
starts a vLLM server per model, runs the evaluation and writes
`eval/results_models/<model>.json`; `experiments/postreview/summarise_models.py`
makes the per-model table. `scripts/layer_ablation.py` computes the ablation
over layers from the saved results. The results of every run in the paper are in
`eval/results_v4/`. `scripts/needs_eval.py` runs the evaluation on problems
reported for each event; its protocol, the 1,116 problems, all judgements and
the scores are in `eval/needs_eval/` (`python scripts/needs_eval.py score --tag a`
recomputes the scores of judge A, `--tag b` those of judge B, without a model).
The problems carry short quotes from English Wikipedia articles, which are under
CC BY-SA 4.0; the article of each crisis is named in `needs.json`. `eval/run_eval.py` provides functions that these scripts
import; run on its own it is an older evaluation that is not used for the
paper's numbers.

## Data

CrisisDB-619 (`data/crises_caps.db`, with exports in `data/release/`) holds
619 rows describing 457 past crises in 17 categories. Some events have
several rows; `is_duplicate_of` links each of them to the row that represents
the event. The authors compiled the rows from English-language web references
(mostly English Wikipedia) with the help of a language model. The impact
figures of 346 rows are recorded as checked against a cited web page (a sample
check found errors in this record, see `DATASHEET.md` section 8.11); 163 rows were
entered with one cited source and not checked again, and 110 are unchecked
(column `check_level`). Narratives and severity were written or assigned with
model help and were not checked.

`DATASHEET.md` gives the origin of every field, the fields that are not
released, and the errors found and corrected in December 2026 (section 8).
The database contains no text copied from third-party sources. The
`lessons` and `complaints` columns of earlier versions were filled from
fixed template sentences; they are not released, and by default the
demonstration does not read them. The reference checklists of the test set
were built when `complaints` was still present: 39 of the 120 references
contain one gap item derived from it, and the references are released as
they were used.

The released `data/crises_caps.db` is a cleaned copy that holds only the
released fields. The correction scripts, `scripts/db_counts.py` and
`scripts/export_dataset.py` are included so that every correction can be
read; they run on the full working database, which is not released, and
not on the cleaned copy (`scripts/README_corrections.md`).

## Licences and attribution

* Code: MIT (`LICENSE`, section A).
* Data: the responsible-use licence in `LICENSE`, section B.
* EM-DAT: the column `emdat_disno` holds EM-DAT event numbers as identifiers
  only (218 rows confirmed against the EM-DAT record, 2 unconfirmed). EM-DAT,
  the Emergency Events Database, CRED / UCLouvain, Brussels, Belgium,
  www.emdat.be (accessed 2026-04-27). No EM-DAT data are included; obtain
  EM-DAT under its own licence.
* Sources: the pages listed in `data_sources_json`, `crisis_source` and
  `verification_log` keep their own licences.
* Models: model weights (by default Qwen2.5-7B-Instruct, Apache 2.0) are
  downloaded by the user under their own licences.
