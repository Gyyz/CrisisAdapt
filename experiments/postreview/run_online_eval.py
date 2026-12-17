"""Post-review evaluation: CrisisAdapt and all baselines in one session.

Runs the 120 test crises and writes per-crisis predictions, metrics and
per-stage provenance to a new results file. It does not touch eval/results.json.

What each system receives: name, type, category, severity, location and the
one-sentence description stored in the database (the evaluation set itself has
no description field). CrisisAdapt's prediction is listed in the order of its
own Stage 3 ranking, so that NDCG@10 and any top-k cut score the ranking the
user sees. Retrieval uses every training crisis (no date window).

Records of past crises (lessons, complaints) are read only when
CRISISADAPT_USE_HISTORY=true (config.USE_HISTORY_RECORDS); when they are off,
neither CrisisAdapt nor the RAG baseline sees them, so both receive the same
retrieved rows. When they are on, both see them only for retrieved crises of
the same kind of hazard or of a knock-on hazard (agents.aspect_adapter.records_for_pipeline).
Rows of the same event (is_duplicate_of) are never retrieved for
a test crisis (core.similarity). The script re-executes itself with
PYTHONHASHSEED=0 so that every run maps names to identifiers identically.

Without a model server (rule path only):
  LLM_BASE_URL=http://127.0.0.1:9 python3 experiments/postreview/run_online_eval.py \
      --out eval/results_offline_postreview3.json --systems crisisadapt,fema7,tfidf,keyword,universal8

Server used for the reported run (vLLM 0.31.0; whitespace must be disabled, otherwise
constrained decoding pads its JSON with whitespace until the 2,048-token limit and the
stages fall back to rules):
  CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen2.5-7B-Instruct --port 8100 --dtype float16 \
      --max-model-len 8192 --structured-outputs-config.backend xgrammar \
      --structured-outputs-config.disable_any_whitespace true

Usage:
  LLM_SEED=1 LLM_BASE_URL=http://localhost:8100/v1 LLM_MODEL=Qwen/Qwen2.5-7B-Instruct LLM_TIMEOUT=900 \
      python3 experiments/postreview/run_online_eval.py --out eval/results_online_postreview.json --workers 8
"""
import argparse, hashlib, json, logging, os, platform, sqlite3, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from statistics import mean, stdev

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

_state = {}


def _init():
    logging.basicConfig(level=logging.ERROR)
    from eval.run_eval import load_eval_set, load_train_test_split, evaluate_crisis
    from eval.baselines import (StaticFEMA7Baseline, TFIDFRetrievalBaseline, KeywordRuleBaseline,
                                ZeroShotLLMBaseline, ChainOfThoughtLLMBaseline, RAGLLMBaseline,
                                Universal8Baseline, ClosedVocabularyLLMBaseline)
    from core.similarity import SimilarityFinder
    from agents.aspect_adapter import aspect_adapter
    import sqlite3, config
    test_ids = set(load_train_test_split()["test_ids"])
    con = sqlite3.connect(f"file:{config.DATABASE_PATH}?mode=ro", uri=True)
    _state["descriptions"] = {i: (d or "") for i, d in con.execute("select id, description from crises")}
    con.close()
    _state.update(
        evaluate=evaluate_crisis, adapter=aspect_adapter,
        finder=SimilarityFinder(exclude_ids=test_ids),  # app defaults: no date window, five neighbours
        fema7=StaticFEMA7Baseline(), tfidf=TFIDFRetrievalBaseline(exclude_ids=test_ids),
        keyword=KeywordRuleBaseline(), zeroshot=ZeroShotLLMBaseline(),
        cot=ChainOfThoughtLLMBaseline(), rag=RAGLLMBaseline(),
        universal8=Universal8Baseline(), vocab=ClosedVocabularyLLMBaseline(),
    )


def _crisisadapt(info, similar):
    res = _state["adapter"].adapt_aspects(info, similar)
    profile = res.get("profile", {})
    layers = {"universal": "universal_aspects", "type_shared": "type_shared_aspects",
              "crisis_specific": "crisis_specific_aspects", "gap": "gap_aspects"}
    layer_order, weights, by_layer, prov, names = [], {}, {}, {}, {}
    for name, key in layers.items():
        by_layer[name] = []
        for a in profile.get(key, []):
            if a.get("id"):
                layer_order.append(a["id"]); weights[a["id"]] = a.get("weight", 0.5)
                by_layer[name].append(a["id"]); prov[a["id"]] = a.get("provenance")
                names[a["id"]] = a.get("name_en", "")
    prio = res.get("prioritization") if isinstance(res.get("prioritization"), dict) else {}
    # The scored order is the Stage 3 ranking; anything it left out follows in layer order.
    ranked = [a.get("id") for a in prio.get("prioritized_aspects", []) if a.get("id") in weights]
    ranked = list(dict.fromkeys(ranked))
    ids = ranked + [i for i in layer_order if i not in set(ranked)]
    return {
        "predicted_aspects": ids, "layer_order": layer_order, "predicted_weights": weights,
        "predicted_layers": by_layer, "aspect_names": names,
        "aspect_provenance": prov, "stage_provenance": res.get("provenance", {}),
        "ranked_by_model": sum(1 for a in prio.get("prioritized_aspects", []) if a.get("source") == "llm"),
        "ranked_total": len(prio.get("prioritized_aspects", [])),
    }


def _one(crisis, systems=None):
    if "evaluate" not in _state:
        _init()
    _state["systems"] = systems
    info = {
        "id": crisis.get("crisis_id"), "name": crisis.get("name"), "type": crisis.get("type"),
        "crisis_category": crisis.get("crisis_category", ""), "severity": crisis.get("severity", 3),
        "location": crisis.get("location", ""),
        "description": crisis.get("description") or _state["descriptions"].get(crisis.get("crisis_id"), ""),
        "start_date": crisis.get("start_date", ""), "detailed_narrative": crisis.get("detailed_narrative", ""),
    }
    from agents.aspect_adapter import records_for_pipeline
    similar = _state["finder"].find_similar_crises(info)
    # The RAG baseline gets exactly what the pipeline may read.
    similar_seen = records_for_pipeline(info, similar)
    out, timing = {}, {}
    runs = [
        ("crisisadapt", lambda: _crisisadapt(info, similar)),
        ("zeroshot_llm", lambda: _state["zeroshot"].predict(info)),
        ("cot_llm", lambda: _state["cot"].predict(info)),
        ("rag_llm", lambda: _state["rag"].predict(info, similar_seen)),
        ("vocab_llm", lambda: _state["vocab"].predict(info)),
        ("fema7", lambda: _state["fema7"].predict(info)),
        ("tfidf", lambda: _state["tfidf"].predict(info)),
        ("keyword", lambda: _state["keyword"].predict(info)),
        ("universal8", lambda: _state["universal8"].predict(info)),
    ]
    wanted = _state.get("systems")
    for name, fn in runs:
        if wanted and name not in wanted:
            continue
        t = time.time()
        try:
            pred = fn()
        except Exception as e:  # recorded, never silently replaced
            pred = {"predicted_aspects": [], "predicted_weights": {}, "predicted_layers": {}, "error": repr(e)[:300]}
        timing[name] = round(time.time() - t, 2)
        out[name] = {"prediction": pred, "metrics": _state["evaluate"](name, pred, crisis)}
    return {"crisis_id": crisis.get("crisis_id"), "crisis_name": crisis.get("name"),
            "crisis_category": crisis.get("crisis_category", ""), "seconds": timing,
            "retrieved_ids": [c.get("id") for c in similar], "systems": out}


DB_CACHE_COLUMNS = {"adaptation_result", "predicted_aspects", "matched_aspects", "analysis_result", "updated_at"}


def db_fingerprint(path):
    """Row count and a hash of the crises table, without the columns the demo
    may write (cached outputs, update time), so that the hash identifies the
    data the evaluation reads."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    cols = [r[1] for r in con.execute("PRAGMA table_info(crises)") if r[1] not in DB_CACHE_COLUMNS]
    h = hashlib.sha256()
    rows = con.execute(f"select {', '.join(cols)} from crises order by id").fetchall()
    for row in rows:
        h.update(json.dumps(row, ensure_ascii=False, default=str).encode())
    con.close()
    return len(rows), h.hexdigest()


def code_fingerprint():
    """Hash of the code that produces predictions and scores."""
    h = hashlib.sha256()
    for sub in ("config.py", "core", "agents", "eval", "experiments/postreview"):
        base = os.path.join(ROOT, sub)
        files = [base] if os.path.isfile(base) else sorted(
            os.path.join(d, f) for d, _, fs in os.walk(base) for f in fs if f.endswith(".py"))
        for f in files:
            h.update(os.path.relpath(f, ROOT).encode()); h.update(open(f, "rb").read())
    return h.hexdigest()


def main():
    if os.environ.get("PYTHONHASHSEED") != "0":
        # Identifier mapping must not depend on the hash seed (workers inherit it).
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable] + sys.argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--systems", default="", help="comma-separated subset; default all")
    args = ap.parse_args()
    from eval.run_eval import load_eval_set, load_train_test_split
    import config
    n_rows, db_hash = db_fingerprint(config.DATABASE_PATH)
    if n_rows != 619 and not os.environ.get("ALLOW_OTHER_DB"):
        sys.exit(f"{config.DATABASE_PATH} has {n_rows} crises, not the 619 of CrisisDB-619 (set ALLOW_OTHER_DB=1 to run anyway)")
    print(f"database {config.DATABASE_PATH}: {n_rows} crises, sha256 {db_hash[:16]}; history records "
          f"{'ON' if config.USE_HISTORY_RECORDS else 'off'}", flush=True)
    test_ids = set(load_train_test_split()["test_ids"])
    crises = [c for c in load_eval_set()["crises"] if c.get("crisis_id") in test_ids]
    if args.limit:
        crises = crises[: args.limit]
    systems = [x for x in args.systems.split(",") if x] or None
    t0 = time.time(); rows = []; failed = []
    partial = open(args.out + ".partial.jsonl", "w")  # survives a crash of the run
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_one, c, systems): c for c in crises}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                row = f.result()
            except Exception as e:
                failed.append({"crisis_id": futs[f].get("crisis_id"), "error": repr(e)[:300]})
                continue
            rows.append(row); partial.write(json.dumps(row, ensure_ascii=False) + "\n"); partial.flush()
            if i % 10 == 0 or i == len(futs):
                print(f"[{i}/{len(futs)}] {time.time() - t0:.0f}s", flush=True)
    partial.close()
    if not rows:
        sys.exit(f"no crisis completed; failures: {failed[:3]}")
    rows.sort(key=lambda r: r["crisis_id"])
    agg = {}
    for name in rows[0]["systems"]:
        keys = sorted({k for r in rows for k in r["systems"][name]["metrics"]})
        agg[name] = {}
        for k in keys:
            vals = [r["systems"][name]["metrics"][k] for r in rows if r["systems"][name]["metrics"].get(k) is not None]
            if vals:
                agg[name][k + "_mean"] = round(mean(vals), 4)
                agg[name][k + "_stdev"] = round(stdev(vals), 4) if len(vals) > 1 else 0.0
        agg[name]["errors"] = sum(1 for r in rows if r["systems"][name]["prediction"].get("error"))
        agg[name]["empty_predictions"] = sum(1 for r in rows if not r["systems"][name]["prediction"].get("predicted_aspects"))
    from eval.baselines import BASELINE_TEMPERATURE
    json.dump({"metadata": {"n": len(rows), "failed_crises": failed, "seed": os.environ.get("LLM_SEED"),
                            "systems": systems or "all", "model": config.LLM_MODEL, "base_url": config.LLM_BASE_URL,
                            "workers": args.workers, "wall_seconds": round(time.time() - t0),
                            "date": time.strftime("%Y-%m-%d %H:%M"),
                            "use_history_records": config.USE_HISTORY_RECORDS,
                            "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
                            "baseline_temperature": BASELINE_TEMPERATURE, "pipeline_temperature": 0.3,
                            "llm_max_tokens": config.LLM_MAX_TOKENS, "llm_timeout": config.LLM_TIMEOUT,
                            "database": {"path": config.DATABASE_PATH, "rows": n_rows, "sha256": db_hash},
                            "code_sha256": code_fingerprint(), "python": platform.python_version()},
               "aggregate": agg, "crises": rows}, open(args.out, "w"), indent=1, ensure_ascii=False)
    os.remove(args.out + ".partial.jsonl")
    for name, a in agg.items():
        print(f"{name:14s} P {100*a.get('precision_mean',0):5.1f} R {100*a.get('recall_mean',0):5.1f} F1 {100*a.get('f1_mean',0):5.1f} NDCG {100*a.get('ndcg_10_mean',0):5.1f} err {a['errors']} empty {a['empty_predictions']}")


if __name__ == "__main__":
    main()
