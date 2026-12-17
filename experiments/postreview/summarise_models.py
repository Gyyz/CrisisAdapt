"""One row per model from a directory of sweep results (run_model_sweep.sh),
plus optional extra result files (for example the main model's seed files).

  python3 experiments/postreview/summarise_models.py [RESULTS_DIR] [EXTRA.json ...]

RESULTS_DIR defaults to $RESULTS_DIR, else eval/results_models. For every model
it reports CrisisAdapt (as run, fixed layers, layer order), the prompting
baselines (zero-shot, chain-of-thought, RAG) and the closed-vocabulary
baseline, what the model completed in each stage of the pipeline, and how many
of the eight universal identifiers each prompting baseline's mapped answer
contains: the reference holds all eight for every crisis, so this coverage
drives much of a baseline's score. Differences are means over crises with a
95% bootstrap interval. Across models it gives the correlation between a
baseline's universal coverage and the CrisisAdapt minus baseline difference
in F1. summary.json is written into RESULTS_DIR.
"""
import glob
import json
import logging
import os
import sys
from statistics import mean

import numpy as np

logging.disable(logging.CRITICAL)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments", "postreview"))
import analyse_online_eval as A  # noqa: E402
from eval.run_eval import load_eval_set  # noqa: E402

PROMPTED = ("zeroshot_llm", "cot_llm", "rag_llm", "vocab_llm")


def boot_ci(d, seed=0, b=10000):
    d = np.asarray(d)
    ms = d[np.random.default_rng(seed).integers(0, len(d), size=(b, len(d)))].mean(axis=1)
    return float(np.quantile(ms, 0.025)), float(np.quantile(ms, 0.975))


def summarise(path, gt, univ):
    d = json.load(open(path))
    v = [A.views(r, gt[r["crisis_id"]]) for r in d["crises"]]
    systems = set(d["crises"][0]["systems"])

    def per(key, k="f1"):
        # a failed CrisisAdapt run has only the "as run" view (empty prediction, scored 0)
        return [100 * x.get(key, x[(key[0], "as run")])[k] for x in v]

    def m(key, k="f1"):
        return mean(per(key, k)) if key[0] in systems else None

    def diff(a, b, k="f1"):
        if a[0] not in systems or b[0] not in systems:
            return None
        dd = [p - q for p, q in zip(per(a, k), per(b, k))]
        return {"diff": mean(dd), "ci": boot_ci(dd)}

    ca = [r["systems"]["crisisadapt"]["prediction"] for r in d["crises"]]
    st = lambda stage: sum(1 for p in ca if (p.get("stage_provenance") or {}).get(stage) == "llm")
    srv = path[:-5] + ".server.json"
    srv = json.load(open(srv)) if os.path.exists(srv) else {}
    row = dict(
        file=os.path.relpath(path, ROOT), model=d["metadata"]["model"].split("/")[-1], n=d["metadata"]["n"],
        seed=d["metadata"].get("seed"), dtype=srv.get("dtype"), max_model_len=srv.get("max_model_len"),
        ca_f1=m(("crisisadapt", "as run")), ca_ndcg=m(("crisisadapt", "as run"), "ndcg"),
        ca_fixed_f1=m(("crisisadapt", "fixed layers")), ca_top10_f1=m(("crisisadapt", "top 10")),
        ca_layer_ndcg=m(("crisisadapt", "layer order"), "ndcg"),
        universal8_f1=m(("universal8", "as run")),
        disc=st("discoverer"), diff_stage=st("differentiator"), prio=st("prioritizer"),
        gap=st("gap_detector"), gap_runs=sum(1 for p in ca if (p.get("stage_provenance") or {}).get("gap_detector") in ("llm", "rule")),
        ranked=mean(p.get("ranked_by_model", 0) for p in ca), total=mean(p.get("ranked_total", 0) for p in ca),
        spec=mean(len(p.get("predicted_layers", {}).get("crisis_specific", [])) for p in ca),
        warn=mean(len(p.get("predicted_layers", {}).get("gap", [])) for p in ca),
        sec=mean(r["seconds"]["crisisadapt"] for r in d["crises"]),
        errors={k: a["errors"] for k, a in d["aggregate"].items() if a.get("errors")},
        empty={k: a["empty_predictions"] for k, a in d["aggregate"].items() if a.get("empty_predictions")},
    )
    for b in PROMPTED:
        if b not in systems:
            continue
        preds = [r["systems"][b]["prediction"] for r in d["crises"]]
        row[f"{b}_f1"] = m((b, "as run"))
        row[f"{b}_ndcg"] = m((b, "as run"), "ndcg")
        if b != "vocab_llm":
            row[f"{b}_strict_f1"] = m((b, "strict"))
        row[f"{b}_universal"] = mean(len(set(p.get("predicted_aspects", [])) & univ) for p in preds)
        row[f"{b}_kept"] = mean(len(p.get("predicted_aspects", [])) for p in preds)
        row[f"{b}_unmapped"] = mean(len(p.get("unmapped_predictions", [])) for p in preds)
        row[f"{b}_empty"] = sum(1 for p in preds if not p.get("predicted_aspects"))
        row[f"ca_minus_{b}"] = diff(("crisisadapt", "as run"), (b, "as run"))
    row["ca_minus_universal8"] = diff(("crisisadapt", "as run"), ("universal8", "as run"))
    row["fixed_minus_universal8"] = diff(("crisisadapt", "fixed layers"), ("universal8", "as run"))
    return row


def fmt(x, w=5):
    return f"{x:{w}.1f}" if isinstance(x, (int, float)) else " " * (w - 1) + "-"


def fmt_d(x):
    return f"{x['diff']:+5.1f} [{x['ci'][0]:+5.1f},{x['ci'][1]:+5.1f}]" if x else " " * 20


def main(argv):
    res_dir = os.environ.get("RESULTS_DIR") or os.path.join(ROOT, "eval", "results_models")
    extra = []
    for a in argv:
        if os.path.isdir(a):
            res_dir = a
        else:
            extra.append(a)
    gt = {c["crisis_id"]: c for c in load_eval_set()["crises"]}
    univ = {a["id"] for a in next(iter(gt.values()))["ground_truth_aspects"]["universal"]}
    files = sorted(f for f in glob.glob(os.path.join(res_dir, "*.json")) if not f.endswith((".server.json", "summary.json")))
    rows = sorted((summarise(f, gt, univ) for f in files + extra), key=lambda r: (r["model"], int(r["seed"] or 1)))
    label = lambda r: r["model"] + ("" if int(r["seed"] or 1) == 1 else f" seed {r['seed']}")

    print(f"F1 (NDCG@10 for CrisisAdapt's layer order); 'univ' = universal identifiers in a baseline's mapped answer (of 8)")
    print(f"{'model':28s} {'CA':>5s} {'fixed':>5s} {'layer':>5s} | {'ZS':>5s} {'CoT':>5s} {'RAG':>5s} {'vocab':>5s} | univ: {'ZS':>4s} {'CoT':>4s} {'RAG':>4s} {'voc':>4s} | stages disc diff prio gap | ranked  spec warn  s/crisis")
    for r in rows:
        print(f"{label(r):28s} {fmt(r['ca_f1'])} {fmt(r['ca_fixed_f1'])} {fmt(r['ca_layer_ndcg'])} |"
              f" {fmt(r.get('zeroshot_llm_f1'))} {fmt(r.get('cot_llm_f1'))} {fmt(r.get('rag_llm_f1'))} {fmt(r.get('vocab_llm_f1'))} |"
              f"       {fmt(r.get('zeroshot_llm_universal'), 4)} {fmt(r.get('cot_llm_universal'), 4)} {fmt(r.get('rag_llm_universal'), 4)} {fmt(r.get('vocab_llm_universal'), 4)} |"
              f"        {r['disc']:3d} {r['diff_stage']:4d} {r['prio']:4d} {r['gap']:3d}/{r['gap_runs']:<3d} | {r['ranked']:4.1f}/{r['total']:4.1f} {r['spec']:4.1f} {r['warn']:4.1f} {r['sec']:6.0f}"
              + (f"  errors={r['errors']}" if r["errors"] else "") + (f" empty={r['empty']}" if r["empty"] else ""))
    print(f"\nF1 differences, points [95% bootstrap CI over crises]")
    print(f"{'model':28s} {'CA - CoT':21s} {'CA - vocab':21s} {'CA - universal8':21s} {'fixed - universal8':21s}")
    for r in rows:
        print(f"{label(r):28s} {fmt_d(r.get('ca_minus_cot_llm'))} {fmt_d(r.get('ca_minus_vocab_llm'))} "
              f"{fmt_d(r.get('ca_minus_universal8'))} {fmt_d(r.get('fixed_minus_universal8'))}")
    corr = {}
    for b in ("zeroshot_llm", "cot_llm", "rag_llm", "vocab_llm"):
        pts = [(r[f"{b}_universal"], r[f"ca_minus_{b}"]["diff"]) for r in rows if r.get(f"ca_minus_{b}")]
        if len(pts) >= 3:
            x, y = np.array(pts).T
            corr[b] = {"n_models": len(pts), "pearson_r": float(np.corrcoef(x, y)[0, 1])}
            print(f"across {len(pts)} runs: correlation of {b} universal coverage with CA minus {b} F1: r = {corr[b]['pearson_r']:+.2f}")
    out = os.path.join(res_dir, "summary.json")
    json.dump({"rows": rows, "correlations": corr}, open(out, "w"), indent=1)
    print(f"\nwritten {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1:])
