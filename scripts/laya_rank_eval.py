#!/usr/bin/env python3
"""NDCG@10 of the CrisisAdapt checklist when its order comes from the Laya decision model.

Reads the item scores written by scripts/laya_rank.py and the stored evaluation runs, reorders each
stored checklist (the items are unchanged, so precision, recall and F1 are unchanged) and scores the
order with the evaluation's own NDCG@10 against the rule-derived reference. Orders compared:
  layer order            universal, type-shared, crisis-specific (interface default)
  Stage 3                the order stored in the run (rules offline, the language model online)
  Laya urgency           expected urgency over the whole list (primary, fixed before scoring)
  Laya critical          probability that neglect costs lives within days (secondary)
  Laya within layers     layers kept in order, items sorted by expected urgency inside each layer
Ties keep layer order. Differences are paired over crises, with a 95% bootstrap interval.

  python3 scripts/laya_rank_eval.py eval/results_v4/laya/scores.json eval/results_v4/offline_history_off.json ...
"""
import ast, json, os, random, statistics as st, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from eval.metrics import ndcg_at_k  # noqa: E402
from eval.run_eval import extract_ground_truth_ids, load_eval_set  # noqa: E402


def boot(d, n=10000, seed=0):
    rng = random.Random(seed); m = len(d)
    xs = sorted(st.mean(d[rng.randrange(m)] for _ in range(m)) for _ in range(n))
    return xs[int(0.025 * n)], xs[int(0.975 * n)]


def orders(row, scores):
    pred = row["systems"]["crisisadapt"]["prediction"]
    names = pred.get("aspect_names") or {}
    if isinstance(names, str):
        names = ast.literal_eval(names)
    lo = pred["layer_order"]
    s = {i: scores[f"{row['crisis_id']}\t{names.get(i, i)}"] for i in lo}
    pos = {i: n for n, i in enumerate(lo)}
    layer = {i: n for n, k in enumerate(("universal", "type_shared", "crisis_specific", "gap")) for i in pred.get("predicted_layers", {}).get(k, [])}
    return {
        "layer order": lo,
        "Stage 3": pred["predicted_aspects"],
        "Laya urgency": sorted(lo, key=lambda i: (-s[i]["expected_urgency"], pos[i])),
        "Laya critical": sorted(lo, key=lambda i: (-s[i]["critical"], pos[i])),
        "Laya within layers": sorted(lo, key=lambda i: (layer.get(i, 9), -s[i]["expected_urgency"], pos[i])),
    }


def main(score_path, paths):
    scores = json.load(open(score_path))["scores"]
    gt = {c["crisis_id"]: extract_ground_truth_ids(c.get("ground_truth_aspects", {}))[1] for c in load_eval_set()["crises"]}
    groups = {}
    for p in paths:
        d = json.load(open(p))
        # The offline run also records the configured model name, so group by what ranked the list.
        ranked = sum(r["systems"]["crisisadapt"]["prediction"].get("ranked_by_model", 0) for r in d["crises"])
        groups.setdefault(d["metadata"].get("model") if ranked else "no model", []).append(d)
    out = {}
    for model, runs in groups.items():
        per = {}
        for d in runs:
            for row in d["crises"]:
                for k, ids in orders(row, scores).items():
                    per.setdefault(k, {}).setdefault(row["crisis_id"], []).append(ndcg_at_k(list(dict.fromkeys(ids)), gt[row["crisis_id"]], k=10))
        ids = sorted(per["layer order"])
        v = {k: [st.mean(per[k][i]) for i in ids] for k in per}
        print(f"\n{model} ({len(runs)} run{'s' if len(runs) > 1 else ''}, {len(ids)} crises)")
        print(f"{'order':20s} {'NDCG@10':>8s}   {'minus layer order':>28s}   {'minus Stage 3':>28s}   W/T/L vs Stage 3")
        out[model] = {}
        for k in v:
            cells = []
            rec = {"ndcg": 100 * st.mean(v[k])}
            for ref in ("layer order", "Stage 3"):
                d = [100 * (a - b) for a, b in zip(v[k], v[ref])]
                lo, hi = boot(d) if k != ref else (0.0, 0.0)
                cells.append(f"{st.mean(d):+6.1f} [{lo:+6.1f}, {hi:+6.1f}]"); rec["minus " + ref] = {"diff": st.mean(d), "ci": [lo, hi]}
            d = [a - b for a, b in zip(v[k], v["Stage 3"])]
            w, l = sum(x > 1e-9 for x in d), sum(x < -1e-9 for x in d); rec["wtl_vs_stage3"] = [w, len(d) - w - l, l]
            print(f"{k:20s} {rec['ndcg']:8.1f}   {cells[0]:>28s}   {cells[1]:>28s}   {w}/{len(d) - w - l}/{l}")
            out[model][k] = rec
    json.dump(out, open(os.path.join(os.path.dirname(score_path), "ndcg.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
