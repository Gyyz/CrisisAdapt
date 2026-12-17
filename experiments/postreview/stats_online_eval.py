"""Intervals, category-level counts and equivalence tests for result files
written by run_online_eval.py (one file per seed).

  python3 experiments/postreview/stats_online_eval.py RESULTS.json [RESULTS_seed2.json ...]
      [--one-per-event] [--margin 3] [--by-category] [--json OUT.json]

Scores come from the views of analyse_online_eval.py (as run, fixed layers,
layer order, ...). Per-crisis scores are averaged over the files (seeds)
first. For each comparison A minus B it reports, in points:

  diff      mean difference over the test crises;
  CI        95% percentile bootstrap over crises (10,000 resamples, seed 0);
  CI cat    95% bootstrap that resamples hazard categories (with all their
            crises): the reference is derived by rule, mostly from the
            category, so crises of one category are not independent;
  crises    on how many crises A is ahead / level / behind;
  cats      the same over the 17 categories (mean difference per category);
  TOST      p-value of a paired two one-sided t-test that the difference
            lies within +-margin points (a small p supports "equivalent
            within the margin"; a large p says nothing).
A difference that is the same on every crisis is reported as such, without
intervals or tests: it is a property of the two lists, not an estimate.

Diagnostic rows (not systems; they are written in the reference's own
vocabulary and show how much of a score is vocabulary agreement):
  universal + keyword  the eight universal identifiers, then the Keyword
                       baseline's identifiers (needs keyword in the file);
  reference lists      the eight universal identifiers and the type-shared
                       list that the reference builder uses for the category;
  oracle-55            the universal identifiers and every reference item that
                       exists among the system's 55 fixed identifiers, in
                       reference-weight order: the best score an output
                       restricted to the system's fixed vocabulary can reach.

It also reports recall on the reference's type-shared items, on the crises
whose reference has some.
"""
import json
import os
import sys
from collections import defaultdict
from statistics import mean

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyse_online_eval as A  # noqa: E402  (puts the repository root on sys.path)
from eval.run_eval import load_eval_set, extract_ground_truth_ids  # noqa: E402

METRICS = ("p", "r", "f1", "ndcg")
B = 10000

# views() scores id lists through analyse_online_eval._score; keep the scored
# list too, so that layer-level recall can be computed from the same views.
_orig_score = A._score


def _score_with_ids(ids, gt_ids, gt_w, extra_wrong=0):
    s = _orig_score(ids, gt_ids, gt_w, extra_wrong)
    s["ids"] = list(dict.fromkeys(ids))
    return s


A._score = _score_with_ids

PAIRS = [
    # the static controls
    (("crisisadapt", "fixed layers"), ("universal8", "as run")),
    (("crisisadapt", "fixed layers"), ("fema7", "as run")),
    (("universal8", "as run"), ("fema7", "as run")),
    (("crisisadapt", "as run"), ("universal8", "as run")),
    (("crisisadapt", "as run"), ("fema7", "as run")),
    (("crisisadapt", "top 10"), ("universal8", "as run")),
    # ranking
    (("crisisadapt", "layer order"), ("crisisadapt", "as run")),
    (("crisisadapt", "layer order"), ("universal8", "as run")),
    # the model
    (("crisisadapt", "as run"), ("crisisadapt", "fixed layers")),
    (("crisisadapt", "as run"), ("vocab_llm", "as run")),
    (("crisisadapt", "fixed layers"), ("vocab_llm", "as run")),
    (("vocab_llm", "as run"), ("universal8", "as run")),
    (("crisisadapt", "as run"), ("cot_llm", "as run")),
    (("crisisadapt", "as run"), ("cot_llm", "strict")),
    (("crisisadapt", "as run"), ("zeroshot_llm", "strict")),
    (("crisisadapt", "as run"), ("rag_llm", "strict")),
    (("vocab_llm", "as run"), ("cot_llm", "as run")),
    (("cot_llm", "as run"), ("fema7", "as run")),
    (("cot_llm", "as run"), ("universal8", "as run")),
    (("rag_llm", "as run"), ("cot_llm", "as run")),
]
BY_CATEGORY = [(PAIRS[0], "f1"), (PAIRS[1], "f1"), (PAIRS[6], "ndcg"), (PAIRS[12], "f1")]


def closed_vocabulary():
    from eval.baselines import _closed_vocabulary
    return {i for i, _, _ in _closed_vocabulary()}


def reference_lists():
    """The type-shared lists the reference builder uses, by category."""
    from eval.create_eval_set import TYPE_SHARED_ASPECTS
    return TYPE_SHARED_ASPECTS


def boot_ci(d, rng):
    d = np.asarray(d)
    idx = rng.integers(0, len(d), size=(B, len(d)))
    ms = d[idx].mean(axis=1)
    return float(np.quantile(ms, 0.025)), float(np.quantile(ms, 0.975))


def cluster_boot_ci(d, groups, rng):
    d = np.asarray(d)
    labels = sorted(set(groups))
    members = [np.flatnonzero(np.asarray(groups) == g) for g in labels]
    sums = np.array([d[m].sum() for m in members])
    counts = np.array([len(m) for m in members])
    pick = rng.integers(0, len(labels), size=(B, len(labels)))
    ms = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
    return float(np.quantile(ms, 0.025)), float(np.quantile(ms, 0.975))


def tost_p(d, margin):
    from scipy.stats import ttest_1samp
    d = np.asarray(d)
    lo = ttest_1samp(d, -margin, alternative="greater").pvalue
    hi = ttest_1samp(d, margin, alternative="less").pvalue
    return float(max(lo, hi))


def wtl(d, eps=1e-9):
    return (sum(1 for x in d if x > eps), sum(1 for x in d if abs(x) <= eps), sum(1 for x in d if x < -eps))


def main(paths, per_event=False, margin=3.0, by_category=False, json_out=None):
    gt_all = {c["crisis_id"]: c for c in load_eval_set()["crises"]}
    runs = []
    for p in paths:
        data = json.load(open(p))
        runs.append({r["crisis_id"]: A.views(r, gt_all[r["crisis_id"]]) for r in data["crises"]})
    ids = sorted(set.intersection(*[set(per) for per in runs]))
    if per_event:
        n_all = len(ids)
        ids = A.one_per_event(ids)
        print(f"one crisis per event: {len(ids)} of {n_all} test crises")
    cat = {i: gt_all[i].get("crisis_category") or "Other" for i in ids}
    keys = sorted({k for per in runs for i in ids for k in per[i]})

    # Reference per crisis.
    ref = {}
    for i in ids:
        g = gt_all[i]
        layer_ids, w = extract_ground_truth_ids(g.get("ground_truth_aspects", {}))
        ts = [a["id"] for a in g.get("ground_truth_aspects", {}).get("type_shared", [])]
        ref[i] = {"ids": g.get("all_aspect_ids", layer_ids), "w": w, "ts": ts}

    # Diagnostic rows, computed once (they do not depend on the seed).
    univ = [a["id"] for a in gt_all[ids[0]]["ground_truth_aspects"]["universal"]]
    vocab55, lists = closed_vocabulary(), reference_lists()
    diag = defaultdict(dict)
    for i in ids:
        g, r = gt_all[i], ref[i]
        c = cat[i]
        c = "Cyclone" if c in ("Hurricane", "Typhoon") else c
        diag[("diagnostic", "reference lists")][i] = A._score(univ + lists.get(c, []), r["ids"], r["w"])
        extra = sorted((a for a in r["ids"] if a in vocab55 and a not in univ), key=lambda a: -r["w"].get(a, 0))
        diag[("diagnostic", "oracle-55")][i] = A._score(univ + extra, r["ids"], r["w"])
        kw = runs[0][i].get(("keyword", "as run"))
        if kw is not None:
            diag[("diagnostic", "universal + keyword")][i] = A._score(univ + [a for a in kw["ids"] if a not in univ], r["ids"], r["w"])

    def series(k, m):
        if k[0] == "diagnostic":
            return [diag[k][i][m] for i in ids]
        # A run in which the system failed on a crisis has no view for it: 0.
        return [mean(per[i][k][m] if k in per[i] else 0.0 for per in runs) for i in ids]

    out = {"files": paths, "n": len(ids), "one_per_event": per_event, "margin_points": margin, "rows": {}, "pairs": [], "type_shared_recall": {}}
    print(f"\n{'system':14s} {'view':20s} {'P':>6s} {'R':>6s} {'F1':>6s} {'NDCG':>6s}   (n={len(ids)}, mean over {len(runs)} file(s))")
    for k in keys + sorted(diag):
        row = {m: 100 * mean(series(k, m)) for m in METRICS}
        out["rows"][f"{k[0]} | {k[1]}"] = row
        print(f"{k[0]:14s} {k[1]:20s} " + " ".join(f"{row[m]:6.1f}" for m in METRICS))

    rng = np.random.default_rng(0)
    print(f"\nA minus B, points: diff [95% CI over crises] [95% CI over categories]; crises ahead/level/behind; categories; TOST p (+-{margin:g})")
    for a, b in PAIRS:
        if a not in keys or b not in keys:
            continue
        print(f"{a[0]} [{a[1]}] - {b[0]} [{b[1]}]")
        for m in ("f1", "ndcg", "r", "p"):
            x, y = series(a, m), series(b, m)
            d = [100 * (u - v) for u, v in zip(x, y)]
            rec = {"a": list(a), "b": list(b), "metric": m, "diff": mean(d), "crises_wtl": wtl(d)}
            bycat = defaultdict(list)
            for i, v in zip(ids, d):
                bycat[cat[i]].append(v)
            rec["categories_wtl"] = wtl([mean(v) for v in bycat.values()])
            if max(d) - min(d) < 1e-9:
                rec["deterministic"] = True
                print(f"   {m:5s} {rec['diff']:+6.1f} on every crisis")
            else:
                rec["ci"], rec["ci_category"] = boot_ci(d, rng), cluster_boot_ci(d, [cat[i] for i in ids], rng)
                rec["tost_p"] = tost_p(d, margin)
                from scipy.stats import wilcoxon
                rec["wilcoxon_p"] = float(wilcoxon(x, y).pvalue)
                print(f"   {m:5s} {rec['diff']:+6.1f} [{rec['ci'][0]:+5.1f}, {rec['ci'][1]:+5.1f}] [{rec['ci_category'][0]:+5.1f}, {rec['ci_category'][1]:+5.1f}]"
                      f"  crises {rec['crises_wtl'][0]}/{rec['crises_wtl'][1]}/{rec['crises_wtl'][2]}"
                      f"  cats {rec['categories_wtl'][0]}/{rec['categories_wtl'][1]}/{rec['categories_wtl'][2]}"
                      f"  TOST p={rec['tost_p']:.3f}  (Wilcoxon p={rec['wilcoxon_p']:.1e})")
            out["pairs"].append(rec)

    if by_category:
        shown = [(a, b, m) for (a, b), m in BY_CATEGORY if a in keys and b in keys]
        print("\ndifference by category (points)")
        for j, (a, b, m) in enumerate(shown):
            print(f"   ({j + 1}) {m.upper()} {a[0]} [{a[1]}] - {b[0]} [{b[1]}]")
        print(f"{'category':20s} {'n':>3s} " + " ".join(f"{'(' + str(j + 1) + ')':>7s}" for j in range(len(shown))))
        for c in sorted(set(cat.values())):
            sel = [j for j, i in enumerate(ids) if cat[i] == c]
            cells = []
            for a, b, m in shown:
                x, y = series(a, m), series(b, m)
                cells.append(f"{100 * mean(x[j] - y[j] for j in sel):+7.1f}")
            print(f"{c:20s} {len(sel):3d} " + " ".join(cells))

    # Recall on the reference's type-shared items.
    has_ts = [i for i in ids if ref[i]["ts"]]
    print(f"\nrecall on the reference's type-shared items ({len(has_ts)} crises have some)")
    for k in keys + sorted(diag):
        vals = []
        for i in has_ts:
            per_run = []
            for per in ([None] if k[0] == "diagnostic" else runs):
                s = diag[k][i] if k[0] == "diagnostic" else per[i].get(k)
                got = set(s["ids"]) if s else set()
                per_run.append(len(got & set(ref[i]["ts"])) / len(ref[i]["ts"]))
            vals.append(mean(per_run))
        out["type_shared_recall"][f"{k[0]} | {k[1]}"] = 100 * mean(vals)
        print(f"   {k[0]:14s} {k[1]:20s} {100 * mean(vals):5.1f}")

    if json_out:
        json.dump(out, open(json_out, "w"), indent=1)
        print(f"\nwritten {json_out}")


if __name__ == "__main__":
    argv = sys.argv[1:]
    opts = {"--one-per-event": False, "--by-category": False}
    margin, json_out, paths = 3.0, None, []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in opts:
            opts[a] = True
        elif a == "--margin":
            margin = float(argv[i + 1]); i += 1
        elif a == "--json":
            json_out = argv[i + 1]; i += 1
        else:
            paths.append(a)
        i += 1
    if not paths:
        sys.exit(__doc__)
    main(paths, per_event=opts["--one-per-event"], margin=margin, by_category=opts["--by-category"], json_out=json_out)
