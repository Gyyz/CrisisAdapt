"""Summarise one or more result files written by run_online_eval.py.

  python3 experiments/postreview/analyse_online_eval.py RESULTS.json [RESULTS_seed2.json ...]

For every system it reports precision, recall, F1 and NDCG@10 under the views
below, averaged over the files given (one file per seed), with the standard
deviation across files when there is more than one.

Views
  as run        every identifier the system output, in its own order.
  top 10        CrisisAdapt only: the first ten items of its Stage 3 ranking.
  fixed layers  CrisisAdapt only: Layers 1 and 2 (no model needed), Stage 3 order.
  strict        prompting baselines only: a proposal that maps to no reference
                identifier counts as a wrong prediction (as CrisisAdapt's open
                layers already do in "as run").
  mapped only   CrisisAdapt only: its open-layer names are put through the
                aligner used for the baselines; names that map to nothing are
                dropped (the treatment the baselines get in "as run").
  names mapped  CrisisAdapt only: every item, template items included, is put
                through the aligner by its display name, exactly as a baseline's
                free text is; unmapped names are dropped. The reference's
                type-shared lists were written separately from the templates
                (8 of their identifiers are template identifiers), so this view
                shows what the templates score when matched by name. The aligner
                is a token-overlap heuristic and some of its matches are wrong.
  layer order   CrisisAdapt only: the full list in layer order (universal,
                type-shared, crisis-specific, warnings), i.e. without Stage 3.
The universal8 system is a control: the eight universal aspects for every
crisis. The reference contains all eight for every crisis.
For CrisisAdapt it also reports how many model items the discoverer dropped
because their names only repeat the prompt's considerations
(agents/aspect_discoverer.py, HEADING_VOCABULARY).

--one-per-event repeats the paired tests on one test crisis per event (the
lowest id of each group of rows linked by is_duplicate_of).
"""
import json, os, sys
from statistics import mean, stdev

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from eval.metrics import aspect_precision, aspect_recall, aspect_f1, ndcg_at_k  # noqa: E402
from eval.run_eval import load_eval_set, extract_ground_truth_ids  # noqa: E402
from eval.baselines import _align_to_canonical  # noqa: E402

LLM_BASELINES = ("zeroshot_llm", "cot_llm", "rag_llm")


def _score(ids, gt_ids, gt_w, extra_wrong=0):
    ids = list(dict.fromkeys(ids))
    tp = len(set(ids) & set(gt_ids))
    n = len(ids) + extra_wrong
    p = tp / n if n else 0.0
    r = aspect_recall(ids, gt_ids)
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"p": p, "r": r, "f1": f, "ndcg": ndcg_at_k(ids, gt_w, k=10), "n": n}


def views(row, gt):
    gt_ids_layer, gt_w = extract_ground_truth_ids(gt.get("ground_truth_aspects", {}))
    gt_ids = gt.get("all_aspect_ids", gt_ids_layer)
    out = {}
    for name, sysres in row["systems"].items():
        pred = sysres["prediction"]
        ids = pred.get("predicted_aspects", [])
        out[(name, "as run")] = _score(ids, gt_ids, gt_w)
        if name == "crisisadapt" and not pred.get("error"):
            layers = pred.get("predicted_layers", {})
            fixed = set(layers.get("universal", [])) | set(layers.get("type_shared", []))
            out[(name, "top 10")] = _score(ids[:10], gt_ids, gt_w)
            out[(name, "fixed layers")] = _score([i for i in ids if i in fixed], gt_ids, gt_w)
            names = pred.get("aspect_names", {})
            mapped = []
            for i in ids:
                if i in fixed:
                    mapped.append(i)
                else:
                    m = _align_to_canonical(names.get(i) or i.replace("_", " "))
                    if m:
                        mapped.append(m)
            out[(name, "mapped only")] = _score(mapped, gt_ids, gt_w)
            all_mapped = []
            for i in ids:
                m = _align_to_canonical(names.get(i) or i.replace("_", " "))
                if m:
                    all_mapped.append(m)
            out[(name, "names mapped")] = _score(all_mapped, gt_ids, gt_w)
            if pred.get("layer_order"):
                out[(name, "layer order")] = _score(pred["layer_order"], gt_ids, gt_w)
        if name in LLM_BASELINES:
            out[(name, "strict")] = _score(ids, gt_ids, gt_w, extra_wrong=len(pred.get("unmapped_predictions", [])))
    return out


def one_per_event(ids):
    """One crisis per event among ids: the lowest id of each duplicate group."""
    from core.similarity import _duplicate_roots
    roots = _duplicate_roots()
    keep = {}
    for i in sorted(ids):
        keep.setdefault(roots.get(i, i), i)
    return sorted(keep.values())


def main(paths, per_event=False):
    gt = {c["crisis_id"]: c for c in load_eval_set()["crises"]}
    runs = []
    for p in paths:
        data = json.load(open(p))
        per = {r["crisis_id"]: views(r, gt[r["crisis_id"]]) for r in data["crises"]}
        runs.append((p, data, per))
        meta = data["metadata"]
        print(f"{os.path.basename(p)}: n={meta['n']} seed={meta.get('seed')} model={meta.get('model')} "
              f"wall={meta.get('wall_seconds')}s failed={len(meta.get('failed_crises', []))}")
        for name, a in data["aggregate"].items():
            if a.get("errors"):
                print(f"   {name}: {a['errors']} errors")

    keys = sorted({k for _, _, per in runs for v in per.values() for k in v})
    print(f"\n{'system':14s} {'view':13s} {'P':>12s} {'R':>12s} {'F1':>12s} {'NDCG@10':>12s} {'items':>6s}")
    table = {}
    for k in keys:
        cells = {}
        for m in ("p", "r", "f1", "ndcg", "n"):
            per_run = [mean(v[k][m] for v in per.values() if k in v) for _, _, per in runs]
            cells[m] = (mean(per_run), stdev(per_run) if len(per_run) > 1 else None)
        table[k] = cells
        fmt = lambda c: f"{100*c[0]:5.1f}" + (f"±{100*c[1]:3.1f}" if c[1] is not None else "")
        print(f"{k[0]:14s} {k[1]:13s} {fmt(cells['p']):>12s} {fmt(cells['r']):>12s} {fmt(cells['f1']):>12s} "
              f"{fmt(cells['ndcg']):>12s} {cells['n'][0]:6.1f}")

    # Paired tests on per-crisis scores averaged over the runs.
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        wilcoxon = None
    ids = sorted(set.intersection(*[set(per) for _, _, per in runs]))
    if per_event:
        n_all = len(ids)
        ids = one_per_event(ids)
        print(f"\none crisis per event: {len(ids)} of {n_all} test crises")
        for k in keys:
            vals = {m: mean(mean(per[i][k][m] for _, _, per in runs if k in per[i]) for i in ids if all(k in per[i] for _, _, per in runs)) for m in ("p", "r", "f1", "ndcg")}
            print(f"{k[0]:14s} {k[1]:13s} " + " ".join(f"{100*vals[m]:12.1f}" for m in ("p", "r", "f1", "ndcg")))

    def series(k, m):
        # A run in which the system failed on a crisis has no view for it; such a
        # crisis is scored as an empty prediction (0) in that run.
        return [mean(per[i][k][m] if k in per[i] else 0.0 for _, _, per in runs) for i in ids]

    pairs = [(("crisisadapt", "as run"), ("fema7", "as run")), (("crisisadapt", "top 10"), ("fema7", "as run")),
             (("crisisadapt", "fixed layers"), ("fema7", "as run")),
             (("crisisadapt", "as run"), ("cot_llm", "as run")), (("crisisadapt", "as run"), ("cot_llm", "strict")),
             (("crisisadapt", "mapped only"), ("cot_llm", "as run")),
             (("crisisadapt", "as run"), ("zeroshot_llm", "strict")), (("crisisadapt", "as run"), ("rag_llm", "strict")),
             (("crisisadapt", "mapped only"), ("rag_llm", "as run")), (("crisisadapt", "mapped only"), ("zeroshot_llm", "as run")),
             (("cot_llm", "as run"), ("fema7", "as run")), (("rag_llm", "as run"), ("cot_llm", "as run")),
             # controls and the closed-vocabulary baseline
             (("crisisadapt", "as run"), ("universal8", "as run")),
             (("crisisadapt", "fixed layers"), ("universal8", "as run")),
             (("crisisadapt", "top 10"), ("universal8", "as run")),
             (("universal8", "as run"), ("fema7", "as run")),
             (("crisisadapt", "layer order"), ("crisisadapt", "as run")),
             (("crisisadapt", "names mapped"), ("crisisadapt", "as run")),
             (("crisisadapt", "as run"), ("vocab_llm", "as run")),
             (("crisisadapt", "fixed layers"), ("vocab_llm", "as run")),
             (("vocab_llm", "as run"), ("cot_llm", "as run")),
             (("vocab_llm", "as run"), ("universal8", "as run"))]
    print("\npaired differences (A minus B, points; Wilcoxon signed-rank p)")
    for a, b in pairs:
        if a not in table or b not in table:
            continue
        line = f"{a[0]} [{a[1]}] vs {b[0]} [{b[1]}]:"
        for m in ("f1", "ndcg", "r", "p"):
            x, y = series(a, m), series(b, m)
            d = 100 * (mean(x) - mean(y))
            pv = ""
            if wilcoxon and any(abs(i - j) > 1e-12 for i, j in zip(x, y)):
                pv = f" (p={wilcoxon(x, y).pvalue:.1e})"
            line += f"  {m} {d:+.1f}{pv}"
        print(line)

    # What the model contributed, and how much of the baselines' output was scored.
    print("\nper crisis (mean over runs)")
    for p, data, _ in runs:
        rows = data["crises"]
        if "crisisadapt" in rows[0]["systems"]:
            ca = [r["systems"]["crisisadapt"]["prediction"] for r in rows if not r["systems"]["crisisadapt"]["prediction"].get("error")]
            lay = {k: mean(len(c["predicted_layers"].get(k, [])) for c in ca) for k in ("universal", "type_shared", "crisis_specific", "gap")}
            stage = {}
            for c in ca:
                for st, src in (c.get("stage_provenance") or {}).items():
                    if not isinstance(src, str):
                        continue
                    stage.setdefault(st, {}).setdefault(src, 0); stage[st][src] += 1
            print(f" {os.path.basename(p)}: layers " + " ".join(f"{k}={v:.1f}" for k, v in lay.items())
                  + f" | ranked by model {mean(c.get('ranked_by_model', 0) for c in ca):.1f} of {mean(c.get('ranked_total', 0) for c in ca):.1f}"
                  + f" | stages {stage}")
            # Model items the discoverer dropped because their name only repeats
            # the prompt's considerations (absent in files written before the guard).
            dropped = [((c.get("stage_provenance") or {}).get("counts") or {}).get("crisis_specific_heading_like_dropped")
                       for c in ca]
            if any(x is not None for x in dropped):
                print(f"   heading-like model items dropped: {sum(x or 0 for x in dropped)} "
                      f"(in {sum(1 for x in dropped if x)} crises)")
            print("   seconds: " + " ".join(f"{s}={mean(r['seconds'][s] for r in rows if s in r['seconds']):.1f}" for s in rows[0]["seconds"]))
        for b in LLM_BASELINES + ("vocab_llm",):
            if b in rows[0]["systems"]:
                pr = [r["systems"][b]["prediction"] for r in rows]
                status = {}
                for x in pr:
                    status[x.get("parse_status", "n/a")] = status.get(x.get("parse_status", "n/a"), 0) + 1
                print(f"   {b}: kept {mean(len(x.get('predicted_aspects', [])) for x in pr):.1f}, "
                      f"unmapped {mean(len(x.get('unmapped_predictions', [])) for x in pr):.1f}, "
                      f"empty {sum(1 for x in pr if not x.get('predicted_aspects'))}, "
                      f"errors {sum(1 for x in pr if x.get('error'))}, parse {status}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--one-per-event"]
    if not args:
        sys.exit(__doc__)
    main(args, per_event="--one-per-event" in sys.argv[1:])
