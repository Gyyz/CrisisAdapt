#!/usr/bin/env python3
"""Ablation over layers for every model, from the saved per-crisis results.

A layer is removed from the finished list; no model is run again. The result is
therefore the contribution of the layer's items to the list, not the effect on
later stages of running the pipeline without it.

    python scripts/layer_ablation.py [--json OUT]
"""
import argparse
import glob
import json
import os
import sys
from statistics import mean

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from eval.metrics import aspect_recall, ndcg_at_k  # noqa: E402
from eval.run_eval import extract_ground_truth_ids, load_eval_set  # noqa: E402

LAYERS = ('universal', 'type_shared', 'crisis_specific', 'gap')
VARIANTS = {'full': LAYERS, **{'no_' + x: tuple(y for y in LAYERS if y != x) for x in LAYERS},
            'fixed': LAYERS[:2], 'universal_only': LAYERS[:1]}


def score(ids, gt_ids, gt_w):
    ids = list(dict.fromkeys(ids))
    tp = len(set(ids) & set(gt_ids))
    p, r = (tp / len(ids) if ids else 0.0), aspect_recall(ids, gt_ids)
    return {'f1': 200 * p * r / (p + r) if p + r else 0.0, 'p': 100 * p, 'r': 100 * r,
            'ndcg': 100 * ndcg_at_k(ids, gt_w, k=10)}


def one_file(path, gt):
    out = {}
    for row in json.load(open(path))['crises']:
        pred = row['systems']['crisisadapt']['prediction']
        if pred.get('error'):  # an empty answer, as in the paper's tables
            print(f"{os.path.basename(path)}: crisis {row['crisis_id']} failed and scores 0", file=sys.stderr)
            pred = {'predicted_layers': {}, 'layer_order': [], 'predicted_aspects': []}
        g = gt[row['crisis_id']]
        ids_layer, w = extract_ground_truth_ids(g.get('ground_truth_aspects', {}))
        ids = g.get('all_aspect_ids', ids_layer)
        res = {}
        for name, keep in VARIANTS.items():
            kept = {i for k in keep for i in pred['predicted_layers'].get(k, [])}
            res[name] = score([i for i in pred['layer_order'] if i in kept], ids, w)
        res['stage3_order'] = score(pred['predicted_aspects'], ids, w)
        out[row['crisis_id']] = res
    return out


def ci(d, b=10000):
    d = np.asarray(d)
    m = d[np.random.default_rng(0).integers(0, len(d), (b, len(d)))].mean(1)
    return [round(float(x), 1) for x in np.percentile(m, [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--json')
    a = ap.parse_args()
    data = load_eval_set()
    rows = data if isinstance(data, list) else next(v for v in data.values() if isinstance(v, list))
    gt = {c['crisis_id']: c for c in rows}
    files = {'Qwen2.5-7B-Instruct': sorted(p for p in glob.glob(f'{ROOT}/eval/results_v4/Qwen2.5-7B-Instruct*.json')
                                            if not p.endswith('.server.json')),
             '(no model)': [f'{ROOT}/eval/results_v4/offline_history_off.json']}
    for p in sorted(glob.glob(f'{ROOT}/eval/results_v4/*.json')):
        if not p.endswith(('.server.json', 'summary.json')) and 'offline' not in p and '7B-Instruct_seed' not in p:
            files.setdefault(os.path.basename(p)[:-5], [p])
    report = {}
    for model, paths in files.items():
        runs = [one_file(p, gt) for p in paths]
        assert all(len(r) == 120 for r in runs), model

        def per(v, k):
            return [mean(r[c][v][k] for r in runs) for c in sorted(runs[0])]
        rep = {v: {k: round(mean(per(v, k)), 1) for k in ('f1', 'p', 'r', 'ndcg')} for v in [*VARIANTS, 'stage3_order']}
        full = per('full', 'f1')
        rep['delta_f1'] = {}
        for v in VARIANTS:
            if v != 'full':
                d = [x - y for x, y in zip(per(v, 'f1'), full)]
                rep['delta_f1'][v] = [round(mean(d), 1), *ci(d)]
        report[model] = rep
    head = list(VARIANTS)
    print(f"{'model':28}" + ''.join(f'{h[:13]:>15}' for h in head) + '  ndcg layer/stage3')
    for m, r in report.items():
        print(f'{m:28}' + ''.join(f"{r[h]['f1']:15.1f}" for h in head) + f"  {r['full']['ndcg']:.1f}/{r['stage3_order']['ndcg']:.1f}")
    if a.json:
        json.dump(report, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
