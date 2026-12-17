#!/usr/bin/env python3
"""Cross-model correlations reported in the paper, from eval/results_v4/summary.json.

One point per model; the three Qwen2.5-7B seeds are averaged into one point (16 models).
summary.json itself stores the same correlations over the 18 runs (seeds as separate points).

  python3 scripts/models_correlation.py [eval/results_v4/summary.json]
"""
import collections, json, statistics as st, sys


def corr(x, y):
    mx, my = st.mean(x), st.mean(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y)) ** 0.5


def val(v):
    return v["diff"] if isinstance(v, dict) else v


path = sys.argv[1] if len(sys.argv) > 1 else "eval/results_v4/summary.json"
rows = [r for r in json.load(open(path))["rows"] if r.get("cot_llm_f1") is not None]
g = collections.defaultdict(list)
for r in rows:
    g[r["model"]].append(r)
m = lambda v, k: st.mean(val(r[k]) for r in v)
print(f"{len(g)} models ({len(rows)} runs; seeds of a model averaged)")
print("CrisisAdapt full-list F1 vs crisis-specific items per crisis: r = %.2f"
      % corr([m(v, "spec") for v in g.values()], [m(v, "ca_f1") for v in g.values()]))
for b in ("cot_llm", "zeroshot_llm", "rag_llm", "vocab_llm"):
    x = [m(v, b + "_universal") for v in g.values()]; y = [m(v, "ca_minus_" + b) for v in g.values()]
    ok = [k for k, v in g.items() if not any(r.get(b + "_empty") for r in v)]
    print(f"{b}: universal aspects named vs CrisisAdapt minus {b} F1: r = {corr(x, y):.2f} (16 models); "
          f"r = {corr([m(g[k], b + '_universal') for k in ok], [m(g[k], 'ca_minus_' + b) for k in ok]):.2f} "
          f"over the {len(ok)} models with no empty answer")
