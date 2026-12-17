#!/usr/bin/env python3
"""Time the offline path (retrieval plus all pipeline stages on rules) for each test crisis.

The evaluation driver records per-system seconds rounded to 0.01 s and times the pipeline without
retrieval; this script measures what a user waits for without a model. No model is contacted
(LLM_BASE_URL points to a closed port), and nothing is written to the database.

  python3 scripts/time_offline.py
"""
import json, os, platform, statistics as st, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
os.environ["LLM_BASE_URL"] = "http://127.0.0.1:9"

import experiments.postreview.run_online_eval as R  # noqa: E402
from eval.run_eval import load_eval_set  # noqa: E402

R._init()
test = set(json.load(open("eval/train_test_split.json"))["test_ids"])
crises = [c for c in load_eval_set()["crises"] if c["crisis_id"] in test]
R._one(crises[0], ["crisisadapt"])  # warm-up: builds the retrieval index
total, retr = [], []
for c in crises:
    info = {"id": c["crisis_id"], "name": c["name"], "type": c["type"], "crisis_category": c.get("crisis_category", ""),
            "severity": c.get("severity", 3), "location": c.get("location", ""),
            "description": R._state["descriptions"].get(c["crisis_id"], "")}
    t0 = time.perf_counter(); similar = R._state["finder"].find_similar_crises(info); t1 = time.perf_counter()
    R._state["adapter"].adapt_aspects(info, similar); t2 = time.perf_counter()
    retr.append(t1 - t0); total.append(t2 - t0)
cpu = ""
if os.path.exists("/proc/cpuinfo"):
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "")
print(f"{len(total)} test crises, CPU {cpu or platform.processor()}, Python {platform.python_version()}")
print("retrieval + pipeline, ms: mean %.1f median %.1f max %.1f; retrieval alone mean %.1f"
      % (1000 * st.mean(total), 1000 * st.median(total), 1000 * max(total), 1000 * st.mean(retr)))
