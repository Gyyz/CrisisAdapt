#!/usr/bin/env python3
"""Score every checklist item of stored evaluation runs with the Laya decision model.

Laya (https://github.com/NandhaKishorM/laya, Apache-2.0) is an encoder with a decision head: it
answers typed questions about a text with probabilities and generates no text. For each crisis and
each item of the stored CrisisAdapt checklist we ask
  urgency  (score, five levels)  how soon action on the item is needed, and
  critical (yes/no)              whether lives would be lost within days if it were neglected.
The model sees what Stage 3 sees: name, category, severity, location, the one-sentence description
and the item's name. It does not see the reference, the layer of the item or its position.

Run in an environment with `pip install laya` (tested with laya 0.6.0):
  python scripts/laya_rank.py --out eval/results_v4/laya/scores.json eval/results_v4/offline_history_off.json ...
Scores are cached by (crisis, item name), so the same item gets the same score in every run file.
"""
import argparse, ast, json, os, sqlite3, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URGENCY = ["not relevant to this crisis", "can wait for months", "needed within weeks",
           "needed within days", "needed within the first 24 hours"]
QUESTIONS = {
    "urgency": {"type": "score", "instructions": "How soon is action on this aspect needed in this crisis?", "criteria": URGENCY},
    "critical": {"type": "noul", "instructions": "Would lives be lost within days if this aspect were neglected in this crisis?"},
}


def state(c, desc, name):
    return (f"Crisis: {c.get('name', '')}\nCategory: {c.get('crisis_category') or c.get('type', '')}\n"
            f"Severity: {c.get('severity', 3)}/5\nLocation: {c.get('location', '')}\nDescription: {desc}\n"
            f"Aspect under review: {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--vegaml", action="store_true", help="use Laya's vegaml engine (frozen LLM reader) instead of the encoder")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    import laya
    crises = {c["crisis_id"]: c for c in json.load(open(os.path.join(ROOT, "eval/eval_dataset.json")))["crises"]}
    con = sqlite3.connect(f"file:{os.path.join(ROOT, 'data/crises_caps.db')}?mode=ro", uri=True)
    desc = {i: (d or "") for i, d in con.execute("select id, description from crises")}
    keys, texts = [], []
    for f in a.files:
        for row in json.load(open(f))["crises"]:
            pred = row["systems"]["crisisadapt"]["prediction"]
            names = pred.get("aspect_names") or {}
            if isinstance(names, str):
                names = ast.literal_eval(names)
            c = crises[row["crisis_id"]]
            for i in pred.get("layer_order", []):
                k = f"{row['crisis_id']}\t{names.get(i, i)}"
                if k not in keys:
                    keys.append(k); texts.append(state(c, c.get("description") or desc.get(row["crisis_id"], ""), names.get(i, i)))
    keyset = dict(zip(keys, texts))
    agent = laya.Agent(vegaml=True) if a.vegaml else laya.Agent()
    t = time.time()
    res = agent.predict_batch(list(keyset.values()), QUESTIONS, batch_size=a.batch)
    out = {}
    for k, r in zip(keyset, res):
        u, cr = r["answers"]["urgency"], r["answers"]["critical"]
        p = u.get("probabilities")
        if isinstance(p, dict):
            p = [p[x] for x in sorted(p, key=lambda z: int(z) if str(z).isdigit() else URGENCY.index(z))]
        out[k] = {"urgency": u.get("score"), "urgency_probabilities": p,
                  "expected_urgency": sum(i * x for i, x in enumerate(p)) if p else u.get("score"),
                  "critical": cr.get("noul")}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"metadata": {"laya": laya.__version__, "model": "laya.Agent(vegaml=True), default reader" if a.vegaml else "convaiinnovations/laya (English encoder, default)",
                            "revision": getattr(laya, "PINNED_REVISIONS", {}).get("convaiinnovations/laya"),
                            "questions": QUESTIONS, "items": len(out), "seconds": round(time.time() - t, 1),
                            "files": [os.path.basename(f) for f in a.files]}, "scores": out}, open(a.out, "w"), indent=1)
    print(len(out), "items scored in", round(time.time() - t, 1), "s")


if __name__ == "__main__":
    main()
