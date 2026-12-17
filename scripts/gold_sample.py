#!/usr/bin/env python3
"""A human-checked sample of CrisisDB-619, to report per-field error rates.

  python3 scripts/gold_sample.py make  [--n 50] [--seed 20261214]   write the sheet to fill in
  python3 scripts/gold_sample.py score data/audits/gold_sample/sheet.csv   error rates per field

`make` draws rows stratified by category (proportional, at least one per category), one row per
event (rows linked as duplicates are skipped), and writes one line per (row, field) with the
database value and the sources the row cites. The checker opens a source, enters what it says in
`source_value`, and one verdict:
  exact        the source gives the same value
  close        numbers within 10%, or inside the range the source gives; dates within the same
               month when the source gives no day; location or category worded differently but the same
  wrong        the source gives a different value
  unsupported  the cited sources do not state the field (say in `note` if another source does)
  empty        the database has no value and the source has none either (leave `wrong` for a
               database blank where the source does give a value)
`checker_source` is the URL actually used. Nothing is written to the database.

Model pre-labels. The sheet may carry `model_*` columns (verdict, value, a verbatim quote and
the page read), written by a language model that opened the cited sources. They are suggestions.
The author checks each line against the quote and fills `author_check` with `ok` (accept the
model verdict) or with one of the verdicts above (override). `score` counts a line only when the
author has decided it: `verdict` if filled, otherwise `author_check`. `score --model` shows what
the unverified model labels alone would give, and must not be reported as a human check.
"""
import argparse, csv, json, math, os, random, sqlite3, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIELDS = ["start_date", "location", "affected_countries", "crisis_category", "fatalities", "injured",
          "displaced", "affected_population", "economic_loss_usd"]
VERDICTS = ("exact", "close", "wrong", "unsupported", "empty")
COLS = ["crisis_id", "name", "in_test_set", "check_level", "field", "db_value", "cited_sources",
        "source_value", "verdict", "checker_source", "note"]


def make(n, seed, out):
    con = sqlite3.connect(f"file:{os.path.join(ROOT, 'data/crises_caps.db')}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    rows = con.execute("select * from crises where is_duplicate_of is null order by id").fetchall()
    test = set(json.load(open(os.path.join(ROOT, "eval/train_test_split.json")))["test_ids"])
    by = {}
    for r in rows:
        by.setdefault(r["crisis_category"] or "", []).append(r)
    rng = random.Random(seed)
    quota = {c: max(1, round(n * len(v) / len(rows))) for c, v in by.items()}
    while sum(quota.values()) > n:  # trim the largest strata first
        c = max(quota, key=lambda k: (quota[k], k)); quota[c] -= 1
    while sum(quota.values()) < n:
        c = max(by, key=lambda k: (len(by[k]) / quota[k], k)); quota[c] += 1
    picked = sorted((r for c in sorted(by) for r in rng.sample(by[c], min(quota[c], len(by[c])))), key=lambda r: r["id"])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(COLS)
        for r in picked:
            urls = [u for (u,) in con.execute("select source_url from crisis_source where crisis_id=? order by tier, id", (r["id"],))]
            try:
                urls += [s.get("url") for s in json.loads(r["data_sources_json"] or "[]") if isinstance(s, dict) and s.get("url")]
            except ValueError:
                pass
            urls = " ; ".join(dict.fromkeys(u for u in urls if u))
            for fld in FIELDS:
                w.writerow([r["id"], r["name"], int(r["id"] in test), r["check_level"] or "", fld,
                            "" if r[fld] is None else r[fld], urls, "", "", "", ""])
    print(f"{len(picked)} rows of {len(rows)} events, {len(picked) * len(FIELDS)} lines -> {out}")
    print("per category:", {c: quota[c] for c in sorted(quota)})


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def read_sheet(path):
    """The sheet as a list of dicts, from CSV or from the Excel copy (needs openpyxl)."""
    if not path.endswith(".xlsx"):
        return list(csv.DictReader(open(path, newline="", encoding="utf-8-sig")))
    import openpyxl
    it = openpyxl.load_workbook(path, read_only=True).worksheets[0].iter_rows(values_only=True)
    head = next(it)
    return [{h: "" if v is None else str(v) for h, v in zip(head, row)} for row in it if any(v is not None for v in row)]


def final_verdict(r, model_only=False):
    if model_only:
        v = (r.get("model_verdict") or "").strip()
        return v if v in VERDICTS else ""
    v = r["verdict"].strip()
    if v:
        return v
    c = (r.get("author_check") or "").strip().lower()
    if c == "ok":  # accepting "not_checked" decides nothing
        m = (r.get("model_verdict") or "").strip()
        return m if m in VERDICTS else ""
    return c


def score(path, model_only=False):
    rows = read_sheet(path)
    for r in rows:
        r["verdict"] = final_verdict(r, model_only)
    bad = [(r["crisis_id"], r["field"], r["verdict"]) for r in rows if r["verdict"].strip() and r["verdict"].strip() not in VERDICTS]
    if bad:
        sys.exit(f"unknown verdicts: {bad[:5]}")
    done = [r for r in rows if r["verdict"].strip()]
    if model_only:
        print("UNVERIFIED MODEL LABELS, not a human check")
    else:
        over = sum(1 for r in done if (r.get("model_verdict") or "").strip() in VERDICTS and r["verdict"] != r["model_verdict"].strip())
        both = sum(1 for r in done if (r.get("model_verdict") or "").strip() in VERDICTS)
        if both:
            print(f"author changed the model verdict on {over} of {both} checked lines")
    print(f"{len(done)} of {len(rows)} lines have a verdict, {len({r['crisis_id'] for r in done})} rows")
    print(f"{'field':20s} {'n':>4s} {'exact':>6s} {'close':>6s} {'wrong':>6s} {'unsup.':>6s} {'empty':>6s}   wrong / checkable [95% CI]   unsupported / filled")
    for fld in FIELDS + ["all fields"]:
        v = [r["verdict"].strip() for r in done if fld == "all fields" or r["field"] == fld]
        c = {k: v.count(k) for k in VERDICTS}
        chk = c["exact"] + c["close"] + c["wrong"]; lo, hi = wilson(c["wrong"], chk)
        filled = chk + c["unsupported"]
        print(f"{fld:20s} {len(v):4d} {c['exact']:6d} {c['close']:6d} {c['wrong']:6d} {c['unsupported']:6d} {c['empty']:6d}   "
              + (f"{100 * c['wrong'] / chk:5.1f}% [{100 * lo:4.1f}, {100 * hi:4.1f}]" if chk else "    n/a           ")
              + (f"        {100 * c['unsupported'] / filled:5.1f}%" if filled else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make"); m.add_argument("--n", type=int, default=50); m.add_argument("--seed", type=int, default=20261214)
    m.add_argument("--out", default=os.path.join(ROOT, "data/audits/gold_sample/sheet.csv"))
    s = sub.add_parser("score"); s.add_argument("sheet"); s.add_argument("--model", action="store_true")
    a = ap.parse_args()
    if a.cmd == "make":
        if os.path.exists(a.out):
            sys.exit(f"{a.out} exists; move it first so that filled-in work is not overwritten")
        make(a.n, a.seed, a.out)
    else:
        score(a.sheet, a.model)
