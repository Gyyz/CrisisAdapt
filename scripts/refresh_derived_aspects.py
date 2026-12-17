#!/usr/bin/env python3
"""
Regenerate the derived columns a_u and a_t of data/crises_caps.db from the
current taxonomy (core/aspect_taxonomy.py) with scripts/derive_caps_aspects.derive.

a_u (the eight universal aspects) and a_t (the type-shared template of the
row's subtype) are copies of the taxonomy, written in May 2026. The taxonomy
changed afterwards (wave-1 fixes of December 2026), and the copies were not
regenerated:

  - a_t: eight type-shared aspects whose urgency became 'critical' still said
    'high' (storm_surge, coastal_evacuation, chemical_release_containment,
    industrial_evacuation, downstream_flood_evacuation, lahar_secondary_flow,
    lava_pyroclastic_zone, slope_stabilization); the typhoon template still
    listed 'Candle' as a lighting item (now 'Battery or solar lights'); the
    epidemic and infectious-disease templates still held the identifiers the
    taxonomy no longer has; names, weights and sub-aspect labels differed;
  - a_u: two universal aspects had their old names (food_water,
    vulnerable_groups).

Six rows re-categorised by scripts/correct_mislabelled_rows.py (222, 225,
230, 250, 253, 254) hold the a_t of the D2-era code; on a rebuild from the
April 2026 database that script already writes the current output, and this
script leaves them as they are.

Nothing in the application or the evaluation reads a_u or a_t: retrieval,
the pipeline and experiments/postreview/run_online_eval.py do not;
eval/create_eval_set.py loads them but builds the reference from other fields
(it only reports a_c, a_g and caps_subtype as metadata); scripts in
eval/validation/ (not used for the reported numbers) read them. caps_subtype,
a_c and a_g are not touched (a_c and a_g are not derived from the taxonomy
alone, and caps_subtype already equals the derived subtype in every row).

Expected values. For every row the script states the sha256 (first 16 hex
digits) of the cell it expects to find, and of the value it writes. A cell
that already holds the new value is skipped; a cell that holds anything else,
or a derived value whose hash differs from the recorded one (the taxonomy has
changed again), stops the script before it writes. Running it again changes
nothing.

Usage:
  python3 scripts/refresh_derived_aspects.py [--db PATH] [--dry-run]
"""
import argparse
import hashlib
import os
import sqlite3
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scripts.derive_caps_aspects import derive  # noqa: E402

# a_u: the same list in every row.
A_U_BEFORE = "bba183bfd765c47f"
A_U_AFTER = "88a7f73eca5a3302"

# a_t: caps_subtype -> (hash of the value written, {hash of the value expected: row ids})
A_T = {
    "dam_failure": ("9a25586daedbad45", {
        "b8f3dda00692bf6d": (
            23, 24, 25, 26, 27, 28, 29, 30, 495, 496, 497, 498, 499, 500
        ),
    }),
    "drought": ("ca6f6ea138767ed5", {
        "a52494c61702327d": (
            31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 511, 512, 513
        ),
    }),
    "earthquake": ("f11d15507373f9fe", {
        "4f47c9b4f0792e95": (
            46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69,
            70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93,
            94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113,
            114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132,
            133, 134, 135, 136, 137, 138, 549, 550, 551, 552, 569, 570, 571, 572, 573, 574, 575, 576, 577,
            608, 609, 613, 614
        ),
    }),
    "epidemic": ("5fdfd6b42968ba08", {
        "66c0391100c08e6a": (
            139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157,
            158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176,
            177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195,
            196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 553, 554, 555, 556,
            557, 558, 594, 595, 596, 597
        ),
    }),
    "famine": ("86433c44c34049e9", {
        "e0872a6baa59c7b3": (
            211, 508, 509, 510
        ),
        "ec9a742d5cb20bf3": (
            230
        ),
    }),
    "flood": ("8d470f582adf686c", {
        "0c76602ddd8dc1c2": (
            212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 223, 224, 226, 227, 228, 229, 231, 232, 233,
            234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 251, 255, 256,
            257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272, 273, 274, 275,
            276, 277, 278, 279, 280, 281, 282, 283, 284, 285, 286, 540, 541, 542, 543, 544, 545, 546, 547,
            548, 586, 587, 589, 590, 610, 611, 615, 616
        ),
    }),
    "heatwave": ("8f128c7b77ccbe83", {
        "68ab8100bf1d2103": (
            288, 289, 290, 291, 292, 293, 294, 295, 460, 461, 462, 463, 464, 465, 466, 467, 468, 469, 470,
            471, 472, 603, 604
        ),
        "8f128c7b77ccbe83": (
            252
        ),
    }),
    "industrial_accident": ("532b658ebd0b20cb", {
        "21d150a8b9722b39": (
            332, 333, 334, 335, 336, 337, 338, 339, 340, 341, 342, 343, 344, 345, 346, 347, 348, 559, 560,
            561, 562, 563, 564, 565, 566, 567, 598, 599, 600, 601, 602
        ),
    }),
    "infectious_disease": ("e5cbda964fa99d43", {
        "8e095b11c3d63227": (
            351, 352, 353, 354, 355, 356, 357, 358, 359, 360, 361, 362, 363, 364, 365, 366, 367, 368, 369,
            370, 371, 372, 373, 374, 375, 376, 377, 378, 379, 380, 381, 382, 383, 384, 385, 386, 387, 388
        ),
    }),
    "landslide": ("5e69fd016032dce9", {
        "3d740424ef6fd858": (
            254
        ),
        "8180a1b55053f4db": (
            349, 350, 501, 502, 503, 504, 505, 506, 507, 588
        ),
    }),
    "severe_storm": ("817efb4ff8acbaa4", {
        "4f408c014256f86b": (
            389, 514, 515, 516, 517, 518, 519, 520, 521, 607, 619
        ),
        "817efb4ff8acbaa4": (
            287
        ),
    }),
    "tsunami": ("0155c4384dec70a9", {
        "21f7d5af84e548da": (
            390, 391, 457, 458, 459
        ),
        "bcf5dc6a0aacaf88": (
            222, 250
        ),
    }),
    "typhoon": ("6bb677b7b04ea37f", {
        "c1c39d4fe9f9a7a2": (
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 225, 296, 297,
            298, 299, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312, 313, 314, 315, 316,
            317, 318, 319, 320, 321, 322, 323, 324, 325, 326, 327, 328, 329, 330, 331, 392, 393, 394, 395,
            396, 397, 398, 399, 400, 401, 402, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 413, 414,
            415, 416, 417, 418, 419, 420, 522, 523, 524, 525, 526, 527, 528, 529, 530, 531, 532, 533, 534,
            535, 536, 537, 538, 539, 578, 579, 580, 581, 582, 583, 584, 585, 606, 617, 618
        ),
    }),
    "volcanic": ("2518a3b944d6e5ca", {
        "4da4acb477938279": (
            421, 422, 423, 424, 425, 426, 427, 428, 429, 430, 431, 432, 433, 434, 435, 436, 488, 489, 490,
            491, 492, 493, 494, 605
        ),
    }),
    "wildfire": ("c1fb1deecbf2492d", {
        "b480bc69a622f494": (
            253, 437, 438, 439, 440, 441, 442, 443, 444, 445, 446, 447, 448, 449, 450, 451, 452, 453, 454,
            455, 456, 473, 474, 475, 476, 477, 478, 479, 480, 481, 482, 483, 484, 485, 486, 487, 568, 591,
            592, 593, 612
        ),
    }),
}


def _sha(text):
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]


def _ids(v):
    return (v,) if isinstance(v, int) else tuple(v)


def expected_a_t():
    """row id -> (caps_subtype, expected before-hash, after-hash)."""
    out = {}
    for subtype, (after, groups) in A_T.items():
        for before, ids in groups.items():
            for cid in _ids(ids):
                assert cid not in out, cid
                out[cid] = (subtype, before, after)
    return out


def plan(con):
    """Pending (row id, column, new value). Raises ValueError, writing nothing, on any unexpected value."""
    con.row_factory = sqlite3.Row
    rows = [dict(r) for r in con.execute("SELECT * FROM crises ORDER BY id")]
    con.row_factory = None
    exp = expected_a_t()
    unexpected, pending = [], []
    seen = set()
    for r in rows:
        cid = r["id"]
        seen.add(cid)
        if cid not in exp:
            unexpected.append(f"row {cid}: not in the expected table")
            continue
        subtype, before, after = exp[cid]
        d = derive(r)
        if r["caps_subtype"] != subtype or d["_subtype"] != subtype:
            unexpected.append(f"row {cid}: subtype {r['caps_subtype']!r} / derived {d['_subtype']!r}, expected {subtype!r}")
            continue
        for col, new, exp_before, exp_after in (("a_u", d["a_u"], A_U_BEFORE, A_U_AFTER),
                                                 ("a_t", d["a_t"], before, after)):
            if _sha(new) != exp_after:
                unexpected.append(f"row {cid} {col}: derived value hashes to {_sha(new)}, recorded {exp_after} "
                                  f"(the taxonomy changed since this script was written)")
                continue
            cur = _sha(r[col])
            if cur == exp_after:
                continue
            if cur != exp_before:
                unexpected.append(f"row {cid} {col}: found hash {cur}, expected {exp_before} (or {exp_after})")
                continue
            pending.append((cid, col, new))
    missing = sorted(set(exp) - seen)
    unexpected += [f"row {cid} does not exist" for cid in missing]
    if unexpected:
        raise ValueError("unexpected database state, nothing written:\n  " + "\n  ".join(unexpected[:40]))
    return pending


def apply(db_path, dry_run=False):
    con = sqlite3.connect(db_path)
    try:
        cols = {r[1] for r in con.execute("PRAGMA table_info(crises)")}
        if cols and not {"a_u", "a_t"} <= cols:
            raise ValueError(f"{db_path} is the cleaned release copy of the database (it has no a_u or a_t "
                             "column); this script runs only on the full working database, which is not "
                             "released (scripts/README_corrections.md, DATASHEET.md Q4.3)")
        pending = plan(con)
        if not dry_run and pending:
            with con:
                for cid, col, new in pending:
                    con.execute(f"UPDATE crises SET {col} = ? WHERE id = ?", (new, cid))
        return pending
    finally:
        con.close()


def main():
    ap = argparse.ArgumentParser(description="Regenerate a_u and a_t from the current taxonomy.")
    ap.add_argument("--db", default=os.path.join(ROOT, "data", "crises_caps.db"))
    ap.add_argument("--dry-run", action="store_true", help="count pending changes, write nothing")
    args = ap.parse_args()
    try:
        pending = apply(args.db, dry_run=args.dry_run)
    except ValueError as e:
        sys.exit(str(e))
    n_u = sum(1 for _, col, _ in pending if col == "a_u")
    n_t = sum(1 for _, col, _ in pending if col == "a_t")
    verb = "pending" if args.dry_run else "written"
    print(f"a_u cells {verb}: {n_u}; a_t cells {verb}: {n_t}")
    if not pending:
        print("all cells already current")


if __name__ == "__main__":
    main()
