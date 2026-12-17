"""Correct the duplicate-event links (is_duplicate_of) in data/crises_caps.db.

Rows linked by is_duplicate_of form one event. Retrieval and the evaluation
rely on these links (core/similarity.py): the query's own event is never
retrieved, the held-out test crises are held out as whole events, and at most
one row per event is returned. A review of all links, of rows sharing an
EM-DAT number, of rows starting on the same day and of rows whose names share
a distinctive word (an event name, a place) within one year found two kinds
of error, corrected here:

- links between different events, which hid real past crises from retrieval
  (for example a 2020 cyclone linked to a 1974 one, four different dengue and
  respiratory outbreaks linked to one 2023 dengue row, West African droughts
  linked to the East Africa drought); they are removed or redirected;
- rows of the same event with no link: later "focused" rows, rows of one
  compound event (an earthquake and its tsunami, a typhoon and the floods of
  its remnants, an earthquake and its aftershocks), a row dated one year off,
  and the national rows of the COVID-19 pandemic. Many of these involve a
  test crisis, whose own event could therefore be retrieved from the
  training rows; they are linked.

Policy. Rows describing the same real-world event are one event, including
the waves and national parts of one epidemic or pandemic (COVID-19, the
2015-2016 Zika epidemic, the 2016-2021 Yemen cholera outbreak, the 2018-2020
Kivu Ebola epidemic and its imported cases), as the existing links already
did for some of them. Distinct outbreaks of the same disease (the 2018 Equateur
and Kivu Ebola outbreaks, Nipah in Kerala in 2018 and 2019) are different
events. Where the rows are too garbled to tell (134 and 132 give different
dates but the same magnitude, deaths and damage), the link is kept: a wrong
link only removes a candidate, a missing one lets a crisis retrieve itself.

Each change states the value it expects to find; the script stops, writing
nothing, if any row holds something else, or if the result would leave an
event (a connected group of linked rows) with no row, or more than one row,
that has no link of its own. Running it again changes nothing.

Rows 133 and 263 were added in December 2026, when the round-2 audit's rows
whose text and figures disagree were checked (scripts/correct_figures.py
corrects their dates; the links do not depend on it).

    python3 scripts/correct_duplicate_links.py [--db PATH] [--dry-run]
"""
import argparse
import os
import sqlite3
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (row id, expected current is_duplicate_of, new is_duplicate_of, reason)
CHANGES = [
    # Links between different events: removed or redirected.
    (8, 77, None, "the 2004 Indian Ocean cyclone season is not the 2004 earthquake and tsunami"),
    (22, 2, None, "Cyclone Amphan (2020) is not Cyclone Tracy (1974)"),
    (33, 34, None, "the 2011 Sahel famine (West Africa) is not the East Africa drought"),
    (35, 34, 33, "the 2012 Sahel drought is the Sahel crisis of row 33, not the East Africa drought"),
    (45, 292, None, "the 2022-2023 Pakistan heat and drought is not the 2015 Indian heat wave"),
    (161, 185, None, "the 2011 Yemen cholera outbreak is not the 2016-2021 outbreak"),
    (172, 205, None, "dengue in India in 2014 is not dengue in 2023"),
    (173, 205, None, "dengue in Southeast Asia in 2015 is not dengue in 2023"),
    (194, 205, None, "the 2019 dengue surge is not dengue in 2023"),
    (195, 148, None, "the 2019 Nipah outbreak in Kerala is not the 2018 one"),
    (190, 149, None, "the May 2018 Equateur Ebola outbreak is not the Kivu epidemic (190 and 191 stay linked)"),
    (207, 205, None, "respiratory diseases in 2023 are not dengue"),
    (237, 216, None, "the 1994 flash floods in Georgia (USA) are not the 1931 China floods"),
    (295, 292, 465, "the 2022 India heat wave is the 2022 South Asia heat wave (row 465), not the 2015 one"),
    (303, 303, None, "a row linked to itself"),
    (441, 452, None, "the 2018 Siberian wildfires are not the 2021 ones"),
    (350, 81, None, "row 350 describes rain-triggered mudslides, not the 27 May 2006 earthquake"),
    # Loops leave an event without a row that represents it: break them.
    (85, 84, None, "breaks the loop 84-85; row 85 represents the 2007 Niigata earthquake"),
    (119, 118, None, "breaks the loop 118-119; row 119 represents the 2017 Puebla earthquake"),
    (404, 403, None, "breaks the loop 403-404; row 404 represents Typhoon Haiyan"),
    # Same event, not linked.
    (508, None, 211, "the 2011 Somalia famine"),
    (211, None, 34, "the 2011 Somalia famine is part of the 2011-2012 East Africa drought crisis"),
    (461, None, 252, "the 2010 Russian heat wave"),
    (595, None, 187, "the 2017-2018 yellow fever outbreak in Brazil"),
    (597, None, 193, "the 2019 measles epidemic in DR Congo"),
    (610, None, 286, "the 2024 Rio Grande do Sul floods"),
    (490, None, 435, "the 2021 La Palma eruption"),
    (600, None, 348, "the 2015 Tianjin port explosions"),
    (618, None, 538, "Cyclone Chido, Mayotte, 2024"),
    (587, None, 264, "the 2015 Chennai floods"),
    (609, None, 570, "the January 2025 Tibet (Dingri, Shigatse) earthquake"),
    (500, None, 284, "the 2023 Derna dam collapses were part of the Libya floods of Storm Daniel"),
    (277, None, 276, "the 2020 South Asian monsoon floods include the Bangladesh floods"),
    (78, None, 77, "the 26 December 2004 Sumatra earthquake caused the Indian Ocean tsunami"),
    (608, None, 549, "the June 2024 Noto aftershocks belong to the Noto Peninsula earthquake"),
    (546, None, 419, "the 2023 Beijing-Hebei floods came from the remnants of Typhoon Doksuri"),
    (596, None, 206, "the 2022-2023 Malawi cholera outbreak is part of the 2023 Africa cholera epidemic"),
    (591, None, 447, "the 2019 Amazon fires"),
    (567, None, 345, "the 2013 Rana Plaza collapse"),
    (494, None, 432, "the 2018 Kilauea eruption"),
    (120, None, 432, "the 4 May 2018 Hawaii earthquake was part of the Kilauea eruption sequence"),
    (612, None, 568, "the January 2025 Los Angeles wildfires"),
    (606, None, 22, "Cyclone Amphan, 2020"),
    (574, None, 126, "the 2019 Ridgecrest earthquakes"),
    (582, None, 316, "Hurricane Ike, 2008"),
    (614, None, 569, "the 28 March 2025 Myanmar earthquake (Sagaing fault, Mandalay)"),
    (613, None, 571, "the 2025 Santorini earthquake swarm"),
    (619, None, 607, "the April 2025 Kentucky storms and tornadoes"),
    (589, None, 21, "Cyclone Idai and its floods, 2019"),
    (192, None, 149, "the 2018-2020 Kivu Ebola epidemic"),
    (196, None, 149, "the 2019 Ebola cases in Uganda were imported from the Kivu epidemic"),
    (198, None, 149, "the 2019 Rwanda Ebola row describes cross-border cases from the Kivu epidemic"),
    (590, None, 271, "the March 2019 Midwest floods"),
    (458, None, 123, "the 2018 Palu earthquake and tsunami"),
    (617, None, 531, "Typhoon Yagi, 2024"),
    (459, None, 436, "the 2022 Hunga Tonga eruption and tsunami"),
    (594, None, 194, "the 2019 dengue surge"),
    (451, None, 478, "the August 2020 California fires (August Complex)"),
    (450, None, 480, "the Dixie Fire (row 450 gives the 2021 fire's area with a 2020 date)"),
    (107, None, 110, "the 2015 Gorkha earthquake (row 107 is dated one year early)"),
    (507, None, 496, "the 2019 Brumadinho dam collapse"),
    (344, None, 100, "the Fukushima nuclear accident was caused by the 2011 earthquake and tsunami"),
    (481, None, 455, "the 2023 Canadian wildfire season"),
    # Found while correcting rows whose text and figures disagree (scripts/correct_figures.py).
    (133, None, 130, "the 30 October 2020 Samos (Aegean Sea) earthquake; row 133 was dated one year late"),
    (263, None, 264, "the 2015 Chennai floods; row 263 had dates of August-September 2015"),
] + [
    (cid, None, 354, "the COVID-19 pandemic: national rows and waves are one event, as rows 377, 380 and 381 already were")
    for cid in (353, 355, 357, 358, 359, 360, 361, 362, 363, 364, 365, 366, 367, 368, 369, 370, 371, 374, 376, 382)
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=os.path.join(ROOT, "data", "crises_caps.db"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if len({c[0] for c in CHANGES}) != len(CHANGES):
        sys.exit("a row appears twice in CHANGES")
    con = sqlite3.connect(args.db)
    current = dict(con.execute("select id, is_duplicate_of from crises"))
    pending, unexpected = [], []
    for cid, old, new, why in CHANGES:
        if cid not in current:
            unexpected.append(f"row {cid} does not exist")
            continue
        val = current[cid]
        if val == new:
            continue  # already applied
        if val != old:
            unexpected.append(f"row {cid}: is_duplicate_of is {val!r}, expected {old!r} (or {new!r} if applied)")
            continue
        if new is not None and new not in current:
            unexpected.append(f"row {cid}: target row {new} does not exist")
            continue
        pending.append((cid, old, new, why))
    if unexpected:
        sys.exit("nothing written; unexpected values:\n  " + "\n  ".join(unexpected))
    final = dict(current)
    for cid, _, new, _ in pending:
        final[cid] = new
    problems, n_events, n_links = check_events(final)
    if problems:
        sys.exit("nothing written; the result would break the one-representative-row rule:\n  " + "\n  ".join(problems))
    for cid, old, new, why in pending:
        print(f"row {cid}: {old} -> {new}  ({why})")
    if not pending:
        print("all changes already applied")
    elif args.dry_run:
        print(f"dry run: {len(pending)} changes not written")
    else:
        with con:
            for cid, _, new, _ in pending:
                con.execute("update crises set is_duplicate_of = ? where id = ?", (new, cid))
        print(f"{len(pending)} rows updated")
    print(f"{n_links} rows linked; {n_events} events")
    con.close()


def check_events(links):
    """Groups are connected components of the undirected link graph; each must
    have exactly one row without a link (the row that represents the event)."""
    par = {i: i for i in links}

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for i, d in links.items():
        if d is not None and d in par:
            par[find(i)] = find(d)
    groups = {}
    for i in links:
        groups.setdefault(find(i), []).append(i)
    problems = []
    for members in groups.values():
        heads = [i for i in members if links[i] is None]
        if len(heads) != 1:
            problems.append(f"event {sorted(members)} has {len(heads)} rows without a link")
    problems += [f"row {i} links to itself" for i, d in links.items() if d == i]
    problems += [f"row {i} links to missing row {d}" for i, d in links.items() if d is not None and d not in links]
    return problems, len(groups), sum(1 for d in links.values() if d is not None)


if __name__ == "__main__":
    main()
