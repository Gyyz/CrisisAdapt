#!/usr/bin/env python3
"""
Review the EM-DAT event numbers (column emdat_disno) of data/crises_caps.db.

Audit fix of December 2026 (round-2 audit, finding 8). The 264 identifiers
were set in April 2026 by scripts/import_emdat_glide.py, which matched on start
year, disaster type and country only. Every one of them was compared by hand
with its record in data/external/emdat.csv (start date, disaster type, country,
location and death toll) and with the row (name, dates, location, figures),
the 27 whose start dates differ by more than 31 days first. The decisions are
written out below, one per row:

  REMOVED     the record is another event (another storm, outbreak, place or
              year); the identifier is set to NULL. 44 rows, including the 12
              the audit listed (5, 149, 175, 196, 284, 340, 466, 500, 525, 566,
              571, 613).
  AUTOMATIC   the record may be the row's event but the row itself is unclear
              (6 mixes two cyclones; 510 is a conflict famine and the record a
              drought of the same region and period); kept, not confirmed.
  CHECKED     the record is the row's event, the row's event in one of its
              countries (EM-DAT keeps one record per country, so 2004-0659-IDN
              is the Indonesian part of the 2004 tsunami), or a record that
              contains it (2020-0441-USA groups the August 2020 fires in
              California, Oregon, Washington and Colorado). 218 rows.

New column emdat_match: 'checked', 'automatic', or NULL where the row has no
identifier. Each removal is also written to crosswalk_log (action
'rejected_on_review'). No EM-DAT value is copied into the database: the
identifiers are references only (EM-DAT, CRED / UCLouvain, www.emdat.be).

Where a record of the right event was seen during the review it is noted in
CANDIDATES, but not assigned: assigning new identifiers is a decision for the
authors.

Each decision states the identifier it expects to find; if a row holds another
one the script stops before writing. Running it again changes nothing.

Usage:
  python3 scripts/correct_emdat_ids.py [--db PATH] [--dry-run]
"""
import argparse
import os
import sqlite3
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REVIEWED_ON = "2026-12-12T00:00:00+00:00"

# row id: (identifier expected, why the record is another event)
REMOVED = {
    5: ("2000-0785-IND", "record is a November 2000 cyclone in Tamil Nadu; the row is the October 1999 Odisha cyclone"),
    8: ("2004-0166-BGD", "record is an April 2004 tornado in Bangladesh; the row is a cyclone season"),
    10: ("2008-0648-BGD", "record is an October 2008 storm in Barisal; the row is Cyclone Sidr (November 2007)"),
    13: ("2010-0693-IND", "record is an October 2010 cyclone in Andhra Pradesh; the row is Cyclone Nisha (November 2008)"),
    70: ("2000-0303-GRC", "record is a May 2000 earthquake in Epirus; the row is the September 1999 Athens earthquake"),
    90: ("2008-0403-IDN", "record is a 9 September 2008 earthquake in South Sumatra (2 deaths); the row is an Aceh earthquake"),
    132: ("2021-0194-JPN", "the row's name and magnitude are those of the 13 February 2021 Fukushima earthquake and its "
                          "date that of the 20 March 2021 Miyagi earthquake (record); not confirmed either way"),
    139: ("2005-0481-IND", "record is an August 2005 outbreak in Maharashtra classed as bacterial; the row is chikungunya"),
    149: ("2018-0076-UGA", "record is a February 2018 bacterial outbreak in a refugee camp in Uganda; the row is the "
                          "2018-2020 Kivu Ebola epidemic in DR Congo"),
    151: ("2019-0531-TON", "record is the 2019 measles outbreak in Tonga; the row is the Samoa epidemic"),
    173: ("2016-0514-VNM", "record is dengue in Viet Nam in 2016; the row is dengue in Southeast Asia in 2015"),
    175: ("2016-0518-BRA", "record is a December 2016 outbreak in Sao Paulo state; the row is the 2015-2016 Zika epidemic"),
    184: ("2017-0385-PAK", "record is a 2017 outbreak in Khyber Pakhtunkhwa, Pakistan; the row is polio in Afghanistan"),
    196: ("2018-0076-UGA", "record is a February 2018 bacterial outbreak in a refugee camp; the row is the June 2019 "
                          "imported Ebola cases"),
    246: ("2007-0161-BGD", "record is the June 2007 Chittagong landslides and floods (120 deaths); the row is the "
                          "July-September 2007 monsoon floods"),
    251: ("2010-0282-PAK", "record is a June 2010 flood in Chitral; the row is the July-August 2010 Indus floods"),
    254: ("2010-0405-CHN", "record is the 13 August 2010 floods in Sichuan and southern Gansu; the row is the 7 August 2010 "
                          "Zhouqu mudslide"),
    275: ("2019-0347-MMR", "record is a July 2019 flood in Myanmar; the row is in Thailand"),
    283: ("2023-0257-BRA", "record is an April 2023 flood in Bahia; the row is the 2024 Rio Grande do Sul floods"),
    284: ("2024-0903-LBY", "record is a December 2024 flood in western Libya; the row is the September 2023 Derna floods"),
    311: ("2004-0448-USA", "record is a storm of 29 August 2004 in Virginia and South Carolina; the row is Hurricane "
                          "Frances (Florida, September 2004)"),
    318: ("2010-0426-MEX", "record is an August 2010 cyclone in Oaxaca, Tabasco and Veracruz; the row is Hurricane Earl"),
    340: ("2001-0574-SEN", "record is a 2001 chemical spill in Dakar; the row is the November 2002 Prestige oil spill"),
    395: ("2006-0517-PHL", "record is a September 2006 typhoon in Luzon (Xangsane); the row is Typhoon Saomai"),
    415: ("2019-0424-PRK", "record is a September 2019 storm in North Korea; the row is Typhoon Maysak (2020)"),
    417: ("2021-0655-CHN", "record is October 2021 severe weather in Shanxi and Shaanxi; the row is Typhoon Chanthu"),
    438: ("2016-0279-FRA", "record is the August 2016 bar fire in Rouen; the row is a wildfire"),
    444: ("2018-0468-USA", "record is the Woolsey Fire (Thousand Oaks); the row is the Camp Fire"),
    445: ("2018-0468-USA", "record is the Woolsey Fire (Thousand Oaks); the row is the Camp Fire rebuild"),
    450: ("2020-0441-USA", "the row describes the 2021 Dixie Fire with a 2020 date; the record is the August 2020 fires"),
    454: ("2021-0621-IDN", "record is the September 2021 Tangerang prison fire; the row is a wildfire"),
    466: ("2024-0352-MEX", "record is the 2024 heat wave (row 469); the row is the 2023 heat wave"),
    499: ("2008-0638-USA", "record is a December 2008 flood in Washington state; the row is the Kingston coal ash spill "
                          "in Tennessee"),
    500: ("2024-0903-LBY", "record is a December 2024 flood in western Libya; the row is the September 2023 Derna dams"),
    507: ("2018-0415-BRA", "record is the November 2018 Niteroi landslide; the row is the January 2019 Brumadinho dam collapse"),
    525: ("2025-0142-GEO", "record is a February 2025 winter storm in Georgia (the country); the row is Hurricane Helene"),
    545: ("2024-0181-AFG", "record is a March 2024 flash flood in northern Afghanistan; the row is the April-May 2024 "
                          "floods in Afghanistan and Pakistan"),
    546: ("2023-0516-CHN", "record is an August 2023 flood in Jilin; the row is the Beijing-Hebei floods"),
    548: ("2021-0380-CHN", "record is a June 2021 flood in Jiangxi; the row is the July 2021 Henan floods"),
    555: ("2022-0319-TZA", "record is an April 2022 outbreak in Kigoma and Katavi; the row is the March 2023 Marburg "
                          "outbreak in Kagera"),
    566: ("2025-0885-USA", "record is an October 2025 explosion in Tennessee; the row is the March 2024 Baltimore bridge "
                          "collapse"),
    571: ("2026-0157-GRC", "record is a March 2026 earthquake in Epirus; the row is the early 2025 Santorini swarm"),
    586: ("2010-0624-AUS", "record is a November 2010 flood in Victoria; the row is the 2010-2011 Queensland floods"),
    613: ("2026-0157-GRC", "record is a March 2026 earthquake in Epirus; the row is the early 2025 Santorini swarm"),
}

# Kept, not confirmed: row id: (identifier expected, why)
AUTOMATIC = {
    6: ("2000-0107-MOZ", "the record is Cyclone Eline in Mozambique (February 2000); the row mixes Cyclone Connie "
                         "with Eline's effects (see its known_issue)"),
    510: ("2021-9546-ETH", "the record is the 2021 drought in Tigray, Afar and Amhara; the row is the conflict "
                           "famine of 2020-2023 in the same region"),
}

# Records of the right event seen during the review; not assigned (author decision).
CANDIDATES = {
    10: "2007-0556-BGD", 13: "2008-0560-IND", 132: "2021-0105-JPN", 149: "2018-0363-COD",
    246: "2007-0311-BGD", 254: "2010-0377-CHN", 586: "2010-0656-AUS",
}

# Confirmed: row id: identifier expected.
CHECKED = {
    7: "2002-0811-SLB", 14: "2013-0008-AUS", 19: "2017-0105-AUS", 30: "2018-0222-LAO",
    36: "2015-9618-IND", 37: "2015-9545-ETH", 40: "2015-9444-MWI", 43: "2020-9424-MDG",
    44: "2018-9278-AFG", 71: "2001-0013-SLV", 72: "2001-0033-IND", 73: "2002-0175-AFG",
    75: "2003-0630-IRN", 76: "2004-0073-MAR", 77: "2004-0659-IND", 78: "2004-0659-IDN",
    79: "2005-0160-IDN", 81: "2006-0279-IDN", 82: "2006-0279-IDN", 83: "2007-0101-JPN",
    84: "2007-0258-JPN", 85: "2007-0258-JPN", 86: "2007-0362-PER", 88: "2008-0192-CHN",
    89: "2008-0374-CHN", 91: "2009-0136-ITA", 92: "2009-0136-ITA", 93: "2010-0017-HTI",
    94: "2010-0091-CHL", 95: "2010-0158-MEX", 96: "2010-0463-NZL", 97: "2011-0068-NZL",
    98: "2011-0068-NZL", 99: "2011-0068-NZL", 100: "2011-0082-JPN", 101: "2012-0097-IDN",
    102: "2012-0097-IDN", 103: "2012-0431-PHL", 105: "2013-0395-PHL", 106: "2014-0094-CHL",
    108: "2014-0281-CHN", 109: "2014-0318-USA", 110: "2015-0144-NPL", 111: "2015-0144-NPL",
    112: "2015-0435-CHL", 115: "2016-0117-ECU", 116: "2016-0313-ITA", 117: "2016-0313-ITA",
    118: "2017-0387-MEX", 119: "2017-0387-MEX", 121: "2018-0257-IDN", 122: "2018-0257-IDN",
    123: "2018-0352-IDN", 124: "2018-0352-IDN", 125: "2018-0352-IDN", 126: "2019-0306-USA",
    127: "2019-0306-USA", 128: "2019-0489-PHL", 129: "2019-0572-ALB", 130: "2020-0466-TUR",
    131: "2020-0572-HRV", 135: "2022-0342-AFG", 137: "2023-0600-MAR", 141: "2010-0557-HTI",
    144: "2014-0090-LBR", 146: "2016-0518-BRA", 147: "2017-0411-MDG", 160: "2010-0557-HTI",
    170: "2014-0090-LBR", 171: "2014-0090-LBR", 177: "2015-0409-KOR", 178: "2015-0409-KOR",
    180: "2016-0440-YEM", 185: "2017-0279-YEM", 186: "2017-0411-MDG", 188: "2018-0077-NGA",
    189: "2018-0077-NGA", 190: "2018-0253-COD", 191: "2018-0253-COD", 192: "2018-0363-COD",
    205: "2023-0473-BGD", 206: "2023-0166-NGA", 244: "2004-0298-BGD", 247: "2007-0487-SLE",
    249: "2008-0627-USA", 255: "2011-0326-THA", 264: "2015-0504-IND", 268: "2018-0190-JPN",
    269: "2018-0441-MLI", 273: "2019-0125-IRN", 276: "2020-0323-BGD", 277: "2020-0323-BGD",
    278: "2020-0296-JPN", 281: "2022-0103-AUS", 282: "2022-0405-PAK", 285: "2023-0582-GRC",
    286: "2024-0269-BRA", 292: "2015-0189-IND", 309: "2003-0468-USA", 310: "2004-0415-USA",
    314: "2005-0547-USA", 321: "2012-0410-USA", 324: "2017-0362-USA", 330: "2020-0376-USA",
    331: "2023-0565-USA", 339: "2001-0535-FRA", 341: "2005-0148-USA", 343: "2010-0167-USA",
    391: "2018-0352-IDN", 396: "2008-0184-MMR", 399: "2011-0279-CHN", 401: "2012-0500-PHL",
    403: "2013-0433-PHL", 404: "2013-0433-PHL", 409: "2015-0462-PHL", 414: "2019-0387-CHN",
    418: "2022-0613-PHL", 420: "2024-0522-PHL", 427: "2010-0170-ISL", 428: "2010-0170-ISL",
    430: "2014-0064-IDN", 431: "2017-0393-IDN", 432: "2018-0146-USA", 433: "2019-0598-NZL",
    434: "2019-0598-NZL", 436: "2022-0026-TON", 437: "2015-0429-IDN", 439: "2017-0176-PRT",
    440: "2017-0176-PRT", 442: "2018-0223-GRC", 443: "2018-0223-GRC", 448: "2019-0545-AUS",
    449: "2019-0545-AUS", 451: "2020-0441-USA", 453: "2021-0454-TUR", 455: "2023-0280-CAN",
    457: "2018-0458-IDN", 458: "2018-0352-IDN", 459: "2022-0026-TON", 462: "2018-0226-JPN",
    467: "2023-0438-ITA", 469: "2024-0352-MEX", 473: "2009-0067-AUS", 474: "2007-0392-GRC",
    475: "2017-0511-USA", 477: "2018-0258-USA", 478: "2020-0441-USA", 479: "2020-0441-USA",
    480: "2021-0433-USA", 484: "2019-0517-USA", 485: "2022-0355-ESP", 486: "2024-0126-USA",
    488: "2018-0168-GTM", 490: "2021-0613-SPI", 491: "2023-0820-IDN", 492: "2014-0336-JPN",
    493: "2008-0182-CHL", 494: "2018-0146-USA", 495: "2015-0486-BRA", 496: "2019-0026-BRA",
    497: "2009-0121-IDN", 498: "2020-0212-USA", 501: "2014-0095-USA", 502: "2017-0343-SLE",
    503: "2020-0332-IND", 504: "2024-0547-IND", 505: "2024-0303-PNG", 506: "2021-0372-JPN",
    513: "2021-9548-SYR", 520: "2020-0580-USA", 524: "2022-0603-PRI", 533: "2022-0604-JPN",
    535: "2020-0217-IND", 537: "2021-0295-BGD", 539: "2024-0320-BGD", 540: "2022-0674-NGA",
    541: "2022-0205-ZAF", 542: "2024-0796-ESP", 543: "2024-0150-KEN", 544: "2024-0219-OMN",
    547: "2016-0292-USA", 549: "2024-0001-JPN", 550: "2024-0189-TWN", 551: "2022-0567-CHN",
    552: "2021-0511-HTI", 553: "2022-0652-UGA", 554: "2023-0087-GNQ", 556: "2024-0697-RWA",
    559: "2014-0162-TUR", 561: "2020-0313-LBN", 562: "2020-0170-IND", 564: "2010-0151-USA",
    568: "2025-0008-USA", 570: "2025-0004-CHN", 572: "2009-0421-IDN", 573: "2011-0397-TUR",
    574: "2019-0306-USA", 575: "2010-0169-CHN", 576: "2016-0043-TWN", 581: "2018-0326-JPN",
    587: "2015-0504-IND", 588: "2017-0090-COL", 590: "2019-0116-USA", 592: "2023-0444-GRC",
    593: "2020-0441-USA", 595: "2017-0551-BRA", 596: "2022-0553-MWI", 601: "2023-0133-IDN",
    602: "2023-0853-IDN", 604: "2024-0415-SAU", 605: "2020-0008-PHL", 606: "2020-0211-BGD",
    609: "2025-0004-CHN", 610: "2024-0269-BRA", 611: "2024-0465-KOR", 612: "2025-0008-USA",
    614: "2025-0223-MMR", 618: "2024-0910-MYT",
}


def plan(con):
    """Pending (row, new identifier, new emdat_match) changes; raises ValueError on unexpected values."""
    assert not (set(REMOVED) & set(AUTOMATIC)) and not (set(REMOVED) & set(CHECKED)) \
        and not (set(AUTOMATIC) & set(CHECKED))
    cols = {r[1] for r in con.execute("PRAGMA table_info(crises)")}
    has_col = "emdat_match" in cols
    sel = "id, emdat_disno" + (", emdat_match" if has_col else ", NULL")
    rows = {r[0]: (r[1], r[2]) for r in con.execute(f"SELECT {sel} FROM crises")}
    target = {}
    for cid, (disno, _) in REMOVED.items():
        target[cid] = (disno, None, None)
    for cid, (disno, _) in AUTOMATIC.items():
        target[cid] = (disno, disno, "automatic")
    for cid, disno in CHECKED.items():
        target[cid] = (disno, disno, "checked")
    unexpected, pending = [], []
    for cid, (cur_id, cur_match) in rows.items():
        if cid not in target:
            if cur_id is not None or cur_match is not None:
                unexpected.append(f"row {cid}: identifier {cur_id!r} ({cur_match!r}) was not reviewed")
            continue
        expected, new_id, new_match = target[cid]
        if (cur_id, cur_match) == (new_id, new_match):
            continue
        if cur_id != expected or cur_match is not None:
            unexpected.append(f"row {cid}: found {cur_id!r} ({cur_match!r}), expected {expected!r}")
            continue
        pending.append((cid, new_id, new_match))
    missing = sorted(set(target) - set(rows))
    unexpected += [f"row {cid} does not exist" for cid in missing]
    if unexpected:
        raise ValueError("nothing written; unexpected values:\n  " + "\n  ".join(unexpected))
    return pending, has_col


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=os.path.join(ROOT, "data", "crises_caps.db"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    con = sqlite3.connect(args.db)
    try:
        pending, has_col = plan(con)
    except ValueError as e:
        sys.exit(str(e))
    logged = {r[0] for r in con.execute(
        "SELECT crisis_id FROM crosswalk_log WHERE external_system = 'EM-DAT' AND action = 'rejected_on_review'")}
    to_log = sorted(set(REMOVED) - logged)
    n_removed = sum(1 for _, new_id, _ in pending if new_id is None)
    print(f"{len(pending)} rows to update ({n_removed} identifiers removed); "
          f"{len(to_log)} crosswalk_log entries to add; column emdat_match {'present' if has_col else 'to add'}")
    if args.dry_run or (not pending and not to_log and has_col):
        if not pending and not to_log and has_col:
            print("all changes already applied")
        con.close()
        return
    with con:
        if not has_col:
            con.execute("ALTER TABLE crises ADD COLUMN emdat_match TEXT")
        for cid, new_id, new_match in pending:
            con.execute("UPDATE crises SET emdat_disno = ?, emdat_match = ? WHERE id = ?", (new_id, new_match, cid))
        for cid in to_log:
            disno, why = REMOVED[cid]
            con.execute(
                "INSERT INTO crosswalk_log (crisis_id, attempted_at, external_system, candidate_id, join_keys, "
                "n_candidates, action, notes) VALUES (?, ?, 'EM-DAT', ?, 'review by hand', NULL, "
                "'rejected_on_review', ?)", (cid, REVIEWED_ON, disno, why))
    counts = dict(con.execute("SELECT COALESCE(emdat_match, 'none'), COUNT(*) FROM crises GROUP BY 1"))
    print(f"emdat_match: {counts}")
    con.close()


if __name__ == "__main__":
    main()
