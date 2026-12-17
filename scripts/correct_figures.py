#!/usr/bin/env python3
"""
Correct rows of CrisisDB-619 whose text and figures describe different events,
and rows whose name, dates or text contradict the row's own sources.

Audit fix of December 2026 (round-2 audit, finding 5). The audit listed 27 rows
whose description or narrative gives a death toll more than three times larger
or smaller than the fatalities column. For each row the event was decided from
the row's own fields, its cited source (data_sources_json, verification_log)
and, where they disagree, the English Wikipedia article the row cites. Then:

  - a figure that the April 2026 verification step overwrote with a value from
    a page about another event is set back to the value it replaced (rows 6,
    107, 133, 263) or, for row 192, to the toll its own description gives for
    its dates (the linked representative row 149 carries the same toll);
    row 107 also takes injured and displaced from row 110, the checked row of
    the same event;
  - where the figure was checked against a page about the row's own event and
    the text was wrong, the number in the text is corrected (a minimal edit),
    or, where the narrative describes another event (rows 79 and 103), the
    narrative is rewritten from the row's own description and source;
  - names and dates that contradict the row's own source are corrected
    (rows 10, 13, 103, 107, 133, 263, 283, 416, 431, 601, 602).

Three of the 27 are not contradictions (222: the 61 deaths are those in Hawaii;
288: the 15,000 are those in France; 523: the 13 are those in New York City);
222 gets one unrelated correction (its narrative placed the 1960 Chilean
earthquake in the Sumatra-Andaman subduction zone). Where the right value is
not certain from the row's own sources, nothing is guessed: the row gets a
note in the new column known_issue (rows 6, 79, 90, 103, 107, 132, 133, 192,
263, 276, 279, 286, 369, 395, 417).

Two rows were found to describe the same event as another row (133 is the
2020 Samos earthquake of row 130; 263 is the 2015 Chennai floods of row 264);
they are linked in scripts/correct_duplicate_links.py, not here.

The figure checks of the April 2026 campaign that used a page about another
event, or a list page with no matching event (row 90), are listed in
INVALID_CHECKS; scripts/add_check_level.py does not count them as checks.

Each change states the value it expects to find. Short fields hold their full
old and new values. Text edits replace passages of a description or
narrative; each passage must occur exactly once, and the whole cell must hash
to the value recorded in TEXT_SHA256 for its text before the edits (or for
its text after them, when they are applied), so the script never overwrites
text it does not know. If any cell holds something else the script stops
before writing. A known_issue cell may also hold the earlier wording of its
note (SUPERSEDED_NOTES, rows 90 and 107), which is replaced. Running it again
changes nothing.

Test crises (eval/train_test_split.json) changed here: 84 (fatalities, a figure
of the ground truth), 101 (description, an input of every system), 431 (name,
an input of every system) and 411 (narrative, which the evaluation does not
read). Their entries of eval/eval_dataset.json are rebuilt with the reference
rules of eval/create_eval_set.py, as scripts/correct_mislabelled_rows.py does;
the split is unchanged.

Usage:
  python3 scripts/correct_figures.py              # apply (idempotent)
  python3 scripts/correct_figures.py --dry-run    # list pending changes, write nothing
"""

import argparse
import hashlib
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CORRECTED_ON = "2026-12-12"
NOTE_ID = "R2-figures"


class FieldEdit(NamedTuple):
    """Set a short field: ``before`` is the full value expected, ``after`` the new one."""
    crisis_id: int
    field: str
    before: Any
    after: Any
    reason: str


class TextEdit(NamedTuple):
    """Replace the passage ``old`` (exactly once in the cell) by ``new``."""
    crisis_id: int
    field: str
    old: str
    new: str
    reason: str


# Columns that hold the same number as fatalities for integer rows.
MIRRORED = {"fatalities": "fatalities_num"}

FIELD_EDITS: List[FieldEdit] = [
    # Figures overwritten in April 2026 with a value from a page about another event.
    FieldEdit(6, "fatalities", 70, 322,
              "the April value (70, tier C 'estimate') is not on the cited page, which gives two deaths "
              "for Cyclone Connie on Reunion; set back to the value it replaced, which the narrative "
              "states; the row is flagged in known_issue"),
    FieldEdit(107, "fatalities", 156, 8800,
              "156 is the toll of the 2014 Jure (Sunkoshi) landslide, another event; the row is the "
              "2015 Gorkha earthquake (linked to row 110) and its description gives 8,800"),
    FieldEdit(133, "fatalities", 1, 30,
              "1 was taken from a page about a 2021 Crete earthquake, another event; set back to the "
              "value it replaced (the narrative's 30); flagged in known_issue"),
    FieldEdit(192, "fatalities", 29, 2287,
              "29 is the toll of the May-July 2018 Equateur outbreak (row 190), another event; the row "
              "covers the Kivu epidemic from 1 August 2018 to 25 June 2020, whose toll its own "
              "description gives (2,287, as row 149, the row it is linked to)"),
    FieldEdit(192, "affected_population", 53, 1000000,
              "53 is the case count of the Equateur outbreak, another event; set back to the value it "
              "replaced, which is unchecked (flagged in known_issue)"),
    FieldEdit(263, "fatalities", 100, 500,
              "100 was taken from a page about the 2015 Assam floods, another event; the row is the "
              "2015 Chennai floods (location, narrative, 1.8 million evacuated); set back to the value "
              "it replaced, which the narrative states"),
    # Unchecked figure contradicting the row's own description and its linked row.
    FieldEdit(84, "fatalities", 2500, 11,
              "the 2007 Chuetsu offshore earthquake killed 11 people: the row's own description and "
              "row 85 (the row of the same event, checked against Wikipedia) give 11"),
    # Names and dates.
    FieldEdit(10, "name", "2008 Cyclone Sidr", "2007 Cyclone Sidr",
              "Cyclone Sidr struck Bangladesh on 15 November 2007 (the row's own source)"),
    FieldEdit(10, "start_date", "2008-11-15", "2007-11-15", "as the name"),
    FieldEdit(10, "end_date", "2008-11-17", "2007-11-17", "as the name"),
    FieldEdit(13, "name", "2010 Cyclone Nisha", "2008 Cyclone Nisha",
              "Cyclone Nisha struck Tamil Nadu on 25-27 November 2008; the stored days and months were "
              "already those of Nisha, the year was wrong (the row's own source says so)"),
    FieldEdit(13, "start_date", "2010-11-25", "2008-11-25", "as the name"),
    FieldEdit(13, "end_date", "2010-11-27", "2008-11-27", "as the name"),
    FieldEdit(103, "start_date", "2012-07-31", "2012-08-31",
              "the row is the magnitude 7.6 earthquake off Samar of 31 August 2012 (its magnitude, its "
              "figure and its cited page)"),
    FieldEdit(103, "end_date", "2012-07-31", "2012-08-31", "as the start date"),
    FieldEdit(103, "location", "Mindanao, Philippines", "Off Samar, Eastern Visayas, Philippines",
              "the epicentre was off Samar; the one death was in Cagayan de Oro, Mindanao"),
    FieldEdit(103, "description", "Magnitude 7.6 earthquake, 112 deaths",
              "Magnitude 7.6 earthquake off Samar, 1 death",
              "112 deaths belonged to the February 2012 Negros earthquake, another event"),
    FieldEdit(107, "name", "2014 Nepal Earthquake", "2015 Nepal Gorkha Earthquake",
              "the row describes the Gorkha earthquake of 25 April 2015, dated one year early"),
    FieldEdit(107, "start_date", "2014-04-25", "2015-04-25", "as the name"),
    FieldEdit(107, "end_date", "2014-04-25", "2015-04-25", "as the name"),
    FieldEdit(107, "injured", 22000, 22309,
              "the value checked on row 110, the row of the same event (Nepal government count, 22,309)"),
    FieldEdit(107, "displaced", 3500000, 2800000,
              "the value checked on row 110, the row of the same event (2.8 million, Nepal government "
              "and UN)"),
    FieldEdit(113, "description", "Magnitude 7.0 earthquake, 50 deaths",
              "Magnitude 7.0 earthquake, 50 direct deaths (277 including disaster-related deaths)",
              "the cited page gives 50 direct and 277 total deaths; the fatalities column holds the total"),
    FieldEdit(133, "name", "2021 Greece Earthquake", "2020 Samos Greece Earthquake",
              "the row describes the magnitude 7.0 Samos earthquake of 30 October 2020 (row 130 is the "
              "same event), dated one year late"),
    FieldEdit(133, "start_date", "2021-10-30", "2020-10-30", "as the name"),
    FieldEdit(133, "end_date", "2021-10-30", "2020-10-30", "as the name"),
    FieldEdit(135, "name", "2022 Hindu Kush Earthquake", "2022 Paktika Afghanistan Earthquake",
              "date, narrative, figure and cited page are those of the 22 June 2022 earthquake in "
              "Paktika and Khost; the old description and location belonged to a smaller earthquake "
              "near Herat"),
    FieldEdit(135, "location", "Herat Province, Afghanistan", "Paktika, Paktia and Khost Provinces, Afghanistan",
              "the provinces the cited source lists"),
    FieldEdit(135, "description", "Magnitude 6.3 earthquake, 26 deaths, collapsed buildings in rural areas.",
              "Magnitude 6.1 earthquake, about 1,100 deaths, collapsed buildings in rural areas.",
              "magnitude and toll of the cited source"),
    FieldEdit(138, "description",
              "Series of earthquakes, magnitude up to 6.6, 54 deaths across affected regions.",
              "Series of earthquakes, magnitude up to 6.3, about 1,480 deaths across affected regions.",
              "the cited page gives four magnitude 6.3 earthquakes and 1,482 deaths"),
    FieldEdit(263, "name", "2015 India Floods", "2015 South India Floods (Chennai)",
              "the row describes the November-December 2015 Chennai floods (row 264)"),
    FieldEdit(263, "start_date", "2015-08-01", "2015-11-08",
              "dates of row 587, the row of the same event whose dates match its sources"),
    FieldEdit(263, "end_date", "2015-09-30", "2015-12-14", "as the start date"),
    FieldEdit(283, "name", "2023 Brazil Rio Grande do Sul Floods", "2024 Rio Grande do Sul Floods Brazil",
              "a copy of the April-May 2024 floods (row 286) dated one year early; its own source is "
              "about 2024"),
    FieldEdit(283, "start_date", "2023-04-29", "2024-04-29", "as the name"),
    FieldEdit(283, "end_date", "2023-05-31", "2024-05-31", "as the name"),
    FieldEdit(331, "description", "Category 4 hurricane, 38 deaths", "Category 4 hurricane, 5 deaths",
              "38 is not supported by any source of the row; the cited NHC report gives 5"),
    FieldEdit(416, "start_date", "2020-11-01", "2020-05-14",
              "Typhoon Vongfong made landfall on 14 May 2020 (the cited page); 1-2 November 2020 are "
              "the dates of Typhoon Goni (row 528)"),
    FieldEdit(416, "end_date", "2020-11-02", "2020-05-17", "dissipated on 17 May 2020 (the cited page)"),
    FieldEdit(416, "description", "Strong typhoon, 20 deaths", "Strong typhoon, 5 deaths",
              "the cited page gives five deaths"),
    FieldEdit(431, "name", "2016 Mount Agung Indonesia Alert", "2017 Mount Agung Indonesia Alert",
              "the alert began in September 2017 (the row's dates and its cited page on the 2017-2019 "
              "eruptions)"),
    FieldEdit(601, "name", "2019 Jakarta Fuel Storage Fire Indonesia", "2023 Jakarta Fuel Storage Fire Indonesia",
              "the Plumpang depot fire of 3 March 2023 (the row's date and source)"),
    FieldEdit(602, "name", "2024 Indonesia Sumatra Nickel Smelter Explosion",
              "2023 Indonesia Morowali Nickel Smelter Explosion",
              "the explosion was at Morowali, Central Sulawesi, on 24 December 2023 (the row's location, "
              "description and date)"),
]

TEXT_EDITS: List[TextEdit] = [
    TextEdit(10, "detailed_narrative", "November 15-16, 2008", "November 15-16, 2007", "year of Sidr"),
    TextEdit(13, "detailed_narrative", "in November-December 2010, causing 42 deaths",
             "in November 2008, causing 204 deaths", "year and toll of the cited source"),
    TextEdit(79, "detailed_narrative",
             "The December 26, 2004 magnitude 9.1 Indian Ocean earthquake off Sumatra was largest earthquake "
             "in 40 years and fourth largest recorded. Undersea rupture generated massive tsunami devastating "
             "coastlines across Indian Ocean. Over 230,000 deaths (167,000+ confirmed) with largest disaster "
             "toll from natural disaster of modern era. Indonesia (170,000+), Thailand (5,000), Sri Lanka "
             "(35,000), India (10,000) most affected. Entire communities obliterated in Aceh, Indonesia. "
             "Economic loss exceeded $10 billion. International relief effort largest in history for that "
             "time. Reconstruction ongoing for years.",
             "The March 28, 2005 magnitude 8.6 earthquake off northern Sumatra, Indonesia, struck the islands "
             "of Nias and Simeulue and killed about 1,313 people, most of them on Nias. It is a different "
             "event from the December 26, 2004 Indian Ocean earthquake and tsunami.",
             "the narrative described the 2004 earthquake and tsunami; rewritten from the row's own "
             "description and cited source"),
    TextEdit(84, "detailed_narrative", "Over 2,500 deaths though most in advanced-warning system region.",
             "11 deaths.", "the earthquake killed 11 people (row 85, the row's description)"),
    TextEdit(101, "description", "Magnitude 8.6 earthquake and multiple aftershocks, 113 deaths from tsunami and collapse.",
             "Magnitude 8.6 earthquake and multiple aftershocks, 2 direct deaths; tsunami warnings were cancelled.",
             "the cited page: tsunami warnings were cancelled and ten people died of heart attacks or shock; "
             "the fatalities column holds the 2 direct deaths"),
    TextEdit(101, "detailed_narrative", "The September 29, 2012 Indian Ocean earthquake",
             "The April 11, 2012 Indian Ocean earthquake", "date of the event (the row's start date)"),
    TextEdit(101, "detailed_narrative",
             "The earthquake killed approximately 35 people with hundreds injured, though the death toll was "
             "lower than potential maximum given the high magnitude.",
             "The earthquake caused few deaths (2 direct deaths; others died of heart attacks or shock), far "
             "fewer than its magnitude might suggest.",
             "toll of the cited page"),
    TextEdit(103, "detailed_narrative",
             "The April 11, 2012 Philippine earthquake (magnitude 6.7) struck off Negros Occidental in central "
             "Philippines. Over 100 deaths primarily from building collapses and landslides. Shallow depth "
             "(12 km) and proximity to populated areas caused significant damage. Over 600 injured and 50,000+ "
             "displaced. Regional damage to Negros island and Panay. Liquefaction-induced damage in some areas. "
             "Philippine disaster response challenged by resources. International assistance limited. "
             "Reconstruction gradual.",
             "The August 31, 2012 magnitude 7.6 earthquake struck off the coast of Samar in the eastern "
             "Philippines at a depth of about 45 km. A tsunami warning was issued for the Pacific and lifted "
             "after two hours. Power was cut in parts of the Visayas, and one person died in a landslide in "
             "Cagayan de Oro, Mindanao.",
             "the narrative described the February 2012 Negros earthquake; rewritten from the row's cited page"),
    TextEdit(107, "detailed_narrative", "The April 25, 2014 Nepal earthquake",
             "The April 25, 2015 Nepal (Gorkha) earthquake", "year of the event"),
    TextEdit(113, "detailed_narrative", "Over 50 deaths primarily from building collapses and landslides.",
             "50 direct deaths, primarily from building collapses and landslides, and 277 in total including "
             "later disaster-related deaths.", "direct and total tolls of the cited page"),
    TextEdit(135, "detailed_narrative", "The June 21, 2022 Hindu Kush earthquake in Afghanistan",
             "The June 22, 2022 Paktika earthquake in Afghanistan", "as the name and start date"),
    TextEdit(135, "detailed_narrative", "causing over 26,000 deaths and tens of thousands injured",
             "causing over 1,000 deaths and thousands injured", "toll of the cited source"),
    TextEdit(192, "detailed_narrative",
             "The August-December 2018 second DRC Ebola outbreak occurred in North Kivu Province, an active "
             "conflict zone, resulting in 66 confirmed cases with 38 deaths despite similar response measures "
             "to the first 2018 outbreak.",
             "The second DRC Ebola outbreak of 2018 began in August 2018 in North Kivu Province, an active "
             "conflict zone, and lasted until June 2020, causing 2,287 deaths despite similar response measures "
             "to the first 2018 outbreak.",
             "the row's dates and description cover the whole Kivu epidemic"),
    TextEdit(202, "detailed_narrative", "Approximately 12 deaths occurred globally during the year as the outbreak spread.",
             "WHO counted more than 220 deaths and 114,000 cases globally as the outbreak spread.",
             "toll of the cited source"),
    TextEdit(222, "detailed_narrative", " in the Sumatra-Andaman subduction zone", "",
             "the 1960 earthquake was off Chile, not in the Sumatra-Andaman subduction zone"),
    TextEdit(283, "detailed_narrative", "severe flooding May 2023", "severe flooding May 2024", "year of the event"),
    TextEdit(283, "detailed_narrative", " Recovery extended into 2024.", "",
             "no longer true once the year is corrected; nothing replaces it"),
    TextEdit(309, "detailed_narrative", "The hurricane caused 16 deaths and approximately $3.6 billion in damages",
             "The hurricane caused 51 deaths (16 of them directly) and approximately $5.5 billion in damages",
             "the cited page: 16 direct and 35 indirect deaths; damage as the economic_loss_usd column"),
    TextEdit(329, "detailed_narrative", "Over 250 deaths primarily in Bahamas.",
             "74 deaths in the Bahamas, with 282 people still missing.", "the cited Bahamas government figures"),
    TextEdit(369, "detailed_narrative", "before vaccine availability.",
             "before vaccine availability. Cumulative deaths reached about 3,500 by 2024 (Our World in Data).",
             "states the period of the fatalities figure (the cited source)"),
    TextEdit(408, "detailed_narrative", "Over 300 deaths primarily in Philippines with flooding and landslides.",
             "One death in China; monsoon flooding enhanced by the storm killed 16 people in the Philippines.",
             "the cited page"),
    TextEdit(411, "detailed_narrative",
             "Over 200 deaths primarily in Philippines with significant deaths in Taiwan and China.",
             "About 45 deaths, most of them from floods in eastern China.",
             "the cited page; the narrative is not an input of the evaluation"),
    TextEdit(416, "detailed_narrative", "Over 20 deaths primarily from flooding and landslides.", "5 deaths.",
             "the cited page"),
    TextEdit(431, "detailed_narrative", "From 2016-2017, Mount Agung", "In 2017, Mount Agung", "as the name"),
]

# sha256 (first 16 hex digits) of each edited text cell before and after the edits of this script.
TEXT_SHA256: Dict[tuple, tuple] = {
    (10, "detailed_narrative"): ("c18c7c181653c67b", "9672660be2ae4954"),
    (13, "detailed_narrative"): ("85228d42c0edc928", "a284f59ea3859866"),
    (79, "detailed_narrative"): ("40ad360547304322", "253c8ccd59497a2d"),
    (84, "detailed_narrative"): ("2f056678e9d9d371", "05043b0ffba882f6"),
    (101, "description"): ("728a074e9fa5d3e6", "ef962281262ed6fd"),
    (101, "detailed_narrative"): ("bee6b2e33d3934e7", "324211d949fbbfe3"),
    (103, "detailed_narrative"): ("c9f7f259c3ca0128", "57e48c434a546928"),
    (107, "detailed_narrative"): ("f84db5b29bcd9ea4", "c86169bf386297fb"),
    (113, "detailed_narrative"): ("e019c2c15080581c", "2e46f1b54f08b04d"),
    (135, "detailed_narrative"): ("9b2f4f13c4279d47", "e0ad8bbe4fabc866"),
    (192, "detailed_narrative"): ("9bcc13f92ddf7a13", "720b8ca462839387"),
    (202, "detailed_narrative"): ("50305aea2adc9f98", "bd72bee33fb80b66"),
    (222, "detailed_narrative"): ("9b246ad6b3858e1f", "973c01ed9f2f8876"),
    (283, "detailed_narrative"): ("660c538f01b2627e", "d41d6be186d7d922"),
    (309, "detailed_narrative"): ("bda0ec50ee7c4141", "d2d80c3cd4a3235a"),
    (329, "detailed_narrative"): ("86038932aa3e347e", "47927c061153210d"),
    (369, "detailed_narrative"): ("c3a60a77c959c6a4", "e9969f42298ed329"),
    (408, "detailed_narrative"): ("f834f94234883505", "89f514e4abf2564e"),
    (411, "detailed_narrative"): ("ef61d05825d39aa9", "b6f9fcc59290c564"),
    (416, "detailed_narrative"): ("118a5d221be9069a", "b6bcf021d51ff847"),
    (431, "detailed_narrative"): ("55d3128960829b3a", "96e63b4bc8b0e20e"),
}

# Rows whose remaining doubts are recorded instead of guessed (column known_issue).
KNOWN_ISSUES: Dict[int, str] = {
    6: ("The row mixes Cyclone Connie (January 2000, two deaths on Reunion) with the effects of "
        "Cyclone Leon-Eline in Mozambique, Zimbabwe and South Africa (February 2000). Its figures are not "
        "checked: the April 2026 value 70 was not on the cited page and was set back to 322."),
    79: ("Injured (150,000), displaced (5,000,000), affected population (100,000,000) and economic loss "
         "($15 billion) look like figures of the December 2004 earthquake and tsunami and are not checked; "
         "only the death toll was checked."),
    90: ("No earthquake matching this row (magnitude 7.3, about 1,100 deaths in Aceh in September 2008) "
         "could be identified. Its only check (April 2026) used a list page of earthquakes in Indonesia "
         "that has no matching entry, so the row is not checked and may not describe a real event."),
    103: ("Injured (600), displaced (50,000), affected population (2,000,000) and economic loss "
          "($200 million) came with the earlier text about the February 2012 Negros earthquake and are "
          "not checked."),
    107: ("The cited source (ReliefWeb, 2014 Jure landslide) describes another event, so the row's figures "
          "are not checked. Injured (22,309) and displaced (2,800,000) are the values checked on row 110, "
          "the row of the same event. Fatalities (8,800, from the description) differ from row 110's "
          "9,000, and affected population (8,000,000) differs from row 110's 2,800,000; both are left "
          "as they are."),
    132: ("The name and magnitude (7.3, Fukushima, wide power cuts) match the earthquake of 13 February "
          "2021; the stored date is that of the 20 March 2021 Miyagi earthquake. Not corrected: the row "
          "cites no source."),
    133: ("Fatalities (30) are not checked. The 30 October 2020 Samos earthquake killed two people in "
          "Greece and 117 in Turkey (row 130); the description gives 4 and the narrative about 30."),
    192: "Affected population (1,000,000) is not checked.",
    263: ("Figures are not checked: the April 2026 check used a page about the 2015 Assam floods. "
          "Row 264 is the checked row of this event."),
    276: ("Death figures disagree: 41 (the cited NAWG/ReliefWeb count, an early count), more than 200 "
          "(description) and more than 600 (narrative). Not resolved from the row's sources."),
    279: ("Death figures disagree: 100 (the cited ReliefWeb country page, not a page about this event), "
          "290 (description) and more than 400 (narrative). Not resolved from the row's sources."),
    286: ("The narrative describes floods in the Amazon region (Rio Negro), while the name, location, "
          "description and figures are those of the 2024 Rio Grande do Sul floods."),
    369: ("Fatalities (3,500) count deaths to 2024, beyond the row's end date (2022-12-31); the "
          "description gives 2,500+ for the row's period. Severity (2) was assigned without a codebook."),
    395: ("Typhoon Saomai struck eastern China in August 2006 (458 deaths in China); the row's dates "
          "(October 2006) and location (Philippines and Taiwan) do not match it. Not corrected: the row's "
          "sources do not settle which event was meant."),
    11: ("Text and figures disagree: fatalities 5 (checked against the page on Cyclone Ellie, which "
         "struck Australia in February 2009) and 192 in the narrative, which places the storm in Samoa in "
         "December 2009 (the toll and place of the 2009 Samoa tsunami). Found by a second scan, not "
         "corrected."),
    157: ("Text and figures disagree: fatalities 164,000 (global measles deaths, WHO) while the description "
          "speaks of 220 cases in the USA and the narrative of about 200 deaths. Found by a second scan, "
          "not corrected (test crisis; the description is a system input)."),
    201: ("Text and figures disagree: fatalities 60,000 (global measles deaths, WHO), the description gives "
          "over 140,000 and the narrative about 200. Found by a second scan, not corrected."),
    258: ("Text and figures disagree: fatalities 25 (checked) and 79 in the narrative. Found by a second "
          "scan, not corrected."),
    446: ("Text and figures disagree: fatalities 5 (tier C, data sparse) and 26 in the narrative. Found by "
          "a second scan, not corrected (test crisis)."),
    417: ("Death figures disagree: 5 (the April check), 1 (description) and more than 30 (narrative); "
          "the location (China/Japan) and the narrative (Philippines and Taiwan) also disagree."),
}

# Earlier versions of KNOWN_ISSUES notes (first version of this script, commit
# c5e396c). A cell holding one of them is replaced by the current note.
SUPERSEDED_NOTES: Dict[int, List[str]] = {
    90: ["No earthquake matching this row (magnitude 7.3, about 1,100 deaths in Aceh in September 2008) "
         "could be identified; the row is not checked and may not describe a real event."],
    107: ["The cited source (ReliefWeb, 2014 Jure landslide) describes another event, so the figures are "
          "not checked; they agree with row 110, the row of the same event."],
}

# April 2026 figure checks that used a page about another event, a list page
# with no matching event, or whose value is not on the cited page.
# scripts/add_check_level.py does not count them.
INVALID_CHECKS = {
    (6, "fatalities"): "value not on the cited page",
    (90, "fatalities"): "list page of earthquakes in Indonesia; no matching event found",
    (107, "fatalities"): "page about the 2014 Jure landslide",
    (133, "fatalities"): "page about a 2021 Crete earthquake",
    (192, "fatalities"): "page about the 2018 Equateur Ebola outbreak",
    (192, "affected_population"): "page about the 2018 Equateur Ebola outbreak",
    (263, "fatalities"): "page about the 2015 Assam floods",
}

_FIELDS = ("name", "start_date", "end_date", "location", "description", "fatalities",
           "injured", "displaced", "affected_population")
_TEXT_FIELDS = ("description", "detailed_narrative")


def _sha(text: Optional[str]) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]


def plan(con: sqlite3.Connection) -> Dict[str, Any]:
    """Pending writes. Raises ValueError, writing nothing, on any unexpected value."""
    unexpected: List[str] = []
    field_pending: List[FieldEdit] = []
    text_cells: Dict[tuple, List[TextEdit]] = {}
    for e in TEXT_EDITS:
        text_cells.setdefault((e.crisis_id, e.field), []).append(e)
    # Field edits on description must not overlap text edits of the same cell.
    for e in FIELD_EDITS:
        assert e.field in _FIELDS, e
        assert (e.crisis_id, e.field) not in text_cells, e
        row = con.execute(f"SELECT {e.field} FROM crises WHERE id = ?", (e.crisis_id,)).fetchone()
        current = row[0] if row else None
        if row is not None and current == e.after:
            continue
        if row is None or current != e.before:
            unexpected.append(f"crisis {e.crisis_id} {e.field}: expected {e.before!r}, found {current!r}")
            continue
        field_pending.append(e)
    text_pending: Dict[tuple, str] = {}
    for (cid, field), edits in text_cells.items():
        assert field in _TEXT_FIELDS, field
        row = con.execute(f"SELECT {field} FROM crises WHERE id = ?", (cid,)).fetchone()
        if row is None:
            unexpected.append(f"crisis {cid} does not exist")
            continue
        current = row[0] or ""
        before_sha, after_sha = TEXT_SHA256[(cid, field)]
        if _sha(current) == after_sha:
            continue  # already applied
        if _sha(current) != before_sha:
            unexpected.append(f"crisis {cid} {field}: text differs from the one this script was written "
                              f"for (sha256 {_sha(current)})")
            continue
        target = current
        for e in edits:
            if target.count(e.old) != 1:
                unexpected.append(f"crisis {cid} {field}: passage {e.old[:40]!r} found {target.count(e.old)} times")
                break
            target = target.replace(e.old, e.new, 1)
        else:
            if _sha(target) != after_sha:
                unexpected.append(f"crisis {cid} {field}: edited text does not hash to the recorded result")
                continue
            text_pending[(cid, field)] = target
    if unexpected:
        raise ValueError("unexpected database state, nothing written:\n  " + "\n  ".join(unexpected))
    return {"fields": field_pending, "texts": text_pending}


def ensure_known_issue_column(con: sqlite3.Connection) -> bool:
    cols = [r[1] for r in con.execute("PRAGMA table_info(crises)")]
    if "known_issue" in cols:
        return False
    con.execute("ALTER TABLE crises ADD COLUMN known_issue TEXT")
    return True


def pending_known_issues(con: sqlite3.Connection) -> Dict[int, str]:
    cols = [r[1] for r in con.execute("PRAGMA table_info(crises)")]
    current = dict(con.execute("SELECT id, known_issue FROM crises")) if "known_issue" in cols else {}
    out, unexpected = {}, []
    for cid, note in KNOWN_ISSUES.items():
        val = current.get(cid)
        if val == note:
            continue
        if val not in (None, "") and val not in SUPERSEDED_NOTES.get(cid, []):
            unexpected.append(f"crisis {cid} known_issue holds another note: {val[:60]!r}")
            continue
        out[cid] = note
    if unexpected:
        raise ValueError("unexpected database state, nothing written:\n  " + "\n  ".join(unexpected))
    return out


def apply(db_path: str, dry_run: bool = False) -> Dict[str, Any]:
    con = sqlite3.connect(db_path)
    try:
        p = plan(con)
        notes = pending_known_issues(con)
        p["notes"] = notes
        if dry_run:
            return p
        with con:
            ensure_known_issue_column(con)
            for e in p["fields"]:
                con.execute(f"UPDATE crises SET {e.field} = ? WHERE id = ?", (e.after, e.crisis_id))
                mirror = MIRRORED.get(e.field)
                if mirror:
                    con.execute(f"UPDATE crises SET {mirror} = ? WHERE id = ?", (e.after, e.crisis_id))
            for (cid, field), text in p["texts"].items():
                con.execute(f"UPDATE crises SET {field} = ? WHERE id = ?", (text, cid))
            for cid, note in notes.items():
                con.execute("UPDATE crises SET known_issue = ? WHERE id = ?", (note, cid))
        return p
    finally:
        con.close()


def corrected_test_ids(split_path: Path) -> List[int]:
    test_ids = set(json.loads(split_path.read_text())["test_ids"])
    ids = {e.crisis_id for e in FIELD_EDITS} | {e.crisis_id for e in TEXT_EDITS}
    return sorted(ids & test_ids)


def rebuild_eval_entries(db_path: str, eval_path: Path, crisis_ids: List[int]) -> List[int]:
    """Replace the entries of the corrected test crises with entries rebuilt from the
    database (reference rules of eval/create_eval_set.py), as the D2 fix does."""
    from eval.create_eval_set import CrisisAspectExtractor
    from scripts.correct_mislabelled_rows import build_eval_entry

    data = json.loads(eval_path.read_text())
    extractor = CrisisAspectExtractor(db_path)
    try:
        rows = {c["id"]: c for c in extractor.load_crises()}
        position = {e["crisis_id"]: i for i, e in enumerate(data["crises"])}
        changed = []
        for cid in crisis_ids:
            entry = build_eval_entry(extractor, rows[cid])
            if data["crises"][position[cid]] != entry:
                data["crises"][position[cid]] = entry
                changed.append(cid)
    finally:
        extractor.close()
    fields = {str(i): sorted({e.field for e in FIELD_EDITS + TEXT_EDITS if e.crisis_id == i})
              for i in crisis_ids}
    note = {
        "id": NOTE_ID,
        "date": CORRECTED_ON,
        "script": "scripts/correct_figures.py",
        "rebuilt_entries": list(crisis_ids),
        "corrected_fields": fields,
        "note": ("Entries rebuilt from the corrected database rows with the reference rules of "
                 "eval/create_eval_set.py; the train/test split is unchanged. Only 84 (fatalities) and "
                 "431 (name) change in this file; 101 (description) and 411 (narrative) change fields "
                 "that the entries do not hold. See DATASHEET.md, section 8."),
    }
    meta = data["metadata"]
    notes = [n for n in meta.get("label_corrections", []) if n.get("id") != NOTE_ID]
    if notes + [note] != meta.get("label_corrections") or changed:
        meta["label_corrections"] = notes + [note]
        eval_path.write_text(json.dumps(data, indent=2))
    return changed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--db", default=str(ROOT / "data" / "crises_caps.db"))
    ap.add_argument("--eval-set", default=str(ROOT / "eval" / "eval_dataset.json"))
    ap.add_argument("--split", default=str(ROOT / "eval" / "train_test_split.json"))
    ap.add_argument("--dry-run", action="store_true", help="list pending changes, write nothing")
    args = ap.parse_args()
    try:
        p = apply(args.db, dry_run=args.dry_run)
    except ValueError as e:
        sys.exit(str(e))
    verb = "pending" if args.dry_run else "applied"
    print(f"{len(p['fields'])} field change(s) {verb}:")
    for e in p["fields"]:
        print(f"  {e.crisis_id:4d} {e.field:20s} {e.before!r} -> {e.after!r}")
    print(f"{len(p['texts'])} text cell(s) {verb}: {sorted(p['texts'])}")
    print(f"{len(p['notes'])} known_issue note(s) {verb}: {sorted(p['notes'])}")
    ids = corrected_test_ids(Path(args.split))
    if args.dry_run:
        print(f"test entries to rebuild: {ids}")
        return
    changed = rebuild_eval_entries(args.db, Path(args.eval_set), ids)
    print(f"test entries rebuilt: {ids}; changed: {changed}")


if __name__ == "__main__":
    main()
