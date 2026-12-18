"""
Enhanced Similarity Finder
==========================
Properly implements TF-IDF cosine similarity with IDF weighting,
token-level location matching, and configurable parameters.

Changes from v1:
- Real TF-IDF (with IDF computed over the corpus, not just TF)
- Improved location similarity with token overlap + containment
- Configurable thresholds with named constants
- Proper stopword list
- Spring/Fall season handling
"""

import math
import re
import logging
from typing import List, Dict, Any, Tuple, Optional
from datetime import datetime, timedelta
from collections import Counter
import config
from core.crisis_db import db
from core.aspect_taxonomy import detect_crisis_subtype, is_outbreak_subtype, same_hazard

logger = logging.getLogger(__name__)

# Named constants instead of magic numbers
MIN_SIMILARITY_THRESHOLD = 0.05
LOCATION_CONTAINMENT_SCORE = 0.6
LOCATION_TOKEN_OVERLAP_BASE = 0.4
MAX_SEVERITY_RANGE = 5  # Severity is on a 1-5 scale
RELATED_TYPE_SCORE = 0.5

# Type labels of disease outbreaks (the second group of _is_related_type), and
# the detected subtypes that are natural hazards (see _type_similarity).
DISEASE_TYPES = frozenset({"infectious disease", "epidemic", "pandemic", "disease outbreak"})
NATURAL_HAZARD_SUBTYPES = frozenset({"earthquake", "flood", "typhoon", "wildfire", "tsunami", "landslide",
                                     "volcanic", "drought", "heatwave", "severe_storm", "dam_failure"})

# English stopwords for text processing
STOPWORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "dare", "ought",
    "and", "or", "but", "nor", "not", "so", "yet", "both", "either",
    "neither", "each", "every", "all", "any", "few", "more", "most",
    "other", "some", "such", "no", "only", "own", "same", "than",
    "too", "very", "just", "because", "as", "until", "while",
    "of", "at", "by", "for", "with", "about", "against", "between",
    "through", "during", "before", "after", "above", "below", "to",
    "from", "up", "down", "in", "out", "on", "off", "over", "under",
    "again", "further", "then", "once", "here", "there", "when",
    "where", "why", "how", "what", "which", "who", "whom", "this",
    "that", "these", "those", "it", "its", "he", "she", "they",
    "them", "his", "her", "their", "our", "my", "your",
})


_ROOTS_CACHE: Optional[Dict[int, int]] = None


def _duplicate_roots() -> Dict[int, int]:
    """Map every crisis id to a representative id of its event.

    Rows linked by ``is_duplicate_of`` (directly or through a chain) describe
    the same event; they share a representative. Built once: the compiled
    rows do not change at run time (the API refuses to edit them), and rows
    that users enter have no duplicate links and map to themselves."""
    global _ROOTS_CACHE
    if _ROOTS_CACHE is None:
        _ROOTS_CACHE = _build_duplicate_roots()
    return _ROOTS_CACHE


def _build_duplicate_roots() -> Dict[int, int]:
    parent: Dict[int, int] = {}

    def find(x: int) -> int:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    for row in db.search_crises_by_date_range("0000-00-00"):
        cid = row.get("id")
        if not isinstance(cid, int):
            continue
        parent.setdefault(cid, cid)
        dup = row.get("is_duplicate_of")
        try:
            dup = int(dup) if dup is not None else None
        except (TypeError, ValueError):
            dup = None
        if dup is not None:
            parent.setdefault(dup, dup)
            a, b = find(cid), find(dup)
            if a != b:
                parent[a] = b
    return {cid: find(cid) for cid in list(parent)}


def expand_with_duplicates(ids) -> set:
    """The given crisis ids plus every row that describes the same event."""
    ids = {i for i in (ids or []) if isinstance(i, int)}
    if not ids:
        return set()
    roots = _duplicate_roots()
    wanted = {roots.get(i, i) for i in ids}
    return ids | {cid for cid, root in roots.items() if root in wanted}


def event_of(crisis_id: int) -> int:
    """Representative id of the event a crisis row describes: rows linked by
    ``is_duplicate_of`` share one, any other row is its own event."""
    return _duplicate_roots().get(crisis_id, crisis_id)


def is_curated(row: Dict[str, Any]) -> bool:
    """True for rows of the compiled database; False for scenarios that users
    entered through the interface (they have no verification status). Entered
    rows are retrieved too (config.RETRIEVE_ENTERED) and stay marked as such."""
    return bool(row.get("verification_status"))


def scenario_key(row: Dict[str, Any]) -> tuple:
    """What makes two entered rows the same scenario: name, place and date."""
    norm = lambda v: " ".join(str(v or "").lower().split())
    return norm(row.get("name")), norm(row.get("location")), norm(row.get("start_date"))[:10]


def entered_candidates(rows: List[Dict[str, Any]], query: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Entered rows that may be retrieved for ``query``: not the query itself,
    not an earlier submission of the same scenario (it would retrieve itself),
    and one row per scenario, the latest."""
    own = scenario_key(query)
    latest: Dict[tuple, Dict[str, Any]] = {}
    for row in rows:
        key = scenario_key(row)
        if key == own or row.get("id") == query.get("id"):
            continue
        if key not in latest or (row.get("id") or 0) > (latest[key].get("id") or 0):
            latest[key] = row
    return list(latest.values())


class SimilarityFinder:
    def __init__(
        self,
        years_back: int = None,
        max_results: int = None,
        exclude_ids: set = None,
        reference_date: str = None,
    ):
        # years_back = 0 means no date limit: every stored crisis is a candidate.
        # reference_date (YYYY-MM-DD) anchors the window; without it the window
        # is counted back from today, which makes the pool depend on the clock.
        self.years_back = config.DEFAULT_YEARS_BACK if years_back is None else years_back
        self.reference_date = reference_date
        self.max_results = max_results or config.MAX_SIMILAR_CRISES
        self.exclude_ids = exclude_ids or set()  # For train/test split

        # Tunable weights (sum to 1.0)
        self.w_type = 0.30
        self.w_subtype = 0.20
        self.w_location = 0.15
        self.w_severity = 0.10
        self.w_description = 0.25

        # Corpus IDF cache (lazy-loaded)
        self._idf_cache: Optional[Dict[str, float]] = None
        self._corpus_docs: Optional[List[List[str]]] = None

    def find_similar_crises(
        self, new_crisis: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Find similar historical crises with multi-factor scoring."""
        if self.years_back:
            anchor = datetime.strptime(self.reference_date, "%Y-%m-%d") if self.reference_date else datetime.now()
            date_str = (anchor - timedelta(days=self.years_back * 365)).strftime("%Y-%m-%d")
        else:
            date_str = "0000-00-00"
        historical_crises = db.search_crises_by_date_range(date_str)

        if not historical_crises:
            return []

        # Rows of the compiled database, and (below) the scenarios that users
        # entered earlier. The IDF index is built from the compiled rows only.
        entered = [c for c in historical_crises if not is_curated(c)] if config.RETRIEVE_ENTERED else []
        historical_crises = [c for c in historical_crises if is_curated(c)]

        # Rows of the same event (is_duplicate_of) are treated as one event:
        # the query's own event is skipped, excluded ids exclude their whole
        # event (train/test split), and at most one row per event is returned.
        roots = _duplicate_roots()
        excluded = expand_with_duplicates(self.exclude_ids) if self.exclude_ids else set()
        historical_crises = [c for c in historical_crises if c.get("id") not in excluded]

        # The IDF index is built once, from the compiled rows that this finder
        # may retrieve (date window and excluded ids applied), before the
        # query's own event is removed. It therefore does not depend on which
        # crisis the process happened to query first, nor on rows that users
        # entered, and the same query always gets the same scores.
        if self._idf_cache is None:
            self._build_idf_index(historical_crises)

        query_root = roots.get(new_crisis.get("id")) if isinstance(new_crisis.get("id"), int) else None
        if query_root is not None:
            historical_crises = [c for c in historical_crises if roots.get(c.get("id")) != query_root]

        for row in entered_candidates(entered, new_crisis):
            row["entered_here"] = True
            historical_crises.append(row)

        # The query's subtype is detected once, not once per candidate.
        query_subtype = detect_crisis_subtype(new_crisis)
        scored = []
        for crisis in historical_crises:
            # Don't match against itself
            if crisis.get("id") == new_crisis.get("id"):
                continue

            score, breakdown = self._calculate_similarity(new_crisis, crisis, query_subtype)
            if score > MIN_SIMILARITY_THRESHOLD:
                crisis["similarity_score"] = round(score, 3)
                crisis["similarity_breakdown"] = breakdown
                scored.append(crisis)

        scored.sort(key=lambda x: x["similarity_score"], reverse=True)
        best_per_event, seen = [], set()
        for crisis in scored:
            root = roots.get(crisis.get("id"), crisis.get("id"))
            if root in seen:
                continue
            seen.add(root)
            best_per_event.append(crisis)
        return best_per_event[: self.max_results]

    def _build_idf_index(self, crises: List[Dict[str, Any]]):
        """Build IDF index from the historical crisis corpus."""
        self._corpus_docs = []
        doc_freq: Counter = Counter()

        for crisis in crises:
            text = f"{crisis.get('name') or ''} {crisis.get('description') or ''}"
            tokens = self._tokenize(text)
            unique_tokens = set(tokens)
            self._corpus_docs.append(tokens)
            for token in unique_tokens:
                doc_freq[token] += 1

        n_docs = len(crises) if crises else 1
        self._idf_cache = {}
        for token, df in doc_freq.items():
            # Standard IDF with smoothing: log((N + 1) / (df + 1)) + 1
            self._idf_cache[token] = math.log((n_docs + 1) / (df + 1)) + 1

        logger.debug(f"Built IDF index: {len(self._idf_cache)} terms from {n_docs} documents")

    def _calculate_similarity(
        self, c1: Dict[str, Any], c2: Dict[str, Any], subtype1: Optional[str] = None
    ) -> Tuple[float, Dict[str, float]]:
        """Multi-factor similarity scoring with breakdown. ``subtype1`` is
        detect_crisis_subtype(c1) when the caller has it already."""
        breakdown = {}

        if subtype1 is None:
            subtype1 = detect_crisis_subtype(c1)
        type_score = self._type_similarity(c1, c2, subtype1)
        breakdown["type"] = round(type_score * self.w_type, 3)

        subtype_score = self._subtype_similarity(c1, c2, subtype1)
        breakdown["subtype"] = round(subtype_score * self.w_subtype, 3)

        loc_score = self._location_similarity(c1, c2)
        breakdown["location"] = round(loc_score * self.w_location, 3)

        sev_score = self._severity_similarity(c1, c2)
        breakdown["severity"] = round(sev_score * self.w_severity, 3)

        desc_score = self._description_similarity_tfidf(c1, c2)
        breakdown["description"] = round(desc_score * self.w_description, 3)

        total = sum(breakdown.values())
        return total, breakdown

    # ── Factor: Type ─────────────────────────────────────────────

    def _type_similarity(self, c1: Dict, c2: Dict, subtype1: Optional[str] = None) -> float:
        """Type labels of the two crises: 1 if equal, RELATED_TYPE_SCORE if in
        one group of _is_related_type, else 0.

        A query type that contradicts the query's detected hazard is replaced
        by the type of that hazard first. The demo form preselects "Natural
        Disaster", so an outbreak entered without changing it would otherwise
        score on type with earthquakes and droughts, and, since the outbreak
        rows of the database are typed Epidemic (DATASHEET section 8), retrieve
        them ahead of past outbreaks."""
        t1 = (c1.get("type") or "").strip().lower()
        t2 = (c2.get("type") or "").strip().lower()
        if subtype1 is not None and t1:
            if is_outbreak_subtype(subtype1) and t1 not in DISEASE_TYPES:
                t1 = "epidemic"
            elif subtype1 in NATURAL_HAZARD_SUBTYPES and t1 in DISEASE_TYPES:
                t1 = "natural disaster"
        if not t1 or not t2:
            return 0.0
        if t1 == t2:
            return 1.0
        if self._is_related_type(t1, t2):
            return RELATED_TYPE_SCORE
        return 0.0

    # ── Factor: Subtype ──────────────────────────────────────────

    def _subtype_similarity(self, c1: Dict, c2: Dict, subtype1: Optional[str] = None) -> float:
        """1.0 when both crises are the same kind of hazard, else 0.0.

        The subtype is the one the pipeline uses for its templates
        (detect_crisis_subtype: the category when there is one, otherwise
        whole-word keywords); same_hazard counts the two outbreak subtypes
        as one, and a crisis of unknown kind matches nothing. The earlier
        substring test matched "fire" in "firewood" and "outbreak" in
        "tornado outbreak", so a displacement scenario retrieved wildfires
        and tornadoes retrieved an Ebola outbreak."""
        if subtype1 is None:
            subtype1 = detect_crisis_subtype(c1)
        return 1.0 if same_hazard(subtype1, detect_crisis_subtype(c2)) else 0.0

    # ── Factor: Location ─────────────────────────────────────────

    def _location_similarity(self, c1: Dict, c2: Dict) -> float:
        loc1 = (c1.get("location") or "").strip().lower()
        loc2 = (c2.get("location") or "").strip().lower()
        if not loc1 or not loc2:
            return 0.0
        if loc1 == loc2:
            return 1.0

        # Token-based comparison (handles "Sichuan" vs "Sichuan Province, China")
        tokens1 = set(self._tokenize_location(loc1))
        tokens2 = set(self._tokenize_location(loc2))

        if not tokens1 or not tokens2:
            return 0.0

        overlap = tokens1 & tokens2
        if not overlap:
            return 0.0

        # Jaccard-like score
        jaccard = len(overlap) / len(tokens1 | tokens2)

        # Bonus for containment (one location is a sub-region of another)
        containment_bonus = 0.0
        if loc1 in loc2 or loc2 in loc1:
            containment_bonus = 0.2

        return min(jaccard + containment_bonus, 1.0)

    # ── Factor: Severity ─────────────────────────────────────────

    def _severity_similarity(self, c1: Dict, c2: Dict) -> float:
        s1 = c1.get("severity", 3)
        s2 = c2.get("severity", 3)
        # Ensure we handle arbitrary severity ranges
        try:
            s1 = float(s1)
            s2 = float(s2)
        except (TypeError, ValueError):
            return 0.5  # default if severity is malformed
        diff = abs(s1 - s2)
        return max(1.0 - diff / (MAX_SEVERITY_RANGE - 1), 0.0)

    # ── Factor: Description (Real TF-IDF) ────────────────────────

    def _description_similarity_tfidf(self, c1: Dict, c2: Dict) -> float:
        """TF-IDF cosine similarity on description + name text."""
        text1 = f"{c1.get('name') or ''} {c1.get('description') or ''}"
        text2 = f"{c2.get('name') or ''} {c2.get('description') or ''}"

        tokens1 = self._tokenize(text1)
        tokens2 = self._tokenize(text2)

        if not tokens1 or not tokens2:
            return 0.0

        tf1 = Counter(tokens1)
        tf2 = Counter(tokens2)

        # Compute TF-IDF vectors
        idf = self._idf_cache or {}
        default_idf = 1.0  # fallback for unknown terms

        all_terms = set(tf1.keys()) | set(tf2.keys())

        dot = 0.0
        mag1_sq = 0.0
        mag2_sq = 0.0

        for term in all_terms:
            w = idf.get(term, default_idf)
            tfidf1 = tf1.get(term, 0) * w
            tfidf2 = tf2.get(term, 0) * w
            dot += tfidf1 * tfidf2
            mag1_sq += tfidf1 * tfidf1
            mag2_sq += tfidf2 * tfidf2

        mag1 = math.sqrt(mag1_sq)
        mag2 = math.sqrt(mag2_sq)

        if mag1 == 0 or mag2 == 0:
            return 0.0

        return dot / (mag1 * mag2)

    # ── Helpers ──────────────────────────────────────────────────

    def _is_related_type(self, t1: str, t2: str) -> bool:
        # Normalize to lowercase for comparison
        t1_l, t2_l = t1.lower(), t2.lower()
        related_groups = [
            {"natural disaster", "earthquake", "flood", "typhoon", "landslide",
             "fire", "drought", "tsunami", "volcanic", "wildfire", "cyclone",
             "hurricane", "heatwave"},
            {"infectious disease", "epidemic", "pandemic", "disease outbreak"},
        ]
        for group in related_groups:
            if t1_l in group and t2_l in group:
                return True
        return False

    def _tokenize(self, text: str) -> List[str]:
        """Tokenize text into lowercased English words, removing stopwords."""
        if not text:
            return []
        words = re.findall(r"[a-zA-Z]{2,}", text.lower())
        return [w for w in words if w not in STOPWORDS]

    def _tokenize_location(self, loc: str) -> List[str]:
        """Tokenize a location string into meaningful parts."""
        parts = re.split(r"[,，、\s·\-/()（）]", loc)
        return [p.strip().lower() for p in parts if len(p.strip()) > 1]

    def get_type_keywords(self, crisis_type: str) -> List[str]:
        keywords_map = {
            "Natural Disaster": ["earthquake", "flood", "typhoon", "landslide", "fire", "drought", "tsunami"],
            "Infectious Disease": ["virus", "bacteria", "infection", "transmission", "isolation", "treatment", "vaccine"],
            "Epidemic": ["transmission", "outbreak", "mask", "protection", "isolation", "lockdown"],
        }
        return keywords_map.get(crisis_type, [])


# ---------------------------------------------------------------------------
# Backend selector
# ---------------------------------------------------------------------------
#
# Per an internal review (round 1): the legacy `SimilarityFinder` is now
# the *default* backend (so existing callers don't break), but a
# `BM25 + dense + RRF` hybrid is available behind the
# ``SIMILARITY_BACKEND`` env var:
#
#     SIMILARITY_BACKEND=tfidf   -> legacy (default)
#     SIMILARITY_BACKEND=hybrid  -> HybridSimilarityFinder
#
# `MIN_SIMILARITY_THRESHOLD` was 0.05; `ABSTAIN_TOP1_THRESHOLD` (in
# the hybrid backend) is 0.45 against the normalised RRF top score:
# top-1 below that returns [] so the LLM doesn't get fed
# misleading-similar neighbours.
import os as _os

_BACKEND = (_os.environ.get("SIMILARITY_BACKEND") or "tfidf").strip().lower()


def _make_finder():
    if _BACKEND == "hybrid":
        try:
            from core.retrieval_hybrid import HybridSimilarityFinder
            logger.info("SIMILARITY_BACKEND=hybrid -> HybridSimilarityFinder")
            return HybridSimilarityFinder()
        except Exception as e:
            logger.warning(
                "Hybrid backend requested but failed to load (%s); "
                "falling back to legacy TF-IDF SimilarityFinder.", e,
            )
    return SimilarityFinder()


# Global singleton
similarity_finder = _make_finder()
