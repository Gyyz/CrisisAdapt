"""
BM25 + dense hybrid retrieval for CrisisDB.
===========================================

Per an internal review (round 1):

* Pure TF-IDF over short crisis descriptions suffers from massive
  vocabulary mismatch ("quake" / "seismic event" / "tremor"). A
  dense channel using a small sentence-transformer (BAAI/bge-small-en-v1.5
  ≈ 90 MB) closes most of that gap with negligible cost on a 619-row
  corpus.
* Top-1 < 0.45 should *abstain* — returning a low-quality neighbour
  to the LLM is worse than returning none at all (internal review;
  ablation evidence: -Similarity → +1.9% F1).
* RELATED_TYPE_SCORE = 0.5 over a flat "all natural disasters are
  related" set is too loose. Restrict to physical-mechanism families
  (geophysical / hydrological / meteorological / climatological /
  biological) and lower the score to 0.25.

This module provides ``HybridSimilarityFinder``, a drop-in
replacement for ``SimilarityFinder`` that uses RRF (Reciprocal Rank
Fusion, k=60) over a sparse and a dense channel. It degrades
gracefully:

* If ``rank_bm25`` is missing → falls back to the project's existing
  TF-IDF as the sparse channel.
* If ``sentence-transformers`` is missing or the dense model can't be
  loaded → operates in sparse-only mode (still better than the
  legacy because of the tighter type-family rules + abstain).

The active backend is controlled by:

    SIMILARITY_BACKEND = "tfidf"   (default — legacy behaviour)
                       | "hybrid"  (BM25 + dense + RRF)
"""

from __future__ import annotations

import logging
import math
import os
import pickle
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMBED_CACHE_DIR = os.path.join(REPO_ROOT, "data", "embeddings")
DENSE_MODEL_NAME = "BAAI/bge-small-en-v1.5"

# Tighter families (internal review): only events sharing a physical
# mechanism are "related". Categories not listed are treated as
# unrelated (score = 0.0).
TYPE_FAMILIES: Dict[str, str] = {
    # Geophysical
    "earthquake": "geophysical",
    "tsunami": "geophysical",
    "volcanic eruption": "geophysical",
    "mudslide": "geophysical",
    "dam failure": "geophysical",   # structural, but kindred root cause
    # Hydrological
    "flood": "hydrological",
    # Meteorological
    "hurricane": "meteorological",
    "typhoon": "meteorological",
    "cyclone": "meteorological",
    "severe storm": "meteorological",
    # Climatological
    "drought": "climatological",
    "heatwave": "climatological",
    "wildfire": "climatological",   # often climate-driven; also meteorological
    "famine": "climatological",     # often drought-induced
    # Biological
    "epidemic": "biological",
    "pandemic": "biological",
    # Industrial
    "industrial accident": "industrial",
}

RELATED_FAMILY_SCORE = 0.25  # was 0.5
ABSTAIN_TOP1_THRESHOLD = 0.45  # below this → return empty list
RRF_K = 60                      # standard reciprocal-rank-fusion constant


def family_of(category: Optional[str]) -> Optional[str]:
    if not category:
        return None
    return TYPE_FAMILIES.get(category.strip().lower())


# ---------------------------------------------------------------------------
# Optional dependencies — degrade gracefully when missing
# ---------------------------------------------------------------------------

try:  # noqa: SIM105
    from rank_bm25 import BM25Okapi  # type: ignore
    HAVE_BM25 = True
except ImportError:
    HAVE_BM25 = False
    logger.info(
        "rank_bm25 not installed; hybrid backend will fall back to "
        "TF-IDF for the sparse channel. `pip install rank_bm25` for "
        "the proper BM25 implementation."
    )

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
    HAVE_SBERT = True
except ImportError:
    HAVE_SBERT = False
    logger.info(
        "sentence-transformers not installed; hybrid backend will "
        "operate in sparse-only mode. `pip install sentence-transformers` "
        "for dense retrieval."
    )

try:
    import numpy as np  # type: ignore
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False
    if HAVE_SBERT:
        logger.warning(
            "sentence-transformers is installed but numpy is missing; "
            "dense channel disabled."
        )
        HAVE_SBERT = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _doc_text(crisis: Dict[str, Any]) -> str:
    """Project a crisis row into a single concatenated text used by
    both channels. We keep this short — TF-IDF/BM25 are noisy on long
    docs and sentence-transformer truncation kicks in around 512
    tokens anyway."""
    parts = [
        crisis.get("name") or "",
        crisis.get("crisis_category") or "",
        crisis.get("description") or "",
    ]
    return " ".join(p for p in parts if p)


def _tokenize_simple(text: str) -> List[str]:
    """Lowercase word tokens. BM25Okapi expects pre-tokenised input."""
    import re
    return [t for t in re.findall(r"[a-zA-Z]{2,}", text.lower())]


# ---------------------------------------------------------------------------
# Channels
# ---------------------------------------------------------------------------

class SparseChannel:
    """BM25 if available, otherwise TF-IDF (using the existing
    `SimilarityFinder._description_similarity_tfidf` style scoring
    for parity with the legacy backend)."""

    def __init__(self, docs: List[List[str]]):
        self.docs = docs
        if HAVE_BM25:
            # k1=0.9, b=0.4 are typical short-text tuning per the BM25
            # literature on short queries.
            self.bm25 = BM25Okapi(docs, k1=0.9, b=0.4)
            self.kind = "bm25"
        else:
            self.bm25 = None
            self.kind = "tfidf"
            self._build_tfidf()

    def _build_tfidf(self) -> None:
        from collections import Counter
        df: Counter = Counter()
        for d in self.docs:
            for t in set(d):
                df[t] += 1
        n = max(len(self.docs), 1)
        self.idf = {t: math.log((n + 1) / (v + 1)) + 1 for t, v in df.items()}

    def score_query(self, query_tokens: List[str]) -> List[float]:
        if self.kind == "bm25":
            return list(self.bm25.get_scores(query_tokens))
        # TF-IDF cosine, same shape as legacy
        from collections import Counter
        scores: List[float] = []
        q_tf = Counter(query_tokens)
        q_vec = {t: q_tf[t] * self.idf.get(t, 1.0) for t in q_tf}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
        for d in self.docs:
            d_tf = Counter(d)
            d_vec = {t: d_tf[t] * self.idf.get(t, 1.0) for t in d_tf}
            d_norm = math.sqrt(sum(v * v for v in d_vec.values())) or 1.0
            dot = sum(q_vec.get(t, 0) * d_vec.get(t, 0)
                      for t in set(q_vec) & set(d_vec))
            scores.append(dot / (q_norm * d_norm))
        return scores


class DenseChannel:
    """Lightweight wrapper over a sentence-transformer model with an
    on-disk embedding cache keyed by (model name + corpus content
    hash)."""

    def __init__(self, model_name: str = DENSE_MODEL_NAME):
        self.model_name = model_name
        self.model = None
        self.embeddings = None  # type: ignore[assignment]
        self.usable = HAVE_SBERT and HAVE_NUMPY

    def _cache_path(self, corpus_hash: str) -> str:
        os.makedirs(EMBED_CACHE_DIR, exist_ok=True)
        safe = self.model_name.replace("/", "__")
        return os.path.join(
            EMBED_CACHE_DIR, f"{safe}__{corpus_hash}.pkl"
        )

    @staticmethod
    def _hash_corpus(texts: List[str]) -> str:
        import hashlib
        h = hashlib.sha256()
        for t in texts:
            h.update(t.encode("utf-8"))
            h.update(b"\0")
        return h.hexdigest()[:16]

    def fit(self, texts: List[str]) -> None:
        if not self.usable:
            return
        corpus_hash = self._hash_corpus(texts)
        path = self._cache_path(corpus_hash)
        if os.path.exists(path):
            with open(path, "rb") as f:
                self.embeddings = pickle.load(f)
            logger.info("Loaded dense embeddings from cache: %s", path)
            return
        logger.info("Encoding %d docs with %s", len(texts), self.model_name)
        try:
            self.model = SentenceTransformer(self.model_name)
        except Exception as e:
            logger.warning("Failed to load %s: %s", self.model_name, e)
            self.usable = False
            return
        embs = self.model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )
        self.embeddings = embs
        try:
            with open(path, "wb") as f:
                pickle.dump(embs, f)
        except OSError as e:
            logger.warning("Failed to write embedding cache: %s", e)

    def score_query(self, query: str) -> List[float]:
        if not self.usable or self.embeddings is None:
            return []
        if self.model is None:
            self.model = SentenceTransformer(self.model_name)
        q = self.model.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        )[0]
        # Normalised vectors → dot product == cosine similarity.
        return list(map(float, self.embeddings @ q))


# ---------------------------------------------------------------------------
# RRF
# ---------------------------------------------------------------------------

def reciprocal_rank_fusion(
    scores_per_channel: List[List[float]], k: int = RRF_K
) -> List[float]:
    """Return per-document RRF score given multiple channel score
    lists of equal length. Higher source-channel score → higher
    rank."""
    n = len(scores_per_channel[0])
    out = [0.0] * n
    for scores in scores_per_channel:
        # Rank documents in descending order of score.
        order = sorted(range(n), key=lambda i: scores[i], reverse=True)
        for rank, doc_idx in enumerate(order, start=1):
            out[doc_idx] += 1.0 / (k + rank)
    return out


# ---------------------------------------------------------------------------
# Hybrid finder
# ---------------------------------------------------------------------------

class HybridSimilarityFinder:
    """Drop-in for the legacy ``SimilarityFinder``: same constructor
    signature; same ``find_similar_crises`` semantics; per-row scores
    are RRF-fused."""

    def __init__(
        self,
        years_back: Optional[int] = None,
        max_results: Optional[int] = None,
        exclude_ids: Optional[set] = None,
        abstain_threshold: float = ABSTAIN_TOP1_THRESHOLD,
    ):
        import config
        from core.crisis_db import db
        self._db = db
        self.years_back = years_back or config.DEFAULT_YEARS_BACK
        self.max_results = max_results or config.MAX_SIMILAR_CRISES
        self.exclude_ids = exclude_ids or set()
        self.abstain_threshold = abstain_threshold
        # Channels are lazy-built on first call.
        self._sparse: Optional[SparseChannel] = None
        self._dense: Optional[DenseChannel] = None
        self._corpus: List[Dict[str, Any]] = []

    def _build_channels(self, crises: List[Dict[str, Any]]) -> None:
        texts = [_doc_text(c) for c in crises]
        tokens = [_tokenize_simple(t) for t in texts]
        self._sparse = SparseChannel(tokens)
        self._dense = DenseChannel()
        self._dense.fit(texts)
        self._corpus = crises
        logger.info(
            "Built hybrid retrieval index: sparse=%s dense=%s n=%d",
            self._sparse.kind, "bge-small" if self._dense.usable else "off",
            len(crises),
        )

    def find_similar_crises(
        self, new_crisis: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        from datetime import datetime, timedelta
        start = datetime.now() - timedelta(days=self.years_back * 365)
        candidates = self._db.search_crises_by_date_range(
            start.strftime("%Y-%m-%d")
        )
        if not candidates:
            return []
        if self.exclude_ids:
            candidates = [c for c in candidates if c.get("id") not in self.exclude_ids]
        candidates = [c for c in candidates if c.get("id") != new_crisis.get("id")]
        if not candidates:
            return []

        if self._sparse is None or len(candidates) != len(self._corpus):
            # Rebuild whenever the candidate set size changes (e.g. a
            # new exclude_ids or a freshly-loaded DB).
            self._build_channels(candidates)

        query_text = _doc_text(new_crisis)
        sparse_scores = self._sparse.score_query(_tokenize_simple(query_text)) \
            if self._sparse else [0.0] * len(candidates)

        channels = [sparse_scores]
        if self._dense and self._dense.usable:
            dense_scores = self._dense.score_query(query_text)
            channels.append(dense_scores)

        rrf_scores = reciprocal_rank_fusion(channels)

        # Multiplicative type-family bonus: only events in the same
        # category get full credit; same-family different-category get
        # the relaxed RELATED_FAMILY_SCORE; otherwise we down-weight
        # the candidate to ~0.25 of its base score so cross-mechanism
        # neighbours don't pollute the top-K.
        base_cat = (new_crisis.get("crisis_category") or "").strip().lower()
        base_fam = family_of(base_cat)
        scored: List[Tuple[float, Dict[str, Any], Dict[str, float]]] = []
        for c, s in zip(candidates, rrf_scores):
            cand_cat = (c.get("crisis_category") or "").strip().lower()
            cand_fam = family_of(cand_cat)
            if base_cat and cand_cat and base_cat == cand_cat:
                family_mult = 1.0
                rel = "same_category"
            elif base_fam and cand_fam and base_fam == cand_fam:
                family_mult = RELATED_FAMILY_SCORE / 0.5  # 0.5
                rel = "same_family"
            else:
                family_mult = RELATED_FAMILY_SCORE         # 0.25
                rel = "cross_family"
            scored.append((
                s * family_mult,
                c,
                {"rrf": round(s, 4), "family_mult": family_mult, "relation": rel},
            ))

        scored.sort(key=lambda triple: triple[0], reverse=True)

        if not scored:
            return []
        # Normalise the top score to [0, 1] for an interpretable
        # abstain comparison. RRF sits in (0, 2/(K+1)] for two
        # channels so the floor of 0.45 doesn't translate directly;
        # abstain on relative top-1 score < ABSTAIN × max(score) instead.
        top_raw = scored[0][0]
        max_possible = sum(1.0 / (RRF_K + 1) for _ in channels)
        top_norm = top_raw / max_possible if max_possible else 0.0
        if top_norm < self.abstain_threshold:
            logger.info(
                "Hybrid retrieval ABSTAINED: top1 normalised score "
                "%.3f < threshold %.3f", top_norm, self.abstain_threshold
            )
            return []

        out: List[Dict[str, Any]] = []
        for raw_score, crisis, breakdown in scored[: self.max_results]:
            crisis = dict(crisis)
            crisis["similarity_score"] = round(raw_score, 4)
            crisis["similarity_breakdown"] = breakdown
            out.append(crisis)
        return out
