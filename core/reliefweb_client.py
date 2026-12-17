"""
ReliefWeb v2 API client.
========================

Per an internal review (authoritative-source integration): the project's media-monitor module currently uses a
hard-coded mock; meanwhile OCHA's ReliefWeb publishes 800k+ situation
reports / appeals / maps as a free, fully-tagged JSON API. This
client wraps the relevant subset.

Endpoints used
--------------
- ``GET https://api.reliefweb.int/v1/reports`` — search/filter
  situation reports. Supports filtering by ``country.iso3``,
  ``disaster.glide``, ``date.original`` ranges, and free-text
  ``query`` strings.

Local cache
-----------
Every request is keyed by a sha256 of (URL + sorted-JSON-body) and
cached as a JSON file under ``data/media_cache/``. Cache TTL is
controlled by the caller via ``max_age_hours``; the default is 24h
which is appropriate for "what new sitreps appeared since yesterday"
polling but should be lowered for active-incident monitoring.

HXL theme alignment
-------------------
ReliefWeb tags reports with a ``theme`` taxonomy (~30 themes, e.g.
"Health", "Shelter and Non-Food Items", "Food and Nutrition",
"Protection and Human Rights"). ``map_theme_to_humaid()`` performs a
lossy projection onto the project's HumAID-11 categories so the rest
of the pipeline (gap detection, aspect prioritisation) can consume a
single label vocabulary.

Usage
-----
    from core.reliefweb_client import ReliefWebClient
    client = ReliefWebClient()
    reports = client.fetch_reports(iso3="HTI", glide="EQ-2010-000009-HTI")
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger(__name__)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CACHE_DIR = os.path.join(REPO_ROOT, "data", "media_cache")

RELIEFWEB_BASE = "https://api.reliefweb.int/v2"
# ReliefWeb requires an *approved* appname (per the v2 API rules) for
# rate-limit accounting. Register one at:
#     https://apidoc.reliefweb.int/parameters#appname
# Then export RELIEFWEB_APPNAME=<your-approved-name> before running
# the agent. Until that's done, the API will return 403; callers will
# see a ReliefWebError and the media monitor will fall back to mock
# data (clearly tagged ``_origin='mock'``).
APP_NAME = os.environ.get("RELIEFWEB_APPNAME", "crisisadapt-research-unregistered")

# Lossy projection from ReliefWeb's `theme` taxonomy onto the project's
# HumAID-11 humanitarian categories. Themes not listed here fall back
# to "Other relevant information".
THEME_TO_HUMAID: Dict[str, str] = {
    "Health": "Caution and advice",
    "Disease Outbreak": "Caution and advice",
    "Epidemic": "Caution and advice",
    "Coordination": "Other relevant information",
    "Logistics and Telecommunications": "Infrastructure and utility damage",
    "Shelter and Non-Food Items": "Displaced people and evacuations",
    "Camp Coordination and Camp Management": "Displaced people and evacuations",
    "Food and Nutrition": "Requests or urgent needs",
    "Water Sanitation Hygiene": "Requests or urgent needs",
    "Protection and Human Rights": "Sympathy and support",
    "Education": "Other relevant information",
    "Recovery and Reconstruction": "Rescue volunteering or donation effort",
    "Mine Action": "Caution and advice",
    "Agriculture": "Other relevant information",
    "Climate Change and Environment": "Caution and advice",
    "Contributions": "Rescue volunteering or donation effort",
    "Disaster Management": "Caution and advice",
    "Gender": "Sympathy and support",
    "HIV/Aids": "Caution and advice",
    "Humanitarian Financing": "Rescue volunteering or donation effort",
    "Peacekeeping and Peacebuilding": "Other relevant information",
    "Safety and Security": "Caution and advice",
}


def map_theme_to_humaid(theme: str) -> str:
    """Map a ReliefWeb theme onto a HumAID-11 category. Falls back
    to "Other relevant information" for unknown themes."""
    return THEME_TO_HUMAID.get(theme, "Other relevant information")


class ReliefWebError(RuntimeError):
    """Raised on API or cache failures we want callers to handle."""


class ReliefWebClient:
    def __init__(
        self,
        cache_dir: str = DEFAULT_CACHE_DIR,
        timeout: float = 15.0,
        offline: bool = False,
    ):
        self.cache_dir = cache_dir
        self.timeout = timeout
        # `offline=True` makes the client serve only from cache; if a
        # request misses, ReliefWebError is raised instead of touching
        # the network. Useful for CI and reproducibility tests.
        self.offline = offline
        os.makedirs(self.cache_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Cache helpers
    # ------------------------------------------------------------------

    def _cache_key(self, path: str, payload: Dict[str, Any]) -> str:
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        digest = hashlib.sha256(f"{path}\n{canonical}".encode("utf-8")).hexdigest()
        return digest[:32]

    def _cache_path(self, key: str) -> str:
        return os.path.join(self.cache_dir, f"{key}.json")

    def _read_cache(self, key: str, max_age_hours: float) -> Optional[Dict[str, Any]]:
        path = self._cache_path(key)
        if not os.path.exists(path):
            return None
        if max_age_hours > 0:
            age_h = (time.time() - os.path.getmtime(path)) / 3600.0
            if age_h > max_age_hours:
                return None
        try:
            with open(path, "r") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            logger.warning("Cache read failed for %s: %s", path, e)
            return None

    def _write_cache(self, key: str, body: Dict[str, Any]) -> None:
        path = self._cache_path(key)
        try:
            with open(path, "w") as f:
                json.dump(body, f, ensure_ascii=False, indent=2)
        except OSError as e:
            logger.warning("Cache write failed for %s: %s", path, e)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fetch_reports(
        self,
        iso3: Optional[str] = None,
        glide: Optional[str] = None,
        query: Optional[str] = None,
        date_from: Optional[str] = None,  # ISO yyyy-mm-dd
        date_to: Optional[str] = None,
        limit: int = 20,
        max_age_hours: float = 24.0,
    ) -> List[Dict[str, Any]]:
        """Fetch situation reports filtered by country / GLIDE / query.

        Returns a list of report dicts in ReliefWeb's native shape.
        Use ``normalize_report()`` to project each one into the
        media-monitor's expected ``{title, content, source, ...}``
        shape."""
        filters: List[Dict[str, Any]] = []
        if iso3:
            filters.append({"field": "country.iso3", "value": iso3.lower()})
        if glide:
            filters.append({"field": "disaster.glide", "value": glide})
        if date_from or date_to:
            value: Dict[str, str] = {}
            if date_from:
                value["from"] = date_from
            if date_to:
                value["to"] = date_to
            filters.append({"field": "date.original", "value": value})

        payload: Dict[str, Any] = {
            "limit": min(max(limit, 1), 100),
            "preset": "latest",
            "fields": {
                "include": [
                    "title", "body-html", "body", "url", "url_alias",
                    "date", "source.name", "source.shortname",
                    "country.name", "country.iso3",
                    "disaster.name", "disaster.glide",
                    "theme.name", "format.name", "language.name",
                ]
            },
        }
        if filters:
            payload["filter"] = (
                filters[0]
                if len(filters) == 1
                else {"operator": "AND", "conditions": filters}
            )
        if query:
            payload["query"] = {"value": query, "operator": "AND"}

        path = "/reports"
        cache_key = self._cache_key(path, payload)
        cached = self._read_cache(cache_key, max_age_hours)
        if cached is not None:
            return self._extract_data(cached)

        if self.offline:
            raise ReliefWebError(
                f"Offline mode and no cache hit for query "
                f"(iso3={iso3}, glide={glide}, query={query!r})."
            )

        url = f"{RELIEFWEB_BASE}{path}"
        try:
            resp = requests.post(
                url,
                params={"appname": APP_NAME},
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            body = resp.json()
        except requests.RequestException as e:
            raise ReliefWebError(f"ReliefWeb API call failed: {e}") from e

        self._write_cache(cache_key, body)
        return self._extract_data(body)

    @staticmethod
    def _extract_data(body: Dict[str, Any]) -> List[Dict[str, Any]]:
        """ReliefWeb wraps results in ``{data: [{fields: {...}}]}``;
        flatten so callers can read fields directly."""
        data = body.get("data", []) or []
        out: List[Dict[str, Any]] = []
        for entry in data:
            fields = dict(entry.get("fields") or {})
            fields.setdefault("id", entry.get("id"))
            fields.setdefault("href", entry.get("href"))
            out.append(fields)
        return out

    # ------------------------------------------------------------------
    # Normalisation
    # ------------------------------------------------------------------

    @staticmethod
    def normalize_report(report: Dict[str, Any]) -> Dict[str, Any]:
        """Project a raw ReliefWeb report into the {title, content,
        source, ...} shape that ``MediaMonitorAgent._analyze_media_item``
        consumes. Themes are translated to HumAID-11 categories."""
        title = report.get("title", "")
        body = report.get("body") or ""
        # ReliefWeb body fields can be quite long; truncate so the
        # downstream LLM prompt stays bounded.
        if len(body) > 1500:
            body = body[:1500].rstrip() + " …"

        # Sources arrive as a list of dicts.
        sources = report.get("source") or []
        source_name = (
            sources[0].get("shortname") or sources[0].get("name")
            if sources else "ReliefWeb"
        )

        themes = report.get("theme") or []
        humaid_categories = sorted({
            map_theme_to_humaid(t.get("name", "")) for t in themes
        })

        disasters = report.get("disaster") or []
        glide = disasters[0].get("glide") if disasters else None

        return {
            "title": title,
            "content": body,
            "source": source_name,
            "url": report.get("url") or report.get("url_alias"),
            "date": (report.get("date") or {}).get("original"),
            "themes": [t.get("name") for t in themes],
            "humaid_categories": humaid_categories,
            "glide": glide,
            "_origin": "reliefweb",
        }
