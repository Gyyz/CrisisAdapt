"""
Media Monitor Agent - Monitor media information, detect crisis spread risk

Per an internal review: the previous
implementation used hard-coded ``_get_mock_media_data``. This module
now calls OCHA ReliefWeb's v2 API by default and only falls back to
the mock when ``offline=True`` (e.g. in CI) or when the network call
errors. The ReliefWeb client is in ``core/reliefweb_client.py``.
"""
import logging
import os
import time
import threading
from typing import Dict, Any, List, Optional
from datetime import datetime

from agents.base_agent import BaseAgent
from core.crisis_db import db
from core.reliefweb_client import ReliefWebClient, ReliefWebError
import config

logger = logging.getLogger(__name__)


# --- Country → ISO3 mapping for ReliefWeb filtering ------------------
# ReliefWeb filters by ISO3 country codes; our `affected_countries`
# field is free text. The map below covers the countries that account
# for the bulk of CrisisDB-619; unknown names fall back to None and
# the client will issue an unfiltered keyword search instead.
_COUNTRY_TO_ISO3: Dict[str, str] = {
    "afghanistan": "AFG", "albania": "ALB", "algeria": "DZA",
    "argentina": "ARG", "armenia": "ARM", "australia": "AUS",
    "austria": "AUT", "bangladesh": "BGD", "belgium": "BEL",
    "bolivia": "BOL", "brazil": "BRA", "bulgaria": "BGR",
    "burma": "MMR", "myanmar": "MMR", "cambodia": "KHM",
    "cameroon": "CMR", "canada": "CAN", "chile": "CHL", "china": "CHN",
    "colombia": "COL", "congo": "COD", "costa rica": "CRI",
    "croatia": "HRV", "cuba": "CUB", "czech republic": "CZE",
    "ecuador": "ECU", "egypt": "EGY", "el salvador": "SLV",
    "england": "GBR", "ethiopia": "ETH", "fiji": "FJI", "france": "FRA",
    "germany": "DEU", "ghana": "GHA", "greece": "GRC", "guatemala": "GTM",
    "guinea": "GIN", "haiti": "HTI", "honduras": "HND",
    "hong kong": "HKG", "hungary": "HUN", "iceland": "ISL",
    "india": "IND", "indonesia": "IDN", "iran": "IRN", "iraq": "IRQ",
    "ireland": "IRL", "israel": "ISR", "italy": "ITA", "japan": "JPN",
    "jordan": "JOR", "kazakhstan": "KAZ", "kenya": "KEN", "korea": "KOR",
    "laos": "LAO", "lebanon": "LBN", "liberia": "LBR", "libya": "LBY",
    "madagascar": "MDG", "malawi": "MWI", "malaysia": "MYS", "mali": "MLI",
    "mexico": "MEX", "morocco": "MAR", "mozambique": "MOZ",
    "nepal": "NPL", "netherlands": "NLD", "new zealand": "NZL",
    "nicaragua": "NIC", "niger": "NER", "nigeria": "NGA",
    "north korea": "PRK", "norway": "NOR", "pakistan": "PAK",
    "panama": "PAN", "papua new guinea": "PNG", "peru": "PER",
    "philippines": "PHL", "poland": "POL", "portugal": "PRT",
    "puerto rico": "PRI", "russia": "RUS", "rwanda": "RWA",
    "saudi arabia": "SAU", "senegal": "SEN", "sierra leone": "SLE",
    "somalia": "SOM", "south africa": "ZAF", "south korea": "KOR",
    "south sudan": "SSD", "spain": "ESP", "sri lanka": "LKA",
    "sudan": "SDN", "sweden": "SWE", "switzerland": "CHE",
    "syria": "SYR", "taiwan": "TWN", "tanzania": "TZA",
    "thailand": "THA", "tonga": "TON", "tunisia": "TUN",
    "turkey": "TUR", "uganda": "UGA", "ukraine": "UKR",
    "united kingdom": "GBR", "united states": "USA", "usa": "USA",
    "venezuela": "VEN", "vietnam": "VNM", "yemen": "YEM",
    "zambia": "ZMB", "zimbabwe": "ZWE", "east pakistan": "BGD",
}


def _resolve_iso3(crisis: Dict[str, Any]) -> Optional[str]:
    """Best-effort ISO3 extraction from a crisis row's
    ``affected_countries`` / ``location`` free text."""
    candidates: List[str] = []
    for field in ("affected_countries", "location"):
        v = crisis.get(field)
        if not v:
            continue
        # Field may hold a JSON list-as-string or plain text.
        s = str(v).lower().replace("[", "").replace("]", "").replace('"', "")
        for token in s.replace(";", ",").split(","):
            token = token.strip()
            if token:
                candidates.append(token)
    for tok in candidates:
        if tok in _COUNTRY_TO_ISO3:
            return _COUNTRY_TO_ISO3[tok]
    return None


class MediaMonitorAgent(BaseAgent):
    def __init__(self):
        system_prompt = """You are a media monitoring and risk analysis expert. Your responsibilities are:
1. Analyze risk factors in media information that could lead to crisis escalation
2. Identify potential crisis escalation signals
3. Evaluate risk level and provide recommendations

Please respond in JSON format with the following fields:
- risk_level: Risk level (1-5)
- risks: List of risk factors
- recommendations: List of recommended measures
- should_alert: Whether to issue alert (true/false)"""
        super().__init__("Media Monitoring Expert", system_prompt)

        self.monitoring = False
        self.monitor_thread = None
        self.active_monitors = {}
        # `RELIEFWEB_OFFLINE=1` forces cache-only reads (handy in CI).
        offline = os.environ.get("RELIEFWEB_OFFLINE", "").lower() in {"1", "true", "yes"}
        self.reliefweb = ReliefWebClient(offline=offline)
        self._offline = offline

    def start_monitoring(self, crisis_id: int, keywords: List[str] = None) -> bool:
        """
        Start monitoring media information for specified crisis

        Args:
            crisis_id: Crisis ID
            keywords: Monitoring keywords

        Returns:
            Whether successfully started
        """
        if self.monitoring:
            return False

        crisis = db.get_crisis(crisis_id)
        if not crisis:
            return False

        self.monitoring = True
        self.active_monitors[crisis_id] = {
            'keywords': keywords or self._extract_keywords(crisis),
            'start_time': datetime.now()
        }

        self.monitor_thread = threading.Thread(target=self._monitor_loop, args=(crisis_id,))
        self.monitor_thread.daemon = True
        self.monitor_thread.start()

        return True

    def stop_monitoring(self, crisis_id: int = None) -> bool:
        """
        Stop monitoring

        Args:
            crisis_id: Crisis ID, if None stop all monitoring

        Returns:
            Whether successfully stopped
        """
        if crisis_id:
            if crisis_id in self.active_monitors:
                del self.active_monitors[crisis_id]
            if not self.active_monitors:
                self.monitoring = False
        else:
            self.monitoring = False
            self.active_monitors.clear()

        return True

    def _monitor_loop(self, crisis_id: int):
        """Monitoring loop"""
        while self.monitoring and crisis_id in self.active_monitors:
            try:
                self._check_media(crisis_id)
                time.sleep(config.MONITOR_INTERVAL)
            except Exception as e:
                print(f"Monitoring error: {e}")
                break

    def _check_media(self, crisis_id: int):
        """Check media information.

        Calls the real ReliefWeb API (cached, with offline fallback to
        the legacy mock for tests/CI). The previous implementation
        always used the mock."""
        crisis = db.get_crisis(crisis_id)
        if not crisis:
            return

        keywords = self.active_monitors.get(crisis_id, {}).get('keywords', [])
        media_data = self._fetch_media(crisis, keywords)

        for media_item in media_data:
            analysis = self._analyze_media_item(media_item, crisis)

            if analysis.get('should_alert'):
                alert_content = (
                    f"Risk signal: {analysis.get('risks', [])}\n"
                    f"Recommendation: {analysis.get('recommendations', [])}\n"
                    f"Source: {media_item.get('source')}"
                )
                if media_item.get("url"):
                    alert_content += f"\nURL: {media_item['url']}"
                db.add_alert(
                    crisis_id=crisis_id,
                    alert_type='media_risk',
                    content=alert_content,
                    severity=analysis.get('risk_level', 3)
                )

    def _fetch_media(
        self, crisis: Dict[str, Any], keywords: List[str]
    ) -> List[Dict[str, Any]]:
        """Fetch media reports — ReliefWeb first, mock as last-resort.

        Strategy:
        1. If the crisis row has a GLIDE number, query ReliefWeb by
           ``disaster.glide`` (most precise filter).
        2. Otherwise resolve ISO3 from country/location and use that.
        3. If neither GLIDE nor ISO3 resolves, fall back to a free-text
           query on the crisis name.
        4. Any ReliefWebError or empty result → mock fallback so the
           rest of the pipeline keeps moving (the mock is clearly
           tagged as such in `_origin`)."""
        glide = crisis.get("glide_number")
        iso3 = _resolve_iso3(crisis)
        query = crisis.get("name") if not (glide or iso3) else None

        try:
            reports = self.reliefweb.fetch_reports(
                iso3=iso3, glide=glide, query=query, limit=10
            )
        except ReliefWebError as e:
            logger.info(
                "ReliefWeb unavailable (%s); falling back to mock for crisis %s",
                e, crisis.get("id"),
            )
            return self._get_mock_media_data(crisis, keywords)

        normalised = [self.reliefweb.normalize_report(r) for r in reports]
        if not normalised:
            logger.info(
                "ReliefWeb returned 0 reports for crisis %s "
                "(glide=%s iso3=%s query=%s); falling back to mock",
                crisis.get("id"), glide, iso3, query,
            )
            return self._get_mock_media_data(crisis, keywords)
        return normalised

    def _get_mock_media_data(self, crisis: Dict[str, Any],
                              keywords: List[str]) -> List[Dict[str, Any]]:
        """
        Last-resort offline fallback. Used only when the ReliefWeb API
        is unreachable, returns no results, or the agent was started
        with ``RELIEFWEB_OFFLINE=1``. Each item is tagged with
        ``_origin='mock'`` so downstream code (and any audit tooling)
        can distinguish synthetic from real signals.
        """
        crisis_type = crisis.get('type', '')

        mock_data: List[Dict[str, Any]] = []

        if 'Infectious' in crisis_type or 'Epidemic' in crisis_type:
            mock_data.extend([
                {
                    'title': 'New confirmed cases reported in some area',
                    'content': 'Confirmed case numbers showing upward trend',
                    'source': 'News Channel',
                    '_origin': 'mock',
                },
                {
                    'title': 'Medical resources tight',
                    'content': 'Hospital beds insufficient in some areas',
                    'source': 'Medical Report',
                    '_origin': 'mock',
                }
            ])
        elif 'Natural Disaster' in crisis_type:
            mock_data.extend([
                {
                    'title': 'Weather forecast update',
                    'content': 'Heavy rainfall expected in next 24 hours',
                    'source': 'Meteorological Bureau',
                    '_origin': 'mock',
                },
                {
                    'title': 'Traffic disruption',
                    'content': 'Multiple roads interrupted due to disaster',
                    'source': 'Traffic Radio',
                    '_origin': 'mock',
                }
            ])

        return mock_data

    def _analyze_media_item(self, media_item: Dict[str, Any],
                            crisis: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze single media item"""
        prompt = f"""Please analyze the impact of the following media information on the crisis:

Crisis Information:
Type: {crisis.get('type')}
Location: {crisis.get('location')}
Severity: {crisis.get('severity')}/5

Media Information:
Title: {media_item.get('title')}
Content: {media_item.get('content')}
Source: {media_item.get('source')}

Please analyze whether this will cause crisis escalation or upgrade, and provide risk assessment."""

        result = self.invoke_json(prompt)

        if 'raw_response' in result:
            return self._fallback_analysis(media_item, crisis)

        return result

    def _fallback_analysis(self, media_item: Dict[str, Any],
                           crisis: Dict[str, Any]) -> Dict[str, Any]:
        """Fallback analysis"""
        risk_keywords = ['tight', 'insufficient', 'rising', 'disruption', 'shortage', 'rush buying']
        content = media_item.get('title', '') + ' ' + media_item.get('content', '')

        has_risk = any(kw in content for kw in risk_keywords)

        return {
            'risk_level': 4 if has_risk else 2,
            'risks': ['Possible risk signal'] if has_risk else [],
            'recommendations': ['Continue monitoring'] if has_risk else ['Keep observing'],
            'should_alert': has_risk
        }

    def _extract_keywords(self, crisis: Dict[str, Any]) -> List[str]:
        """Extract keywords from crisis information"""
        keywords = [crisis.get('type', ''), crisis.get('location', '')]

        crisis_type = crisis.get('type', '')
        if 'Earthquake' in crisis_type:
            keywords.extend(['aftershock', 'building', 'rescue'])
        elif 'Flood' in crisis_type:
            keywords.extend(['water level', 'dike', 'evacuation'])
        elif 'Infectious' in crisis_type or 'Epidemic' in crisis_type:
            keywords.extend(['confirmed', 'isolation', 'mask'])

        return [k for k in keywords if k]

    def get_alerts(self, crisis_id: int = None) -> List[Dict[str, Any]]:
        """Get alerts list"""
        return db.get_alerts(crisis_id)

    def check_now(self, crisis_id: int) -> Dict[str, Any]:
        """
        Check media information now (do not start continuous monitoring)

        Args:
            crisis_id: Crisis ID

        Returns:
            Check result
        """
        crisis = db.get_crisis(crisis_id)
        if not crisis:
            return {'error': 'Crisis does not exist'}

        keywords = self._extract_keywords(crisis)
        media_data = self._fetch_media(crisis, keywords)

        all_risks = []
        risk_level = 1
        sources_used = sorted({m.get('_origin', 'unknown') for m in media_data})

        for media_item in media_data:
            analysis = self._analyze_media_item(media_item, crisis)
            if analysis.get('should_alert'):
                all_risks.extend(analysis.get('risks', []))
                risk_level = max(risk_level, analysis.get('risk_level', 1))

        return {
            'crisis_id': crisis_id,
            'checked_at': datetime.now().isoformat(),
            'risk_level': risk_level,
            'risks': list(set(all_risks)),
            'should_alert': risk_level >= 3,
            'media_origins': sources_used,
            'reports_seen': len(media_data),
        }


# Global media monitoring Agent instance
media_monitor = MediaMonitorAgent()
