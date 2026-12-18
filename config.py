"""
CrisisAdapt configuration
=========================
The demo runs without any model (every stage has a rule fallback). A model
server is optional: vLLM (default URL), Ollama, or any OpenAI-compatible backend.

For vLLM (recommended for experiments):
  export LLM_BASE_URL=http://localhost:8100/v1
  export LLM_MODEL=Qwen/Qwen2.5-7B-Instruct

For Ollama (local development):
  export LLM_BASE_URL=http://localhost:11434
  export LLM_MODEL=qwen2.5:7b

Legacy env vars (OLLAMA_BASE_URL, OLLAMA_MODEL) are still supported
for backward compatibility but LLM_* takes precedence.
"""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── LLM Configuration ───────────────────────────────────────
# Priority: LLM_* env vars > OLLAMA_* env vars > defaults
# Default points to vLLM on port 8100 (experiment setup)
LLM_BASE_URL = os.environ.get(
    "LLM_BASE_URL",
    os.environ.get("OLLAMA_BASE_URL", "http://localhost:8100/v1"),
)
LLM_MODEL = os.environ.get(
    "LLM_MODEL",
    os.environ.get("OLLAMA_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
)
LLM_TIMEOUT = int(os.environ.get(
    "LLM_TIMEOUT",
    os.environ.get("OLLAMA_TIMEOUT", "120"),
))
LLM_MAX_RETRIES = int(os.environ.get("LLM_MAX_RETRIES", "2"))
# A timed-out call is not retried and marks the server down for 30 s, so the
# remaining stages fall back to rules at once. Off by default (the evaluation
# keeps its retries); the web demo turns it on for its own requests.
LLM_FAIL_FAST = os.environ.get("LLM_FAIL_FAST", "false").strip().lower() in ("1", "true", "yes")
# Timeout per model call for requests of the web demo only (api/routes.py);
# other callers use LLM_TIMEOUT. With fail-fast on, a hung server delays a
# demo request by at most about this long (plus a 5 s reachability check).
DEMO_LLM_TIMEOUT = int(os.environ.get("CRISISADAPT_LLM_TIMEOUT", "90"))
# Output limit per call. A full ranking of about 20 aspects with actions does
# not fit in 2,048 tokens, which left most of the ranking to the rule fallback.
LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "4096"))

# Records of past crises (the `lessons` and `complaints` columns and the
# columns derived from them) were drafted with a language model and are
# unverified; many are templates repeated across events and some accuse named
# governments or agencies. They are off by default: the pipeline neither reads
# nor shows them, and the API never returns them. Set CRISISADAPT_USE_HISTORY=true
# to let the pipeline read them (for comparison with the reviewed version).
USE_HISTORY_RECORDS = os.environ.get("CRISISADAPT_USE_HISTORY", "false").strip().lower() in ("1", "true", "yes")
HISTORY_RECORD_KEYS = (
    "lessons", "complaints", "lessons_original", "complaints_original",
    "lessons_provenance", "complaints_provenance", "a_g", "a_c",
)


def without_history_records(row):
    """Copy of a crisis row without the unverified past-crisis records."""
    if not isinstance(row, dict):
        return row
    return {k: v for k, v in row.items() if k not in HISTORY_RECORD_KEYS}

# Backward-compatible aliases (deprecated, use LLM_* instead)
OLLAMA_BASE_URL = LLM_BASE_URL
OLLAMA_MODEL = LLM_MODEL
OLLAMA_TIMEOUT = LLM_TIMEOUT

# ── Database Configuration ────────────────────────────────────
# As of 2026-05, the canonical DB is `crises_caps.db` (post-CAPS schema:
# carries `a_u`, `a_t`, `a_c`, `a_g`, `caps_subtype` columns + the original
# crisis fields).  The pre-CAPS `crises.db` is no longer maintained; an
# `crises.db` symlink may still exist for back-compat with older scripts.
# CRISISADAPT_DB lets the demo run on its own copy of the database, so that
# nothing a user does in the interface can reach the copy the evaluation reads.
DATABASE_PATH = os.environ.get("CRISISADAPT_DB") or os.path.join(BASE_DIR, "data", "crises_caps.db")

# ── Knowledge Base Configuration ──────────────────────────────
KNOWLEDGE_DIR = os.path.join(BASE_DIR, "data", "knowledge")

# ── Similar Crisis Search Configuration ───────────────────────
DEFAULT_YEARS_BACK = 0    # 0 = no date limit: retrieve from every stored crisis
MAX_SIMILAR_CRISES = 5    # Return at most 5 similar crises
# Crises entered through the interface are stored beside the compiled rows and
# are retrieved as past cases for later crises (marked as entered and unchecked
# wherever they are shown). CRISISADAPT_RETRIEVE_ENTERED=false retrieves
# compiled rows only.
RETRIEVE_ENTERED = os.environ.get("CRISISADAPT_RETRIEVE_ENTERED", "true").strip().lower() in ("1", "true", "yes")

# ── Media Monitoring Configuration ────────────────────────────
MONITOR_INTERVAL = 300    # Monitoring interval (seconds), default 5 minutes
NEWS_API_KEY = os.environ.get("NEWS_API_KEY", "")

# ── Web demo ──────────────────────────────────────────────────
# Older endpoints (free-text analysis, media monitoring, knowledge base,
# experience summary, legacy aspect and supply endpoints) are not part of the
# demonstration and answer 404 unless CRISISADAPT_LEGACY_API=true.
LEGACY_API = os.environ.get("CRISISADAPT_LEGACY_API", "false").strip().lower() in ("1", "true", "yes")
MAX_REQUEST_BYTES = 64 * 1024      # larger request bodies are refused (HTTP 413)
MAX_DESCRIPTION_CHARS = 5000       # longer crisis descriptions are refused (HTTP 400)
MAX_FIELD_CHARS = 200              # name and location

# ── Server Configuration ──────────────────────────────────────
# Local only by default; set CRISISADAPT_HOST=0.0.0.0 to serve on the network.
HOST = os.environ.get("CRISISADAPT_HOST", "127.0.0.1")
PORT = 5001
# Off by default: the Werkzeug debugger allows code execution from the browser.
DEBUG = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
