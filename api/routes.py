"""
API routes of the CrisisAdapt demo.

Part of the demonstration: GET/POST /api/crises, GET/PUT/DELETE
/api/crises/<id>, POST /api/aspects/intelligent and GET /api/health. The
older endpoints (free-text analysis, media monitoring, knowledge base,
experience summary, legacy aspect and supply endpoints) answer 404 unless
config.LEGACY_API is on.
"""
from flask import Blueprint, request, jsonify, abort
from datetime import datetime
import time
from core.crisis_db import db
from core.similarity import similarity_finder, is_curated
import config
from core.aspects import aspects_def
from core.llm_client import llm_client, call_options
from agents.crisis_analyzer import crisis_analyzer
from agents.aspect_adapter import aspect_adapter, normalise_crisis_info, records_for_pipeline
from agents.media_monitor import media_monitor
from agents.summarizer import summarizer
from api.display import drop_placeholders, display_view
import json
import logging

logger = logging.getLogger(__name__)

api_bp = Blueprint('api', __name__, url_prefix='/api')

# Endpoints that are not part of the demonstration (see config.LEGACY_API).
LEGACY_ENDPOINTS = {
    'api.analyze_crisis', 'api.get_analysis', 'api.aspects_visualization', 'api.get_aspects_definition',
    'api.predict_aspects', 'api.get_supplies_suggestions', 'api.start_monitor', 'api.stop_monitor',
    'api.check_now', 'api.get_alerts', 'api.summarize_crisis', 'api.get_knowledge',
}


@api_bp.before_request
def _legacy_off():
    if request.endpoint in LEGACY_ENDPOINTS and not config.LEGACY_API:
        abort(404, description='This endpoint is not part of the demonstration (set CRISISADAPT_LEGACY_API=true to enable it).')


# ── Input of the demo form ─────────────────────────────────────────────
FORM_TYPES = ('Natural Disaster', 'Infectious Disease', 'Epidemic', 'Industrial Disaster')
FORM_SUBTYPES = ('Earthquake', 'Flood', 'Hurricane', 'Typhoon', 'Cyclone', 'Severe Storm', 'Wildfire',
                 'Volcanic Eruption', 'Tsunami', 'Drought', 'Heatwave', 'Famine', 'Mudslide', 'Dam Failure',
                 'Industrial Accident', 'Epidemic', 'Pandemic')
CRISIS_FIELDS = ('name', 'type', 'crisis_category', 'start_date', 'location', 'severity', 'description')


class InvalidInput(ValueError):
    pass


def _valid_date(value: str) -> bool:
    try:
        datetime.strptime(value, '%Y-%m-%d')
        return True
    except ValueError:
        return False


def _crisis_fields(data: dict, stored: bool) -> dict:
    """The crisis fields of a request, checked. Other keys (status, end_date,
    cached results, ...) are ignored: the server sets them. ``stored`` is for
    a crisis that is saved (POST /api/crises): name, type and date are then
    required and type and subtype must be those of the form."""
    out = {k: data[k] for k in CRISIS_FIELDS if k in data and data[k] is not None}
    for key in ('name', 'type', 'crisis_category', 'start_date', 'location', 'description'):
        if key in out and not isinstance(out[key], str):
            raise InvalidInput(f'Field {key} must be text.')
        if key in out:
            out[key] = out[key].strip()
    for key in ('name', 'location'):
        if len(out.get(key, '')) > config.MAX_FIELD_CHARS:
            raise InvalidInput(f'Field {key} is longer than {config.MAX_FIELD_CHARS} characters.')
    if len(out.get('description', '')) > config.MAX_DESCRIPTION_CHARS:
        raise InvalidInput(f'The description is longer than {config.MAX_DESCRIPTION_CHARS} characters.')
    if out.get('start_date') and not _valid_date(out['start_date']):
        raise InvalidInput('start_date must be a date written YYYY-MM-DD.')
    if 'severity' in out:
        sev = out['severity']
        try:
            if isinstance(sev, bool) or float(sev) != int(float(sev)) or not 1 <= int(float(sev)) <= 5:
                raise ValueError
            out['severity'] = int(float(sev))
        except (TypeError, ValueError):
            raise InvalidInput('severity must be a whole number from 1 to 5.')
    if stored:
        for key in ('name', 'type', 'start_date'):
            if not out.get(key):
                raise InvalidInput(f'Missing required field: {key}')
        if out['type'] not in FORM_TYPES:
            raise InvalidInput(f'type must be one of: {", ".join(FORM_TYPES)}.')
        if out.get('crisis_category') and out['crisis_category'] not in FORM_SUBTYPES:
            raise InvalidInput('crisis_category must be empty or one of the subtypes of the form.')
    return out


# ── Model reachability ─────────────────────────────────────────────────
_HEALTH_CACHE = {'at': 0.0, 'reachable': None}
HEALTH_CACHE_SECONDS = 30


def model_reachable(max_age: float = 0) -> bool:
    """Whether the model server answers (GET /models, 5 s timeout). A failed
    check marks the server down for 30 s, so no stage waits for it."""
    now = time.time()
    if max_age and _HEALTH_CACHE['reachable'] is not None and now - _HEALTH_CACHE['at'] < max_age:
        return _HEALTH_CACHE['reachable']
    ok = bool(llm_client.is_available())
    _HEALTH_CACHE.update(at=now, reachable=ok)
    return ok


def _public(x):
    """Crisis rows as the API returns them: never with the unverified,
    model-drafted records of past crises (config.HISTORY_RECORD_KEYS)."""
    if isinstance(x, list):
        return [_public(i) for i in x]
    row = config.without_history_records(x)
    if isinstance(row, dict) and is_curated(row):
        # Outputs of an earlier pipeline version cached in compiled rows.
        for key in _STALE_OUTPUT_KEYS:
            row.pop(key, None)
    return row


_STALE_OUTPUT_KEYS = ('adaptation_result', 'predicted_aspects', 'matched_aspects', 'analysis_result')


def _for_pipeline(crisis, crises):
    """Crises retrieved for ``crisis`` as the pipeline may read them: records of
    past crises only when config.USE_HISTORY_RECORDS is on, and then only for
    related crises (agents.aspect_adapter.records_for_pipeline)."""
    return records_for_pipeline(crisis, crises) if config.USE_HISTORY_RECORDS else _public(crises)


def _read_only(crisis):
    """Rows of the compiled database cannot be changed through the demo."""
    if crisis and is_curated(crisis):
        return jsonify({'error': 'Records of the compiled database are read-only in this demonstration; only scenarios you entered can be changed.'}), 403
    return None


def _body() -> dict:
    """The request's JSON object; an empty dict for a missing, malformed or non-object body.
    A body larger than config.MAX_REQUEST_BYTES is refused (HTTP 413)."""
    if (request.content_length or 0) > config.MAX_REQUEST_BYTES:
        abort(413, description=f'The request is larger than {config.MAX_REQUEST_BYTES // 1024} KB.')
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


def _crisis_id(data: dict):
    """A positive integer crisis id from the request, or None."""
    value = data.get('crisis_id')
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value > 0:
        return value
    if isinstance(value, str) and value.strip().isdigit() and int(value) > 0:
        return int(value)
    return None


@api_bp.errorhandler(Exception)
def _json_error(exc):
    """Errors reach the browser as JSON the page can show, not as an HTML error page."""
    from werkzeug.exceptions import HTTPException
    if isinstance(exc, HTTPException):
        return jsonify({'error': exc.description}), exc.code
    logger.exception("Unhandled error in %s", request.path)
    return jsonify({'error': 'The server could not process this request.'}), 500


# ═══════════════════════════════════════════════════════
# Crisis CRUD
# ═══════════════════════════════════════════════════════

@api_bp.route('/crises', methods=['GET'])
def get_crises():
    """Get list of crises"""
    status = request.args.get('status')
    crisis_type = request.args.get('type')

    crises = db.get_all_crises(status=status, crisis_type=crisis_type)

    for crisis in crises:
        if crisis.get('prepared_items'):
            try:
                crisis['prepared_items'] = json.loads(crisis['prepared_items'])
            except:
                pass

    return jsonify({'crises': _public(crises)})


@api_bp.route('/crises', methods=['POST'])
def create_crisis():
    """Create a new crisis"""
    try:
        fields = _crisis_fields(_body(), stored=True)
    except InvalidInput as e:
        return jsonify({'error': str(e)}), 400
    data = normalise_crisis_info(fields)
    data['status'] = 'active'  # set by the server, never by the client

    crisis_id = db.create_crisis(data)

    return jsonify({'id': crisis_id, 'message': 'Crisis created successfully'}), 201


@api_bp.route('/crises/reset', methods=['POST'])
def reset_crises():
    """Delete every crisis entered through the demo, so that only the
    compiled database remains. Compiled rows are never touched."""
    deleted = db.delete_entered_crises()
    return jsonify({'deleted': deleted, 'remaining': len(db.get_all_crises())})


@api_bp.route('/crises/<int:crisis_id>', methods=['GET'])
def get_crisis(crisis_id):
    """Get crisis details"""
    crisis = db.get_crisis(crisis_id)

    if not crisis:
        return jsonify({'error': 'Crisis does not exist'}), 404

    for field in ['prepared_items', 'analysis_result']:
        if crisis.get(field):
            try:
                crisis[field] = json.loads(crisis[field])
            except:
                pass

    return jsonify(_public(crisis))


@api_bp.route('/crises/<int:crisis_id>', methods=['PUT'])
def update_crisis(crisis_id):
    """Update crisis information"""
    crisis = db.get_crisis(crisis_id)
    if not crisis:
        return jsonify({'error': 'Crisis does not exist'}), 404
    refused = _read_only(crisis)
    if refused:
        return refused

    try:
        data = _crisis_fields(_body(), stored=False)
    except InvalidInput as e:
        return jsonify({'error': str(e)}), 400
    if data.get('type') and data['type'] not in FORM_TYPES:
        return jsonify({'error': f'type must be one of: {", ".join(FORM_TYPES)}.'}), 400
    if not data:
        return jsonify({'error': 'No fields to update'}), 400
    success = db.update_crisis(crisis_id, data)

    if success:
        return jsonify({'message': 'Update successful'})
    else:
        return jsonify({'error': 'Update failed'}), 500


@api_bp.route('/crises/<int:crisis_id>', methods=['DELETE'])
def delete_crisis(crisis_id):
    """Delete a crisis"""
    refused = _read_only(db.get_crisis(crisis_id))
    if refused:
        return refused
    success = db.delete_crisis(crisis_id)

    if success:
        return jsonify({'message': 'Delete successful'})
    else:
        return jsonify({'error': 'Crisis does not exist'}), 404


# ═══════════════════════════════════════════════════════
# Analysis (original)
# ═══════════════════════════════════════════════════════

@api_bp.route('/analyze', methods=['POST'])
def analyze_crisis():
    """Analyze a new crisis and generate preparedness suggestions"""
    data = _body()
    crisis_id = _crisis_id(data)

    if crisis_id:
        crisis = db.get_crisis(crisis_id)
        if not crisis:
            return jsonify({'error': 'Crisis does not exist'}), 404
        new_crisis = crisis
    else:
        new_crisis = data.get('crisis')
        if not isinstance(new_crisis, dict) or not new_crisis:
            return jsonify({'error': 'Please provide crisis_id or crisis data'}), 400
        new_crisis = normalise_crisis_info(new_crisis)

    similar_crises = _for_pipeline(new_crisis, similarity_finder.find_similar_crises(new_crisis))
    result = crisis_analyzer.analyze_crisis(new_crisis, similar_crises)

    if crisis_id and not is_curated(new_crisis):
        db.update_crisis(crisis_id, {
            'analysis_result': json.dumps(result),
            'predicted_aspects': result.get('predicted_aspects', {}),
            'matched_aspects': {a: 0.5 for a in result.get('predicted_aspects', {}).get('priority_aspects', [])}
        })

    return jsonify({
        'crisis': _public(new_crisis),
        'similar_crises': _public(similar_crises),
        'analysis': result
    })


@api_bp.route('/analysis/<int:crisis_id>', methods=['GET'])
def get_analysis(crisis_id):
    """Get analysis results for a crisis"""
    crisis = db.get_crisis(crisis_id)

    if not crisis:
        return jsonify({'error': 'Crisis does not exist'}), 404

    analysis_result = crisis.get('analysis_result')
    if analysis_result:
        try:
            analysis_result = json.loads(analysis_result)
        except:
            pass
    else:
        similar_crises = _for_pipeline(crisis, similarity_finder.find_similar_crises(crisis))
        analysis_result = crisis_analyzer.analyze_crisis(crisis, similar_crises)

    return jsonify({
        'crisis': _public(crisis),
        'analysis': analysis_result
    })


# ═══════════════════════════════════════════════════════
# Enhanced Aspect Intelligence Pipeline (NEW)
# ═══════════════════════════════════════════════════════

@api_bp.route('/aspects/intelligent', methods=['POST'])
def intelligent_aspects():
    """
    The checklist for a crisis: the three layers, the warnings, the comparison
    with past crises and the action plan.

    Input: ``crisis_id`` of a stored crisis, or ``crisis`` (the form's fields;
    nothing is stored). ``use_model`` (default true) set to false runs every
    stage on its rules without calling any model. With a model, the server is
    checked first; if it does not answer, the run is rules only. Model calls
    of this route use config.DEMO_LLM_TIMEOUT and are not retried after a
    timeout, so a hung model server cannot hold the page for long.

    Output: ``result`` (the pipeline's result, without prompt placeholders and
    without the example supply list), ``display`` (api/display.py: the
    checklist in layer order and in the ranking of the priority stage, and
    the origin of every action-plan entry), ``model_status`` and the
    retrieved crises.
    """
    data = _body()

    use_model = data.get('use_model', True)
    if not isinstance(use_model, bool):
        return jsonify({'error': 'use_model must be true or false.'}), 400

    crisis_id = _crisis_id(data)
    if crisis_id:
        crisis = db.get_crisis(crisis_id)
        if not crisis:
            return jsonify({'error': 'Crisis does not exist'}), 404
    else:
        crisis = data.get('crisis')
        if not isinstance(crisis, dict) or not crisis:
            return jsonify({'error': 'Please provide crisis_id or crisis data'}), 400
        try:
            crisis = normalise_crisis_info(_crisis_fields(crisis, stored=False))
        except InvalidInput as e:
            return jsonify({'error': str(e)}), 400

    logger.info(f"[API] Running intelligent aspect pipeline for '{crisis.get('name', '')}'")

    reachable = model_reachable() if use_model else None
    rules_only = not (use_model and reachable)

    # Find similar crises
    similar_crises = similarity_finder.find_similar_crises(crisis)

    # Run the full pipeline
    with call_options(rules_only=rules_only, timeout=config.DEMO_LLM_TIMEOUT, fail_fast=True):
        result = aspect_adapter.adapt_aspects(crisis, similar_crises)

    # Persist the result only for scenarios the user entered, never into
    # rows of the compiled database (the evaluation reads them).
    if crisis_id and not is_curated(crisis):
        try:
            db.update_crisis(crisis_id, {
                'predicted_aspects': json.dumps(result.get('profile', {}).get('summary', {})),
                'adaptation_result': json.dumps(result),
            })
        except Exception as e:
            logger.error(f"Failed to persist aspect result: {e}")

    # What the page shows: no prompt placeholders, and no example supply list
    # (generic, and wrong for several hazards; the checklist carries the
    # hazard's own items).
    shown = drop_placeholders(result)
    shown.pop('specific_needs', None)
    prov = shown.get('provenance') if isinstance(shown.get('provenance'), dict) else {}
    used = any(prov.get(k) == 'llm' for k in ('discoverer', 'gap_detector', 'differentiator', 'prioritizer'))
    if not use_model:
        model_status = 'not_requested'
    elif not reachable:
        model_status = 'unreachable'
    else:
        model_status = 'used' if used else 'fallback'

    return jsonify({
        'crisis': _public(crisis),
        'similar_crises_count': len(similar_crises),
        'similar_crises': _public(similar_crises),  # all retrieved crises, without the unverified records
        'result': shown,
        'display': display_view(shown),
        'model_status': model_status,
    })


@api_bp.route('/aspects/visualization/<int:crisis_id>', methods=['GET'])
def aspects_visualization(crisis_id):
    """Get visualization-ready data for a crisis's aspects."""
    crisis = db.get_crisis(crisis_id)
    if not crisis:
        return jsonify({'error': 'Crisis does not exist'}), 404

    # A cached result exists only for scenarios the user entered; compiled
    # rows carry outputs of an earlier pipeline version, which are ignored.
    cached = crisis.get('adaptation_result') if not is_curated(crisis) else None
    if cached:
        try:
            result = json.loads(cached) if isinstance(cached, str) else cached
            viz = aspect_adapter.get_aspects_visualization(result)
            return jsonify(viz)
        except:
            pass

    # Run fresh
    similar = similarity_finder.find_similar_crises(crisis)
    result = aspect_adapter.adapt_aspects(crisis, similar)
    viz = aspect_adapter.get_aspects_visualization(result)
    return jsonify(viz)


# ═══════════════════════════════════════════════════════
# Legacy Aspect Endpoints (kept for compatibility)
# ═══════════════════════════════════════════════════════

@api_bp.route('/aspects/definition', methods=['GET'])
def get_aspects_definition():
    """Get Aspects definition"""
    return jsonify(aspects_def.get_all_aspects())


@api_bp.route('/aspects/predict', methods=['POST'])
def predict_aspects():
    """Predict Aspects for a crisis (legacy: runs the intelligent pipeline)"""
    data = _body()

    if not data:
        return jsonify({'error': 'Please provide crisis information'}), 400

    crisis_id = _crisis_id(data)
    if crisis_id:
        crisis = db.get_crisis(crisis_id)
        if crisis:
            data = crisis
    else:
        data = normalise_crisis_info(data)

    similar_crises = similarity_finder.find_similar_crises(data)

    # Use new pipeline
    result = aspect_adapter.adapt_aspects(data, similar_crises)

    if crisis_id and not is_curated(data):
        try:
            db.update_crisis(crisis_id, {
                'predicted_aspects': json.dumps(result.get('predicted_aspects', {})),
                'matched_aspects': json.dumps({a: 0.5 for a in result.get('predicted_aspects', [])}),
                'adaptation_result': json.dumps(result)
            })
        except:
            pass

    return jsonify({
        'crisis': _public(data),
        'predicted_aspects': result,
        'similar_crises': _public(similar_crises)
    })


@api_bp.route('/aspects/supplies', methods=['POST'])
def get_supplies_suggestions():
    """Get supplies suggestions"""
    data = _body()

    if not data:
        return jsonify({'error': 'Please provide crisis information'}), 400

    supplies = aspects_def.get_supplies_suggestions(normalise_crisis_info(data))

    return jsonify({
        'crisis': data,
        'supplies': supplies
    })


# ═══════════════════════════════════════════════════════
# Media Monitoring
# ═══════════════════════════════════════════════════════

@api_bp.route('/monitor/start', methods=['POST'])
def start_monitor():
    """Start media monitoring"""
    data = _body()
    crisis_id = _crisis_id(data)
    keywords = data.get('keywords')

    if not crisis_id:
        return jsonify({'error': 'Please provide crisis_id'}), 400

    success = media_monitor.start_monitoring(crisis_id, keywords)

    if success:
        return jsonify({'message': 'Monitoring started'})
    else:
        return jsonify({'error': 'Start failed'}), 500


@api_bp.route('/monitor/stop', methods=['POST'])
def stop_monitor():
    """Stop media monitoring"""
    data = _body()
    crisis_id = _crisis_id(data)

    success = media_monitor.stop_monitoring(crisis_id)

    return jsonify({'message': 'Monitoring stopped'})


@api_bp.route('/monitor/check', methods=['POST'])
def check_now():
    """Check media information immediately"""
    data = _body()
    crisis_id = _crisis_id(data)

    if not crisis_id:
        return jsonify({'error': 'Please provide crisis_id'}), 400
    if not db.get_crisis(crisis_id):
        return jsonify({'error': 'Crisis does not exist'}), 404

    result = media_monitor.check_now(crisis_id)

    return jsonify(result)


@api_bp.route('/alerts', methods=['GET'])
def get_alerts():
    """Get alerts list"""
    crisis_id = request.args.get('crisis_id', type=int)
    alerts = media_monitor.get_alerts(crisis_id)
    return jsonify({'alerts': alerts})


# ═══════════════════════════════════════════════════════
# Summarization & Knowledge
# ═══════════════════════════════════════════════════════

@api_bp.route('/summarize/<int:crisis_id>', methods=['POST'])
def summarize_crisis(crisis_id):
    """Generate crisis summary"""
    if not db.get_crisis(crisis_id):
        return jsonify({'error': 'Crisis does not exist'}), 404
    refused = _read_only(db.get_crisis(crisis_id))
    if refused:
        return refused
    data = _body()
    end_date = data.get('end_date')
    result = summarizer.complete_crisis(crisis_id, end_date)
    return jsonify(result)


@api_bp.route('/knowledge', methods=['GET'])
def get_knowledge():
    """Get knowledge base"""
    crisis_type = request.args.get('type')
    keyword = request.args.get('keyword')

    if crisis_type or keyword:
        lessons = db.search_knowledge(crisis_type, keyword)
    else:
        lessons = db.get_all_knowledge()

    return jsonify({'lessons': lessons})


@api_bp.route('/health', methods=['GET'])
def health_check():
    """Server status and whether a model server answers (checked at most every 30 s)."""
    reachable = model_reachable(max_age=HEALTH_CACHE_SECONDS)
    return jsonify({
        'status': 'ok', 'timestamp': datetime.now().isoformat(),
        'model': {'reachable': reachable, 'name': config.LLM_MODEL if reachable else None},
    })
