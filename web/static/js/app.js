const API_BASE = '/api';

// Every call resolves to an object. A network failure or a non-JSON reply
// (for example an HTML error page) becomes {error: "..."} so callers can show it.
async function request(endpoint, options) {
    try {
        const res = await fetch(`${API_BASE}${endpoint}`, options);
        let body = null;
        try { body = await res.json(); } catch (e) { body = null; }
        if (body === null || typeof body !== 'object') {
            return { error: `The server returned an unreadable response (HTTP ${res.status}).` };
        }
        if (!res.ok && !body.error) body.error = `Request failed (HTTP ${res.status}).`;
        return body;
    } catch (e) {
        return { error: 'Could not reach the server.' };
    }
}

const JSON_HEADERS = { 'Content-Type': 'application/json' };
const api = {
    get: (endpoint) => request(endpoint),
    post: (endpoint, data) => request(endpoint, { method: 'POST', headers: JSON_HEADERS, body: JSON.stringify(data) }),
    put: (endpoint, data) => request(endpoint, { method: 'PUT', headers: JSON_HEADERS, body: JSON.stringify(data) }),
    delete: (endpoint) => request(endpoint, { method: 'DELETE' }),
};

// Lists from the API, tolerant of an error reply.
const listOf = (obj, key) => (obj && Array.isArray(obj[key]) ? obj[key] : []);
// A list of strings from untrusted output.
const strings = (v) => (Array.isArray(v) ? v.filter(x => typeof x === 'string' && x.trim()) : []);
const URGENCIES = ['critical', 'high', 'medium', 'low'];
const safeUrgency = (v) => (URGENCIES.includes(v) ? v : 'medium');
const safeInt = (v) => (Number.isFinite(Number(v)) ? Math.round(Number(v)) : 0);

// ═══════════════════════════════════════════
// Navigation
// ═══════════════════════════════════════════

function showPage(pageId, opts) {
    document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
    document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
    document.getElementById(pageId).classList.add('active');
    document.querySelector(`[data-page="${pageId}"]`).classList.add('active');

    if (pageId === 'dashboard') loadDashboard();
    if (pageId === 'crises') loadCrises();
    const skipLoad = opts && opts.skipLoad;  // the caller loads the select itself and waits for it
    if (pageId === 'aspects' && !skipLoad) loadAspectsSelects();
}

// ═══════════════════════════════════════════
// Dashboard
// ═══════════════════════════════════════════

async function loadDashboard() {
    const crises = listOf(await api.get('/crises'), 'crises');
    const entered = crises.filter(c => !c.verification_status).length;
    document.getElementById('stored-count').textContent = crises.length
        ? `Stored: ${crises.length - entered} compiled past crises and ${entered} entered here.` : '';
    const date = document.getElementById('crisis-start');
    if (!date.value) date.valueAsDate = new Date();
}

// Whether a model server answers (GET /api/health). Without one, both
// "Rules only" boxes are ticked and disabled.
async function checkModel() {
    const health = await api.get('/health');
    const reachable = !!(health && health.model && health.model.reachable);
    ['crisis-rules-only', 'aspects-rules-only'].forEach(id => {
        const box = document.getElementById(id);
        if (!box) return;
        if (!reachable) box.checked = true;
        box.disabled = !reachable;
    });
    document.querySelectorAll('.model-note').forEach(el => {
        el.textContent = reachable
            ? `Model connected (${health.model.name || 'unnamed'}); a run with it can take a minute or more.`
            : 'No model connected: rules only.';
    });
}

// ═══════════════════════════════════════════
// Stored crises
// ═══════════════════════════════════════════

async function loadCrises() {
    const type = document.getElementById('filter-type').value;
    const status = document.getElementById('filter-status').value;

    let url = '/crises?';
    if (type) url += `type=${encodeURIComponent(type)}&`;
    if (status) url += `status=${encodeURIComponent(status)}&`;

    const data = await api.get(url);

    const tbody = document.querySelector('#crises-table tbody');
    if (listOf(data, 'crises').length === 0) {
        tbody.innerHTML = '<tr><td colspan="7" class="placeholder">No data</td></tr>';
        return;
    }

    // Rows of the compiled database carry a verification status and are
    // read-only; only crises entered here can be deleted.
    tbody.innerHTML = listOf(data, 'crises').map(c => `
        <tr>
            <td>${esc(c.name)}</td>
            <td>${esc(c.type)}</td>
            <td>${esc(c.location || '-')}</td>
            <td>${esc(c.start_date)}</td>
            <td>${c.verification_status ? `Compiled (${esc(c.verification_status)})` : 'Entered here'}</td>
            <td><span class="severity-${safeInt(c.severity)}">${safeInt(c.severity)}/5</span></td>
            <td>
                <button class="btn-secondary" onclick="viewCrisis(${safeInt(c.id)})">View</button>
                <button class="btn-secondary" onclick="runIntelligentAspects(${safeInt(c.id)})">Checklist</button>
                ${c.verification_status ? '' : `<button class="btn-danger" onclick="deleteCrisis(${safeInt(c.id)})">Delete</button>`}
            </td>
        </tr>
    `).join('');
}

async function viewCrisis(id) {
    const data = await api.get(`/crises/${id}`);
    if (data.error) { alert(data.error); return; }

    const modalBody = document.getElementById('modal-body');
    modalBody.innerHTML = `
        <h3>${esc(data.name)}</h3>
        <p><strong>Source:</strong> ${data.verification_status ? `compiled database (${esc(data.verification_status)})` : 'entered here'}</p>
        <p><strong>Type:</strong> ${esc(data.type)}</p>
        <p><strong>Location:</strong> ${esc(data.location || '-')}</p>
        <p><strong>Start Date:</strong> ${esc(data.start_date)}</p>
        <p><strong>Severity:</strong> ${safeInt(data.severity)}/5</p>
        <p><strong>Description:</strong> ${esc(data.description || '-')}</p>
    `;
    document.getElementById('modal').classList.add('active');
}

async function deleteCrisis(id) {
    if (!confirm('Are you sure you want to delete this crisis?')) return;
    const result = await api.delete(`/crises/${id}`);
    if (result.error) {
        alert(result.error);
    } else {
        loadCrises();
        loadDashboard();
    }
}

// ═══════════════════════════════════════════
// Checklist
// ═══════════════════════════════════════════

async function loadAspectsSelects() {
    const data = await api.get('/crises');
    const select = document.getElementById('aspects-crisis-select');
    const current = select.value;
    select.innerHTML = '<option value="">Select a stored crisis</option>' +
        listOf(data, 'crises').map(c => `<option value="${safeInt(c.id)}">${esc(c.name)} (${esc(c.type)})</option>`).join('');
    select.value = current;
}

async function runIntelligentAspects(crisisId) {
    // If called from another page, switch to the checklist page
    if (crisisId) {
        showPage('aspects', { skipLoad: true });
        await loadAspectsSelects();  // the option for a crisis created a moment ago must exist first
        document.getElementById('aspects-crisis-select').value = String(crisisId);
    }
    await predictAspects();
}

let lastResult = null;  // the last API reply, re-rendered when the order is changed

async function predictAspects() {
    const crisisId = document.getElementById('aspects-crisis-select').value;
    if (!crisisId) { alert('Please select a crisis'); return; }
    const rulesOnly = document.getElementById('aspects-rules-only').checked;

    const status = document.getElementById('pipeline-status');
    const layerDisplay = document.getElementById('layer-display');
    status.className = 'pipeline-status';
    status.style.display = 'block';
    status.textContent = rulesOnly
        ? 'Running on rules only...'
        : 'Running with the model. Each model stage can take up to about a minute and a half; tick "Rules only" for an instant result.';
    layerDisplay.style.display = 'none';

    const data = await api.post('/aspects/intelligent', { crisis_id: parseInt(crisisId), use_model: !rulesOnly });

    if (data.error || !data.result) {
        status.className = 'pipeline-status error';
        status.textContent = data.error || 'The server returned no result.';
        return;
    }
    status.style.display = 'none';
    layerDisplay.style.display = 'block';
    try {
        lastResult = data;
        renderIntelligentResults(data);
    } catch (e) {
        status.className = 'pipeline-status error';
        status.textContent = 'The result could not be displayed: ' + e.message;
        status.style.display = 'block';
    }
}

const LAYER_LABELS = {
    universal: ['Layer 1', 'tag-universal'],
    type_shared: ['Layer 2', 'tag-type-shared'],
    crisis_specific: ['Layer 3', 'tag-crisis-specific'],
    gap: ['Warning', 'tag-gap'],
};
const MODEL_STATUS_NOTES = {
    not_requested: 'Rules only: no language model was called.',
    unreachable: 'No model server answered: every stage ran on its rules.',
    fallback: 'A model was connected, but every stage fell back to its rules.',
};

function renderIntelligentResults(data) {
    const obj = (v) => (v && typeof v === 'object' && !Array.isArray(v) ? v : {});
    const result = obj(data.result);
    const profile = obj(result.profile);
    const diff = obj(result.differentiation);
    const prio = obj(result.prioritization);
    const view = obj(data.display);
    const checklist = (Array.isArray(view.checklist) ? view.checklist : []).filter(x => x && typeof x === 'object');

    // ─── No template for this kind of crisis ───
    renderTemplateNotice(typeof result.template_notice === 'string' ? result.template_notice : '');

    // ─── Summary ───
    const count = (layer) => checklist.filter(i => i.layer === layer).length;
    document.getElementById('aspect-summary').innerHTML = `
        <div class="card"><div class="stat">${checklist.length}</div><p>Checklist items</p></div>
        <div class="card"><div class="stat" style="color: #ef4444">${checklist.filter(i => i.urgency === 'critical').length}</div><p>Critical</p></div>
        <div class="card"><div class="stat" style="color: #8b5cf6">${count('crisis_specific')}</div><p>Crisis-specific</p></div>
        <div class="card"><div class="stat" style="color: #f59e0b">${count('gap')}</div><p>Warnings</p></div>
    `;

    renderStageSources(obj(result.provenance), safeInt(prio.rule_completed), data.model_status);

    // ─── Ranked checklist (layer order by default) ───
    renderRankedChecklist(view);

    // ─── Action plan ───
    renderActionTimeline(view.action_plan);

    // ─── Warnings (blind spots) ───
    // id -> display name of every non-gap aspect, to show what a warning is attached to
    const nameById = {};
    ['universal_aspects', 'type_shared_aspects', 'crisis_specific_aspects'].forEach(k => {
        (Array.isArray(profile[k]) ? profile[k] : []).forEach(a => { if (a) nameById[a.id] = a.name_en || a.id; });
    });
    renderAspectLayer('gap-aspects', profile.gap_aspects || [], 'gap', profile.gap_evidence || [], nameById);

    // ─── Comparison with past crises ───
    document.getElementById('diff-badge').innerHTML = diff.source ? provenanceBadge(diff.source) : '';
    renderSimilarCrises(data.similar_crises);
    renderDifferentiation(diff);

    // ─── Details by layer ───
    renderAspectLayer('universal-aspects', profile.universal_aspects || [], 'universal');
    // Which template was used, e.g. "Template: vector-borne (matched dengue)"
    const template = obj(result.type_shared_template);
    const templateEl = document.getElementById('type-shared-template');
    if (templateEl) {
        templateEl.textContent = typeof template.label === 'string' && template.label ? `Template: ${template.label}` : '';
    }
    renderAspectLayer('type-shared-aspects', profile.type_shared_aspects || [], 'type_shared');
    renderAspectLayer('crisis-specific-aspects', profile.crisis_specific_aspects || [], 'crisis_specific');
}

// The checklist as one numbered list. Layer order (universal, type-shared,
// crisis-specific, warnings) is the default; the ranking of the priority
// stage is an option, and each of its rows says whether the model or the
// rules ranked it.
function renderRankedChecklist(view) {
    const list = document.getElementById('ranked-checklist');
    const note = document.getElementById('checklist-order-note');
    const select = document.getElementById('checklist-order');
    const order = select && select.value === 'priority' ? 'priority' : 'layer';
    const items = (Array.isArray(view.checklist) ? view.checklist : []).filter(x => x && typeof x === 'object');
    const byId = {};
    items.forEach(i => { byId[i.id] = i; });

    let rows = items.map(i => ({ item: i, rank: i.rank, ranked_by: null }));
    if (order === 'priority') {
        rows = (Array.isArray(view.priority) ? view.priority : [])
            .filter(p => p && byId[p.id])
            .map(p => ({ item: byId[p.id], rank: p.rank, ranked_by: p.ranked_by }));
        const by = view.priority_ranked_by || {};
        note.textContent = `Order proposed by the priority stage: ${safeInt(by.llm)} item(s) ranked by the model, ${safeInt(by.rule)} by rules. This order is an option; layer order is the default.`;
    } else {
        note.textContent = 'Layer order: universal aspects, then type-shared, crisis-specific and warnings, each layer in template order. The badge shows where each item came from.';
    }
    if (!rows.length) {
        list.innerHTML = '<li class="placeholder">No items</li>';
        return;
    }
    const rankedBy = { llm: 'ranked by the model', rule: 'ranked by rules', none: 'not ranked' };
    list.innerHTML = rows.map(({ item, rank, ranked_by }) => {
        const [layerLabel, layerCss] = LAYER_LABELS[item.layer] || ['', ''];
        const urgency = safeUrgency(item.urgency);
        return `<li class="ranked-row" value="${safeInt(rank)}">
            <span class="ranked-name">${esc(item.name)}</span>
            ${provenanceBadge(item.provenance)}
            <span class="layer-tag ${layerCss}">${esc(layerLabel)}</span>
            <span class="aspect-urgency urgency-${urgency}">${urgency}</span>
            ${ranked_by ? `<span class="muted">${esc(rankedBy[ranked_by] || '')}</span>` : ''}
        </li>`;
    }).join('');
}

function renderSimilarCrises(similar) {
    const el = document.getElementById('similar-crises');
    if (!el) return;
    const rows = (Array.isArray(similar) ? similar : []).filter(c => c && typeof c === 'object');
    el.innerHTML = rows.length
        ? '<strong>Similar past crises:</strong> ' + rows.map(c => {
            const score = Number(c.similarity_score);
            const entered = c.entered_here ? ' <span class="badge badge-entered" title="A crisis entered in this tool earlier; nobody has checked it.">entered here, unchecked</span>' : '';
            return `${esc(c.name)}${Number.isFinite(score) ? ` (${score.toFixed(2)})` : ''}${entered}`;
        }).join('; ')
        : 'No similar past crisis was found.';
}

// Escape text that comes from the user, the database or a language model
// before it is placed in innerHTML.
function esc(value) {
    return String(value == null ? '' : value)
        .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}

// Where an item came from. 'system' = fixed taxonomy template, 'rule' = rule-based
// fallback, 'llm' = proposed by the language model.
const PROVENANCE_LABELS = {
    system: ['Template', 'prov-system', 'From the fixed taxonomy; the same for every crisis of this type'],
    rule: ['Rule', 'prov-rule', 'Produced by the rule-based fallback, no language model involved'],
    llm: ['Model', 'prov-llm', 'Proposed by the language model; review before use'],
};

function provenanceBadge(value) {
    const [label, css, title] = PROVENANCE_LABELS[value] || ['Unknown', 'prov-system', ''];
    return `<span class="prov-badge ${css}" title="${esc(title)}">${esc(label)}</span>`;
}

// The server sends a notice when the crisis matches no subtype, so the
// checklist has no type-specific template; it is cleared for other crises.
function renderTemplateNotice(text) {
    const el = document.getElementById('template-notice');
    if (!el) return;
    el.textContent = text;
    el.style.display = text ? 'block' : 'none';
}

function renderStageSources(prov, ruleCompleted, modelStatus) {
    const el = document.getElementById('stage-sources');
    if (!el) return;
    const statusNote = MODEL_STATUS_NOTES[modelStatus];
    const stages = [
        ['Crisis-specific aspects', prov.discoverer],
        ['Warnings', prov.gap_detector],
        ['Comparison with past cases', prov.differentiator],
        ['Priority ranking', prov.prioritizer],
    ].filter(([, v]) => v && v !== 'none');
    if (stages.length === 0) { el.innerHTML = statusNote ? `<span class="stage-note">${esc(statusNote)}</span>` : ''; return; }
    const allRule = stages.every(([, v]) => v === 'rule');
    el.innerHTML = `<strong>Produced by:</strong> ` +
        stages.map(([name, v]) => `${esc(name)} ${provenanceBadge(v)}`).join(' &nbsp; ') +
        (ruleCompleted > 0 && !allRule ? ` &nbsp; <span class="stage-note">The model ranked only part of the checklist; ${ruleCompleted} item(s) were ranked by rule.</span>` : '') +
        (allRule ? ` &nbsp; <span class="stage-note">No language model was used for this result.${statusNote ? ' ' + esc(statusNote) : ''}</span>` : '');
}

function renderAspectLayer(containerId, aspects, layerType, gapEvidence, nameById) {
    const container = document.getElementById(containerId);

    if (!aspects || aspects.length === 0) {
        container.innerHTML = '<p class="placeholder">No aspects in this layer</p>';
        return;
    }

    const colorMap = {
        'universal': '#3b82f6',
        'type_shared': '#f59e0b',
        'crisis_specific': '#8b5cf6',
        'gap': '#ef4444',
    };
    const barColor = colorMap[layerType] || '#3b82f6';

    container.innerHTML = aspects.map(a => {
        const weight = Number.isFinite(Number(a.weight)) ? Math.max(0, Math.min(1, Number(a.weight))) : 0.5;
        const urgency = safeUrgency(a.urgency);
        // Sub-aspect tags of the template layers are template keywords, not
        // advice for this crisis, so only the open layers show them.
        const subAspects = (layerType === 'crisis_specific' || layerType === 'gap') ? strings(a.sub_aspects).slice(0, 6) : [];
        const actions = strings(a.suggested_actions).slice(0, 3);
        const description = typeof a.description === 'string' ? a.description : '';
        const index = aspects.indexOf(a);

        // Blind spots: the evidence behind the warning and the aspect it is attached to
        let evidenceHtml = '';
        if (layerType === 'gap') {
            const quote = strings(a.historical_issues)[0];
            const ev = (gapEvidence || [])[index];
            const boundName = ev && nameById ? nameById[ev.aspect_id] : null;
            if (boundName) {
                evidenceHtml += `<div class="gap-bound">Concerns: <strong>${esc(boundName)}</strong></div>`;
            }
            if (quote) {
                evidenceHtml += `<div class="gap-evidence"><span class="gap-evidence-label">Evidence</span> ${esc(quote)}</div>`;
            }
        }

        return `
            <div class="aspect-card">
                <div class="aspect-name">${esc(a.name_en || a.id)} ${provenanceBadge(a.provenance)}</div>
                <div class="aspect-meta">
                    <span class="aspect-urgency urgency-${urgency}">${urgency}</span>
                    <span style="margin-left:6px">${esc(a.category || '')}</span>
                </div>
                <div class="aspect-weight">Weight: ${(weight * 100).toFixed(0)}%</div>
                <div class="aspect-bar">
                    <div class="aspect-bar-fill" style="width:${weight * 100}%; background:${barColor}"></div>
                </div>
                ${description ? `<p style="font-size:12px;color:#64748b;margin-top:8px">${esc(description)}</p>` : ''}
                ${evidenceHtml}
                ${actions.length > 0 ? `
                    <ul class="aspect-actions">
                        ${actions.map(x => `<li>${esc(x)}</li>`).join('')}
                    </ul>
                ` : ''}
                ${subAspects.length > 0 ? `
                    <div class="sub-aspects">
                        ${subAspects.map(s => `<span class="sub-aspect-tag">${esc(s)}</span>`).join('')}
                    </div>
                ` : ''}
            </div>
        `;
    }).join('');
}

function renderDifferentiation(diff) {
    const container = document.getElementById('differentiation-report');

    if (!diff || (!diff.shared_aspects?.length && !diff.unique_aspects?.length)) {
        container.innerHTML = '<p class="placeholder">No differentiation data</p>';
        return;
    }

    let html = '';

    // Shared aspects
    if (Array.isArray(diff.shared_aspects) && diff.shared_aspects.length) {
        html += `<div class="diff-section"><h4>Aspects Shared with Historical Cases</h4>`;
        diff.shared_aspects.filter(x => x && typeof x === 'object').forEach(s => {
            const shared = Array.isArray(s.shared_with) ? s.shared_with.join(', ') : (s.shared_with || '');
            html += `<div class="diff-item">
                <strong>${esc(s.aspect_name)}</strong> <span class="badge badge-shared">Shared</span>
                <br><span style="font-size:12px;color:#64748b">Appears in: ${esc(shared)}</span>
                ${s.note ? `<br><span style="font-size:12px">${esc(s.note)}</span>` : ''}
            </div>`;
        });
        html += '</div>';
    }

    // Unique aspects
    if (Array.isArray(diff.unique_aspects) && diff.unique_aspects.length) {
        html += `<div class="diff-section"><h4>Aspects Unique to This Crisis</h4>`;
        diff.unique_aspects.filter(x => x && typeof x === 'object').forEach(u => {
            html += `<div class="diff-item">
                <strong>${esc(u.aspect_name)}</strong> <span class="badge badge-unique">Unique</span>
                ${u.reason ? `<br><span style="font-size:12px">${esc(u.reason)}</span>` : ''}
            </div>`;
        });
        html += '</div>';
    }

    // Reinforced aspects: a problem is recorded for a similar past crisis (only
    // when the server reads those records). The records are template-written and
    // unverified; an entry names the theme of the record, not the record.
    // Entries whose record matches no theme (UNMATCHED_RECORD in
    // agents/aspect_differentiator.py) are folded into one summary line.
    // Repeated lines are shown once, and the block is hidden when empty.
    const UNMATCHED_RECORD = 'Problem not matched to a known theme';
    const reinforcedAll = (Array.isArray(diff.reinforced_aspects) ? diff.reinforced_aspects : [])
        .filter(x => x && typeof x === 'object');
    const unmatched = reinforcedAll.filter(r => r.historical_issue === UNMATCHED_RECORD);
    const seenReinforced = new Set();
    const reinforced = reinforcedAll
        .filter(r => r.historical_issue !== UNMATCHED_RECORD)
        .filter(r => {
            const key = [r.aspect_name, r.historical_issue, r.recommendation].map(v => String(v == null ? '' : v)).join('\n');
            if (seenReinforced.has(key)) return false;
            seenReinforced.add(key);
            return true;
        });
    if (reinforced.length || unmatched.length) {
        html += `<div class="diff-section"><h4>Problems recorded for similar past crises (template-written, unverified)</h4>`;
        reinforced.forEach(r => {
            html += `<div class="diff-item">
                <strong>${esc(r.aspect_name)}</strong> <span class="badge badge-reinforced">Needs Reinforcement</span>
                ${r.historical_issue ? `<br><span style="font-size:12px">Unverified record: ${esc(r.historical_issue)}</span>` : ''}
                ${r.recommendation ? `<br><span style="font-size:12px;color:#1d4ed8">Recommendation: ${esc(r.recommendation)}</span>` : ''}
            </div>`;
        });
        if (unmatched.length) {
            const names = [...new Set(unmatched.map(r => String(r.aspect_name == null ? '' : r.aspect_name)).filter(Boolean))];
            const n = unmatched.length;
            html += `<div class="diff-item"><span style="font-size:12px;color:#64748b">${n} other unverified record${n === 1 ? '' : 's'} of past crises (not matched to a theme)${names.length ? `, attached to: ${esc(names.join(', '))}` : ''}</span></div>`;
        }
        html += '</div>';
    }

    // Emerging risks
    if (Array.isArray(diff.emerging_risks) && diff.emerging_risks.length) {
        html += `<div class="diff-section"><h4>Emerging Risks</h4>`;
        diff.emerging_risks.filter(x => x && typeof x === 'object').forEach(e => {
            html += `<div class="diff-item">
                <strong>${esc(e.risk_name || 'Unknown Risk')}</strong> <span class="badge badge-emerging">${safeUrgency(e.urgency)}</span>
                ${e.description ? `<br><span style="font-size:12px">${esc(e.description)}</span>` : ''}
            </div>`;
        });
        html += '</div>';
    }

    // Summary
    if (diff.summary) {
        html += `<div class="aspect-rationale"><strong>Summary:</strong> ${esc(diff.summary)}</div>`;
    }

    container.innerHTML = html;
}

// The four columns of the action plan (display.action_plan from the API).
// Each entry names the checklist item it belongs to and carries the badge of
// its text: the item's own template or rule action, or text written by the
// model (the badge then says Model even under a template item).
function renderActionTimeline(plan) {
    const container = document.getElementById('action-timeline');
    if (!plan || typeof plan !== 'object') {
        container.innerHTML = '<p class="placeholder">No action plan available</p>';
        return;
    }

    const sections = [
        { key: 'immediate_0_24h', label: 'Immediate (0-24 h from alert or onset)', css: 'time-immediate', border: '#ef4444' },
        { key: 'short_1_7d', label: 'Short-term (1-7 days)', css: 'time-short', border: '#f59e0b' },
        { key: 'medium_1_4w', label: 'Medium-term (1-4 weeks)', css: 'time-medium', border: '#3b82f6' },
        { key: 'long_1_6m', label: 'Long-term (1-6 months)', css: 'time-long', border: '#22c55e' },
    ];

    let html = '';
    sections.forEach(s => {
        const items = (Array.isArray(plan[s.key]) ? plan[s.key] : [])
            .filter(i => i && typeof i === 'object' && typeof i.text === 'string' && i.text.trim());
        if (items.length === 0) return;
        html += `<div class="timeline-section">
            <h4><span class="time-badge ${s.css}">${s.label}</span></h4>
            ${items.map(i => `<div class="timeline-item" style="border-left-color:${s.border}">
                ${esc(i.text)} ${provenanceBadge(i.provenance)}
                ${i.aspect_name ? `<span class="muted">for ${esc(i.aspect_name)}</span>` : '<span class="muted">not tied to a checklist item</span>'}
            </div>`).join('')}
        </div>`;
    });

    container.innerHTML = html || '<p class="placeholder">No action plan available</p>';
}

// ═══════════════════════════════════════════
// Init
// ═══════════════════════════════════════════

document.addEventListener('DOMContentLoaded', () => {
    // Navigation
    document.querySelectorAll('.nav-btn').forEach(btn => {
        btn.addEventListener('click', () => showPage(btn.dataset.page));
    });

    // Modal close
    document.querySelector('.close').addEventListener('click', () => {
        document.getElementById('modal').classList.remove('active');
    });

    // Quick crisis form
    document.getElementById('quick-crisis-form').addEventListener('submit', async (e) => {
        e.preventDefault();

        const data = {
            name: document.getElementById('crisis-name').value,
            type: document.getElementById('crisis-type').value,
            crisis_category: document.getElementById('crisis-category').value,
            start_date: document.getElementById('crisis-start').value,
            location: document.getElementById('crisis-location').value,
            severity: parseInt(document.getElementById('crisis-severity').value),
            description: document.getElementById('crisis-desc').value
        };
        const rulesOnly = document.getElementById('crisis-rules-only').checked;

        const result = await api.post('/crises', data);

        if (result.error) {
            alert(result.error);
        } else {
            document.getElementById('quick-crisis-form').reset();
            document.getElementById('crisis-start').valueAsDate = new Date();
            document.getElementById('crisis-rules-only').checked = rulesOnly;
            // The checklist page runs with the form's choice of model or rules.
            document.getElementById('aspects-rules-only').checked = rulesOnly;
            loadDashboard();
            await runIntelligentAspects(result.id);
        }
    });

    // Stored crises
    document.getElementById('apply-filters').addEventListener('click', loadCrises);
    document.getElementById('reset-entered').addEventListener('click', async () => {
        if (!confirm('Delete every crisis entered here? The compiled database is not changed.')) return;
        const r = await api.post('/crises/reset', {});
        if (r.error) { alert(r.error); return; }
        alert(`${r.deleted} entered crisis record(s) deleted; ${r.remaining} compiled records remain.`);
        loadCrises();
        loadDashboard();
    });

    // Checklist
    document.getElementById('predict-aspects').addEventListener('click', predictAspects);
    document.getElementById('checklist-order').addEventListener('change', () => {
        if (lastResult) renderRankedChecklist(lastResult.display || {});
    });

    loadDashboard();
    checkModel();
});
