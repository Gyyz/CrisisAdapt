#!/usr/bin/env python3
"""Score CrisisAdapt result files against the independent, practitioner-written sector reference
(IFRC planned sectors of the matched appeal/DREF; OCHA FTS plan requirements by IASC global cluster).

  python3 -I experiments/independent_ref/score_independent.py RESULTS.json [MORE.json ...] [--ref reference.json]
         [--conf high,medium] [--mapping lenient,strict,no_wash] [--freetext ids,names] [--boot 5000]
         [--json out/scores_independent.json] [--per-crisis] [--ifrc-quality sector_budget]
  e.g. final results:  python3 -I scripts/score_independent.py eval/results_offline_*.json eval/results_online_*_seed{1,2,3}.json \
                         eval/results_models/*.json --json   # .server.json / summary.json are skipped out/final.json > out/final.txt

RESULTS.json are files written by experiments/postreview/run_online_eval.py (read only). Files are grouped
by run: 'offline' when metadata.base_url ends in ':9' (every stage fell back to rules), otherwise the model
name; several files of one group are seeds and are averaged per crisis before any statistic.

Systems and views (as in experiments/postreview/analyse_online_eval.py, plus the constant lists):
  universal8            constant list of the 8 Layer-1 ids, taxonomy order (no input used)
  universal8_fema_order constant list: FEMA-7 order + vulnerable_groups (no input used)
  fema7, keyword, tfidf baselines, taken once (they are identical in every file; checked)
  ca:as_run             CrisisAdapt full list in Stage-3 order
  ca:top10              first ten of the Stage-3 list
  ca:fixed              Layers 1 and 2 only, Stage-3 order
  ca:layer_order        full list in layer order (L1, L2, L3, gaps), i.e. without the Stage-3 prioritiser
  zeroshot_llm, cot_llm, rag_llm   as run (their canonical ids)

Sector mapping: every canonical aspect id -> zero or more reference sectors (table A2S below, written by the
auditors from the aspect descriptions in core/aspect_taxonomy.py; it is NOT practitioner-written).
  lenient  every sector named in the aspect's own description (food_water: food, drinking water, nutrition)
  strict   only the sector named by the aspect's title (drops food_water->NUTRITION, shelter_housing->CCCM,
           communication_info->CEA and every second sector of type-specific ids)
  no_wash  strict, and food_water no longer reaches WASH (drinking water alone is not WASH)
Free-text items (model-written Layer-3/gap items of CrisisAdapt; unmapped proposals of the prompting baselines):
  ids    they reach no sector (only canonical ids count)
  names  a small keyword lexicon (LEX below) assigns sectors to the item name; applied alike to CrisisAdapt's
         free-text items and to the baselines' unmapped proposals (appended after their mapped ids)

Metrics per crisis (planned = scorable sectors of the reference; DRR, cash, support, multi-sector not scored):
  coverage   share of planned sectors reached by at least one predicted item
  sect_prec  share of reached sectors that were planned
  wcov       budget-weighted coverage (only crises whose reference has a budget for every planned sector)
  ndcg       NDCG over the system's sector sequence (items in system order, each expanded into its sectors,
             first occurrence counts; within one item sectors sorted by gold share, the same for all systems);
             gain = budget share; whole list (no cut-off)
Statistics: mean over crises, 95% percentile bootstrap CI over crises (seeded), paired bootstrap CI and
Wilcoxon signed-rank p for differences. Also: a Layer-2 hazard test (do the type-shared items of the matched
template reach planned sectors more often than the type-shared items CrisisAdapt produced for test crises of
other categories?).
"""
import argparse, collections, json, math, os, random, re, sys
from statistics import mean

HERE = os.path.dirname(os.path.abspath(__file__))
SCORABLE = ['SHELTER', 'CCCM', 'FOOD_LIVELIHOODS', 'NUTRITION', 'WASH', 'HEALTH', 'PROTECTION', 'EDUCATION',
            'LOGISTICS', 'TELECOM', 'CEA', 'EARLY_RECOVERY', 'ENVIRONMENT', 'MIGRATION']
UNIVERSAL8 = ['life_safety', 'medical_health', 'shelter_housing', 'food_water', 'communication_info',
              'transportation_access', 'vulnerable_groups', 'energy_power']
UNIVERSAL8_FEMA_ORDER = ['life_safety', 'food_water', 'shelter_housing', 'medical_health', 'energy_power',
                         'communication_info', 'transportation_access', 'vulnerable_groups']

# ---- mapping (lenient). First sector of each list = the sector named by the title (used by 'strict').
_H = ['infection_control', 'epidemiological_tracking', 'medical_surge', 'healthcare_capacity', 'vaccine_treatment',
      'vaccine_distribution', 'contact_tracing', 'quarantine_measures', 'social_distancing', 'exposure_health_screening',
      'heat_illness_response', 'heat_stroke_prevention', 'cooling_centers', 'mass_casualty_management',
      'mental_health_support', 'psychological_support_gap', 'zoonotic_transmission', 'gap_surveillance_underreporting',
      'gap_mental_health', 'air_quality', 'ashfall_air_quality', 'ashfall_management', 'gas_emission']
_W = ['water_contamination', 'drainage_failure', 'water_scarcity_supply', 'water_rationing', 'downstream_water_supply',
      'water_supply_disruption']
_F = ['agricultural_loss', 'crop_damage', 'agricultural_impact', 'livestock_management', 'agricultural_drought',
      'food_insecurity', 'displacement_food_security']
_E = ['wildlife_ecosystem', 'wildlife_habitat', 'desertification', 'chemical_release_containment', 'chemical_contamination',
      'environmental_cleanup', 'nuclear_contamination', 'environmental_contamination', 'oil_spill_response',
      'environmental_degradation']
_P = ['vulnerable_heat_protection', 'stigma_discrimination', 'social_stigma', 'gap_marginalised_access']
_NONE = ['structural_collapse', 'aftershock_risk', 'ground_instability', 'water_rescue', 'wind_damage', 'storm_surge',
         'coastal_erosion', 'power_outage', 'power_grid_failure', 'power_grid_strain', 'grid_overload', 'fire_suppression',
         'ember_spread', 'evacuation_routes', 'coastal_evacuation', 'emergency_evacuation', 'industrial_evacuation',
         'downstream_flood_evacuation', 'downstream_flooding', 'infrastructure_loss', 'slope_stabilization',
         'buried_persons_search', 'lava_pyroclastic_zone', 'lahar_secondary_flow', 'lahar_risk', 'structural_breach_repair',
         'wind_hail_damage', 'lightning_safety', 'localised_flash_flood', 'air_travel_disruption', 'worker_safety',
         'outdoor_worker_safety', 'legal_liability', 'tsunami_response', 'landslide_risk', 'dam_infrastructure',
         'gap_distribution_fairness', 'gap_interagency_coordination', 'inter_agency_coordination', 'gap_response_delay',
         'response_timeliness', 'resource_equity', 'life_safety', 'energy_power']
A2S = {
    'medical_health': ['HEALTH'], 'shelter_housing': ['SHELTER', 'CCCM'], 'food_water': ['FOOD_LIVELIHOODS', 'WASH', 'NUTRITION'],
    'communication_info': ['TELECOM', 'CEA'], 'transportation_access': ['LOGISTICS'], 'vulnerable_groups': ['PROTECTION'],
    **{k: ['HEALTH'] for k in _H}, 'waterborne_disease': ['HEALTH', 'WASH'],
    **{k: ['WASH'] for k in _W}, 'saltwater_inundation': ['WASH', 'FOOD_LIVELIHOODS'],
    **{k: ['FOOD_LIVELIHOODS'] for k in _F}, 'livelihood_collapse': ['FOOD_LIVELIHOODS', 'EARLY_RECOVERY'],
    'economic_impact': ['FOOD_LIVELIHOODS', 'EARLY_RECOVERY'], 'economic_recovery': ['EARLY_RECOVERY', 'FOOD_LIVELIHOODS'],
    'therapeutic_feeding': ['NUTRITION'], 'infrastructure_damage': ['EARLY_RECOVERY'], 'debris_field_clearance': ['EARLY_RECOVERY'],
    'supply_chain_disruption': ['LOGISTICS'], 'road_blockage': ['LOGISTICS'], 'island_isolation': ['LOGISTICS'],
    **{k: ['ENVIRONMENT'] for k in _E}, **{k: ['PROTECTION'] for k in _P},
    'public_compliance': ['CEA'], 'gap_info_transparency': ['CEA'], 'information_transparency': ['CEA'],
    'education_disruption': ['EDUCATION'], 'mass_displacement': ['CCCM', 'MIGRATION'],
    **{k: [] for k in _NONE},
}
# Extension of score_independent.A2S for ids added after the round-2 audit (wave 1 and wave 2) and for one
# older rule id the audit mapping missed. Written 2026-12-13 BEFORE any scoring of the final result files.
# Rule, as in the audit mapping: the sector the item's title names, by analogy with existing entries
# (search and site-safety items reach no sector, like buried_persons_search and worker_safety; casualty care
# reaches HEALTH, like mass_casualty_management; road items reach LOGISTICS, like road_blockage).
A2S_EXT = {
    'blast_collapse_search': [], 'collapse_search_rescue': [],          # search: no humanitarian sector
    'blast_site_safety': [], 'collapse_site_safety': [],                # site safety: like worker_safety
    'blast_injury_care': ['HEALTH'], 'collapse_injury_care': ['HEALTH'],
    'mass_casualty_triage': ['HEALTH'],                                 # like mass_casualty_management
    'management_of_the_dead': [],                                       # title names no sector
    'cold_exposure_warming': ['HEALTH'], 'temperature_exposure': ['HEALTH'],  # like cooling_centers
    'gap_carbon_monoxide': ['HEALTH'],                                  # like gap_mental_health
    'gap_protection_risks': ['PROTECTION'],
    'outbreak_wash': ['WASH'],
    'reactive_vaccination': ['HEALTH'], 'safe_burial': ['HEALTH'], 'vector_control': ['HEALTH'],
    'radiation_monitoring_dose_control': ['HEALTH'],                    # like exposure_health_screening
    'radiological_protective_actions': [], 'radiological_food_water_control': [],
    'snow_ice_roads': ['LOGISTICS'], 'remote_access': ['LOGISTICS'],    # like road_blockage, island_isolation
}
A2S.update(A2S_EXT)

# strict: the title sector only, except food_water whose title names two sectors (food and water)
STRICT_OVERRIDE = {'food_water': ['FOOD_LIVELIHOODS', 'WASH']}
LEX = [  # free-text item name -> sectors (author-written lexicon; only for the 'names' variant)
    ('SHELTER', r'shelter|housing|\btents?\b|tarpaulin|non-food|\bnfi|household items|evacuation cent'),
    ('CCCM', r'\bcamps?\b|displacement site|collective cent'),
    ('FOOD_LIVELIHOODS', r'\bfood|livelihood|\bcrops?\b|agricultur|livestock|harvest|\bmarkets?\b|income|famine'),
    ('NUTRITION', r'nutrition|malnutrition|feeding'),
    ('WASH', r'water|sanitation|hygiene|latrine|toilet|\bwash\b|cholera|sewage|drainage'),
    ('HEALTH', r'health|medical|disease|epidemi|outbreak|vaccin|hospital|clinic|injur|trauma|mental|psycho|surveillance|vector|mosquito|infection|casualt'),
    ('PROTECTION', r'protection|gender|\bgbv\b|violence|child|elderly|disab|vulnerab|marginali|exclusion|discrimin|stigma|family links|trafficking'),
    ('EDUCATION', r'school|education'),
    ('LOGISTICS', r'logistic|supply chain|transport|\broads?\b|convoy|airport'),
    ('TELECOM', r'telecom|connectivity|\bradio\b|internet|mobile network|communication network'),
    ('CEA', r'community engagement|rumou?r|misinformation|risk communication|feedback|\btrust\b|public information|messaging|awareness'),
    ('EARLY_RECOVERY', r'recovery|rebuild|reconstruct|debris|rubble'),
    ('ENVIRONMENT', r'environment|pollut|contamina|ecosystem|wildlife|hazardous material|chemical|oil spill'),
    ('MIGRATION', r'migra|displaced|refugee|displacement'),
]
LEX_RE = [(s, re.compile(p, re.I)) for s, p in LEX]
NOT_SCORED = {'DRR', 'CASH', 'SUPPORT', 'EXCLUDED'}


def sectors_of_id(a, mapping):
    m = A2S.get(a)
    if m is None:
        return None
    if mapping in ('strict', 'no_wash'):
        m = STRICT_OVERRIDE.get(a, m[:1])
        if mapping == 'no_wash' and a == 'food_water':
            m = ['FOOD_LIVELIHOODS']
    return m


def sectors_of_name(name):
    return [s for s, rx in LEX_RE if rx.search(name.replace('_', ' '))]


def sector_sequence(items, gold, mapping, freetext, names=None, extra_names=()):
    """items: ids in system order. Returns ordered list of distinct sectors reached, and count of free-text items."""
    seq, n_free = [], 0
    def add(secs):
        for s in sorted(secs, key=lambda s: -(gold.get(s) or 0.0)):
            if s not in seq:
                seq.append(s)
    for a in items:
        secs = sectors_of_id(a, mapping)
        if secs is None:
            n_free += 1
            secs = sectors_of_name((names or {}).get(a) or a) if freetext == 'names' else []
        add(secs)
    if freetext == 'names':
        for n in extra_names:
            add(sectors_of_name(n))
    return seq, n_free


def gold_from(ref_dict):
    g = {}
    for s, v in ref_dict.items():
        if s in NOT_SCORED or s not in SCORABLE:
            continue
        if v is None:
            g.setdefault(s, None)
        else:
            g[s] = (g.get(s) or 0.0) + v
    tot = sum(v for v in g.values() if v)
    has_budget = bool(g) and all(v is not None for v in g.values()) and tot > 0
    return {s: (v / tot if has_budget else None) for s, v in g.items()}, has_budget


def metrics(seq, gold, has_budget):
    planned = set(gold)
    hit = [s for s in seq if s in planned]
    out = {'coverage': len(hit) / len(planned), 'sect_prec': len(hit) / len(seq) if seq else 0.0}
    if has_budget:
        out['wcov'] = sum(gold[s] for s in hit)
        dcg = sum(gold[s] / math.log2(i + 2) for i, s in enumerate(seq) if s in planned)
        idcg = sum(v / math.log2(i + 2) for i, v in enumerate(sorted(gold.values(), reverse=True)))
        out['ndcg'] = dcg / idcg if idcg else None
    return out


def load_groups(paths):
    groups = collections.OrderedDict()
    for p in paths:
        r = json.load(open(p))
        if not isinstance(r, dict) or 'crises' not in r:
            print(f'skipping {p}: not a run_online_eval.py result file', file=sys.stderr)
            continue
        md = r.get('metadata', {})
        label = 'offline' if str(md.get('base_url', '')).rstrip('/').endswith(':9') else str(md.get('model', os.path.basename(p))).split('/')[-1]
        groups.setdefault(label, []).append((p, {str(c['crisis_id']): c for c in r['crises']}))
    return groups


def views_of(crisis_row):
    """Return {view: (ids, names, extra_names, layers)} for one crisis of one file."""
    out = {}
    for name, sysres in crisis_row['systems'].items():
        pred = sysres.get('prediction') or {}
        if pred.get('error'):
            continue
        ids = list(dict.fromkeys(pred.get('predicted_aspects', [])))
        if name == 'crisisadapt':
            layers = pred.get('predicted_layers', {})
            fixed = set(layers.get('universal', [])) | set(layers.get('type_shared', []))
            nm = pred.get('aspect_names', {})
            out['ca:as_run'] = (ids, nm, (), layers)
            out['ca:top10'] = (ids[:10], nm, (), layers)
            out['ca:fixed'] = ([i for i in ids if i in fixed], nm, (), layers)
            out['ca:layer_order'] = (list(dict.fromkeys(pred.get('layer_order') or ids)), nm, (), layers)
        else:
            out[name] = (ids, {}, tuple(pred.get('unmapped_predictions', []) or ()), {})
    return out


def boot_ci(vals, n, seed=0):
    if len(vals) < 2:
        return (float('nan'), float('nan'))
    rnd = random.Random(seed)
    ms = sorted(mean(rnd.choice(vals) for _ in vals) for _ in range(n))
    return ms[int(0.025 * n)], ms[int(0.975 * n) - 1]


def wilcoxon_p(d):
    nz = [x for x in d if abs(x) > 1e-12]
    if len(nz) < 1:
        return 1.0
    try:
        import warnings
        from scipy.stats import wilcoxon
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return float(wilcoxon(nz).pvalue)
    except Exception:
        return float('nan')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('results', nargs='+')
    ap.add_argument('--ref', default=os.path.join(HERE, 'reference.json'))
    ap.add_argument('--refs', default='ifrc,fts_plan,fts_fund')
    ap.add_argument('--conf', default='high,medium')
    ap.add_argument('--mapping', default='lenient,strict,no_wash')
    ap.add_argument('--freetext', default='ids,names')
    ap.add_argument('--boot', type=int, default=5000)
    ap.add_argument('--json', default=None)
    ap.add_argument('--per-crisis', action='store_true')
    ap.add_argument('--ifrc-quality', default='sector_budget,item_category_budget,presence_only',
                    help='keep only IFRC references of these kinds (sector_budget = per-sector budget table or GO DREF record)')
    a = ap.parse_args()
    REF = json.load(open(a.ref))
    conf = set(a.conf.split(','))
    groups = load_groups(a.results)
    # deterministic baselines: take them once, check they agree across files
    base_src = next(iter(groups.values()))[0][1]
    for g, files in groups.items():
        for p, rows in files:
            for cid, row in rows.items():
                for b in ('fema7', 'keyword', 'tfidf'):
                    if b in row['systems'] and cid in base_src and b in base_src[cid]['systems']:
                        if row['systems'][b]['prediction']['predicted_aspects'] != base_src[cid]['systems'][b]['prediction']['predicted_aspects']:
                            print(f'WARNING: {b} differs between files for crisis {cid} ({p})', file=sys.stderr)
    all_out = {'args': vars(a), 'groups': {g: [p for p, _ in f] for g, f in groups.items()}, 'tables': {}}
    for refname in a.refs.split(','):
        cids = [c for c, r in REF.items() if r['confidence'] in conf and r.get(refname)
                and (refname != 'ifrc' or r.get('ifrc_quality', 'sector_budget') in a.ifrc_quality.split(','))]
        gold = {}
        for c in cids:
            g, hb = gold_from(REF[c][refname])
            if g:
                gold[c] = (g, hb)
        cids = sorted(gold, key=int)
        for mapping in a.mapping.split(','):
            for freetext in a.freetext.split(','):
                key = f'{refname}|{mapping}|{freetext}'
                per = collections.defaultdict(dict)   # system -> cid -> metrics (seed-averaged)
                nfree = collections.Counter()
                def put(sysname, cid, runs):
                    ms = {}
                    for m in ('coverage', 'sect_prec', 'wcov', 'ndcg'):
                        v = [r[m] for r in runs if r.get(m) is not None]
                        if v:
                            ms[m] = mean(v)
                    per[sysname][cid] = ms
                for c in cids:
                    g, hb = gold[c]
                    for nm, lst in (('universal8', UNIVERSAL8), ('universal8_fema_order', UNIVERSAL8_FEMA_ORDER)):
                        put(nm, c, [metrics(sector_sequence(lst, g, mapping, freetext)[0], g, hb)])
                    for b in ('fema7', 'keyword', 'tfidf'):
                        if c in base_src and b in base_src[c]['systems']:
                            ids, nmap, extra, _ = views_of(base_src[c])[b]
                            put(b, c, [metrics(sector_sequence(ids, g, mapping, freetext, nmap, extra)[0], g, hb)])
                    for gname, files in groups.items():
                        runs = collections.defaultdict(list)
                        for p, rows in files:
                            if c not in rows:
                                continue
                            for view, (ids, nmap, extra, _) in views_of(rows[c]).items():
                                if view in ('fema7', 'keyword', 'tfidf'):
                                    continue
                                seq, nf = sector_sequence(ids, g, mapping, freetext, nmap, extra)
                                nfree[f'{gname}:{view}'] += nf
                                runs[view].append(metrics(seq, g, hb))
                        for view, rs in runs.items():
                            put(f'{gname}:{view}', c, rs)
                tab = {'n_crises': len(cids), 'n_with_budget': sum(1 for c in cids if gold[c][1]),
                       'mean_planned_sectors': mean(len(gold[c][0]) for c in cids) if cids else None,
                       'systems': {}, 'pairs': {}, 'free_text_items': dict(nfree)}
                for s, d in per.items():
                    tab['systems'][s] = {}
                    for m in ('coverage', 'sect_prec', 'wcov', 'ndcg'):
                        v = [d[c][m] for c in d if m in d[c]]
                        if v:
                            lo, hi = boot_ci(v, a.boot)
                            tab['systems'][s][m] = {'mean': mean(v), 'lo': lo, 'hi': hi, 'n': len(v)}
                    if a.per_crisis:
                        tab['systems'][s]['per_crisis'] = d
                # pairs
                pairs = []
                for s in per:
                    for b in ('universal8', 'universal8_fema_order', 'fema7'):
                        if s != b and not (s.startswith('universal8') and b.startswith('universal8') and s > b):
                            pairs.append((s, b))
                if 'offline' in groups:
                    for gname in groups:
                        if gname != 'offline' and f'{gname}:ca:as_run' in per and 'offline:ca:as_run' in per:
                            pairs.append((f'{gname}:ca:as_run', 'offline:ca:as_run'))
                for gname in groups:
                    for v in ('ca:as_run', 'ca:top10', 'ca:fixed', 'ca:layer_order'):
                        s = f'{gname}:{v}'
                        for b in ('zeroshot_llm', 'cot_llm', 'rag_llm'):
                            if s in per and f'{gname}:{b}' in per:
                                pairs.append((s, f'{gname}:{b}'))
                    for x, y in (('ca:as_run', 'ca:fixed'), ('ca:as_run', 'ca:layer_order')):
                        if f'{gname}:{x}' in per and f'{gname}:{y}' in per:
                            pairs.append((f'{gname}:{x}', f'{gname}:{y}'))
                for x, y in pairs:
                    for m in ('coverage', 'ndcg'):
                        ids = [c for c in cids if m in per[x].get(c, {}) and m in per[y].get(c, {})]
                        if len(ids) < 3:
                            continue
                        d = [per[x][c][m] - per[y][c][m] for c in ids]
                        lo, hi = boot_ci(d, a.boot, seed=1)
                        tab['pairs'][f'{x} - {y} | {m}'] = {'diff': mean(d), 'lo': lo, 'hi': hi, 'n': len(ids),
                                                            'wins': sum(t > 1e-9 for t in d), 'ties': sum(abs(t) <= 1e-9 for t in d),
                                                            'losses': sum(t < -1e-9 for t in d), 'wilcoxon_p': wilcoxon_p(d)}
                all_out['tables'][key] = tab
                print_table(key, tab)
    # Layer-2 hazard test (ids only; lenient and strict)
    all_out['layer2_test'] = layer2_test(groups, REF, conf, a.refs.split(','), a.boot, a.ifrc_quality.split(','))
    if a.json:
        json.dump(all_out, open(a.json, 'w'), indent=1)
        print('\nwritten', a.json)


def print_table(key, tab):
    f = lambda d, m: (f"{100*d[m]['mean']:5.1f} [{100*d[m]['lo']:5.1f},{100*d[m]['hi']:5.1f}]" if m in d else ' ' * 19)
    print(f"\n=== {key}: n={tab['n_crises']} crises (budget for every planned sector: {tab['n_with_budget']}); "
          f"planned scorable sectors per crisis {tab['mean_planned_sectors']:.1f}")
    print(f"{'system':38s} {'coverage':>19s} {'sector precision':>19s} {'budget-wt coverage':>19s} {'NDCG (budget gain)':>19s}")
    for s, d in tab['systems'].items():
        print(f"{s:38s} {f(d, 'coverage')} {f(d, 'sect_prec')} {f(d, 'wcov')} {f(d, 'ndcg')}")
    if tab['free_text_items']:
        print('   free-text items (not canonical ids):', {k: v for k, v in tab['free_text_items'].items() if v})
    keep = [k for k in tab['pairs'] if ('universal8 |' in k or 'fema_order |' in k or 'fema7 |' in k or '_llm |' in k or 'ca:fixed |' in k
                                        or 'layer_order |' in k or 'offline:ca:as_run |' in k)]
    for k in keep:
        p = tab['pairs'][k]
        print(f"   {k:62s} {100*p['diff']:+6.1f} [{100*p['lo']:+6.1f},{100*p['hi']:+6.1f}] p={p['wilcoxon_p']:.3g} "
              f"n={p['n']} W/T/L {p['wins']}/{p['ties']}/{p['losses']}")


def layer2_test(groups, REF, conf, refs, nboot, quality=('sector_budget', 'item_category_budget', 'presence_only')):
    """For each run group: precision (share of the sectors reached by Layer-2 items that were planned) and recall
    (share of planned sectors reached by Layer-2 items) of the matched template, minus the mean over Layer-2 lists
    that CrisisAdapt produced for test crises of a different category (same file)."""
    out = {}
    for gname, files in groups.items():
        p, rows = files[0]
        if not any('crisisadapt' in r['systems'] for r in rows.values()):
            continue
        L2 = {c: (r['crisis_category'], r['systems']['crisisadapt']['prediction'].get('predicted_layers', {}).get('type_shared', []))
              for c, r in rows.items() if 'crisisadapt' in r['systems']}
        for refname in refs:
            for mapping in ('lenient', 'strict'):
                res = []
                for c, r in REF.items():
                    if r['confidence'] not in conf or not r.get(refname) or c not in L2:
                        continue
                    if refname == 'ifrc' and r.get('ifrc_quality', 'sector_budget') not in quality:
                        continue
                    g, hb = gold_from(r[refname])
                    if not g:
                        continue
                    def pr(lst):
                        secs = {s for a in lst for s in (sectors_of_id(a, mapping) or [])}
                        if not secs:
                            return None
                        return len(secs & set(g)) / len(secs), len(secs & set(g)) / len(g)
                    own = pr(L2[c][1])
                    others = [pr(l) for cc, (cat, l) in L2.items() if cat != L2[c][0]]
                    others = [o for o in others if o]
                    if own is None or not others:
                        continue
                    res.append((c, own[0] - mean(o[0] for o in others), own[1] - mean(o[1] for o in others), own[0], own[1]))
                if len(res) >= 3:
                    dp = [x[1] for x in res]; dr = [x[2] for x in res]
                    out[f'{gname}|{refname}|{mapping}'] = {
                        'n': len(res), 'own_precision': mean(x[3] for x in res), 'own_recall': mean(x[4] for x in res),
                        'precision_minus_other_types': mean(dp), 'precision_ci': boot_ci(dp, nboot, 2), 'precision_p': wilcoxon_p(dp),
                        'recall_minus_other_types': mean(dr), 'recall_ci': boot_ci(dr, nboot, 3), 'recall_p': wilcoxon_p(dr)}
                    o = out[f'{gname}|{refname}|{mapping}']
                    print(f"\nLayer-2 hazard test {gname} {refname} {mapping}: n={o['n']} own precision {100*o['own_precision']:.1f} "
                          f"(vs other types {100*o['precision_minus_other_types']:+.1f} [{100*o['precision_ci'][0]:+.1f},{100*o['precision_ci'][1]:+.1f}] p={o['precision_p']:.3g}); "
                          f"own recall {100*o['own_recall']:.1f} (vs other types {100*o['recall_minus_other_types']:+.1f} "
                          f"[{100*o['recall_ci'][0]:+.1f},{100*o['recall_ci'][1]:+.1f}] p={o['recall_p']:.3g})")
    return out


if __name__ == '__main__':
    main()
