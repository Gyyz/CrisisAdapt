#!/usr/bin/env python3
"""Reported-needs evaluation (protocol: eval/needs_eval/PROTOCOL.md).

    python scripts/needs_eval.py fetch --work DIR
    python scripts/needs_eval.py needs --work DIR --url http://127.0.0.1:8178/v1 --judge MODEL
    python scripts/needs_eval.py judge --work DIR --url URL --judge MODEL --tag a [--models main]
    python scripts/needs_eval.py mask --url URL --judge MODEL          (items without place names)
    python scripts/needs_eval.py judge --masked --url URL --judge MODEL --tag a_masked [--models main]
    python scripts/needs_eval.py score --tag a

`--models` takes all, main or a comma-separated list. DIR holds the article texts, which are not released. Needs, judgements and
scores are written to eval/needs_eval/.
"""
import argparse
import concurrent.futures as cf
import glob
import json
import os
import re
import sqlite3
import sys
import time
import urllib.parse

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, 'eval', 'needs_eval')
UA = {'User-Agent': 'research-script/1.0'}
API = 'https://en.wikipedia.org/w/api.php'
MAIN = ['Qwen2.5-7B-Instruct', 'Qwen2.5-7B-Instruct_seed2', 'Qwen2.5-7B-Instruct_seed3']


def load(p):
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def save(p, x):
    with open(p, 'w', encoding='utf-8') as f:
        json.dump(x, f, indent=1, ensure_ascii=False)


def crises():
    d = load(f'{ROOT}/eval/eval_dataset.json')
    ids = [c['crisis_id'] for c in next(v for v in d.values() if isinstance(v, list))]
    con = sqlite3.connect(f'file:{ROOT}/data/crises_caps.db?mode=ro', uri=True)
    con.row_factory = sqlite3.Row
    return {i: dict(con.execute('select * from crises where id=?', (i,)).fetchone()) for i in sorted(ids)}


# ---------------------------------------------------------------- articles
def wiki(**q):
    for k in range(5):
        r = requests.get(API, params={**q, 'format': 'json', 'formatversion': 2}, headers=UA, timeout=30)
        if r.status_code == 200 and 'query' in r.json():
            return r.json()
        if r.status_code == 200 and k == 4:
            raise RuntimeError(str(r.json())[:300])
        time.sleep(5 * (k + 1))
    r.raise_for_status()


def article(title):
    p = wiki(action='query', prop='extracts|info|revisions', rvprop='ids', explaintext=1, redirects=1, titles=title)['query']['pages'][0]
    if p.get('missing') or len(p.get('extract', '')) < 500:
        return None
    return {'title': p['title'], 'revision': p['revisions'][0]['revid'], 'text': p['extract']}


def fetch(a):
    os.makedirs(f'{a.work}/articles', exist_ok=True)
    for i, r in crises().items():
        path = f'{a.work}/articles/{i}.json'
        if os.path.exists(path):
            continue
        art, how = None, None
        m = re.findall(r'https?://en\.wikipedia\.org/wiki/([^"\s,\]}#]+)', r['data_sources_json'] or '')
        if m:
            art, how = article(urllib.parse.unquote(m[0]).replace('_', ' ')), 'cited'
        if not art:
            hits = wiki(action='query', list='search', srsearch=r['name'], srlimit=1)['query']['search']
            art, how = (article(hits[0]['title']) if hits else None), 'search'
        save(path, {'crisis_id': i, 'name': r['name'], 'how': how, 'article': art})
        time.sleep(0.5)
    xs = [load(p) for p in glob.glob(f'{a.work}/articles/*.json')]
    print(len(xs), 'crises,', sum(x['how'] == 'cited' for x in xs), 'cited,', sum(x['article'] is None for x in xs), 'without article')


# ---------------------------------------------------------------- judge calls
def ask(a, prompt, schema, max_tokens=2500):
    body = {'model': a.judge, 'messages': [{'role': 'user', 'content': prompt}], 'temperature': 0, 'max_tokens': max_tokens,
            'response_format': {'type': 'json_schema', 'json_schema': {'name': 'x', 'schema': schema, 'strict': True}}}
    if 'gemma' in a.judge.lower() or 'qwen3' in a.judge.lower():
        body['chat_template_kwargs'] = {'enable_thinking': False}
    for k in range(3):
        try:
            r = requests.post(f'{a.url}/chat/completions', json=body, timeout=900)
            r.raise_for_status()
            return json.loads(r.json()['choices'][0]['message']['content'])
        except (requests.RequestException, json.JSONDecodeError, KeyError) as e:
            err = e
            body['seed'] = k + 1
    print('failed:', repr(err)[:200], file=sys.stderr)
    return None


S, I, B = {'type': 'string'}, {'type': 'integer'}, {'type': 'boolean'}


def obj(**p):
    return {'type': 'object', 'properties': p, 'required': list(p), 'additionalProperties': False}


NEEDS_SCHEMA = obj(reason=S, article_covers_event=B, needs={'type': 'array', 'maxItems': 12, 'items': obj(need=S, quote=S)})
NEEDS_PROMPT = """Crisis: {name} ({category}, {location}, start {start})

Wikipedia article "{title}":
<article>
{text}
</article>

1. Does the article cover this event (the same event, or a section about it)? Give a short reason.
2. If it does, list up to 12 concrete problems that people or responders faced, or concrete response needs, that the article reports for this event. Each must be something a response plan could prepare for. Be specific to what happened: prefer "salt water ruined rice fields and wells" to "damage". Do not list plain magnitudes, death tolls or the hazard itself, and do not repeat yourself. For each, copy one sentence or part of a sentence from the article word for word as the quote. Use only the article. If it reports fewer, list fewer. If it does not cover the event, return an empty list."""


def norm(s):
    return ' '.join(re.findall(r'\w+', s.lower()))


def needs(a):
    cr = crises()

    def one(i):
        art = load(f'{a.work}/articles/{i}.json')
        if not art['article']:
            return i, {'status': 'no article'}
        t, r = art['article'], cr[i]
        text = ' '.join(t['text'].split(' ')[:9000])
        x = ask(a, NEEDS_PROMPT.format(name=r['name'], category=r['crisis_category'], location=r['location'],
                                       start=r['start_date'], title=t['title'], text=text), NEEDS_SCHEMA)
        if x is None:
            return i, {'status': 'judge failed'}
        body = norm(text)
        kept = [n for n in x['needs'] if len(norm(n['quote']).split()) >= 4 and norm(n['quote']) in body]
        return i, {'status': 'ok' if x['article_covers_event'] and kept else 'article does not cover the event' if not x['article_covers_event'] else 'no need found',
                   'reason': x['reason'], 'title': t['title'], 'revision': t['revision'], 'how': art['how'],
                   'proposed': len(x['needs']), 'needs': kept if x['article_covers_event'] else []}
    with cf.ThreadPoolExecutor(16) as ex:
        out = dict(ex.map(one, cr))
    save(f'{OUT}/needs.json', {str(k): v for k, v in sorted(out.items())})
    from collections import Counter
    print(Counter(v['status'] for v in out.values()), 'needs', sum(len(v.get('needs', [])) for v in out.values()),
          'proposed', sum(v.get('proposed', 0) for v in out.values()))


# ---------------------------------------------------------------- lists
def cot_names(raw):
    from eval.baselines import _parse_llm_aspects
    names = [str(x.get('name') or x.get('id') or '') for x in _parse_llm_aspects(raw or '')]
    return [n for n in dict.fromkeys(names) if n]


def lists_of(model, cr, offline):
    rows = {c['crisis_id']: c for c in load(f'{ROOT}/eval/results_v4/{model}.json')['crises']}
    own, full, cot = {}, {}, {}
    for i, c in rows.items():
        p = c['systems']['crisisadapt']['prediction']
        n, pv = p.get('aspect_names', {}), p.get('aspect_provenance', {})
        order = p.get('layer_order', [])
        full[i] = [n[x] for x in order]
        open_layers = set(p['predicted_layers'].get('crisis_specific', [])) | set(p['predicted_layers'].get('gap', []))
        own[i] = [n[x] for x in order if x in open_layers and pv.get(x) == 'llm']
        if 'cot_llm' in c['systems']:
            cot[i] = cot_names(c['systems']['cot_llm']['prediction'].get('raw_response', ''))
    return own, full, cot


_FIXED = {}


def fixed_list(i, layers):
    if not _FIXED:
        for c in load(f'{ROOT}/eval/results_v4/offline_history_off.json')['crises']:
            _FIXED[c['crisis_id']] = c['systems']['crisisadapt']['prediction']
    p = _FIXED[i]
    return [p['aspect_names'][x] for y in layers for x in p['predicted_layers'][y]]


def event_of(r):
    return r['is_duplicate_of'] or r['id']


def partner(i, cr, usable):
    same = [j for j in sorted(cr) if cr[j]['crisis_category'] == cr[i]['crisis_category'] and event_of(cr[j]) != event_of(cr[i])]
    later = [j for j in same if j > i] + [j for j in same if j < i]
    return later[0] if later else None


JUDGE_PROMPT = """Below are needs that were reported for a crisis ({category}), and a planning checklist of item names.

Needs:
{needs}

Checklist:
{items}

For every need, decide how the checklist covers it:
- "specific": one item names this problem itself, or a measure aimed directly at it. The item must be about the same thing, not only the same sector.
- "general": no item names it, but an item names the broad sector it belongs to.
- "none": neither.
Give the number of the best item (0 if "none"). Judge only by the names, strictly, and treat every need separately. Return one entry per need, in order."""


def all_models():
    return sorted(os.path.basename(p)[:-5] for p in glob.glob(f'{ROOT}/eval/results_v4/*.json')
                  if not p.endswith(('.server.json', 'summary.json')) and 'offline' not in p)


def judge(a):
    cr = crises()
    masked = load(f'{OUT}/masked_items.json') if a.masked else None
    nd = {int(k): v for k, v in load(f'{OUT}/needs.json').items() if v['status'] == 'ok'}
    offline = lists_of('offline_history_off', cr, None)[1]
    path = f'{OUT}/judgements_{a.tag}.json'
    done = load(path) if os.path.exists(path) else {}
    models = MAIN if a.models == 'main' else all_models() if a.models == 'all' else a.models.split(',')
    jobs = {}
    for i in nd:
        jobs[f'offline|offline|{i}'] = (i, offline[i])
        if masked is None:
            jobs[f'offline|universal8|{i}'] = (i, fixed_list(i, ['universal']))
            jobs[f'offline|fixed|{i}'] = (i, fixed_list(i, ['universal', 'type_shared']))
            other = [j for j in sorted(cr) if cr[j]['crisis_category'] != cr[i]['crisis_category']
                     and not set(fixed_list(j, ['type_shared'])) & set(fixed_list(i, ['type_shared'])) and fixed_list(j, ['type_shared'])]
            j = next((x for x in other if x > i), other[0])
            jobs[f'offline|fixed_swapped|{i}'] = (i, fixed_list(i, ['universal']) + fixed_list(j, ['type_shared']))
    for m in models:
        own, full, cot = lists_of(m, cr, offline)
        if masked is not None:
            own = {i: masked.get(f'{m}|{i}', []) for i in own}
        for i in nd:
            jobs[f'{m}|own|{i}'] = (i, own[i])
            j = partner(i, cr, nd)
            if j:
                jobs[f'{m}|swapped|{i}'] = (i, own[j])
            if masked is not None:
                continue
            jobs[f'{m}|online|{i}'] = (i, full[i])
            jobs[f'{m}|cot|{i}'] = (i, cot.get(i, []))

    def one(key):
        i, items = jobs[key]
        ns = [n['need'] for n in nd[i]['needs']]
        if not items:
            return key, {'items': [], 'match': [['none', 0]] * len(ns)}
        schema = obj(matches={'type': 'array', 'minItems': len(ns), 'maxItems': len(ns),
                              'items': obj(need=I, item=I, coverage={'type': 'string', 'enum': ['specific', 'general', 'none']})})
        x = ask(a, JUDGE_PROMPT.format(category=cr[i]['crisis_category'],
                                       needs='\n'.join(f'{k}. {n}' for k, n in enumerate(ns, 1)),
                                       items='\n'.join(f'{k}. {n}' for k, n in enumerate(items, 1))), schema)
        if x is None:
            return key, None
        ok = [m['coverage'] if m['coverage'] == 'none' or 1 <= m['item'] <= len(items) else 'none' for m in x['matches']]
        return key, {'items': items, 'match': [[c, m['item'] if c != 'none' else 0] for c, m in zip(ok, x['matches'])]}
    todo = [k for k in jobs if k not in done]
    print(len(jobs), 'judgements,', len(todo), 'to do')
    with cf.ThreadPoolExecutor(64) as ex:
        for n, (k, v) in enumerate(ex.map(one, todo), 1):
            if v is not None:
                done[k] = v
            if n % 300 == 0:
                save(path, done)
                print(n, flush=True)
    save(path, done)
    print('missing', sum(k not in done for k in jobs))


# ---------------------------------------------------------------- items without place and event names
MASK_PROMPT = """Rewrite every checklist item so that it contains no name of a country, region, city, river, sea, mountain, people, organisation, person or event, and no date. Delete the name, or use a neutral word such as "the area" where the grammar needs one. Change nothing else: keep every other detail. An item without such a name stays exactly as it is.

{items}

Return one entry per item, in order."""


def mask(a):
    """Own items of every model with place and event names removed, for all 120 crises."""
    cr = crises()
    path = f'{OUT}/masked_items.json'
    done = load(path) if os.path.exists(path) else {}
    jobs = {f'{m}|{i}': v for m in all_models() for i, v in lists_of(m, cr, None)[0].items() if v}

    def one(k):
        n = len(jobs[k])
        x = ask(a, MASK_PROMPT.format(items='\n'.join(f'{j}. {v}' for j, v in enumerate(jobs[k], 1))),
                obj(items={'type': 'array', 'minItems': n, 'maxItems': n, 'items': S}))
        return k, x and [re.sub(r'^\d+\.\s*', '', v) for v in x['items']]
    with cf.ThreadPoolExecutor(64) as ex:
        for k, v in ex.map(one, [k for k in jobs if k not in done]):
            if v:
                done[k] = v
    save(path, done)
    print(len(jobs), 'lists, missing', sum(k not in done for k in jobs))


# ---------------------------------------------------------------- scores
def score(a):
    import numpy as np
    from scipy.stats import wilcoxon
    cr = crises()
    J = load(f'{OUT}/judgements_{a.tag}.json')
    ids = sorted({int(k.split('|')[2]) for k in J})
    models = sorted({k.split('|')[0] for k in J} - {'offline'})
    groups = {'Qwen2.5-7B-Instruct': [m for m in MAIN if m in models]}
    groups.update({m: [m] for m in models if m not in MAIN})

    def share(m, cond, i, levels=('specific',)):
        x = J.get(f'{m}|{cond}|{i}')
        return None if x is None else 100 * np.mean([c in levels for c, _ in x['match']])

    def avg(ms, cond, i, levels=('specific',)):
        v = [share(m, cond, i, levels) for m in ms]
        return None if any(x is None for x in v) else float(np.mean(v))

    def paired(f, g, sub):
        d = [(f(i), g(i)) for i in sub]
        d = np.array([(x, y) for x, y in d if x is not None and y is not None])
        if not len(d):
            return None
        e = d[:, 0] - d[:, 1]
        b = e[np.random.default_rng(0).integers(0, len(e), (10000, len(e)))].mean(1)
        return {'n': len(e), 'a': round(d[:, 0].mean(), 1), 'b': round(d[:, 1].mean(), 1), 'diff': round(e.mean(), 1),
                'ci': [round(float(x), 1) for x in np.percentile(b, [2.5, 97.5])],
                'p': float(wilcoxon(e).pvalue) if np.any(e) else 1.0, 'better': int((e > 0).sum()), 'worse': int((e < 0).sum())}
    off = lambda i, lv=('specific',): share('offline', 'offline', i, lv)  # noqa: E731

    def gain(ms, cond, i):
        v = [(J.get(f'offline|offline|{i}'), J.get(f'{m}|{cond}|{i}')) for m in ms]
        if any(o is None or x is None for o, x in v):
            return None
        return float(np.mean([100 * np.mean([p[0] != 'specific' and q[0] == 'specific' for p, q in zip(o['match'], x['match'])]) for o, x in v]))
    rep = {}
    recent = [i for i in ids if str(cr[i]['start_date'])[:4] >= '2024']
    both = ('specific', 'general')
    for g, ms in groups.items():
        prec, per = [], []
        for m in ms:
            for i in ids:
                x = J.get(f'{m}|own|{i}')
                if x and x['items']:
                    per.append(len(x['items']))
                    prec.append(len({k for c, k in x['match'] if c == 'specific'}) / len(x['items']))
        rep[g] = {
            'own_vs_swapped': paired(lambda i: avg(ms, 'own', i), lambda i: avg(ms, 'swapped', i), ids),
            'online_vs_offline': paired(lambda i: avg(ms, 'online', i), off, ids),
            'online_vs_cot': paired(lambda i: avg(ms, 'online', i), lambda i: avg(ms, 'cot', i), ids),
            'online_vs_offline_any_level': paired(lambda i: avg(ms, 'online', i, both), lambda i: off(i, both), ids),
            'gain_own_vs_swapped': paired(lambda i: gain(ms, 'own', i), lambda i: gain(ms, 'swapped', i), ids),
            'online_vs_universal8': paired(lambda i: avg(ms, 'online', i), lambda i: share('offline', 'universal8', i), ids),
            'own_vs_swapped_2024on': paired(lambda i: avg(ms, 'own', i), lambda i: avg(ms, 'swapped', i), recent),
            'online_vs_offline_2024on': paired(lambda i: avg(ms, 'online', i), off, recent),
            'own_items_matching_a_need': round(100 * float(np.mean(prec)), 1) if prec else None,
            'own_items_per_crisis': round(float(np.mean(per)), 1) if per else None}
    q = rep['Qwen2.5-7B-Instruct']
    p = q['online_vs_offline'] and sorted([('own_vs_swapped', q['own_vs_swapped']['p']), ('online_vs_offline', q['online_vs_offline']['p'])], key=lambda x: x[1])
    if p:
        q['holm'] = {p[0][0]: min(1, 2 * p[0][1]), p[1][0]: min(1, max(2 * p[0][1], p[1][1]))}
    rep['no model'] = {'own_items_per_crisis': None, 'own_items_matching_a_need': None,
                       **{f'{x}_vs_universal8': paired(lambda i, x=x: share('offline', x, i), lambda i: share('offline', 'universal8', i), ids)
                          for x in ('fixed', 'offline')},
                       'fixed_vs_fixed_swapped': paired(lambda i: share('offline', 'fixed', i), lambda i: share('offline', 'fixed_swapped', i), ids)}
    save(f'{OUT}/scores_{a.tag}.json', rep)
    for g, r in rep.items():
        print(g, '| items', r['own_items_per_crisis'], '| matching a need %', r['own_items_matching_a_need'])
        for k, v in r.items():
            if isinstance(v, dict) and 'diff' in v:
                print(f"   {k:30} {v['a']:5.1f} vs {v['b']:5.1f}  {v['diff']:+5.1f} {v['ci']} p={v['p']:.2g} n={v['n']} +{v['better']}/-{v['worse']}")
            elif k == 'holm':
                print('   holm', v)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('step', choices=['fetch', 'needs', 'judge', 'mask', 'score'])
    ap.add_argument('--work')
    ap.add_argument('--url')
    ap.add_argument('--judge')
    ap.add_argument('--tag', default='a')
    ap.add_argument('--models', default='all')
    ap.add_argument('--masked', action='store_true', help='judge own and swapped items without place and event names')
    a = ap.parse_args()
    {'fetch': fetch, 'needs': needs, 'judge': judge, 'mask': mask, 'score': score}[a.step](a)


if __name__ == '__main__':
    main()
