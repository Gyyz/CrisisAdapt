#!/usr/bin/env python3
"""Make the 2-minute demo video from the running web page.

The page is driven by a headless browser and captured frame by frame, so every
screen is the real output of the server; captions are drawn under the page.
The wait for the model is cut, and the caption gives the measured time.

    python scripts/make_demo_video.py --url http://127.0.0.1:5001 --out demo.mp4

Needs ffmpeg, pillow and playwright with its chromium, and a server that has a
model connected. It stores two crises, so run it on a copy of the database.
The model's items differ between runs; the caption says so.
"""
import argparse
import json
import os
import subprocess
import tempfile
import textwrap
import time

from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

W, H, BAND = 1920, 1080, 150          # the page gets the 930 rows above the caption band
SCALE, FPS = 1.5, 30
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf'
CRISIS = {
    'name': 'Dengue outbreak in Delhi', 'start': '2026-09-01', 'location': 'Delhi, India',
    'desc': ('A large dengue outbreak in Delhi. Case counts are believed to be heavily underreported in '
             'informal settlements, where residents rely on unregistered private clinics. There are '
             'inter-agency reporting gaps between the municipal corporations, the state health department '
             'and the national vector-borne disease programme. Fogging coverage is uneven.'),
}
LATER = {
    'name': 'Dengue outbreak in Mumbai', 'start': '2026-10-05', 'location': 'Mumbai, India',
    'desc': ('Dengue cases are rising fast in Mumbai after late monsoon rain. '
             'Hospitals in the eastern suburbs report bed shortages.'),
}
OVERLAY = """() => {
  const c = document.createElement('div'); c.id = 'vcur';
  c.style.cssText = 'position:fixed;z-index:99999;left:900px;top:560px;width:22px;height:22px;margin:-11px 0 0 -11px;border-radius:50%;background:rgba(234,88,12,.45);border:2px solid #ea580c;pointer-events:none';
  const b = document.createElement('div'); b.id = 'vbox';
  b.style.cssText = 'position:absolute;z-index:99998;border:3px solid #ea580c;border-radius:8px;pointer-events:none;display:none';
  document.body.append(c, b);
}"""


def font(size, bold=False):
    return ImageFont.truetype(FONT % ('-Bold' if bold else ''), size)


class Film:
    def __init__(self, page, work):
        self.page, self.work = page, work
        self.frames, self.t, self.n = [], 0.0, 0
        self.text, self.cues, self.cur = '', [], [900, 560]

    def caption(self, text):
        if self.cues:
            self.cues[-1][1] = self.t
        self.text = text
        self.cues.append([self.t, None, text])

    def add(self, img, dur):
        path = os.path.join(self.work, f'{self.n:05d}.png')
        img.save(path, compress_level=1)
        self.frames.append((path, dur))
        self.n += 1
        self.t += dur

    def shot(self, dur):
        raw = os.path.join(self.work, 'raw.png')
        self.page.screenshot(path=raw)
        img = Image.new('RGB', (W, H), '#0f172a')
        img.paste(Image.open(raw).convert('RGB'), (0, 0))
        d = ImageDraw.Draw(img)
        # Two lines of about equal length, so no single word is left over.
        lines = textwrap.wrap(self.text, 88)
        if len(lines) > 1:
            width = len(self.text) // 2
            while len(textwrap.wrap(self.text, width)) > 2:
                width += 1
            lines = textwrap.wrap(self.text, width)
        assert len(lines) <= 2, self.text
        y = H - BAND + (BAND - 48 * len(lines)) // 2
        for line in lines:
            d.text((W / 2, y), line, font=font(34), fill='white', anchor='ma')
            y += 48
        self.add(img, dur)

    def hold(self, sec):
        # Long holds are for reading: a bit more time, and no cursor over the text.
        if sec >= 3:
            self.page.evaluate('document.getElementById("vcur").style.opacity=0')
            sec *= 1.22
        self.shot(round(sec * FPS) / FPS)
        self.page.evaluate('document.getElementById("vcur").style.opacity=1')

    def card(self, rows, sec):
        img = Image.new('RGB', (W, H), '#0f172a')
        d = ImageDraw.Draw(img)
        y = (H - sum(r[3] for r in rows)) // 2
        for text, size, colour, step in rows:
            d.text((W / 2, y), text, font=font(size, size >= 44), fill=colour, anchor='ma')
            y += step
        if self.cues and self.cues[-1][1] is None:
            self.cues[-1][1] = self.t
        self.add(img, sec)

    def move(self, sel, sec=0.5):
        b = self.page.locator(sel).first.bounding_box()
        x, y = b['x'] + min(b['width'] / 2, 160), b['y'] + b['height'] / 2
        x0, y0 = self.cur
        n = int(sec * FPS / 2)
        for i in range(1, n + 1):
            k = i / n
            k = k * k * (3 - 2 * k)
            self.page.evaluate('([x,y])=>{const c=document.getElementById("vcur");c.style.left=x+"px";c.style.top=y+"px"}',
                               [x0 + (x - x0) * k, y0 + (y - y0) * k])
            self.shot(2 / FPS)
        self.cur = [x, y]

    def box(self, sel=None, pad=4):
        """Outline an element (page coordinates), or remove the outline."""
        self.page.evaluate("""([s,p])=>{const b=document.getElementById('vbox'); if(!s){b.style.display='none';return}
            const r=document.querySelector(s).getBoundingClientRect();
            Object.assign(b.style,{display:'block',left:r.left+scrollX-p+'px',top:r.top+scrollY-p+'px',width:r.width+2*p+'px',height:r.height+2*p+'px'})}""", [sel, pad])

    def type(self, sel, text, sec):
        n = max(1, int(sec * FPS / 2))
        self.page.click(sel)
        for i in range(1, n + 1):
            self.page.fill(sel, text[:round(len(text) * i / n)])
            self.shot(2 / FPS)

    def scroll(self, sel, sec=0.9, offset=20):
        self.page.evaluate('document.getElementById("vcur").style.opacity=0')
        y0 = self.page.evaluate('scrollY')
        y1 = self.page.evaluate('([s,o])=>Math.max(0,Math.min(document.querySelector(s).getBoundingClientRect().top+scrollY-o,document.documentElement.scrollHeight-innerHeight))', [sel, offset])
        n = int(sec * FPS)
        for i in range(1, n + 1):
            k = i / n
            k = k * k * (3 - 2 * k)
            self.page.evaluate('y=>window.scrollTo(0,y)', y0 + (y1 - y0) * k)
            self.shot(1 / FPS)

    def build(self, sel):
        """Click a button that builds a checklist; return the reply and its time."""
        t = time.time()
        with self.page.expect_response('**/api/aspects/intelligent', timeout=600000) as r:
            self.page.click(sel)
            self.page.wait_for_timeout(250)
            self.shot(0.8)
        data = r.value.json()
        sec = time.time() - t
        self.page.wait_for_timeout(500)
        return data, sec


def film(page, work, url):
    f = Film(page, work)
    page.goto(url)
    page.wait_for_function("document.getElementById('stored-count').textContent && document.querySelector('.model-note').textContent")
    assert 'Model connected' in page.locator('.model-note').first.inner_text(), 'no model connected'
    page.evaluate(OVERLAY)

    f.card([('CrisisAdapt', 84, 'white', 130),
            ('A crisis preparedness checklist generator', 44, '#cbd5e1', 62),
            ('that still works without a language model', 44, '#cbd5e1', 110),
            ('System demonstration', 30, '#94a3b8', 40)], 3)

    f.caption('The user describes a crisis in a few sentences. Example: an invented dengue outbreak in Delhi.')
    f.hold(1.8)
    f.move('#crisis-name', 0.4)
    f.type('#crisis-name', CRISIS['name'], 1.0)
    page.select_option('#crisis-type', 'Infectious Disease')
    f.hold(0.4)
    page.fill('#crisis-start', CRISIS['start'])
    f.hold(0.3)
    f.type('#crisis-location', CRISIS['location'], 0.6)
    page.select_option('#crisis-severity', '4')
    f.hold(0.4)
    f.type('#crisis-desc', CRISIS['desc'], 4.0)
    f.caption('The text says that cases are under-reported and that there are reporting gaps between agencies.')
    f.hold(4)

    f.caption('First run: rules only. No language model is called, and the result is the same every time.')
    f.move('#crisis-rules-only', 0.6)
    page.check('#crisis-rules-only')
    f.hold(1.8)
    f.move('#quick-crisis-form button[type=submit]', 0.5)
    rules, _ = f.build('#quick-crisis-form button[type=submit]')
    assert rules['model_status'] == 'not_requested', rules['model_status']
    n = len(rules['display']['checklist'])
    f.scroll('#layer-display')
    f.box('#stage-sources')
    f.caption(f'The checklist is ready at once: {n} items. The page states which component produced each part.')
    f.hold(4.5)
    f.box()

    f.caption('Layer 1: eight universal aspects. Layer 2: aspects for this type of crisis, here mosquito-borne disease.')
    f.scroll('#layer-display > .card:nth-of-type(3)')
    f.hold(5)
    f.caption('Layer 3 and the warnings depend on the description. Each badge names the source: template or rule.')
    f.box('#ranked-checklist li:nth-child(12)')
    f.hold(5)
    f.box()

    f.caption('The action plan orders the first action of each item by time, and names the item it belongs to.')
    f.scroll('#layer-display > .card:nth-of-type(4)')
    f.hold(5)

    f.caption('Warnings point to problems that are easy to overlook. Each one quotes the sentence that triggered it.')
    f.scroll('#gap-aspects', offset=90)
    f.box('#gap-aspects > :nth-child(2)')
    f.hold(6)
    f.box()

    f.caption('The crisis is compared with the most similar past crises in our database of 619 records.')
    f.scroll('#similar-crises', offset=110)
    f.box('#similar-crises')
    f.hold(4.5)
    f.box()

    f.caption('Second run: the same crisis with a local 7B model (Qwen 2.5). It runs on the user\'s own server.')
    f.scroll('header', 0.7)
    f.move('#aspects-rules-only', 0.5)
    page.uncheck('#aspects-rules-only')
    f.hold(2)
    f.move('#predict-aspects', 0.4)
    model, sec = f.build('#predict-aspects')
    assert model['model_status'] == 'used', model['model_status']
    f.caption(f'This run took {sec:.0f} seconds; the wait is cut from the video.')
    f.scroll('#layer-display')
    f.box('#stage-sources')
    f.hold(3.5)
    f.box()

    items = model['display']['checklist']
    llm = [i for i, x in enumerate(items, 1) if x['provenance'] == 'llm']
    f.caption(f'The fixed layers stay the same. The model proposed {len(llm)} items; each has a "Model" badge.')
    f.scroll(f'#ranked-checklist li:nth-child({max(1, llm[0] - 5)})')
    f.box(f'#ranked-checklist li:nth-child({llm[0]})')
    f.hold(4.5)
    f.caption('Model items are proposals and change from run to run. '
              'Some repeat or misread the text, so a planner must review them.')
    f.hold(4.5)
    f.box()

    f.scroll('#layer-display > .card:nth-of-type(3)')
    f.move('#checklist-order', 0.5)
    page.select_option('#checklist-order', 'priority')
    f.caption('The model can also rank the list. This is only an option: layer order scored better in our evaluation.')
    f.hold(5.5)

    f.scroll('header', 0.7)
    f.move('[data-page=crises]', 0.4)
    page.click('[data-page=crises]')
    page.select_option('#filter-status', 'active')
    page.click('#apply-filters')
    page.wait_for_timeout(800)
    f.caption('The new crisis and its checklist are saved, so the collection of cases grows with use. '
              'Entries can be deleted one by one, or all at once.')
    f.box('#crises-table')
    f.hold(3.6)
    f.box()

    page.click('[data-page=dashboard]')
    page.fill('#crisis-name', LATER['name'])
    page.select_option('#crisis-type', 'Infectious Disease')
    page.fill('#crisis-start', LATER['start'])
    page.fill('#crisis-location', LATER['location'])
    page.select_option('#crisis-severity', '3')
    page.fill('#crisis-desc', LATER['desc'])
    page.check('#crisis-rules-only')
    f.caption('A later crisis: a dengue outbreak in Mumbai, entered in the same way.')
    f.hold(2.6)
    later, _ = f.build('#quick-crisis-form button[type=submit]')
    assert any(c.get('entered_here') and c['name'] == CRISIS['name'] for c in later['similar_crises']), later['similar_crises']
    f.scroll('#similar-crises', offset=110)
    f.box('#similar-crises')
    f.caption('The saved Delhi case is now retrieved as a similar past crisis. '
              'It is marked as entered here and unchecked.')
    f.hold(5.5)
    f.box()

    f.card([('What CrisisAdapt offers', 52, 'white', 110),
            ('A complete checklist with no model at all, in about 40 ms', 36, '#86efac', 70),
            ('Every item shows what wrote it: template, rule or model', 36, '#86efac', 70),
            ('Reported problems named, by two judge models (104 crises):', 32, 'white', 56),
            ('constant list 36% / 22%     no model 43% / 34%     7B model 46% / 40%', 36, '#86efac', 100),
            ('A direct prompt ties with the system at 7B and names more at 27B.', 30, '#cbd5e1', 50),
            ('Not shown yet: usefulness to practitioners.', 30, '#cbd5e1', 50),
            ('Next: an agent that monitors reports and drafts updates for a person to confirm.', 30, '#cbd5e1', 70),
            ('Research prototype, not an operational tool. Details are in the paper.', 30, '#fdba74', 40)], 10)
    return f, {'items_rules': n, 'items_model': len(items), 'model_items': len(llm), 'model_seconds': round(sec, 1)}


def stamp(t):
    ms = round(t * 1000)
    return f'{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--url', default='http://127.0.0.1:5001')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as work, sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={'width': int(W / SCALE), 'height': int((H - BAND) / SCALE)},
                                device_scale_factor=SCALE)
        errors = []
        page.on('pageerror', lambda e: errors.append(str(e)))
        f, info = film(page, work, a.url)
        browser.close()
        assert not errors, errors
        assert f.t <= 119, f'{f.t:.1f} s is too long'
        listing = os.path.join(work, 'frames.txt')
        with open(listing, 'w') as fh:
            for path, dur in f.frames:
                fh.write(f"file '{path}'\nduration {dur:.6f}\n")
            fh.write(f"file '{f.frames[-1][0]}'\n")
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', listing,
                        '-vf', f'fps={FPS},format=yuv420p', '-t', f'{f.t:.3f}', '-c:v', 'libx264', '-crf', '18',
                        '-preset', 'slow', '-movflags', '+faststart', a.out], check=True)
        with open(os.path.splitext(a.out)[0] + '.srt', 'w') as fh:
            for i, (s, e, text) in enumerate(f.cues, 1):
                fh.write(f'{i}\n{stamp(s)} --> {stamp(e or f.t)}\n{text}\n\n')
    print(json.dumps({'seconds': round(f.t, 1), **info}))


if __name__ == '__main__':
    main()
