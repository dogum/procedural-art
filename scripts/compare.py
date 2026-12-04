#!/usr/bin/env python3
"""Same brief, different models: hand a brief to another model, bring its answer back, show them side by side.

    python scripts/compare.py list
    python scripts/compare.py prompt BRIEF [--model "OpenAI Codex"]   paste-ready instructions for another agent
    python scripts/compare.py add BRIEF PATH --model "OpenAI Codex" --version "gpt-5.x" --via "Codex cloud"
                              [--turns 1] [--date 2026-12-04] [--branch compare/codex/BRIEF] [--notes "..."]
    python scripts/compare.py build                                    write docs/compare/index.html

A brief is compare/briefs/BRIEF.md: a short header (title, kind: canvas | image, output) and the prompt,
word for word as every model receives it. `prompt` wraps it with the rules of the comparison and where
to commit the answer, so the same text can be pasted into any model's session. `add` copies an answer
into docs/compare/BRIEF/, renders it the same way for every model (a canvas file with
skills/procedural-canvas/scripts/render_headless.js: time, page errors, a repeat render; images as they
are), makes a thumbnail and records it in docs/compare/BRIEF/entries.json. An answer that already lives
under docs/ (the canvas gallery) is recorded in place, not copied. `build` writes the page.
"""
import argparse
import datetime
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BRIEFS = os.path.join(ROOT, 'compare', 'briefs')
OUT = os.path.join(ROOT, 'docs', 'compare')
HARNESS = os.path.join(ROOT, 'skills', 'procedural-canvas', 'scripts', 'render_headless.js')


def slug(s):
    return re.sub(r'[^a-z0-9]+', '-', s.lower()).strip('-')


def read_brief(name):
    path = os.path.join(BRIEFS, name + '.md')
    if not os.path.exists(path):
        sys.exit(f"no brief {name!r}; see `compare.py list`")
    text = open(path, encoding='utf-8').read()
    m = re.match(r'---\n(.*?)\n---\n\n?(.*)', text, re.S)
    head = dict(line.split(': ', 1) for line in m.group(1).splitlines() if ': ' in line)
    head['prompt'] = m.group(2).strip()
    head['name'] = name
    return head


def briefs():
    return sorted(f[:-3] for f in os.listdir(BRIEFS) if f.endswith('.md'))


def cmd_list(a):
    for b in briefs():
        h = read_brief(b)
        n = len(load(b))
        print(f"{b:<24} {h['kind']:<7} {n} answer(s)  {h['title']}")


def cmd_prompt(a):
    h = read_brief(a.brief)
    who = slug(a.model) if a.model else 'MODEL'
    branch = f"compare/{who}/{a.brief}"
    where = f"compare/answers/{a.brief}/{who}/"
    avoid = ''
    if h.get('avoid'):
        paths = ', '.join(f'`{p.strip()}`' for p in h['avoid'].split(','))
        avoid = ('\n- This repository already holds an answer to this brief and tools made for it. Do not open, read, run or '
                 f'reuse them: {paths}. Work as if they were not there.')
    print(f"""You are taking part in a side-by-side comparison of models on the same creative brief, for the
repository dogum/procedural-art. Several models get exactly the brief below; their answers are shown next to
each other with credit.

Rules:
- Work only on a new branch named `{branch}` (create it from main). Do not change anything else in the
  repository, and do not open a pull request.
- Do the brief as well as you can. You may render and look at your own output and improve it as many times
  as you like; say at the end roughly how many rounds you did.
- No generative image model, no downloaded images or textures.{avoid}
- Put everything you deliver in `{where}`: the output file(s) the brief asks for, the source code you
  wrote, and a NOTES.md with: the model and version you are, the tool or app you ran in, how long the
  final output takes to render, how many look-and-fix rounds you did, and what you think is weakest.
- Commit with a clear message and push the branch.

The brief ({h['kind']}, output: {h['output']}):

---
{h['prompt']}
---""")


def entries_path(b):
    return os.path.join(OUT, b, 'entries.json')


def load(b):
    p = entries_path(b)
    return json.load(open(p)) if os.path.exists(p) else []


def render_canvas(path, png):
    r = subprocess.run(['node', HARNESS, path, png, '--repeat'], capture_output=True, text=True)
    out = r.stdout + r.stderr
    t = re.search(r': ([\d.]+) s,', out)
    return dict(render_s=float(t.group(1)) if t else None, deterministic='identical' in out,
                page_errors=r.returncode == 3, log=out.strip().splitlines()[-2:])


def thumb(src, dst, width=960):
    from PIL import Image
    im = Image.open(src).convert('RGB')
    im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    im.save(dst, quality=86)
    return im.size


def cmd_add(a):
    h = read_brief(a.brief)
    who = slug(a.model + (' ' + a.version if a.version else ''))
    d = os.path.join(OUT, a.brief)
    os.makedirs(d, exist_ok=True)
    src = os.path.abspath(a.path)
    docs = os.path.join(ROOT, 'docs') + os.sep
    files = []
    if src.startswith(docs) and not os.path.isdir(src):
        rel = os.path.relpath(src, d)                    # already published (the canvas gallery): link to it
        files = [rel]
        main = src
    else:
        dst = os.path.join(d, who)
        rs, rd = os.path.realpath(src), os.path.realpath(dst)
        inside = lambda p, q: p.startswith(q + os.sep)
        if rs == rd:
            pass                                             # already published here: re-index it in place
        elif inside(rs, rd) or inside(rd, rs):
            sys.exit(f"{a.path} overlaps {os.path.relpath(dst, ROOT)}; copy it somewhere else first")
        else:
            if os.path.isdir(dst):
                shutil.rmtree(dst)
            if os.path.isdir(src):
                shutil.copytree(src, dst)
            else:
                os.makedirs(dst)
                shutil.copy2(src, dst)
        for root, _, fs in os.walk(dst):
            for f in sorted(fs):
                files.append(os.path.relpath(os.path.join(root, f), d))
        want = '.html' if h['kind'] == 'canvas' else '.png'
        cands = [f for f in files if f.endswith(want)]
        if not cands:
            sys.exit(f"no {want} file in {a.path}")
        main = os.path.join(d, cands[0])
    e = dict(model=a.model, version=a.version, via=a.via, turns=a.turns, date=a.date or str(datetime.date.today()),
             branch=a.branch, notes=a.notes, files=files, main=os.path.relpath(main, d), bytes=os.path.getsize(main))
    fd, png = tempfile.mkstemp(suffix='.png', dir=d)     # a scratch preview, never an answer's own file
    os.close(fd); os.remove(png)
    if h['kind'] == 'canvas':
        e.update(render_canvas(main, png))
        if not os.path.exists(png):
            sys.exit('the harness did not produce a picture:\n' + '\n'.join(e['log']))
    else:                                                     # images: every PNG of the answer, side by side
        from PIL import Image
        ims = [Image.open(os.path.join(d, x)).convert('RGB') for x in files if x.endswith('.png')]
        hh = min(im.height for im in ims)
        ims = [im.resize((round(im.width * hh / im.height), hh), Image.LANCZOS) for im in ims]
        sheet = Image.new('RGB', (sum(im.width for im in ims) + 12 * (len(ims) - 1), hh), (236, 235, 229))
        x = 0
        for im in ims:
            sheet.paste(im, (x, 0)); x += im.width + 12
        sheet.save(png)
    e['thumb'] = who + '.jpg'
    thumb(png, os.path.join(d, e['thumb']), 960 if h['kind'] == 'canvas' else 1400)
    os.remove(png)
    es = [x for x in load(a.brief) if slug(x['model'] + (' ' + x['version'] if x.get('version') else '')) != who]
    es.append(e)
    json.dump(es, open(entries_path(a.brief), 'w'), indent=1)
    print(f"added {a.model} to {a.brief}: {e['main']}, {e['bytes'] / 1000:.0f} KB"
          + (f", {e['render_s']} s, repeat {'identical' if e['deterministic'] else 'DIFFERS'}" if h['kind'] == 'canvas' else ''))


def cmd_build(a):
    secs = []
    for b in briefs():
        h = read_brief(b)
        es = load(b)
        cards = []
        for e in es:
            facts = [f"{e['bytes'] / 1000:.0f} KB"]
            if e.get('render_s') is not None:
                facts.append(f"{e['render_s']:.1f} s to paint")
                facts.append('same picture every time' if e.get('deterministic') else 'differs between renders')
            if e.get('turns'):
                facts.append(f"{e['turns']} round{'s' if e['turns'] != 1 else ''} of looking")
            who = html.escape(e['model'] + (f" ({e['version']})" if e.get('version') else ''))
            cards.append(f"""      <figure class="entry">
        <a class="frame" href="{b}/{html.escape(e['main'])}"><img src="{b}/{e['thumb']}" alt="{html.escape(h['title'])}, the answer by {who}" loading="lazy"></a>
        <figcaption><b>{who}</b>{(' · ' + html.escape(e['via'])) if e.get('via') else ''}<br>{' · '.join(facts)}{('<br>' + html.escape(e['notes'])) if e.get('notes') else ''}</figcaption>
      </figure>""")
        grid = '\n'.join(cards) or '      <p class="empty">No answers yet. Run <code>python scripts/compare.py prompt ' + b + '</code> and paste it into a model\'s session.</p>'
        secs.append(f"""  <section class="brief" id="{b}">
    <h2>{html.escape(h['title'])}</h2>
    <p class="meta">{h['kind']} · {len(es)} answer{'s' if len(es) != 1 else ''}</p>
    <div class="entries">
{grid}
    </div>
    <details><summary>The brief, as every model received it</summary><pre>{html.escape(h['prompt'])}</pre></details>
  </section>""")
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="description" content="The same creative brief given to different models, word for word, and their answers side by side.">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Cpath d='M2 26 L12 10 L17 17 L21 12 L30 26 Z' fill='%23d8935c'/%3E%3C/svg%3E">
<title>Same brief · procedural-art</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Big+Shoulders+Display:wght@600;800;900&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;1,8..60,400&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet">
<link rel="stylesheet" href="../paint/paint.css">
<style>
.lede{{max-width:64ch;font-size:1.1rem;margin:.6em 0 0}}
.brief{{border-top:1px solid var(--rule);margin-top:clamp(28px,5vw,56px);padding-top:18px}}
.brief h2{{font-family:var(--display);font-weight:800;text-transform:uppercase;font-size:clamp(1.5rem,2.6vw,2.2rem);line-height:.95;margin:0 0 .2em}}
.meta,.entry figcaption{{font-family:var(--mono);font-size:.76rem;color:var(--muted);line-height:1.6}}
.entry figcaption b{{color:var(--ink);font-weight:500}}
.entries{{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,360px),1fr));gap:clamp(14px,2vw,24px);margin-top:12px}}
.entry{{margin:0}} .entry .frame{{display:block}} .entry img{{display:block;width:100%;height:auto}}
.empty{{font-family:var(--mono);font-size:.8rem;color:var(--muted)}}
details{{margin:1em 0}} summary{{cursor:pointer;font-family:var(--mono);font-size:.8rem}}
pre{{white-space:pre-wrap;font-family:var(--mono);font-size:.78rem;line-height:1.55;background:var(--sheet);padding:14px;border-radius:2px;overflow:auto}}
code{{font-family:var(--mono);font-size:.9em}}
</style>
</head>
<body>
<div class="wrap">
  <div class="top"><span><b>procedural-art</b> · same brief</span><nav aria-label="Site"><a href="../">Showcase</a><a href="../canvas/">One file, one landscape</a><a href="https://github.com/dogum/procedural-art">GitHub</a></nav></div>
  <h1>Same brief, <span class="thin">different models</span></h1>
  <p class="lede">Each brief below went to several models word for word, with the same rules: no image model, no downloaded pictures, as many rounds of looking at their own work as they like. Every answer is rendered here by the same harness and shown with credit to the model that made it.</p>
{chr(10).join(secs)}
</div>
</body>
</html>
"""
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, 'index.html'), 'w', encoding='utf-8').write(page)
    print(f"wrote docs/compare/index.html ({len(briefs())} briefs)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('list')
    p = sub.add_parser('prompt'); p.add_argument('brief'); p.add_argument('--model', default=None)
    p = sub.add_parser('add'); p.add_argument('brief'); p.add_argument('path')
    p.add_argument('--model', required=True); p.add_argument('--version', default='')
    p.add_argument('--via', default=''); p.add_argument('--turns', type=int, default=None)
    p.add_argument('--date', default=None); p.add_argument('--branch', default=''); p.add_argument('--notes', default='')
    sub.add_parser('build')
    a = ap.parse_args()
    dict(list=cmd_list, prompt=cmd_prompt, add=cmd_add, build=cmd_build)[a.cmd](a)


if __name__ == '__main__':
    main()
