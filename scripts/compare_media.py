#!/usr/bin/env python3
"""Social pieces for a comparison: a grid image and a short video, one row per model.

    python scripts/compare_media.py grid  BRIEF --out grid.jpg [--width 2400] [--title "..."]
    python scripts/compare_media.py video BRIEF --out compare.mp4 [--size 1080x1350] [--seconds 3]

Reads docs/compare/BRIEF/entries.json (see scripts/compare.py). An image answer contributes each of its PNGs
(in name order, so charcoal-crow/dog/frog line up across models); a canvas answer contributes its thumbnail.
The grid puts one model per row with its name on the left. The video shows each subject with every model's
answer in turn and then all of them together, with the model's name on each panel. Needs Pillow; the video
needs ffmpeg. Labels use the DejaVu fonts if installed, else Pillow's default font.
"""
import argparse
import json
import os
import subprocess

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER, INK, MUTED = (236, 235, 229), (28, 34, 42), (93, 101, 110)


def font(size, bold=False):
    for p in (f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf",
              f"/Library/Fonts/Arial{' Bold' if bold else ''}.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def rows(brief):
    d = os.path.join(ROOT, 'docs', 'compare', brief)
    out = []
    for e in json.load(open(os.path.join(d, 'entries.json'))):
        pngs = sorted(f for f in e['files'] if f.endswith('.png'))
        paths = [os.path.normpath(os.path.join(d, f)) for f in pngs] or [os.path.join(d, e['thumb'])]
        name = e['model'] + (f" ({e['version']})" if e.get('version') else '')
        out.append((name, e.get('notes', ''), [Image.open(p).convert('RGB') for p in paths]))
    return out


def fit(im, w, h):
    s = min(w / im.width, h / im.height)
    im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    c = Image.new('RGB', (w, h), PAPER)
    c.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
    return c


def cmd_grid(a):
    R = rows(a.brief)
    cols = max(len(r[2]) for r in R)
    label = int(a.width * 0.16)
    gap = max(8, a.width // 200)
    cw = (a.width - label - gap * (cols + 1)) // cols
    ch = round(cw * max(im.height / im.width for r in R for im in r[2]))
    top = min(int(cw * 0.22), int(a.width * 0.08)) if a.title else gap
    H = top + len(R) * (ch + gap) + gap
    g = Image.new('RGB', (a.width, H), PAPER)
    dr = ImageDraw.Draw(g)
    if a.title:
        size = int(top * 0.42)
        while size > 12 and dr.textlength(a.title, font=font(size, True)) > a.width - 4 * gap:
            size -= 2                                      # the title fits the width
        dr.text((gap * 2, top * 0.25), a.title, fill=INK, font=font(size, True))
    for i, (name, notes, ims) in enumerate(R):
        y = top + i * (ch + gap)
        f = font(max(14, label // 9), True)
        words, line, lines = name.split(), '', []
        for w_ in words:                                   # wrap the name into the label column
            t = (line + ' ' + w_).strip()
            if dr.textlength(t, font=f) > label - 3 * gap and line:
                lines.append(line); line = w_
            else:
                line = t
        lines.append(line)
        for k, ln in enumerate(lines):
            dr.text((gap * 2, y + ch / 2 - len(lines) * f.size * 0.6 + k * f.size * 1.2), ln, fill=INK, font=f)
        for j, im in enumerate(ims):
            g.paste(fit(im, cw, ch), (label + gap + j * (cw + gap), y))
    g.save(a.out, quality=90)
    print(f"wrote {a.out}  {g.size[0]}x{g.size[1]}  {len(R)} models x {cols}")


def panel(im, name, W, H):
    """The picture as large as fits, with the model's name just above it, centred in W x H."""
    f = font(max(12, min(int(H * 0.04), int(W * 0.06))), True)
    lh = int(f.size * 1.6)
    s = min(W / im.width, (H - lh) / im.height)
    pic = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    out = Image.new('RGB', (W, H), PAPER)
    y0 = (H - lh - pic.height) // 2
    out.paste(pic, ((W - pic.width) // 2, y0 + lh))
    ImageDraw.Draw(out).text(((W - pic.width) // 2 + 4, y0 + lh * 0.15), name, fill=INK, font=f)
    return out


def cmd_video(a):
    R = rows(a.brief)
    W, H = (int(v) for v in a.size.split('x'))
    cols = max(len(r[2]) for r in R)
    frames = []
    for j in range(cols):                                  # each subject, every model in turn
        for name, _, ims in R:
            if j < len(ims):
                frames.append(panel(ims[j], name, W, H))
    n = len(R)                                             # then all models together, one subject at a time
    for j in range(cols):
        tile = Image.new('RGB', (W, H), PAPER)
        portrait = all(ims[j].height >= ims[j].width for _, _, ims in R if j < len(ims))
        for i, (name, _, ims) in enumerate(R):                # side by side for tall pictures, stacked for wide ones
            if j >= len(ims):
                continue
            if portrait:
                cw = W // n
                tile.paste(panel(ims[j], name, cw, H), (i * cw, 0))
            else:
                rh = H // n
                tile.paste(panel(ims[j], name, W, rh), (0, i * rh))
        frames.append(tile)
    fps, hold, fade = 30, a.seconds, 0.5
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                           '-r', str(fps), '-i', '-', '-pix_fmt', 'yuv420p', '-crf', '20', '-movflags', '+faststart', a.out],
                          stdin=subprocess.PIPE)
    k = 0
    for i, fr in enumerate(frames):                       # hold each panel, then cross-fade to the next
        nxt = frames[i + 1] if i + 1 < len(frames) else fr
        raw = fr.tobytes()
        for t in range(int(hold * fps)):
            ff.stdin.write(raw); k += 1
        for t in range(int(fade * fps)):
            ff.stdin.write(Image.blend(fr, nxt, (t + 1) / (fade * fps)).tobytes()); k += 1
    ff.stdin.close()
    if ff.wait():
        raise SystemExit('ffmpeg failed')
    print(f"wrote {a.out}  {W}x{H}  {k / fps:.0f} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('grid'); p.add_argument('brief'); p.add_argument('--out', required=True)
    p.add_argument('--width', type=int, default=2400); p.add_argument('--title', default='')
    p = sub.add_parser('video'); p.add_argument('brief'); p.add_argument('--out', required=True)
    p.add_argument('--size', default='1080x1350'); p.add_argument('--seconds', type=float, default=2.5)
    a = ap.parse_args()
    dict(grid=cmd_grid, video=cmd_video)[a.cmd](a)


if __name__ == '__main__':
    main()
