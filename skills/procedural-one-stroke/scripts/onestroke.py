#!/usr/bin/env python3
"""One stroke, never lifted: draw a picture from a single hand-placed line, in one of five media.

  python onestroke.py check  heron.stroke                       is it really one line? how long, which parts, any gap
  python onestroke.py look   heron.stroke --out heron.png       the finished sheet (add --grid, --until PART, --crop)
  python onestroke.py film   heron.stroke --out heron.mp4       the line being drawn, with the tool

A .stroke file is the picture: points `x y width [pressure]` on a 1080 x 1350 sheet, in the order the hand makes
them, plus which medium and which paint. This script joins the points with a smooth wrist motion and hands them to a
simulated medium (media/*.c). It places no points of its own. Format: references/media.md.
Needs numpy, scipy, pillow and a C compiler (cc, gcc or clang); ffmpeg for films.
"""
import argparse, ctypes, hashlib, math, os, platform, shutil, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
PW, PH, FPS = 1080, 1350, 30                       # picture units, frames a second
TOOLS = {'oil': 0, 'scratchboard': 1, 'ink': 2, 'pencil': 3, 'watercolour': 4}
CELLS = {'watercolour': 1}                         # cells per output pixel (others 2)
STEP = {'oil': 1.5, 'scratchboard': 0.5, 'ink': 1.5, 'pencil': 0.7, 'watercolour': 1.0}   # longest step of the hand
SHADOW = {'oil': .36, 'scratchboard': .36}
HOLD = {'watercolour': 6.0}                        # seconds the finished sheet stays (wet paper goes on moving)
# absorption per channel; in `mix HEAVY LIGHT share` the first settles into the paper and the second travels
PIGMENTS = {'burnt umber': (.86, 1.50, 2.25), 'burnt sienna': (.42, 1.35, 2.45), 'ultramarine': (2.10, 1.45, .28),
            'phthalo blue': (2.70, 1.22, .42), 'phthalo green': (2.75, .62, 1.05), 'indigo': (2.35, 1.55, .85),
            'quinacridone rose': (.22, 2.10, .95), 'sepia': (1.30, 1.75, 2.15)}
RAINBOW = [(0, '6FF7E8'), (.17, '45C6FF'), (.34, '6A86FF'), (.50, 'B06BFF'), (.64, 'FF62B8'), (.78, 'FF8A5C'), (.90, 'FFC24D'), (1, 'FFE27A')]


def rgb(h):
    h = h.lstrip('#')
    return [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]


# ---------------------------------------------------------------- the stroke file
class Stroke:
    def __init__(self, path):
        self.path, self.medium, self.title, self.seconds, self.seed = Path(path), None, Path(path).stem, None, 20261227
        self.dip = self.lead = None; self.board, self.tilt = RAINBOW, (0.12, 0.94, -0.03)
        self.mix, self.wet, self.pace, self.points = ('burnt umber', 'phthalo blue', .8), [], {}, []
        colour, a, b = {}, np.zeros(3), np.zeros(3)
        load, feed, tempo, part = 1.0, 60.0, 1.0, ''
        for n, line in enumerate(open(path, encoding='utf-8'), 1):
            line = line.split('--')[0].strip()
            if not line:
                continue
            w, *t = line.split()
            try:
                if w == 'medium': self.medium = 'watercolour' if t[0] == 'watercolor' else t[0]
                elif w == 'title': self.title = ' '.join(t)
                elif w == 'seconds': self.seconds = float(t[0])
                elif w == 'seed': self.seed = int(t[0])
                elif w == 'dip': self.dip = float(t[0])
                elif w == 'lead': self.lead = float(t[0])
                elif w == 'board': self.board = [(float(q.split(':')[0]), q.split(':')[1]) for q in t]
                elif w == 'tilt': self.tilt = tuple(map(float, t))
                elif w == 'mix': self.mix = (*(s.strip() for s in ' '.join(t[:-1]).split('+')), float(t[-1]))
                elif w == 'wet': self.wet.append(tuple(map(float, t)))
                elif w in ('color', 'colour'): colour[t[0]] = np.array(rgb(t[1]))
                elif w == 'paint':
                    a, b = colour[t[0]], colour[t[1] if len(t) > 1 else t[0]]
                    feed = float(t[2]) if len(t) > 2 else 60.0
                elif w == 'load': load = float(t[0])
                elif w == 'tempo': tempo = float(t[0])
                elif w == 'part': part = ' '.join(t)
                elif w == 'pace': self.pace[part] = float(t[0])
                else:
                    for p in filter(None, (q.split() for q in line.split(';'))):
                        x, y, wd, *pr = map(float, p)
                        self.points.append((x, y, wd, pr[0] if pr else load, *a, *b, feed, tempo, part, n))
            except (ValueError, KeyError, IndexError) as e:
                sys.exit(f'{path}:{n}: cannot read "{line[:60]}" ({type(e).__name__}: {e})')
        if self.medium not in TOOLS:
            sys.exit(f'{path}: the first line should be `medium NAME`, one of {", ".join(TOOLS)}')
        if len(self.points) < 3:
            sys.exit(f'{path}: a stroke needs at least three points')
        self.parts = list(dict.fromkeys(p[12] for p in self.points))

    def options(self):
        if self.medium == 'scratchboard':
            return [*self.tilt[:2], self.tilt[2]] + [v for at, h in self.board for v in (at, *rgb(h))]
        if self.medium == 'ink': return [self.dip] if self.dip else []
        if self.medium == 'pencil': return [self.lead] if self.lead else []
        if self.medium == 'watercolour': return [*PIGMENTS[self.mix[0]], *PIGMENTS[self.mix[1]], self.mix[2], *(v for w in self.wet for v in w)]
        return []

    def hand(self):
        """Every position of the hand between my points: a centripetal Catmull-Rom curve through all of them, sampled
        at even steps, with the time the hand takes (fast in broad sweeps, slow round tight turns)."""
        P = np.array([p[:12] for p in self.points], float); xy = P[:, :2]; n = len(P); step = 0.5
        ext = np.vstack([2 * xy[0] - xy[1], xy, 2 * xy[-1] - xy[-2]]); out = []
        for i in range(n - 1):
            p0, p1, p2, p3 = ext[i:i + 4]
            d = lambda a, b: max(math.hypot(*(b - a)) ** 0.5, 1e-3)
            t0 = 0; t1 = t0 + d(p0, p1); t2 = t1 + d(p1, p2); t3 = t2 + d(p2, p3)
            m = max(int(math.hypot(*(p2 - p1)) * 1.15 / step), 2); t = np.linspace(t1, t2, m, endpoint=False)[:, None]
            a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1; a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2; b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            c = (t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2
            f = (t - t1) / (t2 - t1); fs = f * f * (3 - 2 * f)
            mixd = lambda k, g: P[i, k] + (P[i + 1, k] - P[i, k]) * g
            out.append(np.hstack([c, mixd(2, fs), mixd(3, f), np.repeat(P[i:i + 1, 4:10], m, 0), np.full((m, 1), P[i, 10]), mixd(11, f), np.full((m, 1), i)]))
        Q = np.vstack(out)
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(Q[:, :2], axis=0).T))]
        cost = np.r_[0, np.cumsum(np.diff(s) / np.clip(Q[:-1, 2] * 0.022, 0.5, STEP[self.medium]))]   # wide marks need fewer steps
        g = np.arange(0, cost[-1], 1.0); j = np.clip(np.searchsorted(cost, g, 'right') - 1, 0, len(Q) - 2)
        f = ((g - cost[j]) / np.maximum(cost[j + 1] - cost[j], 1e-9))[:, None]
        R = Q[j] * (1 - f) + Q[j + 1] * f; R[:, 4:11] = Q[j, 4:11]; idx = Q[j, 12].astype(int)
        dist = np.interp(g, cost, s); dl = np.r_[np.diff(dist), 0.5]
        d1 = np.gradient(R[:, :2], axis=0); ang = np.unwrap(np.arctan2(d1[:, 1], d1[:, 0]))
        k = gaussian_filter1d(np.abs(np.gradient(ang)) / np.maximum(dl, 1e-3), 12)
        v = np.maximum(R[:, 11] * (260 + 15 * R[:, 2]) / (1 + (k * 26) ** 0.8), 30)
        dt = dl / np.exp(gaussian_filter1d(np.log(v), 45))
        if self.pace:                                  # `pace`: seconds a part takes, eased where one runs into the next
            part = np.array([p[12] for p in self.points])[idx]; lf = np.zeros(len(R))
            for name, sec in self.pace.items():
                m = part == name
                if m.any(): lf[m] = np.log(sec / dt[m].sum())
            dt = np.minimum(dt * np.exp(gaussian_filter1d(lf, 220)), 0.02)
        if self.seconds: dt = dt * self.seconds / dt.sum()
        S = np.zeros((len(R), 12), np.float32); S[:, :10] = R[:, :10]; S[:, 10] = 1 - np.exp(-dl * 2.2 / np.maximum(R[:, 10], 1)); S[:, 11] = dt
        return S, np.cumsum(dt), dist, idx


# ---------------------------------------------------------------- the medium
def library():
    src = sorted((HERE / 'media').glob('*.[ch]')); key = hashlib.sha1(b''.join(p.read_bytes() for p in src) + platform.platform().encode()).hexdigest()[:12]
    so = Path(tempfile.gettempdir()) / f'onestroke_{os.getuid() if hasattr(os, "getuid") else 0}_{key}.so'
    if not so.exists():
        tmp = so.with_suffix(f'.{os.getpid()}.so'); log = ''
        for cc in filter(None, [os.environ.get('CC'), 'cc', 'gcc', 'clang']):
            if not shutil.which(cc): continue
            for extra in (['-march=native', '-fopenmp'], ['-fopenmp'], ['-march=native'], []):
                r = subprocess.run([cc, '-O3', '-ffast-math', '-shared', '-fPIC', *extra, *(str(p) for p in src if p.suffix == '.c'), '-o', str(tmp), '-lm'], capture_output=True, text=True)
                if r.returncode == 0:
                    os.replace(tmp, so); break
                log = r.stderr
            if so.exists(): break
        else:
            sys.exit('The media are C and need a compiler (cc, gcc or clang); none of them worked.\n' + log[-800:])
    L = ctypes.CDLL(str(so)); i, f, v = ctypes.c_int, ctypes.c_float, ctypes.c_void_p
    L.os_open.argtypes = [ctypes.c_char_p, i, i, f, i, ctypes.c_uint32, v, i]; L.os_stroke.argtypes = [v, i, i]; L.os_tick.argtypes = [f, i]
    L.os_left.restype = f; L.os_sheet.restype = L.os_picture.restype = v; L.os_state.argtypes = [v, i]; L.os_state.restype = ctypes.c_size_t
    L.os_tool.argtypes = [v, i, i, i, f, v]
    return L


class Sheet:
    """The paper, linen or board, and whatever the line has done to it so far."""
    def __init__(self, st, height=PH, cells=None):
        self.L, self.st = library(), st; k = cells or CELLS.get(st.medium, 2)
        self.h = height; self.w = round(height * PW / PH); self.k = k; self.px = height / PH; s = k * self.px
        o = np.array(st.options(), np.float32)
        self.L.os_open(st.medium.encode(), self.w * k, self.h * k, s, k, st.seed, o.ctypes.data, len(o))
        self.L.os_photo()

    def lay(self, s, look): s = np.ascontiguousarray(s); self.L.os_stroke(s.ctypes.data, len(s), look)
    def tick(self, dt, look): self.L.os_tick(dt, look)
    def left(self): return self.L.os_left()
    def _view(self, p, h, w): return np.ctypeslib.as_array(ctypes.cast(p, ctypes.POINTER(ctypes.c_uint8)), (h, w, 3))
    def picture(self): return self._view(self.L.os_picture(), self.h, self.w)
    def full(self): return self._view(self.L.os_sheet(), self.h * self.k, self.w * self.k)

    def save_state(self, path):
        b = np.empty(self.L.os_state(None, 0), np.uint8); self.L.os_state(b.ctypes.data, 0); tmp = path.with_suffix('.tmp.npy'); np.save(tmp, b); os.replace(tmp, path)

    def load_state(self, path):
        b = np.load(path); self.L.os_state(b.ctypes.data, 1); self.L.os_photo()

    def play(self, S, T, t0, t1, look):
        """The hand from t0 to t1 seconds, and the time that passes for the medium."""
        a, b = np.searchsorted(T, [t0, t1], 'right'); b = len(S) if t1 >= T[-1] else b
        if b > a: self.lay(S[a:b], look)
        self.tick(t1 - t0, look)


# ---------------------------------------------------------------- commands
def check(st):
    S, T, dist, idx = st.hand(); gap = np.hypot(*np.diff(S[:, :2], axis=0).T); part = np.array([p[12] for p in st.points])[idx]
    print(f'{st.title}: {st.medium}, one line of {len(st.points)} points, {dist[-1]:.0f} units long ({dist[-1] / PW:.0f} sheet widths), {T[-1]:.0f} s')
    for name in st.parts:
        m = part == name
        if m.any(): print(f'  {name or "(unnamed)":34s} {sum(p[12] == name for p in st.points):4d} points  {np.ptp(dist[m]):6.0f} units  {S[m, 11].sum():5.1f} s')
    bad = []
    if gap.max() > 2: bad.append(f'the line jumps {gap.max():.1f} units')
    bad += [f'line {p[13]}: a {what} of {p[k]:g} lifts the tool' for p in st.points for k, what in ((2, 'width'), (3, 'pressure')) if p[k] <= 0]
    off = (S[:, 0] < 0) | (S[:, 0] > PW) | (S[:, 1] < 0) | (S[:, 1] > PH)
    if off.any(): bad.append(f'it leaves the sheet at {S[off][0, 0]:.0f}, {S[off][0, 1]:.0f} in "{part[off][0] or "(unnamed)"}"')
    print('  never lifts, never leaves the sheet' if not bad else '  NOT ONE STROKE: ' + '; '.join(bad))
    return not bad


def look(st, a):
    from PIL import Image, ImageDraw
    S, T, dist, idx = st.hand(); end = float(T[-1])
    if a.until:
        last = [i for i, p in enumerate(st.points) if p[12].startswith(a.until)]
        if not last: sys.exit(f'no part starts with "{a.until}"; parts: {", ".join(st.parts)}')
        end = float(T[min(np.searchsorted(idx, last[-1] + 1), len(T) - 1)])
    sh = Sheet(st, a.height, a.cells); still = st.medium in ('ink', 'watercolour'); n = math.ceil(end * FPS)
    for i in range(n): sh.play(S, T, end * i / n, end * (i + 1) / n, 0)
    for i in range(int(a.dry * FPS) if still else 0): sh.tick(1 / FPS, 0)
    sh.L.os_photo(); full = a.full or a.crop; im = Image.fromarray((sh.full() if full else sh.picture()).copy()); q = im.width / PW
    if a.grid:
        d = ImageDraw.Draw(im, 'RGBA'); dark = np.asarray(im).mean() < 90; ink = (255, 255, 255, 70) if dark else (0, 0, 0, 60)
        for v in range(0, PW, 100): d.line([(v * q, 0), (v * q, im.height)], fill=ink); d.text((v * q + 3, 2), str(v), fill=ink[:3] + (200,))
        for v in range(0, PH, 100): d.line([(0, v * q), (im.width, v * q)], fill=ink); d.text((3, v * q + 2), str(v), fill=ink[:3] + (200,))
    if a.crop: im = im.crop([round(float(v) * q) for v in a.crop.split(',')])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); im.save(a.out, quality=93)
    print(f'{a.out}  {im.width}x{im.height}' + (f'  {st.medium} left on the tool: {sh.left():.0%}' if st.medium in ('ink', 'watercolour') else ''))


def film(st, a):
    """Frames are drawn in chunks; after each one the sheet is saved, so a killed run goes on where it stopped."""
    if not check(st): sys.exit(1)
    for p in filter(None, (a.out, a.still)): Path(p).parent.mkdir(parents=True, exist_ok=True)   # before the work, not after it
    S, T, dist, idx = st.hand(); end = float(T[-1]); lead, lift, hold = 1.4, 1.1, HOLD.get(st.medium, 4.5); nf = int((lead + end + lift + hold) * FPS)
    ft = np.arange(nf) / FPS - lead; tc = np.clip(ft, 0, end); g = lambda c, s: gaussian_filter1d(np.interp(tc, T, S[:, c]), s, mode='nearest')
    x, y, w = np.interp(tc, T, S[:, 0]), np.interp(tc, T, S[:, 1]), g(2, 1.2); fx, fy, hx, hy = g(0, 2.2), g(1, 2.2), g(0, 8), g(1, 8)   # fingers, then the hand
    air = np.where(ft < 0, np.clip(-ft / 0.9, 0, 1), np.where(ft > end, np.clip((ft - end) / lift, 0, 1), 0)) ** 1.6
    fed = np.stack([np.interp(tc, T, gaussian_filter1d((S[:, 4 + c] + S[:, 7 + c]) / 2, 260, mode='nearest')) for c in range(3)], 1)
    kind = TOOLS[st.medium]; soft = kind in (0, 2, 4)

    def tool(sh, frame, i):
        if air[i] >= 1 or a.no_tool: return
        up = air[i] * 900; ang = math.atan2(2150 - hy[i], 1700 - hx[i]) + (.22 if kind == 2 else 0); ax, ay = math.cos(ang), math.sin(ang)
        tx, ty = x[i] + ax * up, y[i] + ay * up * .9; ex, ey = tx, ty
        if soft:
            press = 1 if air[i] == 0 else max(0, 1 - air[i] * 12); reach = 118 + (max(0, w[i] - 110) * 1.1 - 34 * min(w[i] / 110, 1)) * press; ex, ey = fx[i] + ax * (up + reach), fy[i] + ay * (up * .9 + reach)
            d = math.hypot(ex - tx, ey - ty)
            if d > reach * 1.25: ex, ey = tx + (ex - tx) / d * reach * 1.25, ty + (ey - ty) / d * reach * 1.25
        ink = .26 + 1.34 * max(sh.left(), 0) ** .85; wq = min(1, .25 + 1.1 * sh.left())   # the hair is as dark as the mark it is making
        paint, body = {0: (fed[i], (.30, .17, .10)), 2: ([p * math.exp(-1.5 * ink) for p in (.95, .94, .90)], (.90, .86, .77)),
                       4: ([math.exp(-wq * .8 * (PIGMENTS[st.mix[0]][c] + st.mix[2] * PIGMENTS[st.mix[1]][c])) for c in range(3)], (.42, .25, .14))}.get(kind, ((0, 0, 0), (0, 0, 0)))
        o = np.array([tx, ty, ex, ey, ang, w[i], air[i], SHADOW.get(st.medium, .26), *paint, *body], np.float32)
        sh.L.os_tool(frame.ctypes.data, sh.w, sh.h, kind, sh.px, o.ctypes.data)

    ff = shutil.which('ffmpeg'); eng = b''.join(p.read_bytes() for p in sorted((HERE / 'media').glob('*')))
    key = hashlib.sha1(st.path.read_bytes() + eng + Path(__file__).read_bytes() + repr((a.height, a.cells, a.no_tool, a.crf, bool(ff))).encode()).hexdigest()[:10]
    wd = Path(a.work) / f'{st.path.stem}_{key}'; wd.mkdir(parents=True, exist_ok=True); per = 10 * FPS; chunks = math.ceil(nf / per)
    seg = [wd / (f'{c:03d}.mp4' if ff else f'{c:03d}.done') for c in range(chunks)]; sh = Sheet(st, a.height, a.cells); start = 0
    for c in range(chunks, 0, -1):
        if (wd / f'sheet_{c:03d}.npy').exists() and all(s.exists() for s in seg[:c]):
            sh.load_state(wd / f'sheet_{c:03d}.npy'); start = c; print(f'going on after {c * 10} s'); break
    clock = lambda i: min(max(ft[i], 0), 1e9)
    for c in range(start, chunks):
        tmp = wd / f'tmp_{c:03d}.mp4'
        if ff:
            enc = subprocess.Popen([ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{sh.w}x{sh.h}', '-r', str(FPS), '-i', '-', '-an', '-c:v', 'libx264', '-crf', str(a.crf), '-preset', a.preset,
                                    '-vf', 'crop=trunc(iw/2)*2:trunc(ih/2)*2,scale=out_color_matrix=bt709:out_range=tv', '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', str(tmp)], stdin=subprocess.PIPE)
        for i in range(c * per, min(nf, (c + 1) * per)):
            if i and ft[i] > 0: sh.play(S, T, clock(i - 1), clock(i), 1)
            frame = sh.picture().copy(); tool(sh, frame, i)
            if ff: enc.stdin.write(frame.tobytes())
            else:
                from PIL import Image
                Image.fromarray(frame).save(wd / f'{i:05d}.png')
        if ff:
            enc.stdin.close()
            if enc.wait(): sys.exit('ffmpeg failed')
            os.replace(tmp, seg[c])
        else: seg[c].touch()
        sh.save_state(wd / f'sheet_{c + 1:03d}.npy'); (wd / f'sheet_{c:03d}.npy').unlink(missing_ok=True); print(f'{min(nf, (c + 1) * per) / FPS:.0f} of {nf / FPS:.0f} s', flush=True)
    if a.still:
        from PIL import Image
        Image.fromarray(sh.full().copy()).save(a.still, quality=93); print(a.still)
    if not ff: print(f'no ffmpeg: the frames are in {wd}'); return
    (wd / 'list.txt').write_text(''.join(f"file '{s.name}'\n" for s in seg))
    subprocess.run([ff, '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', str(wd / 'list.txt'), '-c', 'copy', '-movflags', '+faststart', a.out], check=True); print(a.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = ap.add_subparsers(dest='cmd', required=True)
    for cmd in ('check', 'look', 'film'):
        p = sub.add_parser(cmd); p.add_argument('stroke')
        if cmd == 'check': continue
        p.add_argument('--out', default=None); p.add_argument('--height', type=int, default=PH, help='pixels (1350)')
        p.add_argument('--cells', type=int, default=None, help='simulation cells per pixel: 1 for a fast draft (default 2, watercolour 1)')
        if cmd == 'look':
            p.add_argument('--until', default='', help='stop after the last part whose name starts with this'); p.add_argument('--grid', action='store_true', help='coordinates over the picture')
            p.add_argument('--crop', default='', help='x0,y0,x1,y1 in picture units, at full simulation size'); p.add_argument('--full', action='store_true', help='every simulation cell (2160 x 2700)')
            p.add_argument('--dry', type=float, default=5.0, help='seconds ink and water go on moving after the last point')
        else:
            p.add_argument('--still', default=None, help='also save the finished sheet'); p.add_argument('--work', default='work/onestroke'); p.add_argument('--no-tool', action='store_true')
            p.add_argument('--crf', type=int, default=17); p.add_argument('--preset', default='medium')
    a = ap.parse_args(); st = Stroke(a.stroke)
    if a.cmd == 'check': sys.exit(0 if check(st) else 1)
    a.out = a.out or st.path.stem + ('.png' if a.cmd == 'look' else '.mp4'); (look if a.cmd == 'look' else film)(st, a)


if __name__ == '__main__':
    main()
