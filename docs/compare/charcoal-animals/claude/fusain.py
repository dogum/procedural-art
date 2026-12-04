"""fusain: charcoal and graphite on paper, drawn stroke by stroke.

    from fusain import *
    s = Sheet(1200, 1600, seed=3)
    s.hatch(body, tone=shadow, flow=flow, spacing=0.012, length=0.08)     # tone from many strokes
    s.contour(body, weight=1 - light)                                      # lost where the light hits it
    s.stroke([[(0.40, 0.70), (0.46, 0.74)]], pressure=1.0, width=0.004)  # an accent
    s.smudge(shadow_under, amount=0.6)
    s.save('out.png')

What is simulated (nothing here filters a finished picture):

  paper     a sheet with tooth: a height field of grain (fine fibres and a coarser cockle).
            The paper is the light; nothing white is ever drawn.
  stick     a stroke is a stick of charcoal (or a graphite lead) pulled along a path. Laid on
            its side it is a broad band with streaks that run the length of the stroke (the
            stick's own worn face); on its tip it is a line. Pressure rises where the stick
            lands, holds, and lifts off at the end; the path wobbles a little.
  deposit   charcoal catches on the tooth: a light touch marks only the crowns of the grain,
            pressing harder fills the valleys. Passes add up and saturate: the same place
            cannot get blacker than the stick.
  hands     smudging (a finger or a stump) moves charcoal along a direction, lifts a little
            and fills the valleys, so smudged tone is smooth. The eraser lifts it again.

Coordinates are in picture units like atelier: x from 0 to width/height, y from 0 (top) to 1;
sizes are fractions of the picture height. Fields (masks, tones, flow angles) are H x W arrays.

numpy, scipy and pillow only (ffmpeg for the process film). See ../references/fusain.md.
"""
import os
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from atelier import (F32, blur, fill, rgb, sd_box, sd_circle, sd_curve, sd_ellipse, sd_poly,  # noqa: E402,F401
                     sd_segment, smin, smoothstep, value_noise, curve, along, across, light_dir)

PAPERS = {
    'grey': ((0.865, 0.858, 0.832), 1.0),        # a warm light grey drawing paper (the default)
    'ingres': ((0.890, 0.872, 0.826), 1.15),     # laid, cream, more tooth
    'white': ((0.955, 0.950, 0.935), 0.8),       # cartridge
}
STICKS = {
    'vine': dict(color=(0.115, 0.112, 0.118), cap=1.9, soft=1.0, grain=1.0),       # soft willow charcoal
    'compressed': dict(color=(0.07, 0.068, 0.072), cap=2.6, soft=0.7, grain=0.8),  # deep black, fills more
    'graphite': dict(color=(0.22, 0.225, 0.24), cap=1.4, soft=0.6, grain=0.7),     # silvery, sheen
}


def _noise1(n, scale, rng):
    """A smooth 1-D random signal of n samples, features about `scale` samples apart, -1..1."""
    k = max(2, int(n / max(scale, 1e-3)) + 3)
    v = rng.uniform(-1, 1, k)
    t = np.linspace(0, k - 3, n)
    i = np.clip(t.astype(int), 0, k - 2)
    f = t - i
    f = f * f * (3 - 2 * f)
    return (v[i] * (1 - f) + v[i + 1] * f).astype(F32)


class Sheet:
    """A sheet of drawing paper and a stick.

    Sheet(width, height, seed=1, paper='grey', stick='vine', tooth=1.0, film=False)
    paper   a name in PAPERS or an (r, g, b) colour
    stick   'vine' (soft charcoal), 'compressed' or 'graphite'; any call can change it
    tooth   how rough the paper is (0.5 smooth .. 1.6 rough)
    """

    def __init__(self, width, height, seed=1, paper='grey', stick='vine', tooth=1.0, film=False, log=True):
        self.W, self.H, self.seed = int(width), int(height), seed
        self.rng = np.random.default_rng(seed)
        col, t0 = PAPERS.get(paper, (None, 1.0)) if isinstance(paper, str) else (None, 1.0)
        self.paper = np.asarray(col if col is not None else rgb(paper), F32)
        self.tooth_amount = tooth * t0
        H, W = self.H, self.W
        y, x = np.mgrid[0:H, 0:W].astype(F32)
        self.x, self.y = x / H, y / H
        prng = np.random.default_rng(seed * 7919 + 11)
        fine = value_noise(H, W, max(1.5, 0.0017 * H), prng, octaves=2)
        fib = value_noise(H, W, max(2.5, 0.0045 * H), prng, octaves=2)
        cockle = value_noise(H, W, 0.05 * H, prng, octaves=2)
        t = 0.62 * fine + 0.30 * fib + 0.08 * cockle
        t = (t - t.mean()) / (t.std() + 1e-6)
        # as a rank 0..1, so a pressure of p touches about the top p of the grain
        r = np.empty(t.size, F32)
        r[np.argsort(t, axis=None)] = np.linspace(0, 1, t.size, dtype=F32)
        self.tooth = r.reshape(H, W)
        self.d = np.zeros((H, W), F32)          # charcoal on the sheet
        self.set_stick(stick)
        self._film = [] if film else None
        self._log = log
        self.n_strokes = 0

    # ---- the stick -------------------------------------------------------------------
    def set_stick(self, stick):
        self.stick = stick
        self._st = STICKS[stick]

    # ---- laying strokes --------------------------------------------------------------
    def _lay(self, paths, widths, pressures, side, texture=1.0, land=0.35, taper=0.3, start_taper=0.06,
             wobble=0.0, edge=0.12, runout=0.0, core=0.0, streaky=1.0, feather=0.0, load=1.0):
        """Lay strokes. paths: list of (K, 2) arrays in pixels. Everything per stroke.
        core     how much darker the middle of the band is than its edges (the stick pressed
                 harder along its middle; the edges, pressed less, catch only the crowns of the grain)
        streaky  how strongly the stick's worn face streaks the band (1 = a worn stick, 0 = even)
        feather  how far in from the edge the band fades (a fraction of its width)
        load     how much charcoal comes off per pass (a stick laid flat and pressed gives more)"""
        rng = self.rng
        H, W = self.H, self.W
        tooth = self.tooth
        st = self._st
        xs, ys, vs = [], [], []
        step = 0.55
        for P, w, pr, sd in zip(paths, widths, pressures, side):
            P = np.asarray(P, F32)
            if len(P) < 2:
                continue
            seg = np.hypot(*np.diff(P, axis=0).T)
            cum = np.concatenate([[0], np.cumsum(seg)])
            L = float(cum[-1])
            if L < 0.8:
                continue
            nu = max(2, int(L / step) + 1)
            u = np.linspace(0, L, nu, dtype=F32)
            px = np.interp(u, cum, P[:, 0]).astype(F32)
            py = np.interp(u, cum, P[:, 1]).astype(F32)
            tx = np.gradient(px)
            ty = np.gradient(py)
            tn = np.hypot(tx, ty) + 1e-6
            nx, ny = -ty / tn, tx / tn
            if wobble:
                wb = _noise1(nu, max(6.0, L / 3), rng) * wobble * max(w, 2.0)
                px, py = px + nx * wb, py + ny * wb
            ww = max(float(w), 0.8)
            nv = max(1, int(ww / step) + 1)
            v = (np.linspace(-0.5, 0.5, nv, dtype=F32) if nv > 1 else np.zeros(1, F32))
            un = u / L
            # pressure along the stroke: lands (a darker start), holds, lifts off
            prof = (smoothstep(0, max(start_taper, 1e-3), un) * (1 + land * np.exp(-un / 0.07))
                    * (1 - smoothstep(1 - taper, 1.0, un) * 0.95) * (1 - runout * un))
            prof = prof * (1 + 0.18 * _noise1(nu, max(8.0, L / 5), rng))
            # the stick's worn face: streaks that run the whole length of the stroke
            if sd:
                streak = 1 - streaky * 0.38 * (1 - _noise1(nv, max(1.2, nv / (3 + rng.uniform(0, 5))), rng))
                streak *= 1 - 0.5 * streaky * texture * (rng.random(nv) < 0.12)
            else:
                streak = np.ones(nv, F32)
            ragged = edge * (1 + _noise1(nu, max(5.0, L / 8), rng))
            ev = np.abs(v)[None, :]
            edge_f = 1 - smoothstep(0.5 - np.maximum(ragged, 0.02)[:, None] - 0.06 - feather, 0.5, ev)
            cross = (1 - core) + core * np.maximum(np.cos(np.pi * np.clip(np.nan_to_num(ev), 0, 0.5)), 0) ** 0.8
            # the band narrows a little where the stick lifts off
            width_f = 0.55 + 0.45 * smoothstep(0, 0.25, un) * (1 - 0.5 * smoothstep(0.7, 1.0, un))
            vv = v[None, :] * ww * width_f[:, None]
            X = px[:, None] + nx[:, None] * vv
            Y = py[:, None] + ny[:, None] * vv
            a = pr * prof[:, None] * streak[None, :] * edge_f * cross
            xs.append(X.ravel())
            ys.append(Y.ravel())
            vs.append(a.ravel().astype(F32))
            self.n_strokes += 1
        if not xs:
            return
        X = np.concatenate(xs)
        Y = np.concatenate(ys)
        A = np.concatenate(vs)
        x0 = np.floor(X).astype(np.int64)
        y0 = np.floor(Y).astype(np.int64)
        fx = (X - x0).astype(F32)
        fy = (Y - y0).astype(F32)
        gr = 0.42 * st['grain'] * self.tooth_amount
        # a light touch catches only the crowns of the grain; pressing harder fills the valleys
        th = 1.0 - np.clip(A, 0, 1.6) * 0.95
        tt = tooth.ravel()
        inc = np.zeros(H * W, F32)
        for ddx, ddy, wgt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            ix, iy = x0 + ddx, y0 + ddy
            ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H) & (A > 1e-4)
            idx = iy[ok] * W + ix[ok]
            t = tt[idx]
            a_ = A[ok]
            # pressed hard, the stick fills the valleys too: grain shows where the pressure drops
            floor = 0.2 + 0.65 * smoothstep(0.55, 1.15, a_)
            contact = (floor + (1 - floor) * smoothstep(th[ok] - gr, th[ok] + gr, t)) * np.minimum(a_, 1.4) * load
            inc += np.bincount(idx, weights=contact * wgt[ok] * (step * step) * 1.1, minlength=H * W).astype(F32)
        # the dust spreads a little into the grain around where it lands
        inc = ndi.gaussian_filter(inc.reshape(H, W), 0.00035 * H)
        cap = st['cap']
        self.d = cap - (cap - self.d) * np.exp(-inc / cap)
        self._frame()

    def stroke(self, lines, pressure=0.8, width=0.006, side=False, wobble=0.15, taper=0.3, land=0.35, texture=1.0,
               broad=False):
        """Deliberate strokes: each line is a list of (x, y) in picture units, drawn once in order.
        width is a fraction of the picture height (the stick's tip, or its side when side=True)."""
        H = self.H
        n = len(lines)
        ws = np.broadcast_to(np.asarray(width, F32), (n,)) * H
        ps = np.broadcast_to(np.asarray(pressure, F32), (n,))
        paths = []
        for ln in lines:
            P = np.asarray(ln, F32) * H
            if len(P) > 2:
                P = np.asarray(curve([tuple(p) for p in P], n=max(6, int(np.hypot(*np.ptp(P, 0)) / 6))), F32)
            paths.append(P)
        extra = dict(core=0.8, streaky=0.3, feather=0.2, edge=0.2, load=1.35) if broad else {}
        self._lay(paths, ws, ps, [side or broad] * n, texture=texture, land=land, taper=taper, wobble=wobble, **extra)

    def trace(self, seeds, flow, length, mask=None, step=None, bend=1.0, stop=0.25, reverse=False, offset=None):
        """Paths from seed points (N x 2, pixels) along an angle field (radians, H x W or a number):
        each grows forwards a pixel step at a time and stops at `length` px or when it leaves the mask."""
        H, W = self.H, self.W
        seeds = np.asarray(seeds, F32).reshape(-1, 2)
        N = len(seeds)
        lens = np.broadcast_to(np.asarray(length, F32), (N,)).copy()
        stp = step or max(1.5, float(np.median(lens)) / 14)
        K = int(np.ceil(lens.max() / stp)) + 1
        flow_f = np.asarray(flow, F32)
        field = flow_f.ndim == 2
        P = np.zeros((N, K, 2), F32)
        P[:, 0] = seeds
        cur = seeds.copy()
        alive = np.ones(N, bool)
        n_ok = np.ones(N, np.int32)
        prev = None
        for k in range(1, K):
            ix = np.clip(cur[:, 0].astype(int), 0, W - 1)
            iy = np.clip(cur[:, 1].astype(int), 0, H - 1)
            a = flow_f[iy, ix] if field else np.full(N, float(flow_f), F32)
            if offset is not None:
                a = a + (offset if np.ndim(offset) == 0 else np.asarray(offset, F32))
            d = np.stack([np.cos(a), np.sin(a)], -1)
            if prev is None and reverse:
                d = -d
            if prev is not None:                                 # an angle field has no front: keep going the same way
                flip = (d * prev).sum(-1) < 0
                d[flip] *= -1
                d = prev + (d - prev) * bend
                d /= np.linalg.norm(d, axis=-1, keepdims=True) + 1e-9
            nxt = cur + d * stp
            jx = np.clip(nxt[:, 0].astype(int), 0, W - 1)
            jy = np.clip(nxt[:, 1].astype(int), 0, H - 1)
            inside = np.ones(N, bool) if mask is None else mask[jy, jx] > stop
            alive &= inside & (k * stp <= lens) & (nxt[:, 0] >= 0) & (nxt[:, 0] < W) & (nxt[:, 1] >= 0) & (nxt[:, 1] < H)
            cur = np.where(alive[:, None], nxt, cur)
            P[:, k] = cur
            n_ok += alive
            prev = d
        return [P[i, :n_ok[i]] for i in range(N)]

    def hatch(self, mask, tone=0.5, flow=0.0, spacing=0.012, length=0.06, width=None, pressure=1.0, side=True,
              jitter=0.18, cross=0.0, bend=1.0, both=True, wobble=0.12, taper=0.35, land=0.35, density=1.0,
              min_len=0.25, gamma=1.0, confine=True, broad=False, name=None):
        """Tone from many strokes. Seeds are scattered over `mask`; each stroke runs along `flow`
        (angle field or number) for about `length`; where `tone` (0 paper .. 1 as dark as the stick
        goes; number or field) is darker, strokes are closer and pressed harder. `cross` (radians)
        adds a second pass at that angle to the first where the tone is above 0.55. broad=True lays
        the stick flat on its side: wide soft bands, darker along their middle, grainy only at
        their thinning edges (the way big tonal blocks are blocked in)."""
        rng = self.rng
        H, W = self.H, self.W
        m = np.clip(np.broadcast_to(np.asarray(mask, F32), (H, W)), 0, 1)
        tn = np.clip(np.broadcast_to(np.asarray(tone, F32), (H, W)), 0, 1.2)
        sp = max(1.5, spacing * H)
        wd = (width if width is not None else spacing * 1.6) * H
        Lp = length * H
        passes = [(0.0, 0.0)] + ([(cross, 0.55)] if cross else [])
        tot = 0
        for ang_off, t_min in passes:
            gy, gx = np.mgrid[0:H:sp, 0:W:sp].astype(F32)
            gx = (gx + rng.uniform(0, sp, gx.shape)).ravel()
            gy = (gy + rng.uniform(0, sp, gy.shape)).ravel()
            ix = np.clip(gx.astype(int), 0, W - 1)
            iy = np.clip(gy.astype(int), 0, H - 1)
            tv = tn[iy, ix] * m[iy, ix]
            keep = (m[iy, ix] > 0.3) & (rng.random(len(gx)) < np.clip(density * (tv / 0.35) ** gamma, 0, 1)) & (tv > t_min)
            gx, gy, tv = gx[keep], gy[keep], tv[keep]
            if not len(gx):
                continue
            f = np.asarray(flow, F32)
            fl = (f + ang_off) if f.ndim == 0 else f + ang_off
            jt = rng.normal(0, jitter, len(gx)).astype(F32)
            lens = Lp * rng.uniform(0.6, 1.25, len(gx))
            m_ = m if confine else None
            fl_field = fl if f.ndim == 2 else np.float32(fl)
            seeds = np.stack([gx, gy], -1)
            if both:                                         # the stroke straddles its seed, inside the mask
                part = rng.uniform(0.2, 0.5, len(gx))
                fwd = self.trace(seeds, fl_field, lens * (1 - part), mask=m_, bend=bend, offset=jt)
                bwd = self.trace(seeds, fl_field, lens * part, mask=m_, bend=bend, offset=jt, reverse=True)
                paths = [np.concatenate([b[::-1], fw[1:]], 0) if len(b) > 1 else fw for fw, b in zip(fwd, bwd)]
            else:
                paths = self.trace(seeds, fl_field, lens, mask=m_, bend=bend, offset=jt)
            keep2 = [i for i, Pp in enumerate(paths) if len(Pp) >= 2 and np.hypot(*(Pp[-1] - Pp[0])) > min_len * Lp]
            paths = [paths[i] for i in keep2]
            pr = (pressure * (0.28 + 0.85 * tv[keep2]) * rng.uniform(0.8, 1.15, len(keep2))).astype(F32)
            ws = (wd * rng.uniform(0.75, 1.25, len(keep2))).astype(F32)
            order = rng.permutation(len(paths))
            extra = dict(core=0.8, streaky=0.3, feather=0.2, edge=0.2, load=1.35) if broad else {}
            self._lay([paths[i] for i in order], ws[order], pr[order], [side] * len(paths), land=land, taper=taper,
                      wobble=wobble, **extra)
            tot += len(paths)
        if self._log:
            print(f"  {name or 'hatch':<20s} {tot:6d} strokes", flush=True)
        return tot

    def _turn(self, P, a):
        """Rotate a path by a small angle about its first point."""
        if len(P) < 2 or abs(a) < 1e-4:
            return P
        c, s = np.cos(a), np.sin(a)
        q = P - P[0]
        return (P[0] + np.stack([q[:, 0] * c - q[:, 1] * s, q[:, 0] * s + q[:, 1] * c], -1)).astype(F32)

    def contour(self, shape, weight=1.0, pressure=0.9, width=0.0035, seg=(0.03, 0.12), gap=0.35, level=0.5,
                lost=0.25, wobble=0.25, double=0.15, overshoot=0.15, name=None):
        """Lines along the edge of a mask (or zero level of a signed distance, pass level=0 and
        shape=-sd). Broken into strokes of `seg` length (fractions of the height) with gaps; a stroke
        is pressed by `weight` (field or number: 1 - light makes edges lost where the light hits
        them) and dropped where weight < `lost`."""
        import contourpy
        rng = self.rng
        H = self.H
        f = np.asarray(shape, F32)
        cg = contourpy.contour_generator(z=f)
        lines = cg.lines(level)
        wf = np.broadcast_to(np.asarray(weight, F32), (self.H, self.W))
        paths, ps = [], []
        for ln in lines:
            ln = np.asarray(ln, F32)
            if len(ln) < 4:
                continue
            seglen = np.hypot(*np.diff(ln, axis=0).T)
            cum = np.concatenate([[0], np.cumsum(seglen)])
            L = cum[-1]
            if L < 6:
                continue
            s = rng.uniform(0, seg[0] * H)
            while s < L:
                ln_len = rng.uniform(*seg) * H
                e = min(L, s + ln_len)
                if e - s > 4:
                    uu = np.linspace(s - overshoot * (e - s) * rng.random(), min(L, e + overshoot * (e - s) * rng.random()), max(4, int((e - s) / 4)))
                    uu = np.clip(uu, 0, L)
                    P = np.stack([np.interp(uu, cum, ln[:, 0]), np.interp(uu, cum, ln[:, 1])], -1).astype(F32)
                    mid = P[len(P) // 2].astype(int)
                    w = float(wf[np.clip(mid[1], 0, self.H - 1), np.clip(mid[0], 0, self.W - 1)])
                    if w >= lost:
                        paths.append(P)
                        ps.append(pressure * (0.35 + 0.75 * w))
                        if rng.random() < double:            # the line found again, a little off
                            off = rng.normal(0, 1.2, 2).astype(F32)
                            paths.append(P + off)
                            ps.append(pressure * 0.5 * w)
                s = e + rng.uniform(0.2, 1.0) * gap * ln_len
        n = len(paths)
        if n:
            ws = (width * H * rng.uniform(0.7, 1.3, n)).astype(F32)
            self._lay(paths, ws, np.asarray(ps, F32), [False] * n, wobble=wobble, taper=0.35, land=0.5)
        if self._log:
            print(f"  {name or 'contour':<20s} {n:6d} strokes", flush=True)
        return n

    # ---- hands -------------------------------------------------------------------------
    def smudge(self, mask, amount=0.6, direction=None, reach=0.012, lift=0.15):
        """Rub with a finger or a stump: the charcoal under `mask` is spread `reach` (fraction of the
        height) along `direction` (radians; None = every way), a little is lifted, and the valleys
        fill, so the tone goes smooth."""
        H, W = self.H, self.W
        m = np.clip(np.broadcast_to(np.asarray(mask, F32), (H, W)), 0, 1) * amount
        r = max(1.0, reach * H)
        if direction is None:
            sm = ndi.gaussian_filter(self.d, r)
        else:
            # pushed one way: shift-and-average along the direction
            dx, dy = np.cos(direction), np.sin(direction)
            sm = np.zeros_like(self.d)
            n = 9
            for i in range(n):
                t = r * (i / (n - 1)) * 1.6
                sm += ndi.shift(self.d, (dy * t, dx * t), order=1, mode='nearest')
            sm = ndi.gaussian_filter(sm / n, r * 0.25)
        self.d = self.d * (1 - m) + sm * (1 - lift) * m
        self._frame()

    def erase(self, mask, amount=0.8, crumbs=0.06):
        """The eraser: lifts charcoal under `mask`. It never comes back to clean paper on a valley."""
        m = np.clip(np.asarray(mask, F32), 0, 1) * amount
        keep = crumbs * (1 - self.tooth)                        # what stays down in the grain
        self.d = self.d * (1 - m) + np.minimum(self.d, self.d * keep * 4) * m
        self._frame()

    def lift(self, lines, width=0.004, amount=0.7):
        """The edge of an eraser (or a kneaded one pinched to a point) pulled along lines: light
        edges on feathers, a glint, a highlight drawn back into a dark."""
        from PIL import ImageDraw
        H = self.H
        im = Image.new('F', (self.W, self.H), 0.0)
        dr = ImageDraw.Draw(im)
        for ln in lines:
            P = [(float(px) * H, float(py) * H) for px, py in ln]
            if len(P) > 2:
                P = [(float(a) * H, float(b) * H) for a, b in curve([tuple(p) for p in ln], n=8)]
            dr.line(P, fill=1.0, width=max(1, int(round(width * H))), joint='curve')
        m = blur(np.asarray(im, F32), max(0.6, 0.25 * width * H))
        self.erase(m, amount)

    def tone(self, mask, value, soft=0.004):
        """Charcoal dust laid flat and rubbed in with a rag or stump: a quick even tone, as a base
        to draw over. value 0..1."""
        m = blur(np.clip(np.asarray(mask, F32), 0, 1), soft * self.H) * value
        cap = self._st['cap']
        inc = m * (0.9 + 0.2 * (self.tooth - 0.5))
        self.d = cap - (cap - self.d) * np.exp(-inc / cap)
        self._frame()

    # ---- looking -------------------------------------------------------------------------
    def render(self):
        """The sheet as sRGB, H x W x 3, 0..1."""
        cov = 1 - np.exp(-1.35 * self.d)
        st = self._st
        paper = self.paper[None, None, :] * (1 + 0.035 * self.tooth_amount * (self.tooth[..., None] - 0.5))
        # a little sheen where graphite is thick, nothing for charcoal
        out = paper * (1 - cov[..., None]) + np.asarray(st['color'], F32)[None, None, :] * cov[..., None]
        if self.stick == 'graphite':
            out += (0.05 * smoothstep(0.6, 1.4, self.d) * self.tooth)[..., None]
        return np.clip(out, 0, 1)

    def save(self, path):
        img = Image.fromarray((self.render() * 255 + 0.5).astype(np.uint8))
        if str(path).lower().endswith(('.jpg', '.jpeg')):
            img.save(path, quality=93, subsampling=0)
        else:
            img.save(path)
        if self._log:
            print(f"wrote {path}  {self.W}x{self.H}  {self.n_strokes} strokes", flush=True)

    def _frame(self):
        if self._film is not None:
            sm = Image.fromarray((self.render() * 255 + 0.5).astype(np.uint8))
            h = 720 if self.H > 720 else self.H
            w = int(round(self.W * h / self.H)) // 2 * 2
            self._film.append(np.asarray(sm.resize((w, h // 2 * 2), Image.LANCZOS)))

    def film(self, path, fps=12, hold=2.0):
        """The drawing being made, one frame per call, as an mp4 (needs ffmpeg)."""
        if not self._film:
            raise RuntimeError("make the Sheet with film=True")
        frames = self._film + [self._film[-1]] * int(hold * fps)
        h, w = frames[0].shape[:2]
        cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}',
               '-r', str(fps), '-i', '-', '-pix_fmt', 'yuv420p', '-crf', '18', '-movflags', '+faststart', path]
        pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for f in frames:
            pr.stdin.write(np.ascontiguousarray(f).tobytes())
        pr.stdin.close()
        pr.wait()
        if self._log:
            print(f"wrote {path}  {len(frames)} frames", flush=True)


# ----------------------------------------------------------------------------------------
# from a 3D stage to a drawing
# ----------------------------------------------------------------------------------------
def form(B, names):
    """For objects of a stage render (stage.Scene.render): one mask, how lit it is (0..1), and the
    direction their surfaces run on the picture (radians). `names` is a name, a prefix, or a list."""
    names = [names] if isinstance(names, str) else list(names)
    m = np.zeros((B.H, B.W), F32)
    for nm in names:
        m = np.maximum(m, B.group(nm))
    return m, B.light, B.flow


def shadow_of(B, ground, light_cut=0.45):
    """Where a ground plane in a stage render is in cast shadow (0..1)."""
    g = B.masks.get(ground, np.zeros((B.H, B.W), F32))
    g = ndi.binary_erosion(g > 0.99, iterations=3).astype(F32)          # not the blend with the sky at its edge
    return g * (1 - smoothstep(0.05, light_cut, B.light))


def silhouette_flow(m, smooth=0.01, H=None):
    """Directions running along the outline of a mask, smoothed inward: strokes that wrap a form."""
    H = H or m.shape[0]
    s = ndi.gaussian_filter(m.astype(F32), max(1.0, smooth * H))
    gy, gx = np.gradient(s)
    return np.arctan2(gx, -gy).astype(F32)


def _things(B, names):
    m = np.zeros((B.H, B.W), F32)
    for nm in names or []:
        m = np.maximum(m, B.group(nm))
    return m


def draw_subject(sheet, B, mask, fade=1.0, fur=0.0, accents=(), darks=(), scale=1.0, broad=1.0, flow=None, light=None,
                 lines=True, body=0.0, dark_field=None, shade=0.8, name='subject'):
    """Draw a subject from a stage render the way a charcoal sketch is made, in passes:
    placing lines, big tonal blocks with the stick laid flat, the shadow shapes the same way pressed harder,
    the darkest darks (where the form turns away and where things meet), fur (short strokes along
    the growth, flicked across the outline), the outline found again where it is in shadow and
    lost where the light hits it, and dark accents (eyes, nose, claws) in compressed charcoal.

    mask     the subject (H x W); fade multiplies every tone (leave parts unfinished)
    fur      0 for smooth surfaces .. 1 for a scruffy coat
    accents  stage object names to put in as solid darks; darks: names to push darker overall
    scale    stroke size multiplier (1 = sized for a subject filling most of the sheet)
    broad    multiplies the width of the broad tonal strokes (1 = the stick laid flat, as drawn)
    flow     angle field (default B.flow); light: 0..1 field (default B.light)
    body     a value laid over the whole subject in the light too (0 white .. 0.5 a mid-grey thing)
    dark_field  an H x W field 0..1 of markings drawn dark whatever the light (patches on a coat)
    shade    the value of the shadow side (see values)"""
    H = sheet.H
    m = np.clip(mask, 0, 1)
    fl = B.flow if flow is None else flow
    fd = np.broadcast_to(np.asarray(fade, F32), m.shape)
    v = values(B, shade=shade) if light is None else 1 - np.asarray(light, F32)
    v = 1 - (1 - v) * (1 - body)
    sh = v
    dk = _things(B, darks)
    dark_field = np.zeros_like(m) if dark_field is None else np.clip(np.asarray(dark_field, F32), 0, 1)
    k = scale
    # where one form passes in front of another inside the subject: a line a draughtsman would find
    inner = internal_edges(B, m)
    if fur:                                   # a coat breaks the outline into locks and tufts
        rng = np.random.default_rng(sheet.seed + 101)
        nz = value_noise(H, sheet.W, 0.012 * H, rng, octaves=2) - 0.5
        near = blur(m, 0.008 * H)
        band = smoothstep(0.02, 0.2, near) * (1 - smoothstep(0.7, 1.0, near))       # only about the outline
        m = smoothstep(0.35, 0.65, blur(m, 0.003 * H) + fur * 0.55 * nz * band)
    # 1. placing lines: long, light, a little wrong in places, mostly lost later under the tone
    if lines:
        sheet.contour(m, weight=0.45 * fd, pressure=0.35, width=0.0018 * k, seg=(0.08, 0.22), gap=0.2, lost=0.05,
                      wobble=0.5, double=0.35, overshoot=0.3, name=f'{name} lines')
    # 2. the big tonal blocks: the stick laid flat, wide soft bands darker along their middle,
    #    over everything not in full light; the lit planes stay paper
    kb = k * broad
    t1 = m * fd * smoothstep(0.18, 0.75, v) * 0.85
    sheet.hatch(m * (t1 > 0.03), tone=t1, flow=fl, spacing=0.02 * kb, width=0.028 * kb, length=0.13 * k,
                pressure=0.55, jitter=0.2, broad=True, density=0.9, name=f'{name} blocks')
    # 3. the shadow shapes, the same way, pressed harder
    t2 = m * fd * smoothstep(0.55, 0.85, np.maximum(np.maximum(v, 0.75 * dk), 0.8 * dark_field))
    sheet.hatch(m * (t2 > 0.05), tone=t2, flow=fl, spacing=0.016 * kb, width=0.022 * kb, length=0.1 * k,
                pressure=0.95, jitter=0.18, broad=True, name=f'{name} shadow shapes')
    # 4. darkest darks: the core of the shadow, under things, where forms overlap, inside the ears
    t3 = m * fd * np.clip(np.maximum.reduce([smoothstep(0.86, 0.97, v) * 0.85, dk * 0.8, inner * 0.9,
                                             dark_field * 0.9]), 0, 1)
    sheet.hatch(m * (t3 > 0.12), tone=t3, flow=fl, spacing=0.01 * kb, width=0.012 * kb, length=0.055 * k,
                pressure=1.2, jitter=0.22, broad=True, name=f'{name} darks')
    # 5. texture on top, sparse: a few strokes with the form (or with the growth of a coat)
    tf = m * fd * (0.15 + 0.85 * smoothstep(0.2, 0.9, sh))
    sheet.hatch(m, tone=tf, flow=fl, spacing=0.016 * k, width=0.005 * k, length=0.04 * k, side=True,
                pressure=0.8, jitter=0.3, density=0.25 + 0.35 * fur, name=f'{name} texture')
    if fur:
        edge = np.clip(blur(m, 0.004 * H), 0, 1)
        band = smoothstep(0.15, 0.5, edge) * (1 - smoothstep(0.6, 0.95, edge))
        sheet.hatch(band, tone=band * fd * (0.45 + 0.55 * sh) * fur, flow=fl, spacing=0.008 * k, width=0.004 * k,
                    length=0.022 * k, side=False, pressure=0.9, jitter=0.45, both=False, density=0.8 * fur,
                    confine=False, name=f'{name} flicks')
    # 6. the outline, found where it is in shadow and lost in the light
    sheet.contour(m, weight=fd * (0.15 + 0.85 * smoothstep(0.2, 0.9, blur(sh, 0.004 * H))), pressure=0.95,
                  width=0.0032 * k, seg=(0.025, 0.08), gap=0.45, lost=0.3, wobble=0.35, double=0.2,
                  name=f'{name} outline')
    # 7. accents in compressed charcoal
    if accents:
        acc = _things(B, accents)
        if acc.max() > 0.2:
            stick = sheet.stick
            sheet.set_stick('compressed')
            sheet.hatch(acc, tone=acc * 1.1, flow=fl, spacing=0.005 * k, width=0.006 * k, length=0.012 * k,
                        side=True, pressure=1.3, jitter=0.4, min_len=0.1, density=1.4, name=f'{name} accents')
            sheet.contour(acc, weight=1.0, pressure=1.1, width=0.0028 * k, seg=(0.01, 0.04), gap=0.25, lost=0.0,
                          double=0.0, name=f'{name} accent edges')
            sheet.set_stick(stick)
    # 8. lift the brightest lights with the eraser
    hi = m * (1 - smoothstep(0.02, 0.12, v)) * fd
    sheet.erase(blur(hi, 0.003 * H), amount=0.45)


def values(B, key=None, shade=0.8):
    """How dark each point of a stage render should be drawn, 0 (paper) .. 1, the way the planes
    of a form are ranked in a drawing: the lit side in a few light values, the turn, the core of
    the shadow darkest, reflected light lifting it a little toward the ground, cast shadows.
    shade is the value of the shadow side (0.8 a strong light; 0.6 keeps a pale coat pale in shadow)."""
    n = B.normal
    kv = np.asarray(B.scene.key if key is None else key, F32)
    lam = n[0] * kv[0] + n[1] * kv[1] + n[2] * kv[2]
    lit = np.clip(lam, 0, 1)
    v_lit = 0.06 + 0.64 * (1 - lit) ** 1.35
    turn = smoothstep(0.0, -0.25, lam)
    refl = smoothstep(-0.55, -0.95, lam) * smoothstep(0.1, -0.6, n[1])     # faces turned down get the ground's light
    v_sh = shade + 0.14 * turn - 0.16 * refl
    v = np.where(lam > 0, v_lit, v_sh)
    # cast shadows: lit by its normal but the stage found something in the way
    cast = (lam > 0.05) * (1 - smoothstep(0.02, 0.25, B.light / np.maximum(lit, 1e-3) * 0.85))
    # local value: a dark coat (or a black nose) is darker in the light too
    loc = np.zeros_like(v)
    for nm, th in B.things.items():
        mk = B.masks.get(nm)
        if mk is None:
            continue
        lum = float(np.dot(th.color, [0.299, 0.587, 0.114]))
        loc = np.maximum(loc, mk * np.clip((0.72 - lum) / 0.6, 0, 1))
    v = 1 - (1 - v) * (1 - 0.7 * loc)
    v = np.maximum(v, 0.78 * cast * shade / 0.8)
    return np.clip(v, 0, 1).astype(F32)


def internal_edges(B, mask, width=0.0025):
    """Where, inside a subject, one form passes in front of another (a jump in depth): the lines a
    draughtsman finds inside the outline."""
    H = B.H
    d = ndi.gaussian_filter(B.depth, 0.6)
    gy, gx = np.gradient(d)
    g = np.hypot(gx, gy) / (np.median(d[mask > 0.5]) + 1e-6) * H if (mask > 0.5).any() else np.zeros_like(d)
    e = smoothstep(0.6, 2.0, g)
    e = ndi.maximum_filter(e, size=max(1, int(width * H)))
    inside = ndi.binary_erosion(mask > 0.5, iterations=max(1, int(0.004 * H)))
    return (e * inside).astype(F32)


def ground_shadow(sheet, B, ground, depth=0.8, subject=None, under=0.6, scale=1.0, angle=0.0):
    """The cast shadow on a stage's ground, laid with flat strokes and rubbed; with `subject` (its
    mask) also the dark a subject keeps right under itself where it sits on the ground."""
    H = sheet.H
    g = B.masks.get(ground, np.zeros((B.H, B.W), F32))
    sm = blur(shadow_of(B, ground), 0.003 * H)
    if subject is not None:
        s0 = np.clip(subject, 0, 1)
        rows = np.flatnonzero(s0.max(1) > 0.5)
        if len(rows):                                                        # the shadow it throws, near its feet
            low = rows.max()
            yy = np.arange(H, dtype=F32)[:, None]
            sm = sm * smoothstep(low - 0.12 * H, low - 0.04 * H, yy) * smoothstep(0.02, 0.2, blur(s0, 0.06 * H))
        s0 = np.clip(subject, 0, 1)
        dn = ndi.shift(s0, (0.012 * H, 0), order=1, mode='constant')
        near = blur(dn, 0.012 * H) * (1 - s0) * g
        sm = np.maximum(sm, under * smoothstep(0.05, 0.5, near))
    sheet.hatch(sm, tone=sm * depth, flow=angle, spacing=0.012 * scale, width=0.014 * scale, length=0.11 * scale,
                pressure=0.75, jitter=0.08, name='cast shadow')
    sheet.smudge(blur(sm, 0.006 * H), amount=0.7, reach=0.008, direction=angle)


__all__ = ['Sheet', 'PAPERS', 'STICKS', 'form', 'shadow_of', 'silhouette_flow', 'draw_subject', 'ground_shadow', 'values', 'internal_edges', 'F32', 'blur', 'fill', 'rgb',
           'sd_box', 'sd_circle', 'sd_curve', 'sd_ellipse', 'sd_poly', 'sd_segment', 'smin', 'smoothstep',
           'value_noise', 'curve', 'along', 'across', 'light_dir', 'np', 'ndi']
