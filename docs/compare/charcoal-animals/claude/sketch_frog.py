"""A tree frog on a branch, in charcoal: a slender frog sitting up on a branch that climbs from
lower left to upper right, its head raised, a big bulging eye under a ridge, the mouth line running
back under it and a fold down its side; the long hind legs folded in a Z under the body (the thigh
and the shin both showing), the arms reaching forward and the long fingers and toes spread over the
bark with round pads at their tips; a twig of leaves behind. The frog and the branch are set up in
3D with stage.py so the drawing knows the form; fusain.py draws the skin with the side of the stick
in a few broad tones (no fur), the branch in long bold strokes along its length, the leaves as a
few loose strokes, and the eye, the pads and the mouth with the tip.

    python sketch_frog.py --out frog.png [--height 1600] [--film frog.mp4] [--study study.png]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
from fusain import Sheet, draw_subject, smoothstep, blur, F32  # noqa: E402
from stage import Scene, Camera, ellipsoid, capsule, sphere  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--out', default='sketch_frog.png')
ap.add_argument('--height', type=int, default=1600)
ap.add_argument('--film', default=None)
ap.add_argument('--study', default=None)
ap.add_argument('--seed', type=int, default=5)
a = ap.parse_args()

H = a.height
W = int(round(H * 0.85))

# ---- the frog's frame: x forward (up the branch), y up, z to its left (centimetres) ----------------
PITCH = 30.0                                  # the branch climbs to the right
YAW = 40.0                                    # turned toward us from a pure side view
p_, y_ = np.radians(PITCH), np.radians(YAW)
FWD = np.array([np.cos(p_) * np.cos(y_), np.sin(p_), -np.cos(p_) * np.sin(y_)], F32)
UPd = np.array([-np.sin(p_) * np.cos(y_), np.cos(p_), np.sin(p_) * np.sin(y_)], F32)
LEFT = np.cross(FWD, UPd)
LEFT /= np.linalg.norm(LEFT)                  # its left side, away from us: the near side is z < 0
A = np.stack([FWD, UPd, LEFT], 1)


def Wp(x, y, z=0.0):
    return (FWD * x + UPd * y + LEFT * z).astype(F32)


def ell(cx, cy, cz, rx, ry, rz, tilt=0.0, yaw=0.0, roll=0.0):
    t, w, r = np.radians(tilt), np.radians(yaw), np.radians(roll)
    Rt = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]], F32)
    Ry = np.array([[np.cos(w), 0, -np.sin(w)], [0, 1, 0], [np.sin(w), 0, np.cos(w)]], F32)
    Rr = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]], F32)
    return ellipsoid(Wp(cx, cy, cz), (rx, ry, rz), rot=(A @ Ry @ Rt @ Rr).astype(F32))


def cap(p0, p1, r0, r1=None):
    return capsule(Wp(*p0), Wp(*p1), r0, r1)


CAM = np.array([1.0, 5.0, -32.0], F32)
sc = Scene(Camera(tuple(CAM), (1.0, 1.2, -1.2), fov=24), key=(-0.15, 0.85, -0.55), shadow=0.28, soft=12,
           backdrop=(0.86, 0.86, 0.83))

# the branch, under the frog, running off the sheet at the lower left
br = []
pts = [(-17, -2.2, 1.4), (-9, -1.4, 0.6), (-2, -0.85, 0.1), (3.5, -0.75, -0.1), (5.8, -0.6, -0.3), (7.6, -0.4, -0.4)]
rad = [1.15, 1.0, 0.85, 0.75, 0.5, 0.22]
for i in range(len(pts) - 1):
    br.append(cap(pts[i], pts[i + 1], rad[i], rad[i + 1]))
sc.add('branch', br, '#8c8479', k=0.3, grain=tuple(FWD))
TOP = 0.1                                     # the top of the branch under the frog

SKIN = '#aaa499'
# a slender body sitting up, the head raised, a flat wide snout
sc.add('frog.body', [ell(-0.3, 1.7, 0.0, 2.4, 1.0, 1.2, tilt=32),       # back and belly
                     ell(-1.9, 0.85, 0.0, 0.95, 0.8, 1.0),                 # the rump on the branch
                     ell(2.2, 2.95, 0.0, 1.3, 0.8, 1.15, tilt=14),         # head
                     ell(3.2, 2.85, 0.0, 0.85, 0.52, 0.9, tilt=0)],        # snout
        SKIN, k=0.5)
# the eye ridge: a lid over the top of each eye
sc.add('frog.lid', [ell(2.85, 3.55, sd * 0.7, 0.6, 0.3, 0.45, tilt=8) for sd in (1, -1)], SKIN, k=0.1)
for sd in (1, -1):
    # the eye: big, bulging out of the side of the head, glossy and mid-dark (the pupil comes later)
    sc.add(f'frog.eye{sd}', sphere(Wp(2.9, 3.3, sd * 0.86), 0.52), '#6e6961')
    # the arm: from the shoulder down and forward, the forearm reaching up the branch
    sh_, el, wr = (1.45, 1.9, sd * 0.9), (1.45, 0.7, sd * 1.45), (2.95, TOP + 0.15, sd * 1.25)
    parts = [cap(sh_, el, 0.32, 0.25), cap(el, wr, 0.24, 0.18)]
    pads = []
    for ang in (-55, -15, 20, 55):            # four long fingers spread over the bark
        t = np.radians(ang)
        tip = (wr[0] + 1.05 * np.cos(t), TOP - 0.05 - 0.25 * abs(np.sin(t)), wr[2] + sd * 1.05 * np.sin(t))
        parts.append(cap(wr, tip, 0.11, 0.08))
        pads.append(sphere(Wp(*tip), 0.16))
    sc.add(f'frog.arm{sd}', parts, SKIN, k=0.12)
    sc.add(f'frog.pads{sd}', pads, '#b7b1a6')
    # the hind leg folded in a Z: the thigh forward from the hip, the shin back under it to the
    # ankle, the long foot forward again along the branch
    hip, kn, an = (-1.7, 1.1, sd * 1.05), (0.8, 1.15, sd * 1.85), (-1.7, TOP + 0.35, sd * 2.25)
    ft = (0.3, TOP + 0.05, sd * 2.3)
    parts = [cap(hip, kn, 0.78, 0.42), cap(kn, an, 0.4, 0.27), cap(an, ft, 0.25, 0.14)]
    hpads = []
    for ang in (-35, -5, 25, 50):
        t = np.radians(ang)
        tip = (ft[0] + 1.15 * np.cos(t), TOP - 0.05 - 0.2 * abs(np.sin(t)), ft[2] + sd * 1.0 * np.sin(t))
        parts.append(cap(ft, tip, 0.1, 0.07))
        hpads.append(sphere(Wp(*tip), 0.15))
    sc.add(f'frog.thigh{sd}', parts[:1], SKIN, k=0.1, grain=tuple(FWD))
    sc.add(f'frog.leg{sd}', parts[1:], SKIN, k=0.15)
    sc.add(f'frog.hpads{sd}', hpads, '#b7b1a6')

sheet = Sheet(W, H, seed=a.seed, film=bool(a.film))
B = sc.render(sheet, res=700)
if a.study:
    from PIL import Image
    Image.fromarray((np.clip(B.study, 0, 1) * 255).astype(np.uint8)).save(a.study)

x, y = sheet.x, sheet.y
aspect = W / H
frog = np.clip(B.group('frog'), 0, 1)
branch = B.masks['branch'] * (1 - frog)

# ---- the branch: broad tone along it, then bark in long bold strokes, darker underneath ---------------
fade_b = 0.8 * smoothstep(0.0, 0.3, x / aspect) * (1 - 0.35 * smoothstep(0.75, 1.0, y))
draw_subject(sheet, B, branch, fade=fade_b, fur=0.0, scale=1.2, lines=False, shade=0.42, name='branch')
under = branch * smoothstep(0.3, 0.8, 1 - B.light)
sheet.hatch(branch, tone=fade_b * (0.35 + 0.65 * under), flow=B.flow, spacing=0.02, width=0.005, length=0.2,
            side=False, pressure=0.9, jitter=0.05, density=0.6, taper=0.5, name='bark')
# a few strokes run on past the end of the branch at the lower left, as the stick is swept off
b0, b1 = B.project(Wp(-14, -2.6, 1.2)), B.project(Wp(-19, -3.0, 1.6))
sheet.stroke([[(b0[0] + 0.01 * i, b0[1] + 0.012 * i), (b1[0] + 0.014 * i, b1[1] + 0.02 * i)] for i in range(-2, 3)],
             pressure=1.0, width=0.007, side=True, taper=0.6)

# ---- the twig behind with three leaves, a few loose strokes each ------------------------------------
t0 = B.project(Wp(5.2, -0.2, -0.2))
t1 = (t0[0] + 0.05, t0[1] - 0.1)
t2 = (t0[0] + 0.07, t0[1] - 0.19)
sheet.stroke([[t0, ((t0[0] + t1[0]) / 2 + 0.008, (t0[1] + t1[1]) / 2), t1, t2]], pressure=0.9, width=0.0045,
             wobble=0.2, taper=0.5)
leaves = [(t1, -0.25, 0.13, 0.03), (t2, -1.25, 0.11, 0.026), (((t0[0] + t1[0]) / 2 + 0.006, (t0[1] + t1[1]) / 2),
                                                             -2.6, 0.1, 0.024)]
for (cx, cy), ang, L, w in leaves:
    d = np.array([np.cos(ang), np.sin(ang)])
    nrm = np.array([-d[1], d[0]])
    ts = np.linspace(0, 1, 9)
    mid = [(cx + L * t * d[0] + 0.15 * w * np.sin(np.pi * t) * nrm[0],
            cy + L * t * d[1] + 0.15 * w * np.sin(np.pi * t) * nrm[1]) for t in ts]
    # the side of the stick along the leaf: wide in the middle, out to the tip
    sheet.stroke([mid], pressure=1.0, width=w * 1.7, broad=True, taper=0.5)
    # one edge found with the tip, the other left open
    edge = [(px + nrm[0] * w * 0.8 * np.sin(np.pi * t) ** 0.7, py + nrm[1] * w * 0.8 * np.sin(np.pi * t) ** 0.7)
            for (px, py), t in zip(mid, ts)]
    sheet.stroke([edge], pressure=0.95, width=0.0028, wobble=0.25, taper=0.4)
    sheet.stroke([mid[:7]], pressure=0.7, width=0.002)
# and a loose sprig in the top left, behind, barely there
s0 = (0.17, 0.33)
sheet.stroke([[s0, (0.185, 0.27), (0.21, 0.2)]], pressure=0.6, width=0.0035, wobble=0.3)
for (dx, dy) in ((-0.04, -0.07), (0.05, -0.06), (0.0, -0.09)):
    sheet.stroke([[(0.19, 0.25), (0.19 + dx * 0.5, 0.25 + dy * 0.6), (0.19 + dx, 0.25 + dy)]], pressure=0.6,
                 width=0.006, side=True, taper=0.6)

# ---- the frog -----------------------------------------------------------------------------------------
eyes = B.group('frog.eye')
draw_subject(sheet, B, frog * (1 - eyes), fade=1.0, fur=0.0, scale=0.8, body=0.05, shade=0.52,
             name='frog')
# rubbed with the stump: the skin goes smooth, the strokes melt into soft tone (the outline stays)
inside = blur(frog * (1 - eyes), 0.004 * H) > 0.85
sheet.smudge(blur(inside.astype(F32), 0.002 * H), amount=0.75, reach=0.005, lift=0.2)
# a smooth skin is drawn more with line than with tone: each part's own edge, where it passes in
# front of another, found with the tip; firmer in shadow, lost in the light
for nm in ['frog.arm-1', 'frog.thigh-1', 'frog.leg-1', 'frog.pads-1', 'frog.hpads-1', 'frog.arm1',
           'frog.leg1']:
    mk = B.masks.get(nm)
    if mk is None or mk.sum() < 20:
        continue
    sheet.contour(mk, weight=0.55 + 0.45 * smoothstep(0.2, 0.9, 1 - B.light), pressure=0.95, width=0.0026,
                  seg=(0.02, 0.07), gap=0.25, lost=0.1, wobble=0.2, double=0.1, name=f'{nm} edge')
# the eye: a mid tone, darker below, the ring round it, the pupil a dark slot, a glint lifted out
for sd in (-1, 1):
    e = B.masks.get(f'frog.eye{sd}')
    if e is None or e.sum() < 4:
        continue
    sheet.hatch(e, tone=e * (0.6 + 0.4 * smoothstep(0.3, 0.9, 1 - B.light)), flow=0.3, spacing=0.006,
                width=0.006, length=0.025, pressure=0.85, side=True, density=1.0, name='eye')
    sheet.smudge(e, amount=0.8, reach=0.003, lift=0.05)          # glossy: rubbed smooth
    sheet.contour(e, weight=1.0, pressure=1.1, width=0.003, seg=(0.02, 0.06), gap=0.1, lost=0.0, wobble=0.15,
                  double=0.0, name='eye ring')
EYE_C, EYE_R = Wp(2.9, 3.3, -0.86), 0.52
to_cam = (CAM - EYE_C) / np.linalg.norm(CAM - EYE_C)
pc = B.project(EYE_C + to_cam * EYE_R * 0.9)          # the pupil looks out at us
sheet.set_stick('compressed')
sheet.stroke([[(pc[0] - 0.012, pc[1] + 0.001), (pc[0], pc[1] - 0.001), (pc[0] + 0.012, pc[1] + 0.001)]] * 2,
             pressure=1.6, width=0.012, side=True, land=0.1, taper=0.25, wobble=0.0)
sheet.set_stick('vine')
ec = B.project(EYE_C)
rr = float(np.hypot(*(np.subtract(B.project(EYE_C + UPd * EYE_R), ec))))     # the eye's radius on the sheet
gx, gy = pc[0] - 0.45 * rr, pc[1] - 0.5 * rr
# the ridge over the eye: an arc above it, heavier at its top
arc = [(ec[0] + 1.22 * rr * np.cos(t), ec[1] + 1.12 * rr * np.sin(t))
       for t in np.linspace(np.radians(195), np.radians(330), 10)]
sheet.stroke([arc], pressure=1.0, width=0.0035, wobble=0.15, taper=0.5)
sheet.erase(np.exp(-((x - gx) ** 2 + (y - gy) ** 2) / (2 * (0.2 * rr) ** 2)), amount=0.97)
# the mouth: from the tip of the snout back under the eye toward the ear drum
mth = [B.project(Wp(*p)) for p in ((4.0, 2.65, -0.3), (3.4, 2.55, -0.8), (2.6, 2.6, -1.1), (1.8, 2.85, -1.1))]
sheet.stroke([mth], pressure=1.1, width=0.003, wobble=0.15, taper=0.3)
# the ear drum, a small ring behind the eye
ty_ = B.project(Wp(1.85, 3.15, -1.05))
ang = np.linspace(0.3, 2 * np.pi - 0.3, 14)
sheet.stroke([[(ty_[0] + 0.009 * np.cos(t), ty_[1] + 0.008 * np.sin(t)) for t in ang]], pressure=0.75, width=0.0022)
# the fold down the side: from behind the eye to the hip, and a light edge lifted above it
fold = [B.project(Wp(*p)) for p in ((2.3, 2.95, -1.2), (1.3, 2.55, -1.2), (0.3, 2.05, -1.2), (-0.9, 1.4, -1.15))]
# a tree frog's dark stripe: from the snout through the eye and down the side, with a light edge above
stripe = [B.project(Wp(*p)) for p in ((3.95, 2.95, -0.5), (3.45, 3.05, -0.95))] + fold
sheet.stroke([stripe[:2], fold], pressure=0.9, width=0.009, broad=True, taper=0.5)
sheet.stroke([fold], pressure=0.9, width=0.003, wobble=0.2, taper=0.4)
sheet.lift([[(px, py - 0.007) for px, py in fold]], width=0.0045, amount=0.7)
# the knee and the line where the shin tucks under the thigh, found again with the tip
kn = [B.project(Wp(*p)) for p in ((-1.6, 0.55, -1.75), (-0.4, 0.45, -2.05), (0.45, 0.55, -2.2))]
sheet.stroke([kn], pressure=1.0, width=0.0035, wobble=0.15, taper=0.4)
sheet.save(a.out)
if a.film:
    sheet.film(a.film)
