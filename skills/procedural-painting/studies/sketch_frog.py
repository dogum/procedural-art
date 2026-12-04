"""A tree frog on a branch, in charcoal: the frog clinging to a branch that climbs from lower left
to upper right, its big eye up, front feet spread with their toe pads, hind legs folded under it,
two leaves on a twig behind. The frog and the branch are set up in 3D with stage.py so the drawing
knows the form; fusain.py draws the skin in smooth tone (no fur), the branch in long bold strokes
along its length, the leaves as a few lines, and the eye and toe pads as accents.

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

# ---- the frog, in its own frame: x forward (up the branch), y up, z to its left (centimetres) ------
PITCH = 24.0                                  # the branch climbs; the frog lies along it, head up
YAW = 20.0                                    # turned toward us from a pure side view
p_, y_ = np.radians(PITCH), np.radians(YAW)
FWD = np.array([np.cos(p_) * np.cos(y_), np.sin(p_), -np.cos(p_) * np.sin(y_)], F32)     # +x right, a little toward us
UPd = np.array([-np.sin(p_) * np.cos(y_), np.cos(p_), np.sin(p_) * np.sin(y_)], F32)
LEFT = np.cross(FWD, UPd)
LEFT /= np.linalg.norm(LEFT)
A = np.stack([FWD, UPd, LEFT], 1)


def Wp(x, y, z=0.0):
    return (FWD * x + UPd * y + LEFT * z).astype(F32)


def ell(cx, cy, cz, rx, ry, rz, tilt=0.0, yaw=0.0):
    t, w = np.radians(tilt), np.radians(yaw)
    Rt = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]], F32)
    Ry = np.array([[np.cos(w), 0, -np.sin(w)], [0, 1, 0], [np.sin(w), 0, np.cos(w)]], F32)
    return ellipsoid(Wp(cx, cy, cz), (rx, ry, rz), rot=(A @ Ry @ Rt).astype(F32))


def cap(p0, p1, r0, r1=None):
    return capsule(Wp(*p0), Wp(*p1), r0, r1)


sc = Scene(Camera((-1.0, 8.0, -25.0), (0.2, 0.9, 0.0), fov=30), key=(-0.55, 0.8, -0.35), shadow=0.28, soft=12,
           backdrop=(0.86, 0.86, 0.83))

# the branch, under the frog, climbing the same way and running off the sheet at both ends
br = []
pts = [(-16, -1.6, 1.0), (-8, -1.3, 0.4), (0, -1.05, 0), (7, -1.2, -0.2), (13, -0.6, -0.8), (18, 0.6, -1.2)]
rad = [1.35, 1.2, 1.1, 1.0, 0.85, 0.7]
for i in range(len(pts) - 1):
    br.append(cap(pts[i], pts[i + 1], rad[i], rad[i + 1]))
br.append(cap((6, -0.9, -0.1), (10, 2.6, 0.6), 0.45, 0.25))          # a twig off it, up behind the frog
sc.add('branch', br, '#8c8479', k=0.25, grain=tuple(FWD))

# body and head
SKIN = '#a39d92'
sc.add('frog.body', [ell(-0.2, 1.1, 0.0, 2.5, 1.25, 1.6, tilt=6),
                     ell(2.0, 1.55, 0.0, 1.45, 0.95, 1.45, tilt=-4),      # head
                     ell(3.05, 1.35, 0.0, 0.7, 0.6, 1.0, tilt=-10),       # snout
                     ell(-2.2, 0.75, 0.0, 0.9, 0.8, 1.05)], SKIN, k=0.55)
sc.add('frog.eyelid', [ell(2.2, 2.25, 0.85, 0.7, 0.62, 0.6), ell(2.2, 2.25, -0.85, 0.7, 0.62, 0.6)], SKIN, k=0.15)
for sd in (1, -1):
    sc.add(f'frog.eye{sd}', sphere(Wp(2.4, 2.38, sd * 1.0), 0.41), '#2a2826')
for sd in (1, -1):
    # front leg: upper arm down to the branch, forearm forward, four splayed fingers with pads
    sh_, el, wr = (1.5, 0.75, sd * 1.15), (2.2, -0.05, sd * 1.75), (3.0, -0.3, sd * 1.45)
    parts = [cap(sh_, el, 0.42, 0.33), cap(el, wr, 0.3, 0.22)]
    pads = []
    for j, ang in enumerate((-50, -15, 20, 55)):
        t = np.radians(ang)
        tip = (wr[0] + 0.9 * np.cos(t), -0.45, wr[2] + sd * 0.9 * np.sin(t))
        parts.append(cap(wr, tip, 0.12, 0.09))
        pads.append(sphere(Wp(*tip), 0.2))
    sc.add(f'frog.arm{sd}', parts, SKIN, k=0.12)
    sc.add(f'frog.pads{sd}', pads, '#b0aa9f')
    # hind leg folded along the side: thigh forward, shin back, the long foot forward again
    hip, kn, an = (-1.7, 0.6, sd * 1.2), (0.6, 0.35, sd * 2.0), (-1.9, -0.25, sd * 2.0)
    parts = [cap(hip, kn, 0.7, 0.45), cap(kn, an, 0.42, 0.28), cap(an, (0.2, -0.55, sd * 2.35), 0.26, 0.16)]
    hp = []
    for j, ang in enumerate((-30, 0, 30)):
        t = np.radians(ang)
        tip = (0.2 + 1.0 * np.cos(t), -0.6, sd * (2.35 + 0.9 * np.sin(t)))
        parts.append(cap((0.2, -0.55, sd * 2.35), tip, 0.1, 0.08))
        hp.append(sphere(Wp(*tip), 0.19))
    sc.add(f'frog.leg{sd}', parts, SKIN, k=0.2)
    sc.add(f'frog.hpads{sd}', hp, '#b0aa9f')

sheet = Sheet(W, H, seed=a.seed, film=bool(a.film))
B = sc.render(sheet, res=640)
if a.study:
    from PIL import Image
    Image.fromarray((np.clip(B.study, 0, 1) * 255).astype(np.uint8)).save(a.study)

x, y = sheet.x, sheet.y
aspect = W / H
frog = np.clip(B.group('frog'), 0, 1)
branch = B.masks['branch'] * (1 - frog)
# leaves on the twig, drawn flat: two long leaves, a midrib, a few veins
leaves = [((0.27, 0.16), 1.05, 0.14, 0.034), ((0.25, 0.19), 2.5, 0.12, 0.03), ((0.255, 0.24), -0.35, 0.09, 0.022)]
lf = np.zeros_like(x)
for (cx, cy), ang, L, w in leaves:
    u = (x - cx) * np.cos(ang) + (y - cy) * np.sin(ang)
    v = -(x - cx) * np.sin(ang) + (y - cy) * np.cos(ang)
    t = np.clip(u / L, 0, 1)
    half = w * np.sin(np.pi * t) ** 0.8 * (1 - 0.3 * t)
    lf = np.maximum(lf, ((u > 0) & (u < L) & (np.abs(v) < half)).astype(F32))
lf = blur(lf, 0.0015 * H)

# the branch fades out toward the lower left: the drawing is left unfinished there
fade_b = smoothstep(0.02, 0.35, x / aspect) * (1 - 0.4 * smoothstep(0.75, 1.0, y))
draw_subject(sheet, B, branch, fade=fade_b, fur=0.0, broad=2.2, scale=1.1, lines=False, name='branch')
# bark: long strokes along the branch, darker on its underside
sheet.hatch(branch, tone=branch * fade_b * 0.7, flow=B.flow, spacing=0.02, width=0.006, length=0.16, side=False,
            pressure=0.8, jitter=0.06, density=0.7, name='bark')
draw_subject(sheet, B, frog, fade=1.0, fur=0.0, broad=1.3, scale=0.8, body=0.3,
             accents=['frog.eye-1'], darks=['frog.eye1', 'frog.pads-1', 'frog.hpads-1'], name='frog')
# the pupil: a dark slot across the eye
pc = B.project(Wp(2.62, 2.33, -1.32))
sheet.stroke([[(pc[0] - 0.012, pc[1] + 0.001), (pc[0] + 0.012, pc[1] - 0.001)]], pressure=1.4, width=0.008, side=True,
             land=0.2, taper=0.2)
# a smooth skin is drawn more with line than with tone: the outline again, firmer, lost only in full light
sheet.contour(frog, weight=0.35 + 0.65 * smoothstep(0.2, 0.9, 1 - B.light), pressure=1.0, width=0.0034,
              seg=(0.03, 0.09), gap=0.25, lost=0.0, wobble=0.25, double=0.3, name='frog outline')
# the wet glint in the eye, lifted with the eraser
ex, ey = B.project(Wp(2.55, 2.55, -1.25))
sheet.erase(np.exp(-((x - ex) ** 2 + (y - ey) ** 2) / (2 * 0.0045 ** 2)), amount=0.85)
# a few spots on the back, and the mouth line
rng = np.random.default_rng(a.seed + 3)
back = frog * smoothstep(0.35, 0.8, B.light)
ys_, xs_ = np.nonzero(back > 0.6)
if len(xs_):
    pick = rng.choice(len(xs_), size=min(9, len(xs_)), replace=False)
    sheet.stroke([[(xs_[i] / H, ys_[i] / H), (xs_[i] / H + 0.006, ys_[i] / H + 0.002)] for i in pick],
                 pressure=0.9, width=0.008, side=True, wobble=0.3)
m0 = B.project(Wp(3.6, 1.05, -0.25))
m1 = B.project(Wp(2.2, 1.12, -1.25))
m2 = B.project(Wp(1.2, 1.5, -1.5))
sheet.stroke([[m0, ((m0[0] + m1[0]) / 2, (m0[1] + m1[1]) / 2 + 0.004), m1, m2]], pressure=1.0, width=0.0028)
# the leaves: an outline, a midrib, a little tone on the shadow side
sheet.contour(lf, weight=0.9, pressure=0.85, width=0.0028, seg=(0.04, 0.12), gap=0.2, lost=0.0, wobble=0.3,
              name='leaf edges')
for (cx, cy), ang, L, w in leaves:
    tip = (cx + L * np.cos(ang), cy + L * np.sin(ang))
    sheet.stroke([[(cx, cy), ((cx + tip[0]) / 2 + 0.004, (cy + tip[1]) / 2 - 0.003), tip]], pressure=0.8,
                 width=0.0022)
# the sprig the leaves grow on, down to the branch
sp0 = B.project(Wp(-3.5, -0.4, -0.6))
sheet.stroke([[sp0, ((sp0[0] + 0.25) / 2 - 0.035, (sp0[1] + 0.2) / 2 + 0.01), (0.255, 0.24), (0.27, 0.16)]],
             pressure=0.9, width=0.0038, wobble=0.25)
lf_shade = lf * smoothstep(-0.2, 0.5, np.sin(np.arctan2(y - 0.25, x - 0.26)))
sheet.hatch(lf, tone=0.25 + lf_shade * 0.55, flow=0.6, spacing=0.012, width=0.012, length=0.05, pressure=0.75,
            name='leaf tone')
sheet.save(a.out)
if a.film:
    sheet.film(a.film)
