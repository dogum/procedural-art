"""A crow, in charcoal: standing, facing right, its near wing raised and spread up and back so the
long flight feathers fan out, the far wing lifting behind it. The bird is set up in 3D with
stage.py (a body, a head and beak, a tail, legs with toes, and every flight feather as its own thin
blade) so the drawing knows how each feather turns to the light; fusain.py draws the feathers with
long strokes radiating along each one, the black body in massed dark strokes with the sheen left
light, the legs and toes as single accents, and a smudged shadow under the feet.

    python sketch_crow.py --out crow.png [--height 1600] [--film crow.mp4] [--study study.png]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
from fusain import Sheet, draw_subject, ground_shadow, F32  # noqa: E402
from stage import Scene, Camera, ellipsoid, capsule, sphere, plane  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--out', default='sketch_crow.png')
ap.add_argument('--height', type=int, default=1600)
ap.add_argument('--film', default=None)
ap.add_argument('--study', default=None)
ap.add_argument('--seed', type=int, default=6)
a = ap.parse_args()

H = a.height
W = int(round(H * 0.85))

# ---- the crow, in its own frame: x forward, y up, z to its left (centimetres) ---------------------
YAW = 16.0                                    # turned a little toward us from a pure side view
yw = np.radians(YAW)
FWD = np.array([np.cos(yw), 0.0, -np.sin(yw)], F32)
UP = np.array([0, 1, 0], F32)
LEFT = np.cross(FWD, UP)
A = np.stack([FWD, UP, LEFT], 1)


def Wp(x, y, z=0.0):
    return (FWD * x + UP * y + LEFT * z).astype(F32)


def ell(cx, cy, cz, rx, ry, rz, tilt=0.0):
    t = np.radians(tilt)
    Rt = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]], F32)
    return ellipsoid(Wp(cx, cy, cz), (rx, ry, rz), rot=(A @ Rt).astype(F32))


def cap(p0, p1, r0, r1=None):
    return capsule(Wp(*p0), Wp(*p1), r0, r1)


def blade(root, ang, length, width, z, bank=0.0):
    """A flight feather: a thin blade from `root` (x, y in the bird's frame) pointing at `ang`
    degrees (0 = forward, 90 = up, 180 = back), lying in the wing's plane at side offset z."""
    t = np.radians(ang)
    d_loc = np.array([np.cos(t), np.sin(t), 0.0])
    c = (root[0] + d_loc[0] * length / 2, root[1] + d_loc[1] * length / 2, z)
    e1 = A @ d_loc
    e3 = A @ np.array([0.0, np.sin(np.radians(bank)), np.cos(np.radians(bank))])
    e3 = e3 - (e3 @ e1) * e1
    e3 /= np.linalg.norm(e3)
    e2 = np.cross(e3, e1)
    M = np.stack([e1, e2, e3], 1).astype(F32)
    return ellipsoid(Wp(*c), (length / 2, width / 2, 0.35), rot=M)


sc = Scene(Camera((-4.0, 34.0, -150.0), (-1.0, 27.0, 0.0), fov=30), key=(-0.5, 0.85, -0.45), shadow=0.22, soft=16,
           backdrop=(0.86, 0.86, 0.83))
sc.add('ground', plane((0, 0, 0), (0, 1, 0)), '#d8d6cf')
INK = '#5e5b57'
sc.add('crow.body', [ell(0.0, 17.0, 0.0, 12.0, 7.6, 7.4, tilt=18),
                     cap((7.0, 21.0, 0), (10.5, 26.5, 0), 5.0, 4.6),                  # neck
                     sphere(Wp(11.5, 28.0, 0), 5.0),                                   # head
                     ell(-10.0, 13.5, 0.0, 5.0, 2.2, 3.6, tilt=24)], INK, k=1.6)      # the root of the tail
sc.add('crow.beak', [cap((14.0, 28.2, 0), (21.5, 26.6, 0), 1.9, 0.25), cap((14.0, 27.0, 0), (20.5, 26.3, 0), 1.3, 0.2)],
       '#2a2928', k=0.6)
sc.add('crow.eye', sphere(Wp(13.6, 29.6, -4.3), 0.75), '#0f0f0f')
# the near leg standing; the far one lifted mid-step, toes curled under
legs = {-1: ((1.6, 12.0, -2.4), (2.8, 6.5, -2.8), (2.2, 0.5, -3.0), 0.0),
        1: ((0.6, 12.0, 2.4), (5.4, 8.0, 2.8), (8.8, 3.6, 3.0), 1.0)}
for sd, (hip, knee, foot, lifted) in legs.items():
    parts = [cap(hip, knee, 0.9, 0.42), cap(knee, foot, 0.4, 0.34)]
    for ang in (-28, 0, 28):
        t = np.radians(ang)
        mid = (foot[0] + 2.4 * np.cos(t), foot[1] - lifted * 0.8, foot[2] + 2.4 * np.sin(t))
        tip = (foot[0] + (4.4 - lifted * 1.6) * np.cos(t), foot[1] - lifted * 2.4 if lifted else 0.35,
               foot[2] + 4.4 * np.sin(t))
        parts += [cap(foot, mid, 0.3, 0.22), cap(mid, tip, 0.22, 0.12)]
    parts.append(cap(foot, (foot[0] - 2.8, foot[1] - lifted * 0.6 if lifted else 0.35, foot[2]), 0.3, 0.16))
    sc.add(f'crow.leg{sd}', parts, '#2e2d2c', k=0.2)
# the tail: a fan of long feathers back and a little down
sc.add('crow.tail', [blade((-8.0, 13.0), 196 + i * 2.2 - 5, 17.0 - abs(i - 2) * 0.8, 3.6, -1.2 + 0.6 * i, bank=60)
                     for i in range(5)], INK, k=0.3)

# the near wing raised and spread: an arm up and back to the wrist, primaries fanned from the wrist,
# secondaries along the arm
EDGES = []                                    # (root, angle, length, width, z) of the near wing's feathers
for wing, z, scale, lift in (('near', -7.5, 1.0, 0.0), ('far', 6.5, 0.85, 6.0)):
    sh = (2.0, 22.0)
    wr = (-7.0 + lift * 0.2, 37.0 + lift)
    feathers = [cap((sh[0], sh[1], z * 0.6), (wr[0], wr[1], z), 2.2 * scale, 1.4 * scale)]
    n_p = 9
    for i in range(n_p):                                       # primaries: from the wrist, up and back
        ang = 70 + i * 11
        L = (28 - i * 0.9) * scale
        feathers.append(blade(wr, ang, L, 3.0 * scale, z + 0.4 * i * np.sign(z), bank=8))
        EDGES.append((wr, ang, L, 3.0 * scale, z + 0.4 * i * np.sign(z) - 0.5) if wing == 'near' else None)
    for i in range(7):                                         # secondaries: from along the arm, back
        f = (i + 1) / 8
        root = (wr[0] + (sh[0] - wr[0]) * f, wr[1] + (sh[1] - wr[1]) * f)
        feathers.append(blade(root, 168 + i * 3, (18 - i * 0.6) * scale, 3.4 * scale, z + 0.3 * i * np.sign(z), bank=4))
        EDGES.append((root, 168 + i * 3, (18 - i * 0.6) * scale, 3.4 * scale, z + 0.3 * i * np.sign(z) - 0.5)
                     if wing == 'near' else None)
    for i in range(6):                                         # coverts over their roots
        f = (i + 0.5) / 6
        root = (wr[0] + (sh[0] - wr[0]) * f, wr[1] + (sh[1] - wr[1]) * f)
        feathers.append(blade(root, 150 + i * 4, 8.5 * scale, 3.0 * scale, z * 0.92, bank=4))
    sc.add(f'crow.wing.{wing}', feathers, INK if wing == 'near' else '#6a6763', k=0.4)

sheet = Sheet(W, H, seed=a.seed, film=bool(a.film))
B = sc.render(sheet, res=700)
if a.study:
    from PIL import Image
    Image.fromarray((np.clip(B.study, 0, 1) * 255).astype(np.uint8)).save(a.study)

x, y = sheet.x, sheet.y
crow = np.clip(B.group('crow'), 0, 1)
wings = np.clip(B.group('crow.wing'), 0, 1)
body = crow * (1 - wings)
# the far wing and the tips of the near one are left lighter, as if drawn last and fast
fade = 1 - 0.35 * B.group('crow.wing.far')
draw_subject(sheet, B, wings, fade=fade, fur=0.0, scale=1.0, lines=True, body=0.0, shade=0.62, name='wings')
# each feather again: long strokes radiating along it, and its edge where it overlaps the next
sheet.hatch(wings, tone=wings * fade * 0.6, flow=B.flow, spacing=0.014, width=0.004, length=0.12, side=False,
            pressure=0.8, jitter=0.04, density=0.6, name='feather strokes')
# the light along each flight feather's edge, where it lies over the next: lifted with the eraser's edge
lifts = []
for e in EDGES:
    if e is None:
        continue
    (rx, ry), ang, L, w, z = e
    t = np.radians(ang)
    d, n = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
    lifts.append([B.project(Wp(rx + d[0] * L * u + n[0] * w * 0.42 * np.sin(np.pi * min(u * 1.3, 1)),
                                 ry + d[1] * L * u + n[1] * w * 0.42 * np.sin(np.pi * min(u * 1.3, 1)), z))
                  for u in np.linspace(0.12, 0.92, 8)])
sheet.lift(lifts, width=0.0045, amount=0.6)
draw_subject(sheet, B, body, fade=1.0, fur=0.25, scale=0.9, body=0.18, shade=0.66,
             accents=['crow.eye', 'crow.beak', 'crow.leg1', 'crow.leg-1'], name='crow')
# the body as layered feathers: rows of short scalloped edges lifted light, each over a darker
# stroke, along the flank and the breast (the dark between them is the feather underneath)
rng = np.random.default_rng(a.seed + 11)
scal_d, scal_l = [], []
for row, yy in enumerate(np.arange(12.0, 24.5, 2.8)):
    for xx in np.arange(-8.5 + (row % 2) * 2.1, 10.5, 4.2):
        if rng.random() < 0.3:
            continue
        if (xx / 12.5) ** 2 + ((yy - 17.0) / 7.8) ** 2 > 0.8:
            continue
        zz = -7.0 * np.sqrt(max(0.05, 1 - (xx / 12.5) ** 2 - ((yy - 17.0) / 7.8) ** 2))
        jx, jy = rng.normal(0, 0.6, 2)
        sz = rng.uniform(0.8, 1.3)
        arc = [B.project(Wp(xx + jx - 2.0 * sz * np.cos(u), yy + jy - 1.1 * sz * np.sin(u), zz))
               for u in np.linspace(0.3, 2.7, 6)]
        scal_l.append(arc)
        scal_d.append([(px, py + 0.004) for px, py in arc])
keep = [i for i, pts in enumerate(scal_l)
        if body[int(np.clip(pts[2][1] * H, 0, H - 1)), int(np.clip(pts[2][0] * H, 0, W - 1))] > 0.5]
sheet.stroke([scal_d[i] for i in keep], pressure=0.9, width=0.0045, side=True, wobble=0.2, taper=0.5)
sheet.lift([scal_l[i] for i in keep], width=0.0038, amount=0.65)
# the eye: a ring of paper round the dark, and a glint
ex, ey = B.project(Wp(13.6, 29.6, -4.3))
r_ = np.hypot(x - ex, y - ey)
sheet.erase(np.exp(-((r_ - 0.0075) / 0.0018) ** 2), amount=0.55)
sheet.tone(r_ < 0.0055, 3.0, soft=0.001)
sheet.erase(np.exp(-((x - ex + 0.0024) ** 2 + (y - ey + 0.0026) ** 2) / (2 * 0.001 ** 2)), amount=0.9)
ground_shadow(sheet, B, 'ground', depth=0.45, subject=crow * (y > 0.6), under=0.8)
sheet.save(a.out)
if a.film:
    sheet.film(a.film)
