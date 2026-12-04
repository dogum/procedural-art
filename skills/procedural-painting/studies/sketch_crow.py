"""A crow, in charcoal (round 2): standing, facing right, its near wing raised up and back so the long
flight feathers fan out above it, the far wing lifting behind; a heavy beak, a dark eye with a
catchlight, the tail angled down behind the legs, the feet gripping the ground.

Round 2 draws the bird part by part with fusain's drawing-by-parts kit, back to front: the far
wing, the tail feathers, the body and head as rubbed dark masses with the lie of the feathers in
them, then the near wing one feather at a time (outer primaries first, each inner one laid over
the last, then the secondaries, then two rows of coverts over their bases). Every feather is its
own mass (Sheet.feather) with its shaft lifted pale and its trailing edge lifted light where it
lies over the next, so the black reads as layered feathers rather than a mottled patch.

    python sketch_crow.py --out crow.png [--height 1600] [--film crow.mp4] [--study study.png]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
from fusain import Sheet, tube, oval, completion, blur, F32  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--out', default='sketch_crow.png')
ap.add_argument('--height', type=int, default=1600)
ap.add_argument('--film', default=None)
ap.add_argument('--study', default=None)
ap.add_argument('--seed', type=int, default=6)
a = ap.parse_args()

H = a.height
W = int(round(H * 0.75))
DX = -0.02                                       # the whole bird, nudged on the sheet
GROUND = 0.845                                   # where its feet stand


def P(x, y):
    return (x + DX, y)


def Ps(pts):
    return [P(x, y) for x, y in pts]


def ang(d):
    r = np.radians(d)
    return np.array([np.cos(r), np.sin(r)])


def shaft(base, deg, L, bend=0.06):
    """A feather's shaft from its root, `deg` the way it points, bowed a little toward its trailing side."""
    d = ang(deg)
    n = np.array([-d[1], d[0]])
    b = np.array(P(*base))
    return [tuple(b + d * L * t - n * bend * L * np.sin(np.pi * t * 0.9)) for t in np.linspace(0, 1, 6)]


s = Sheet(W, H, seed=a.seed, paper='grey', stick='vine', tooth=1.05, film=bool(a.film))
fin = completion(s, *P(0.47, 0.45), 0.5, 0.55, soft=0.45, ragged=0.35)
rng = np.random.default_rng(a.seed)

# ---- the far wing, lifting behind: a few primaries showing over the back, paler ------------------------
for i in range(6):
    t = i / 5
    base = (0.50 + 0.02 * t, 0.36 + 0.07 * t)
    s.feather(shaft(base, -78 - 40 * t, 0.17 - 0.03 * t, 0.05), vanes=(0.006, 0.013), value=0.7,
              light_edge=0.4, fade=fin * 0.7, stroke=0.0045, crease=0.3)

# ---- the tail, down and back behind the legs ---------------------------------------------------------
for i in range(7):
    t = i / 6
    base = (0.335 - 0.012 * t, 0.68 + 0.014 * t)
    s.feather(shaft(base, 156 - 14 * t + rng.normal(0, 2), 0.24 - 0.03 * abs(t - 0.5), 0.02),
              vanes=(0.014, 0.02), value=0.85, barb=50, light_edge=0.5, fade=fin, stroke=0.005, crease=0.4)

# ---- the far leg, then the body and the head as dark masses -------------------------------------------
s.mass(tube(Ps([(0.47, 0.72), (0.475, 0.78), (0.48, GROUND)]), [0.011, 0.0075, 0.0065]), 0.85, model=0.3,
       flow=90, smooth=False, stroke=0.007, fade=fin * 0.8, name='far leg')


def foot(x, toes, value, fade):
    """A crow's foot on the ground: scaly toes as thin tubes that curl down at the tip, a claw on each."""
    root = np.array(P(x, GROUND - 0.004))
    for d, L in toes:
        e = root + ang(d) * L
        mid = root + ang(d) * L * 0.55 + np.array([0, -0.003])
        s.mass(tube([tuple(root), tuple(mid), tuple(e)], [0.0055, 0.0045, 0.0035]), value, model=0.4, flow=d,
               smooth=False, stroke=0.005, length=3, grain=0.0, over=0.5, fade=fade, name='toe')
        s.stroke([[tuple(e), tuple(e + ang(d + 75 if abs(d) < 90 else d - 75) * 0.009)]], pressure=1.2,
                 width=0.0025, taper=0.7)                                                    # the claw


foot(0.48, ((8, 0.07), (-12, 0.06), (150, 0.045)), 0.8, fin * 0.8)
body = [tuple(p) for p in oval(P(0.47, 0.62), 0.165, 0.09, -24, 14)]
bd = s.mass(body, 0.78, model=0.4, relief=1.0, over=0.9, crease=0.6, flow=[
    (*P(0.38, 0.6), 160), (*P(0.5, 0.53), 170), (*P(0.58, 0.6), 115), (*P(0.47, 0.68), 160)],
    stroke=0.024, length=5, rub=0.85, grain=0.25, fade=fin, pools=[(*P(0.46, 0.54), 0.1, 0.03, -0.35, -24),
                                                                    (*P(0.48, 0.69), 0.08, 0.025, 0.2)],
    name='body')
bd.edge(pressure=0.85, width=0.003, lost=0.4, name='body edge')
neck = Ps([(0.52, 0.53), (0.55, 0.47), (0.61, 0.46), (0.64, 0.5), (0.635, 0.57), (0.6, 0.62), (0.55, 0.6)])
nk = s.mass(neck, 0.8, model=0.4, relief=1.0, over=0.6, join=bd, flow=[(*P(0.6, 0.5), 110), (*P(0.56, 0.57), 130)],
            stroke=0.016, length=4, rub=0.85, grain=0.2, fade=fin, name='throat')
head = Ps([(0.52, 0.5), (0.53, 0.42), (0.57, 0.375), (0.62, 0.37), (0.66, 0.4), (0.665, 0.45), (0.63, 0.5),
           (0.6, 0.54)])
hd = s.mass(head, 0.8, model=0.4, relief=1.0, over=0.8, crease=0.0, join=nk, flow=[
    (*P(0.6, 0.39), 175), (*P(0.62, 0.46), 150), (*P(0.56, 0.48), 115)],
    stroke=0.016, length=4, rub=0.6, grain=0.25, fade=fin, pools=[(*P(0.6, 0.385), 0.04, 0.012, -0.3, -10)],
    name='head')
# the feathers of the breast and the throat: locks along the lie, some lifted with the sheen on them
bd.tufts(140, length=0.022, curl=0.25, width=0.002, pressure=0.95, bunch=3, light=0.08, fringe=0.15, grow=(-1, 0.4),
         seed=1)
# the feathers of the shoulder and the flank, in overlapping rows, each with its light edge
for r, (y0, n, L) in enumerate(((0.555, 6, 0.075), (0.6, 7, 0.08), (0.645, 6, 0.075))):
    for i in range(n):
        x0 = 0.56 - 0.035 * i - 0.02 * r
        s.feather(shaft((x0, y0 + 0.012 * i - 0.005 * r), 160 + rng.normal(0, 4), L, 0.1), vanes=(0.013, 0.017),
                  value=0.85, barb=50, light_edge=0.4, over=0.5, crease=0.4, fade=fin, stroke=0.0045, sheen=0.05)
hd.tufts(60, length=0.014, curl=0.2, width=0.0016, pressure=0.95, bunch=3, light=0.0, fringe=0.2, grow=(-1, 0.2),
         seed=2)

# ---- the beak: heavy, curved on top, the gape running back under the eye --------------------------------
s.set_stick('compressed')
beak = Ps([(0.645, 0.395), (0.69, 0.4), (0.735, 0.425), (0.745, 0.44), (0.72, 0.442), (0.68, 0.445),
           (0.65, 0.452)])
bk = s.mass(beak, 0.95, model=0.35, relief=0.8, over=0.9, flow=8, stroke=0.009, length=4, rub=0.4, grain=0.0,
            fade=fin, name='beak')
s.set_stick('vine')
s.lift([Ps([(0.655, 0.402), (0.695, 0.408), (0.73, 0.428)])], width=0.003, amount=0.6)      # light on its ridge
s.lift([Ps([(0.65, 0.436), (0.7, 0.437), (0.735, 0.441)])], width=0.0018, amount=0.55)     # the gape
s.stroke([Ps([(0.648, 0.44), (0.7, 0.44), (0.742, 0.442)])], pressure=1.1, width=0.0022, taper=0.3)
bk.edge(pressure=1.0, width=0.0025, lost=0.1, seg=(0.01, 0.04), name='beak edge')
s.stroke([[P(0.64 + 0.012 * k, 0.405 + 0.006 * k), P(0.665 + 0.012 * k, 0.408 + 0.006 * k)] for k in range(3)],
         pressure=0.8, width=0.0025, taper=0.6)                                                # nasal bristles
s.eye(P(0.617, 0.405), 0.0095, 0.009, iris=0.95, pupil=(0.55, 0.55), lid=0.7, flecks=0, catch=(-0.3, -0.35),
      fade=1.0)

# ---- the near leg and its toes, gripping ----------------------------------------------------------------
s.mass(oval(P(0.425, 0.73), 0.05, 0.032, 75), 0.85, model=0.4, over=0.5, crease=0.4, flow=95, stroke=0.01,
       fade=fin, name='thigh feathers')
lg = s.mass(tube(Ps([(0.415, 0.74), (0.418, 0.79), (0.42, GROUND)]), [0.012, 0.008, 0.007]), 0.88, model=0.4,
            over=0.8, flow=90, smooth=False, stroke=0.008, fade=fin, name='leg')
foot(0.42, ((3, 0.085), (-16, 0.07), (20, 0.065), (168, 0.05)), 0.88, fin)
for k in range(4):                                                                         # the scales
    y = 0.78 + 0.016 * k
    s.lift([[P(0.405, y), P(0.425, y + 0.004)]], width=0.0015, amount=0.4)

# ---- the near wing, raised: primaries (outer first), secondaries, then two rows of coverts --------------
wrist = np.array((0.44, 0.33))
tip = np.array((0.415, 0.27))
shoulder = np.array((0.46, 0.5))
for i in range(10):                                   # primaries, from the outermost
    t = i / 9
    base = tuple(tip + (wrist - tip) * t)
    L = 0.225 + 0.035 * np.sin(np.pi * min(1, t * 1.6)) - 0.05 * t
    s.feather(shaft(base, -78 - 86 * t + rng.normal(0, 1.5), L, 0.05), vanes=(0.009, 0.021), value=0.88,
              barb=38, light_edge=0.6, fade=fin, stroke=0.0048, crease=0.55, sheen=0.12 * t)
for i in range(10):                                   # secondaries, from the wrist in
    t = i / 9
    base = tuple(wrist + (shoulder - wrist) * t)
    s.feather(shaft(base, -166 - 36 * t + rng.normal(0, 1.5), 0.185 - 0.035 * t, 0.06), vanes=(0.012, 0.024),
              value=0.88, barb=42, light_edge=0.6, fade=fin, stroke=0.0048, crease=0.55, sheen=0.1)
s.mass(Ps([tuple(tip + np.array([0.0, -0.01])), tuple(wrist + np.array([0.02, 0.0])),
           tuple(shoulder + np.array([0.03, 0.0])), tuple(shoulder + np.array([-0.04, 0.03])),
           tuple(wrist + np.array([-0.04, 0.05])), tuple(tip + np.array([-0.03, 0.02]))]), 0.82, model=0.35,
       over=0.9, crease=0.6, flow=-95, stroke=0.012, fade=fin, name='wing arm')
for i in range(9):                                    # greater coverts over their bases
    t = i / 8
    base = tuple(tip + (shoulder - tip) * (0.1 + 0.85 * t) + np.array([0.004, 0]))
    s.feather(shaft(base, -135 + 45 * t, 0.11 - 0.02 * t, 0.08), vanes=(0.012, 0.02), value=0.86, barb=45,
              light_edge=0.65, fade=fin, stroke=0.004, crease=0.6, sheen=0.15)
for i in range(10):                                   # lesser coverts, small, in two rows by the leading edge
    t = (i // 2) / 4 + (i % 2) * 0.1
    base = tuple(wrist + (shoulder - wrist) * min(t, 1) + np.array([0.016 - 0.012 * (i % 2), -0.01]))
    s.feather(shaft(base, -140 + 50 * t, 0.06, 0.1), vanes=(0.01, 0.014), value=0.9, barb=50,
              light_edge=0.5, fade=fin, stroke=0.0035, crease=0.6, sheen=0.1)
s.stroke([Ps([tuple(tip - np.array([0.002, 0.01])), tuple(wrist + np.array([0.014, 0])),
              tuple(shoulder + np.array([0.012, -0.02]))])], pressure=1.0, width=0.004, taper=0.4)  # leading edge

# ---- edges and the ground ----------------------------------------------------------------------------
hd.edge(pressure=0.9, width=0.003, lost=0.35, name='head edge')
gm = np.exp(-(((s.x - P(0.44, 0.0)[0]) / 0.17) ** 2 + ((s.y - GROUND - 0.012) / 0.016) ** 2)).astype(F32)
s.hatch(gm > 0.1, tone=gm * 0.6, flow=0.0, spacing=0.01, width=0.012, length=0.09, pressure=0.7, name='ground')
s.smudge(blur(gm, 0.006 * H), amount=0.6, reach=0.008, direction=0.0)
s.stroke([Ps([(0.18, 0.86), (0.3, 0.857), (0.42, 0.86)]), Ps([(0.5, 0.856), (0.62, 0.86)])], pressure=0.45,
         width=0.002, taper=0.5, wobble=0.4)

s.save(a.out)
if a.study:
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (W, H), (236, 234, 228))
    dr = ImageDraw.Draw(im)
    for pts in (body, head, beak):
        dr.polygon([(x * H, y * H) for x, y in pts], outline=(40, 40, 40))
    im.save(a.study)
if a.film:
    s.film(a.film)
