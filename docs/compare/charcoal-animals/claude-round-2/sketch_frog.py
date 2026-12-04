"""A tree frog on a branch, in charcoal (round 2): a slender frog crouched low along a branch that
climbs from lower left to upper right, facing up it; the long hind leg folded in a Z along its side
(the thigh forward, the shin back, the foot forward again), the arm bent under the shoulder, and the
long fingers and toes spread over the bark and wrapping down its near face with round pads pressed
on it; a big bulging eye with a lens-shaped pupil under a ridge, the mouth line running back under
it, the ear drum behind it and a pale fold down the flank; a twig of leaves behind.

Round 2 draws the frog part by part with fusain's drawing-by-parts kit (Sheet.mass, tube,
Sheet.digit, Sheet.eye, Sheet.between): each part is authored as an outline in a frame laid along
the branch, laid as a rounded mass with the side of the stick, and the parts are put down from back
to front so each one in front hides and creases the one behind it.

    python sketch_frog.py --out frog.png [--height 1600] [--film frog.mp4] [--study study.png]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
from fusain import Sheet, tube, oval, completion, mask_of, blur, F32  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--out', default='sketch_frog.png')
ap.add_argument('--height', type=int, default=1600)
ap.add_argument('--film', default=None)
ap.add_argument('--study', default=None)
ap.add_argument('--seed', type=int, default=5)
a = ap.parse_args()

H = a.height
W = int(round(H * 0.75))

# ---- a frame along the branch: u up the branch, v across it (down, toward its far edge) ----------------
TH = np.radians(-21.0)
T = np.array([np.cos(TH), np.sin(TH)], F32)
N = np.array([-np.sin(TH), np.cos(TH)], F32)
S = 1.26                                          # the frog's size on the sheet
O = np.array([0.12, 0.72], F32)                 # the top of the branch, under the frog's rump


def F(u, v):
    return tuple(O + S * (u * T + v * N))


def R(r):                                         # a size in the frame, on the picture
    return np.asarray(r, F32) * S


def Fs(pts):
    return [F(u, v) for u, v in pts]


def deg(d):                                       # an angle in the branch frame, on the picture
    return float(np.degrees(TH) + d)


s = Sheet(W, H, seed=a.seed, paper='grey', stick='vine', tooth=1.05, film=bool(a.film))
fin = completion(s, *F(0.26, -0.06), 0.55, 0.45, soft=0.45, ragged=0.4)

# ---- the twig and its leaves behind the frog: loose, light, unfinished --------------------------------
twig = Fs([(0.14, 0.0), (0.13, -0.12)]) + [(0.25, 0.47), (0.22, 0.36), (0.2, 0.25), (0.15, 0.15)]
s.stroke([twig], pressure=0.8, width=0.0065, taper=0.5, wobble=0.25)
for (x, y, ang, L, wd) in [(0.235, 0.42, -160, 0.13, 0.036), (0.21, 0.31, -25, 0.14, 0.038),
                           (0.18, 0.2, -140, 0.11, 0.032), (0.15, 0.15, -100, 0.09, 0.027)]:
    base = np.array((x, y))
    d = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
    nn = np.array([-d[1], d[0]])
    mid = [base + d * L * t + nn * 0.012 * np.sin(np.pi * t) for t in np.linspace(0, 1, 6)]
    rib = [m + nn * wd * np.sin(np.pi * t) ** 0.8 for m, t in zip(mid, np.linspace(0, 1, 6))]
    rib2 = [m - nn * wd * 0.8 * np.sin(np.pi * t) ** 0.8 for m, t in zip(mid, np.linspace(0, 1, 6))]
    leaf = rib + rib2[::-1][1:-1]
    s.mass(leaf, 0.5, model=0.5, relief=0.3, flow=ang + 55, stroke=0.012, length=3, rub=0.8, grain=0.15,
           fade=fin * 0.9, name='leaf')
    s.lift([mid[1:-1]], width=0.0025, amount=0.55)
    s.stroke([rib[1:], rib2[1:]], pressure=0.55, width=0.0022, taper=0.4, wobble=0.2)

# ---- the branch: the side of the stick along it, darker underneath, the bark run between guides ------
top = Fs([(-0.35, 0.004), (0.0, 0.0), (0.4, -0.004), (0.85, 0.008)])
bot = Fs([(-0.35, 0.095), (0.0, 0.088), (0.4, 0.078), (0.85, 0.07)])
br = s.mass(top + bot[::-1], 0.62, model=0.55, relief=1.0, flow=deg(0), stroke=0.026, length=5, rub=0.35,
            grain=0.4, fade=fin, pressure=0.85, pools=[(*F(0.25, 0.07), 0.2, 0.03, 0.2, deg(0))], name='branch')
s.between(Fs([(-0.3, 0.02), (0.3, 0.014), (0.85, 0.02)]), Fs([(-0.3, 0.085), (0.3, 0.075), (0.85, 0.066)]), 26,
          width=0.0035, pressure=0.7, span=(0.08, 0.3), seed=1)
s.between(Fs([(-0.3, 0.06), (0.3, 0.054), (0.85, 0.05)]), Fs([(-0.3, 0.094), (0.3, 0.083), (0.85, 0.07)]), 14,
          width=0.009, pressure=0.85, span=(0.1, 0.35), broad=True, seed=2)
s.lift([Fs([(-0.2, 0.012), (0.1, 0.009), (0.45, 0.006)])], width=0.004, amount=0.35)
br.edge(pressure=0.8, width=0.003, lost=0.35, name='branch edge')

# ---- the far legs, behind the body: a hint of a hind foot and a hand -----------------------------------
far = fin * 0.75
s.mass(tube(Fs([(0.07, -0.02), (0.0, 0.005), (-0.02, 0.012)]), R([0.016, 0.012, 0.01])), 0.5, model=0.3,
       flow=None, smooth=False, stroke=0.01, length=3, fade=far, name='far shin')
for p in ([(-0.02, 0.012), (-0.06, 0.016), (-0.085, 0.03)], [(-0.02, 0.012), (-0.05, 0.03), (-0.06, 0.05)]):
    s.digit(Fs(p), R(0.011), R(0.007), value=0.5, fade=far)
for p in ([(0.40, 0.0), (0.45, -0.004), (0.48, 0.004)], [(0.40, 0.0), (0.44, 0.012), (0.46, 0.028)]):
    s.digit(Fs(p), R(0.011), R(0.0075), value=0.5, fade=far)

# ---- the body: a long low wedge, the back rising to the head; the belly pale -------------------------
body = Fs([(0.0, -0.03), (0.005, -0.1), (0.05, -0.152), (0.13, -0.152), (0.23, -0.145), (0.32, -0.158),
           (0.39, -0.13), (0.38, -0.05), (0.3, -0.01), (0.18, 0.0), (0.06, -0.004)])
bd = s.mass(body, 0.34, model=0.55, relief=1.0, over=0.9, crease=0.85, flow=[(*F(0.05, -0.08), deg(-60)),
            (*F(0.2, -0.12), deg(5)), (*F(0.2, -0.03), deg(0)), (*F(0.34, -0.1), deg(-30))],
            stroke=0.02, length=4, rub=0.85, grain=0.08, density=0.3, fade=fin,
            pools=[(*F(0.2, -0.02), 0.13, 0.025, 0.22, deg(0)), (*F(0.32, -0.04), 0.05, 0.03, 0.15)], name='body')
s.between(Fs([(0.08, -0.115), (0.2, -0.13), (0.33, -0.135)]), Fs([(0.08, -0.025), (0.2, -0.018), (0.33, -0.03)]),
          9, width=0.0022, pressure=0.45, span=(0.25, 0.6), seed=3)

# ---- the head: a blunt wedge under the eye, the jaw line, the snout -------------------------------------
head = Fs([(0.27, -0.15), (0.35, -0.182), (0.43, -0.168), (0.49, -0.127), (0.512, -0.095), (0.5, -0.07),
           (0.455, -0.048), (0.38, -0.034), (0.29, -0.05)])
hd = s.mass(head, 0.3, model=0.5, relief=1.0, over=0.7, crease=0.4, join=bd,
            flow=[(*F(0.36, -0.14), deg(-15)), (*F(0.46, -0.08), deg(20)), (*F(0.36, -0.06), deg(5))],
            stroke=0.016, length=3.5, rub=0.85, grain=0.08, density=0.3, fade=fin,
            pools=[(*F(0.40, -0.06), 0.05, 0.016, 0.2, deg(0))], name='head')
s.stroke([Fs([(0.495, -0.08), (0.46, -0.066), (0.41, -0.064), (0.36, -0.075), (0.335, -0.095)])],
         pressure=1.0, width=0.0035, taper=0.4)                                         # the mouth
s.stroke([Fs([(0.36, -0.077), (0.34, -0.06), (0.335, -0.045)])], pressure=0.7, width=0.0025, taper=0.5)
s.mass(oval(F(0.32, -0.11), R(0.017), R(0.016)), 0.5, model=0.6, relief=1.0, flow=deg(70), stroke=0.007, length=2.5,
       rub=0.6, grain=0.0, fade=fin, name='ear drum')
s.stroke([[F(0.32 + 0.018 * np.cos(q), -0.11 + 0.017 * np.sin(q)) for q in np.linspace(0.2, 3.6, 8)]],
         pressure=0.8, width=0.0022, taper=0.3)
# the pale fold running back from behind the eye along the flank, its shadow under it
fold = Fs([(0.33, -0.13), (0.25, -0.122), (0.15, -0.105), (0.07, -0.08)])
s.stroke([Fs([(0.33, -0.124), (0.25, -0.114), (0.15, -0.097), (0.07, -0.073)])], pressure=0.85, width=0.006,
         taper=0.5, broad=True)
s.lift([fold], width=0.005, amount=0.6)
s.stroke([Fs([(0.485, -0.105), (0.475, -0.1)])], pressure=1.1, width=0.004, taper=0.2)  # the nostril

# ---- the hind leg folded along the side: thigh forward, shin back, the foot forward again -----------
th = s.mass(tube(Fs([(0.045, -0.088), (0.15, -0.078), (0.25, -0.056)]), R([0.054, 0.04, 0.026])), 0.38, model=0.6,
            relief=1.0, over=0.9, crease=0.9, flow=deg(5), stroke=0.016, length=4, rub=0.85, grain=0.1, density=0.3,
            smooth=False,
            fade=fin, pools=[(*F(0.15, -0.035), 0.08, 0.018, 0.25, deg(0))], name='thigh')
s.between(Fs([(0.06, -0.115), (0.15, -0.105), (0.24, -0.074)]), Fs([(0.06, -0.035), (0.15, -0.035), (0.24, -0.028)]),
          7, width=0.0022, pressure=0.5, span=(0.3, 0.7), seed=4)
sh = s.mass(tube(Fs([(0.255, -0.045), (0.17, -0.028), (0.08, -0.018), (0.05, -0.012)]), R([0.022, 0.02, 0.016, 0.013])),
            0.4, model=0.6, relief=1.0, over=0.95, crease=0.9, flow=deg(-2), stroke=0.012, length=4, rub=0.5,
            grain=0.1, smooth=False, fade=fin, pools=[(*F(0.16, -0.015), 0.07, 0.01, 0.25, deg(0))], name='shin')
sh.edge(pressure=0.9, width=0.0028, lost=0.25, name='shin edge')
# the foot: from the heel forward along the bark, the toes spread and wrapping down its near face
s.mass(tube(Fs([(0.05, -0.012), (0.1, -0.004), (0.15, 0.0)]), R([0.014, 0.012, 0.01])), 0.42, model=0.5,
       over=0.9, crease=0.7, flow=deg(0), stroke=0.009, length=3, rub=0.5, grain=0.0, smooth=False, fade=fin,
       name='foot')
for p in ([(0.15, 0.0), (0.2, -0.004), (0.235, 0.002)], [(0.15, 0.0), (0.19, 0.012), (0.215, 0.03)],
          [(0.14, 0.002), (0.16, 0.024), (0.165, 0.05)], [(0.13, 0.002), (0.13, 0.028), (0.12, 0.052)]):
    s.digit(Fs(p), R(0.013), R(0.0095), value=0.36, fade=fin, hold=tuple(N))

# ---- the arm: bent under the shoulder, the hand on the bark ahead ---------------------------------------
s.mass(tube(Fs([(0.35, -0.08), (0.335, -0.045), (0.33, -0.012)]), R([0.017, 0.014, 0.012])), 0.38, model=0.55,
       over=0.9, crease=0.85, flow=deg(85), stroke=0.01, length=3, rub=0.5, grain=0.2, smooth=False, fade=fin,
       name='upper arm')
fa = s.mass(tube(Fs([(0.33, -0.012), (0.37, -0.008), (0.405, -0.004)]), R([0.012, 0.011, 0.01])), 0.4, model=0.5,
            over=0.9, crease=0.8, flow=deg(0), stroke=0.009, length=3, rub=0.5, grain=0.0, smooth=False, fade=fin,
            name='forearm')
for p in ([(0.405, -0.004), (0.44, -0.012), (0.47, -0.008)], [(0.405, -0.002), (0.435, 0.01), (0.452, 0.03)],
          [(0.4, 0.0), (0.41, 0.026), (0.405, 0.05)], [(0.395, 0.0), (0.38, 0.022), (0.37, 0.042)]):
    s.digit(Fs(p), R(0.012), R(0.009), value=0.34, fade=fin, hold=tuple(N))

# ---- the eye: a bulging globe on top of the head, a ridge over it, the lens-shaped pupil --------------
ec = F(0.405, -0.155)
s.mass(oval(F(0.405, -0.15), R(0.046), R(0.04), deg(-8)), 0.3, model=0.6, relief=1.0, over=0.6, crease=0.5,
       flow=None, stroke=0.012, length=3, rub=0.6, grain=0.0, fade=fin, name='eye bulge')
s.eye(ec, R(0.034), R(0.029), angle=deg(-6), iris=0.55, pupil=(0.72, 0.34), lid=1.0, flecks=20, catch=(-0.35, -0.45))
s.stroke([[F(0.405 + 0.046 * np.cos(q), -0.15 + 0.04 * np.sin(q)) for q in np.linspace(3.3, 5.0, 7)]],
         pressure=0.7, width=0.003, taper=0.4)                                           # the ridge over it

# ---- edges found again, the spots on the back, the lights lifted ---------------------------------------
bd.edge(pressure=0.85, width=0.003, lost=0.3, name='body edge')
hd.edge(pressure=0.85, width=0.003, lost=0.3, name='head edge')
th.edge(pressure=0.9, width=0.003, lost=0.3, name='thigh edge')
fa.edge(pressure=0.8, width=0.0025, lost=0.3, name='arm edge')
rng = np.random.default_rng(a.seed)
spots = [(rng.uniform(0.06, 0.32), rng.uniform(-0.135, -0.09)) for _ in range(14)]
s.stroke([[F(u, v), F(u + 0.004, v + 0.001)] for u, v in spots], pressure=0.6, width=0.0035, taper=0.2)
s.lift([Fs([(0.08, -0.105), (0.18, -0.132), (0.3, -0.142)]),
        Fs([(0.1, -0.098), (0.2, -0.085)])], width=0.006, amount=0.45)
# the shadow it throws on the top of the branch, rubbed
sh_m = mask_of(s, Fs([(0.02, 0.0), (0.2, 0.005), (0.4, 0.004), (0.4, 0.03), (0.2, 0.035), (0.02, 0.03)]), smooth=False)
s.tone(blur(sh_m, 0.006 * H) * fin, value=0.35, soft=0.004)

s.save(a.out)
if a.study:
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (W, H), (236, 234, 228))
    dr = ImageDraw.Draw(im)
    for pts in (body, head, top + bot[::-1]):
        dr.polygon([(x * H, y * H) for x, y in pts], outline=(40, 40, 40))
    im.save(a.study)
if a.film:
    s.film(a.film)
