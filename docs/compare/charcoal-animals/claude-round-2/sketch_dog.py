"""A seated dog, in charcoal (round 2): a scruffy terrier sitting three quarters to the left, its head
turned toward us, a blocky skull with a bearded muzzle, a dark nose, eyes under shaggy brows, both
drop ears hanging (the far one a dark flap against the neck), a collar with a ring, a dark saddle on
the back, chunky front legs on round paws, the haunch folded under and the tail curled up behind.

Round 2 draws the dog part by part with fusain's drawing-by-parts kit, back to front: each part an
authored outline laid as a rounded mass in the light from the upper left, with the lie of the coat
given by a few anchors per part (Sheet.mass flow anchors), then a few locks of fur per part where
they explain the form (Part.tufts), the beard hanging off the muzzle, the eyes and the nose in
compressed charcoal, the edges found in the shadow and lost in the light, and the drawing let go
toward the margins (completion).

    python sketch_dog.py --out dog.png [--height 1600] [--film dog.mp4] [--study study.png]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
from fusain import Sheet, tube, oval, completion, blur, F32  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--out', default='sketch_dog.png')
ap.add_argument('--height', type=int, default=1600)
ap.add_argument('--film', default=None)
ap.add_argument('--study', default=None)
ap.add_argument('--seed', type=int, default=4)
a = ap.parse_args()

H = a.height
W = int(round(H * 0.75))
s = Sheet(W, H, seed=a.seed, paper='grey', stick='vine', tooth=1.05, film=bool(a.film))
fin = completion(s, 0.38, 0.45, 0.42, 0.6, soft=0.4, ragged=0.35)
COAT = 0.22                                       # a pale coat
MARK = 0.82                                       # the dark markings


def coat(*args, **kw):
    """A part of the coat: a mass with its edge rubbed soft so the parts melt into one another."""
    kw.setdefault('soft', 0.006)
    return s.mass(*args, **kw)


# ---- the tail, curled up behind ---------------------------------------------------------------------
tl = coat(tube([(0.585, 0.8), (0.65, 0.81), (0.7, 0.78), (0.715, 0.72), (0.70, 0.68)],
                 [0.022, 0.02, 0.017, 0.013, 0.008]), 0.7, model=0.4, soft=0.003, flow=None, smooth=False, stroke=0.012,
            fade=fin, name='tail')
tl.tufts(50, length=0.022, curl=0.4, width=0.002, bunch=3, fringe=0.6, grow=(1, -0.3), seed=1)

# ---- the far front leg, behind -----------------------------------------------------------------------
coat(tube([(0.415, 0.64), (0.42, 0.76), (0.425, 0.85)], [0.026, 0.021, 0.02]), COAT + 0.12, model=0.5,
       flow=92, smooth=False, stroke=0.012, fade=fin * 0.9, name='far leg')
coat(oval((0.435, 0.86), 0.03, 0.016), COAT + 0.1, model=0.5, flow=0, stroke=0.01, fade=fin * 0.9, name='far paw')

# ---- the body: the back from the neck down to the rump, a dark saddle on it --------------------------
torso = [(0.32, 0.43), (0.42, 0.385), (0.5, 0.44), (0.57, 0.55), (0.62, 0.68), (0.62, 0.79), (0.55, 0.85),
         (0.42, 0.84), (0.32, 0.76), (0.28, 0.6)]
to = coat(torso, COAT, model=0.7, relief=1.0, flow=[(0.42, 0.43, 30), (0.52, 0.55, 60), (0.58, 0.7, 80),
                                                      (0.36, 0.6, 95)],
            pools=[(0.54, 0.55, 0.035, 0.12, MARK - COAT, 60), (0.6, 0.64, 0.03, 0.08, 0.25, 70)],
            stroke=0.024, length=5, rub=0.6, grain=0.2, fade=fin, name='body')
# the haunch folded under, its round edge found
hh = coat(oval((0.52, 0.75), 0.11, 0.1, -20), COAT + 0.05, model=0.6, over=0.4, crease=0.0, join=to,
            flow=None, stroke=0.02, length=4, rub=0.6, grain=0.2, fade=fin,
            pools=[(0.58, 0.7, 0.04, 0.06, 0.2, 60)], name='haunch')
coat(oval((0.505, 0.865), 0.045, 0.017), COAT + 0.05, model=0.5, over=0.8, crease=0.6, flow=0, stroke=0.01,
       fade=fin, name='hind paw')
# the chest, pale and full, the coat hanging off it
ch = coat([(0.27, 0.45), (0.34, 0.42), (0.38, 0.5), (0.39, 0.62), (0.36, 0.72), (0.3, 0.73), (0.26, 0.6)],
            COAT - 0.05, model=0.45, over=0.7, crease=0.5, join=to, flow=[(0.31, 0.5, 100), (0.33, 0.66, 92)],
            stroke=0.02, length=4, rub=0.6, grain=0.2, fade=fin, name='chest')

# the neck, carrying the head
nk = coat([(0.28, 0.36), (0.4, 0.33), (0.46, 0.42), (0.44, 0.5), (0.33, 0.5), (0.27, 0.44)], COAT + 0.05,
            model=0.45, over=0.0, dust=0.3, join=to, flow=[(0.33, 0.4, 100), (0.42, 0.42, 60)], stroke=0.02, length=4,
            fade=fin, name='neck')
nk.tufts(40, length=0.024, curl=0.3, width=0.002, bunch=3, fringe=0.3, seed=10)

# ---- the near front leg, straight, the paw on the ground ----------------------------------------------
lg = coat(tube([(0.33, 0.62), (0.325, 0.74), (0.32, 0.845)], [0.034, 0.025, 0.023]), COAT, model=0.55,
            over=0.85, crease=0.7, flow=93, smooth=False, stroke=0.014, length=4, fade=fin, name='near leg')
pw = coat(oval((0.31, 0.858), 0.036, 0.02), COAT, model=0.5, over=0.85, crease=0.5, flow=0, stroke=0.012,
            fade=fin, name='near paw')
for x in (0.29, 0.305, 0.32):
    s.stroke([[(x, 0.848), (x - 0.002, 0.872)]], pressure=0.85, width=0.0025, taper=0.4)      # between the toes

# ---- the coat: a few locks where they explain the form -------------------------------------------------
to.tufts(240, length=0.024, curl=0.35, width=0.0022, bunch=3, pressure=1.05, fringe=0.2, light=0.1, seed=2)
hh.tufts(120, length=0.02, curl=0.4, width=0.002, bunch=3, fringe=0.15, light=0.1, seed=3)
ch.tufts(110, length=0.026, curl=0.25, width=0.002, bunch=3, fringe=0.35, light=0.15, seed=4)
lg.tufts(60, length=0.018, curl=0.2, width=0.0018, bunch=3, fringe=0.3, seed=5)

# ---- the collar, round the neck, with its ring -------------------------------------------------------
col = [(0.28, 0.425), (0.33, 0.44), (0.38, 0.445), (0.43, 0.425)]
s.set_stick('compressed')
s.stroke([col], pressure=1.1, width=0.011, taper=0.15, broad=True)
s.set_stick('vine')
s.lift([[(0.29, 0.42), (0.33, 0.433), (0.38, 0.438)]], width=0.0022, amount=0.45)
s.stroke([[(0.335 + 0.012 * np.cos(q), 0.462 + 0.014 * np.sin(q)) for q in np.linspace(-1.2, 4.4, 10)]],
         pressure=0.95, width=0.003, taper=0.2)                                              # the ring

# ---- the head: the far ear behind, the skull, the near ear, the muzzle and its beard -------------------
fe = coat([(0.39, 0.2), (0.43, 0.205), (0.455, 0.25), (0.46, 0.31), (0.445, 0.345), (0.42, 0.33),
             (0.405, 0.27)], MARK, model=0.35, flow=[(0.43, 0.22, 60), (0.445, 0.31, 85)], stroke=0.014,
            fade=fin, name='far ear')
sk = coat([(0.26, 0.2), (0.31, 0.175), (0.38, 0.175), (0.425, 0.205), (0.435, 0.27), (0.42, 0.34),
             (0.37, 0.38), (0.31, 0.375), (0.27, 0.33)], COAT + 0.05, model=0.55, over=0.85, crease=0.6, relief=1.0,
            flow=[(0.33, 0.2, 10), (0.4, 0.27, 75), (0.3, 0.34, 120), (0.37, 0.36, 95)],
            pools=[(0.4, 0.3, 0.025, 0.06, 0.15, 80), (0.31, 0.21, 0.05, 0.02, 0.12)], stroke=0.018, length=4,
            rub=0.6, grain=0.08, fade=fin, name='skull')
sk.tufts(90, length=0.016, curl=0.3, width=0.0018, bunch=3, fringe=0.3, light=0.12, grow=(1, 0.3), seed=6)
ne = coat([(0.275, 0.19), (0.25, 0.215), (0.24, 0.26), (0.245, 0.31), (0.265, 0.32), (0.285, 0.28),
             (0.295, 0.22)], MARK - 0.05, model=0.45, over=0.85, crease=0.6, flow=[(0.27, 0.21, 115),
                                                                                  (0.26, 0.29, 95)],
            stroke=0.012, length=4, rub=0.5, grain=0.25, fade=fin, name='near ear')
s.lift([[(0.252, 0.212), (0.275, 0.195), (0.292, 0.205)]], width=0.004, amount=0.5)      # the fold catches the light
mz = coat([(0.29, 0.265), (0.22, 0.272), (0.17, 0.29), (0.158, 0.32), (0.172, 0.35), (0.23, 0.372),
             (0.29, 0.37), (0.31, 0.32)], COAT - 0.02, model=0.5, over=0.85, crease=0.5, join=sk,
            flow=[(0.21, 0.29, 175), (0.22, 0.35, 105), (0.29, 0.33, 120)], stroke=0.014, length=4, rub=0.6,
            grain=0.2, fade=fin, name='muzzle')
# the beard hanging off the muzzle and the chin
beard = mz.tufts(130, length=0.034, curl=0.2, width=0.0018, bunch=3, fringe=0.9, light=0.15,
                 where=(s.y > 0.335).astype(F32), seed=7)
ne.tufts(25, length=0.02, curl=0.2, width=0.0018, bunch=3, fringe=0.5, seed=8)
fe.tufts(25, length=0.02, curl=0.2, width=0.0018, bunch=3, fringe=0.5, seed=9)

# ---- the face: nose, mouth, eyes under the brows ----------------------------------------------------
s.set_stick('compressed')
s.mass([(0.152, 0.302), (0.177, 0.293), (0.19, 0.31), (0.183, 0.328), (0.158, 0.332)], 1.2, model=0.3, over=0.9,
       flow=0, stroke=0.008, length=2, rub=0.3, grain=0.0, name='nose')
s.set_stick('vine')
s.lift([[(0.161, 0.303), (0.174, 0.299)]], width=0.003, amount=0.6)                          # wet light on it
s.stroke([[(0.168, 0.343), (0.2, 0.356), (0.235, 0.36), (0.265, 0.352)]], pressure=0.95, width=0.003, taper=0.4)
s.stroke([[(0.171, 0.332), (0.169, 0.344)]], pressure=0.8, width=0.0025, taper=0.4)
s.eye((0.285, 0.258), 0.0115, 0.0095, angle=-8, iris=0.85, pupil=(0.6, 0.65), lid=0.9, flecks=0,
      catch=(-0.35, -0.35))
s.eye((0.36, 0.25), 0.011, 0.009, angle=-5, iris=0.85, pupil=(0.6, 0.65), lid=0.9, flecks=0,
      catch=(-0.35, -0.35))
s.stroke([[(0.27, 0.243), (0.285, 0.236), (0.302, 0.24)], [(0.345, 0.233), (0.362, 0.228), (0.378, 0.233)]],
         pressure=0.9, width=0.004, taper=0.5)                                               # the brows
rng = np.random.default_rng(a.seed)
br = [[(x, 0.236 + rng.uniform(-0.004, 0.004)), (x - 0.012 + rng.uniform(-0.004, 0.004), 0.222)]
      for x in np.r_[np.linspace(0.27, 0.3, 4), np.linspace(0.345, 0.375, 4)]]
s.stroke(br, pressure=0.7, width=0.0018, taper=0.6)                                          # brow hairs
s.stroke([[(0.185, 0.322), (0.13 - 0.01 * k, 0.305 + 0.012 * k)] for k in range(3)], pressure=0.45, width=0.0012,
         taper=0.7)                                                                          # whiskers

# ---- edges found in the shadow, the ground --------------------------------------------------------------
for p, nm in ((to, "body"), (hh, "haunch"), (sk, "skull"), (lg, "leg"), (pw, "paw"), (tl, "tail")):
    p.edge(pressure=0.8, width=0.0028, lost=0.35, name=f'{nm} edge')
gm = np.exp(-(((s.x - 0.47) / 0.2) ** 2 + ((s.y - 0.875) / 0.014) ** 2)).astype(F32)
s.hatch(gm > 0.1, tone=gm * 0.55, flow=0.0, spacing=0.01, width=0.012, length=0.09, pressure=0.7, name='ground')
s.smudge(blur(gm, 0.006 * H), amount=0.6, reach=0.008, direction=0.0)

s.save(a.out)
if a.study:
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (W, H), (236, 234, 228))
    dr = ImageDraw.Draw(im)
    for pts in (torso,):
        dr.polygon([(x * H, y * H) for x, y in pts], outline=(40, 40, 40))
    im.save(a.study)
if a.film:
    s.film(a.film)
