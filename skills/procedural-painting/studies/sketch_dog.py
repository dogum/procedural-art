"""A seated dog, in charcoal: a scruffy terrier-like dog sitting three quarters to the left, head
turned toward us, ears hanging, tail curled on the ground. The dog is set up in 3D with stage.py
(ellipsoids and limbs melted together, a low light from the upper left) so the drawing knows where
the form turns, where the cast shadow falls and which way the fur grows; fusain.py then draws it
the way a charcoal sketch is made: light lines to place it, broad side strokes for the big tones,
heavier strokes in the shadows, short strokes for the fur, dark accents at the eyes, nose and paws,
a smudged shadow underneath, and the edges left to fade out.

    python sketch_dog.py --out dog.png [--height 1600] [--film dog.mp4] [--study study.png]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
from fusain import Sheet, draw_subject, ground_shadow, smoothstep, F32  # noqa: E402
from stage import Scene, Camera, ellipsoid, capsule, sphere, plane, torus  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--out', default='sketch_dog.png')
ap.add_argument('--height', type=int, default=1600)
ap.add_argument('--film', default=None)
ap.add_argument('--study', default=None)
ap.add_argument('--seed', type=int, default=4)
a = ap.parse_args()

H = a.height
W = int(round(H * 0.80))

# ---- the dog, in its own frame: x forward, y up, z to its left (metres) ---------------------------
YAW = 38.0                                    # degrees the dog is turned from facing straight left
c, s_ = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
# world: camera looks along +z; the dog faces left and toward us
FWD = np.array([-c, 0.0, -s_], F32)
LEFT = np.array([s_, 0.0, -c], F32) * -1      # its left side, away from us
UP = np.array([0, 1, 0], F32)


def Wp(x, y, z=0.0):
    return (FWD * x + UP * y + LEFT * z).astype(F32)


A = np.stack([FWD, UP, LEFT], 1)              # columns: the dog's axes in the world


def ell(cx, cy, cz, rx, ry, rz, tilt=0.0, roll=0.0, yaw=0.0):
    """An ellipsoid in the dog's frame, tilted (degrees) about its side axis (+ = front end up),
    rolled about its long axis and turned (yaw, + toward its left) about the vertical."""
    t, r, w = np.radians(tilt), np.radians(roll), np.radians(yaw)
    Rt = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]], F32)
    Rr = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]], F32)
    Ry = np.array([[np.cos(w), 0, -np.sin(w)], [0, 1, 0], [np.sin(w), 0, np.cos(w)]], F32)
    return ellipsoid(Wp(cx, cy, cz), (rx, ry, rz), rot=(A @ Ry @ Rt @ Rr).astype(F32))


HEAD_YAW = -10.0                              # the head turned toward us (degrees, about the neck)
PIV = np.array([0.05, 0.0, 0.0], F32)


def hp(x, y, z=0.0):
    """A point of the head, turned with it about the top of the neck: (x, y, z) in the dog's frame."""
    w = np.radians(HEAD_YAW)
    dx, dz = x - PIV[0], z - PIV[2]
    return (PIV[0] + dx * np.cos(w) - dz * np.sin(w), y, PIV[2] + dx * np.sin(w) + dz * np.cos(w))


def hell(cx, cy, cz, rx, ry, rz, **kw):
    return ell(*hp(cx, cy, cz), rx, ry, rz, yaw=HEAD_YAW, **kw)


def cap(p0, p1, r0, r1=None):
    return capsule(Wp(*p0), Wp(*p1), r0, r1)


sc = Scene(Camera((0.05, 0.34, -1.85), (0.06, 0.225, 0.0), fov=24), key=(-0.65, 0.75, -0.45),
           shadow=0.25, soft=14, backdrop=(0.86, 0.86, 0.83))
sc.add('ground', plane((0, 0, 0), (0, 1, 0)), '#d8d6cf')
body = [
    ell(-0.09, 0.13, 0.0, 0.13, 0.12, 0.105),                    # haunch and rump
    cap((-0.07, 0.15, 0), (0.02, 0.285, 0), 0.10, 0.09),          # the back, sitting up
    ell(0.05, 0.25, 0.0, 0.078, 0.105, 0.09, tilt=15),           # chest
    cap((0.035, 0.32, 0), (0.065, 0.39, 0), 0.066, 0.06),         # neck, short
]
sc.add('dog.body', body, '#a49c92', k=0.05, grain=(0, -1, 0))
head = [
    hell(0.08, 0.445, 0.0, 0.08, 0.074, 0.074, tilt=-5),          # skull, big for a small dog
    hell(0.145, 0.418, 0.0, 0.052, 0.044, 0.05, tilt=-8),         # muzzle
    hell(0.118, 0.39, 0.0, 0.05, 0.034, 0.048),                   # jaw and beard
    hell(0.10, 0.482, 0.0, 0.05, 0.028, 0.07),                    # the brow, a shelf over the eyes
]
sc.add('dog.head', head, '#a49c92', k=0.03)
sc.add('dog.nose', ell(*hp(0.192, 0.428, 0.0), 0.011, 0.0095, 0.014, yaw=HEAD_YAW), '#1d1b1a')
for side in (1, -1):
    sc.add(f'dog.eye{side}', sphere(Wp(*hp(0.150, 0.457, side * 0.037)), 0.0095), '#151413')
    sc.add(f'dog.ear{side}', hell(0.065, 0.405, side * 0.08, 0.036, 0.078, 0.016, tilt=-14, roll=side * 10),
           '#4e4640', grain=(0, -1, 0))
    # front legs: from the chest straight down to the paws
    sc.add(f'dog.fleg{side}', [cap((0.06, 0.23, side * 0.047), (0.085, 0.04, side * 0.05), 0.029, 0.022),
                               ell(0.105, 0.017, side * 0.05, 0.038, 0.018, 0.026)], '#a49c92', k=0.012,
           grain=(0, -1, 0))
    # hind legs folded: the thigh along the flank, the hock lying on the ground, the paw forward
    sc.add(f'dog.hleg{side}', [ell(-0.045, 0.105, side * 0.105, 0.12, 0.088, 0.05, tilt=28),
                               cap((-0.15, 0.036, side * 0.11), (0.005, 0.024, side * 0.115), 0.033, 0.024),
                               ell(0.045, 0.019, side * 0.115, 0.05, 0.02, 0.03)], '#a49c92', k=0.012,
           grain=(1, 0, 0))
# the tail: out behind and curling round on the ground toward us, tip lifted
tail = [cap((-0.19, 0.07, 0.0), (-0.255, 0.07, -0.02), 0.024, 0.021),
        cap((-0.255, 0.07, -0.02), (-0.30, 0.11, -0.035), 0.021, 0.018),
        cap((-0.30, 0.11, -0.035), (-0.305, 0.17, -0.04), 0.018, 0.015),
        cap((-0.305, 0.17, -0.04), (-0.275, 0.205, -0.035), 0.015, 0.009)]
sc.add('dog.tail', tail, '#988f86', k=0.01)
sc.add('dog.collar', torus(Wp(0.05, 0.355, 0), 0.064, 0.009, rot=None), '#3a3532')

sheet = Sheet(W, H, seed=a.seed, film=bool(a.film))
B = sc.render(sheet, res=640)
if a.study:
    from PIL import Image
    Image.fromarray((np.clip(B.study, 0, 1) * 255).astype(np.uint8)).save(a.study)

x, y = sheet.x, sheet.y
dog = np.clip(sum(B.group(n) for n in ['dog']), 0, 1)
# the drawing fades out toward the far hind leg and the end of the tail, as a sketch is left
fade = 1 - 0.55 * smoothstep(0.62, 0.9, x / (W / H)) * smoothstep(0.55, 0.95, y)
draw_subject(sheet, B, dog, fade=fade, fur=0.6, broad=1.8, accents=['dog.eye1', 'dog.eye-1', 'dog.nose', 'dog.collar'],
             darks=['dog.ear1', 'dog.ear-1'], name='dog')
ground_shadow(sheet, B, 'ground', depth=0.9, subject=dog)
sheet.save(a.out)
if a.film:
    sheet.film(a.film)
