"""A seated dog, in charcoal: a scruffy terrier sitting three quarters to the left, head turned
toward us, a blocky head with a bearded muzzle, drop ears, dark markings on the back and ears, a
collar with a ring, chunky front legs and a tail curled up behind. The dog is set up in 3D with
stage.py (rounded boxes, ellipsoids and limbs melted together, a light from the upper left) so the
drawing knows where the form turns, where the cast shadow falls and which way the coat grows;
fusain.py then draws it the way a charcoal sketch is made: light lines to place it, the side of
the stick for the big tonal blocks, harder for the shadow shapes and the markings, a few strokes
for the coat, the tip for the accents (eyes, nose, collar, between the toes), a light caught in
each eye with the eraser, a smudged shadow underneath, and the edges left to fade out.

    python sketch_dog.py --out dog.png [--height 1600] [--film dog.mp4] [--study study.png]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
from fusain import Sheet, draw_subject, ground_shadow, smoothstep, value_noise, F32  # noqa: E402
from stage import Scene, Camera, ellipsoid, capsule, sphere, plane, torus, box  # noqa: E402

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
YAW = 34.0                                    # degrees the dog is turned from facing straight left
c, s_ = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
# world: the camera looks along +z; the dog faces left and toward us, its left side away from us
FWD = np.array([-c, 0.0, -s_], F32)
LEFT = np.array([-s_, 0.0, c], F32)
UP = np.array([0, 1, 0], F32)
A = np.stack([FWD, UP, LEFT], 1)              # columns: the dog's axes in the world


def Wp(x, y, z=0.0):
    return (FWD * x + UP * y + LEFT * z).astype(F32)


def R(tilt=0.0, roll=0.0, yaw=0.0):
    """A turn in the dog's frame -> world matrix: tilt (degrees) about its side axis (+ = front end
    up), roll about its long axis (+ = its left side down), yaw (+ toward its left) about the vertical."""
    t, r, w = np.radians(tilt), np.radians(roll), np.radians(yaw)
    Rt = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]], F32)
    Rr = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]], F32)
    Ry = np.array([[np.cos(w), 0, -np.sin(w)], [0, 1, 0], [np.sin(w), 0, np.cos(w)]], F32)
    return (A @ Ry @ Rt @ Rr).astype(F32)


def ell(cx, cy, cz, rx, ry, rz, **kw):
    return ellipsoid(Wp(cx, cy, cz), (rx, ry, rz), rot=R(**kw))


HEAD_YAW = -24.0                              # the head turned toward us (degrees, about the neck)
HEAD_TILT = -2.0                              # and dipped a touch
PIV = np.array([0.05, 0.36, 0.0], F32)


def hp(x, y, z=0.0):
    """A point of the head, turned with it about the top of the neck: (x, y, z) in the dog's frame."""
    p = np.array([x, y, z], F32) - PIV
    t, w = np.radians(HEAD_TILT), np.radians(HEAD_YAW)
    p = np.array([p[0] * np.cos(t) - p[1] * np.sin(t), p[0] * np.sin(t) + p[1] * np.cos(t), p[2]], F32)
    p = np.array([p[0] * np.cos(w) - p[2] * np.sin(w), p[1], p[0] * np.sin(w) + p[2] * np.cos(w)], F32)
    return tuple(p + PIV)


def hell(cx, cy, cz, rx, ry, rz, tilt=0.0, roll=0.0):
    return ellipsoid(Wp(*hp(cx, cy, cz)), (rx, ry, rz), rot=R(tilt + HEAD_TILT, roll, HEAD_YAW))


def hbox(cx, cy, cz, hx, hy, hz, r, tilt=0.0):
    return box(Wp(*hp(cx, cy, cz)), (hx, hy, hz), rot=R(tilt + HEAD_TILT, 0, HEAD_YAW), r=r)


def cap(p0, p1, r0, r1=None):
    return capsule(Wp(*p0), Wp(*p1), r0, r1)


sc = Scene(Camera((0.02, 0.33, -1.85), (0.02, 0.235, 0.0), fov=24), key=(-0.4, 0.75, -0.8),
           shadow=0.25, soft=14, backdrop=(0.86, 0.86, 0.83))
sc.add('ground', plane((0, 0, 0), (0, 1, 0)), '#d8d6cf')
COAT = '#a8a096'
body = [
    ell(-0.085, 0.12, 0.0, 0.12, 0.11, 0.10),                     # haunch and rump
    cap((-0.07, 0.15, 0), (0.015, 0.29, 0), 0.088, 0.078),        # the back, sitting up
    ell(0.045, 0.245, 0.0, 0.07, 0.10, 0.075, tilt=15),           # chest, deep and narrow
    cap((0.03, 0.31, 0), (0.06, 0.38, 0), 0.058, 0.052),          # neck, short
]
sc.add('dog.body', body, COAT, k=0.045, grain=(0, -1, 0))
head = [
    hell(0.075, 0.44, 0.0, 0.06, 0.054, 0.056),                   # skull, domed
    hbox(0.085, 0.43, 0.0, 0.045, 0.038, 0.05, 0.025),            # squared off at the cheeks
    hell(0.098, 0.474, 0.0, 0.042, 0.022, 0.058),                 # the brow, a shelf over the eyes
    hbox(0.158, 0.416, 0.0, 0.05, 0.026, 0.034, 0.02, tilt=-6),    # muzzle, square, below the stop
    hell(0.158, 0.396, 0.0, 0.048, 0.028, 0.036, tilt=-14),       # the beard: coat hanging off the muzzle
    hell(0.11, 0.39, 0.0, 0.04, 0.032, 0.046, tilt=-25),          # and the chin
]
sc.add('dog.head', head, COAT, k=0.016)
sc.add('dog.nose', ell(*hp(0.207, 0.43, 0.0), 0.0105, 0.0095, 0.0145, tilt=HEAD_TILT, yaw=HEAD_YAW), '#1d1b1a')
for side in (1, -1):
    # small dark eyes set under the brow, a little apart
    sc.add(f'dog.eye{side}', sphere(Wp(*hp(0.124, 0.456, side * 0.033)), 0.0092), '#151413')
    # drop ears: set high on the skull, the leather folding over and hanging by the cheek
    sc.add(f'dog.ear{side}', [hell(0.062, 0.482, side * 0.052, 0.028, 0.018, 0.024, roll=side * 35),
                              hell(0.07, 0.448, side * 0.082, 0.03, 0.052, 0.011, tilt=-16, roll=side * 24)],
           '#5c554e', k=0.01, grain=(0, -1, 0))
    # front legs: chunky, straight down from the chest to big paws
    sc.add(f'dog.fleg{side}', [cap((0.055, 0.22, side * 0.042), (0.08, 0.045, side * 0.048), 0.032, 0.026),
                               ell(0.1, 0.019, side * 0.05, 0.042, 0.02, 0.03)], COAT, k=0.012, grain=(0, -1, 0))
    # hind legs folded: the thigh along the flank, the hock lying on the ground, the paw forward
    sc.add(f'dog.hleg{side}', [ell(-0.045, 0.1, side * 0.098, 0.11, 0.082, 0.046, tilt=28),
                               cap((-0.14, 0.034, side * 0.105), (0.0, 0.024, side * 0.11), 0.031, 0.024),
                               ell(0.04, 0.019, side * 0.11, 0.046, 0.02, 0.03)], COAT, k=0.012,
           grain=(1, 0, 0))
# the tail: out behind along the ground, then curling up
tail = [cap((-0.18, 0.09, 0.0), (-0.26, 0.075, -0.01), 0.026, 0.023),
        cap((-0.26, 0.075, -0.01), (-0.32, 0.1, -0.02), 0.023, 0.019),
        cap((-0.32, 0.1, -0.02), (-0.34, 0.16, -0.025), 0.019, 0.014),
        cap((-0.34, 0.16, -0.025), (-0.315, 0.205, -0.025), 0.014, 0.007)]
sc.add('dog.tail', tail, '#6f685f', k=0.01)
# the collar round the neck, tilted with it, and its ring hanging at the throat
sc.add('dog.collar', torus(Wp(0.045, 0.345, 0), 0.059, 0.008, rot=R(tilt=-20)), '#3a3532')
sc.add('dog.ring', torus(Wp(0.108, 0.315, -0.004), 0.013, 0.0032, rot=R(tilt=-20, roll=90)), '#2c2826')

sheet = Sheet(W, H, seed=a.seed, film=bool(a.film))
B = sc.render(sheet, res=700)
if a.study:
    from PIL import Image
    Image.fromarray((np.clip(B.study, 0, 1) * 255).astype(np.uint8)).save(a.study)

x, y = sheet.x, sheet.y
dog = np.clip(B.group('dog'), 0, 1)
# markings: a dark saddle over the back and shoulder and a patch on the haunch, ragged at the edge
rng = np.random.default_rng(a.seed + 7)
nz = value_noise(H, W, 0.03 * H, rng, octaves=2) - 0.5
marks = np.zeros((H, W), F32)
for (px, py, pz), rx, ry, ang in [((-0.02, 0.29, -0.07), 0.07, 0.05, -1.0), ((-0.11, 0.17, -0.1), 0.05, 0.04, 0.2),
                                  ((0.06, 0.37, -0.03), 0.035, 0.018, -0.3)]:
    cx, cy = B.project(Wp(px, py, pz))
    u = ((x - cx) * np.cos(ang) + (y - cy) * np.sin(ang)) / rx
    v = (-(x - cx) * np.sin(ang) + (y - cy) * np.cos(ang)) / ry
    marks = np.maximum(marks, smoothstep(1.2, 0.7, np.hypot(u, v) + 0.5 * nz))
marks *= B.group('dog.body') + B.masks['dog.hleg-1'] * 0.8
marks = np.maximum(marks, 0.7 * B.group('dog.ear'))          # and the ears
# the drawing fades out toward the far hind leg and the tail, as a sketch is left
fade = 1 - 0.45 * smoothstep(0.6, 0.88, x / (W / H)) * smoothstep(0.45, 0.9, y)
draw_subject(sheet, B, dog, fade=fade, fur=0.65, shade=0.64, body=0.1, dark_field=marks,
             accents=['dog.eye1', 'dog.eye-1', 'dog.nose', 'dog.collar', 'dog.ring'],
             name='dog')
# a light caught in each eye, and on the top of the nose, lifted with a pinched eraser
for side in (1, -1):
    ex, ey = B.project(Wp(*hp(0.131, 0.461, side * 0.031)))
    sheet.erase(np.exp(-((x - ex) ** 2 + (y - ey) ** 2) / (2 * 0.0024 ** 2)), amount=0.9)
nx, ny = B.project(Wp(*hp(0.21, 0.439, -0.006)))
sheet.erase(np.exp(-((x - nx) ** 2 + (y - ny) ** 2) / (2 * 0.003 ** 2)), amount=0.6)
# the toes: a couple of short dark cuts on each front paw
cuts = []
for side in (1, -1):
    for dz in (-0.012, 0.012):
        p0 = B.project(Wp(0.118, 0.03, side * 0.05 + dz))
        p1 = B.project(Wp(0.126, 0.012, side * 0.05 + dz))
        cuts.append([p0, p1])
sheet.stroke(cuts, pressure=1.1, width=0.0028, wobble=0.1)
ground_shadow(sheet, B, 'ground', depth=0.9, subject=dog)
sheet.save(a.out)
if a.film:
    sheet.film(a.film)
