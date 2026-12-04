# fusain.py: charcoal and graphite, stroke by stroke

A third medium beside oil (`atelier.py`) and watercolour (`aquarelle.py`): a stick of charcoal or a
graphite lead on toothed paper. Nothing filters a finished picture. Every mark is a stroke laid
along a path, and the drawing is the sum of them.

```python
from fusain import *
from stage import Scene, Camera, ellipsoid, capsule, sphere, plane

sc = Scene(Camera((0, 0.34, -1.9), (0.05, 0.22, 0)), key=(-0.65, 0.75, -0.45))
sc.add('ground', plane((0, 0, 0), (0, 1, 0)), '#d8d6cf')
sc.add('dog.body', [...], '#a49c92', k=0.05, grain=(0, -1, 0))     # grain = the way the fur lies
...
s = Sheet(1280, 1600, seed=4)
B = sc.render(s, res=640)
dog = B.group('dog')
draw_subject(s, B, dog, fur=0.65, shade=0.64, dark_field=markings, accents=['dog.eye1', 'dog.nose'])
ground_shadow(s, B, 'ground', subject=dog)
s.save('dog.png')
```

Read one of the three studies before writing your own: `studies/sketch_dog.py` (a terrier's coat: fur, a
shaggy outline, dark markings as a `dark_field`, a blocky head from rounded boxes), `studies/sketch_frog.py`
(smooth skin: tone rubbed with the stump, each part's edge found with the tip, a glossy eye, a branch
in long bold strokes, leaves as a few loose side strokes), `studies/sketch_crow.py` (a black bird, every flight feather
its own blade so strokes radiate along each). Each takes `--out --height --film --study --seed`.

## What is simulated

| Part | How |
|---|---|
| Paper | A tooth height field (fine fibres, a coarser grain, a slow cockle), kept as a rank 0..1 so a pressure of p touches about the top p of the grain. The paper is the light; nothing white is drawn. Papers: `grey` (default, warm light grey), `ingres` (cream, more tooth), `white`. |
| Stick | `vine` (soft willow charcoal), `compressed` (deep black, fills more of the grain), `graphite` (silvery, a little sheen where thick). `set_stick()` changes it between calls. |
| Stroke | A path resampled every half pixel, with a pressure profile: it lands darker, holds, and lifts off over the last third. On its **side** (`side=True`) the stick is a band with streaks that run the whole stroke (its worn face), ragged edges and a band that narrows as it lifts; on its **tip** it is a line. A little wobble. |
| Deposit | Each sample is splatted bilinearly. Its contact with the paper depends on pressure against the tooth: a light touch marks only the crowns of the grain, pressing harder fills the valleys. Passes add up and saturate (`cap`), so the same place cannot get blacker than the stick. |
| Hands | `smudge` spreads the charcoal under a mask (every way, or pushed along a direction), lifts a little and fills the valleys, so smudged tone goes smooth. `erase` lifts it again but never quite back to clean paper in the valleys. `tone` is charcoal dust rubbed in flat. |

### The broad stroke

`broad=True` on `stroke` or `hatch` lays the stick flat on its side, the way the big tones of a
charcoal sketch are blocked in: a band 3 to 8 times the tip's width, pressed harder along its middle
(a cosine profile across the band) so the core is dark and the edges feather out, few streaks from
the worn face, and more charcoal per pass. Under heavy pressure the stick fills the valleys of the
paper too, so the grain shows only where the pressure drops: at the edges and where the stroke
lifts off. `draw_subject` uses it for its first three tonal passes; fine strokes only go on top, sparse.

## The Sheet

`Sheet(width, height, seed=1, paper='grey', stick='vine', tooth=1.0, film=False)`

Coordinates are picture units as in atelier: `x` from 0 to width/height, `y` from 0 (top) to 1;
sizes are fractions of the height. Fields (masks, tones, angles) are H × W arrays; `s.x`, `s.y` are
the coordinate fields.

| Call | What it does |
|---|---|
| `stroke(lines, pressure=0.8, width=0.006, side=False, wobble=0.15, taper=0.3, land=0.35, broad=False)` | Deliberate strokes: each line a list of (x, y), drawn once in order (smoothed through its points). An accent, a toe, a mouth line, a twig. |
| `hatch(mask, tone, flow, spacing=0.012, length=0.06, width=None, pressure=1.0, side=True, jitter=0.18, cross=0.0, both=True, density=1.0, confine=True, broad=False)` | Tone from many strokes. Seeds scattered over the mask; each stroke grows both ways from its seed along `flow` (an angle field, or a number) and stops at the mask's edge (`confine=False` lets it run over, for fur flicks). Darker `tone` (0..1, number or field) = closer and harder strokes. `cross` adds a second pass at that angle where the tone is above 0.55. |
| `contour(shape, weight=1.0, pressure=0.9, width=0.0035, seg=(0.03, 0.12), gap=0.35, lost=0.25)` | Lines along a mask's edge, broken into strokes of `seg` length with gaps; each pressed by `weight` (a field: `1 - light` makes edges lost where the light hits them) and dropped where weight < `lost`. Some are found again a little off (`double`). |
| `smudge(mask, amount=0.6, direction=None, reach=0.012, lift=0.15)` | Rub with a finger or stump. |
| `erase(mask, amount=0.8)` | Lift lights and glints. |
| `lift(lines, width=0.004, amount=0.7)` | The edge of an eraser pulled along lines: light edges on feathers, a light line above a fold. |
| `tone(mask, value)` | A flat rubbed-in base tone to draw over. |
| `trace(seeds, flow, length, mask=None)` | Paths along a field from seed points (pixels): what `hatch` uses. |
| `save(path)`, `render()`, `film(path)` | The sheet; the process film (one frame per call, needs `film=True` and ffmpeg). |

## From a 3D stage to a drawing

`draw_subject(sheet, B, mask, fade=1, fur=0, accents=(), darks=(), scale=1, broad=1, body=0, shade=0.8, dark_field=None, lines=True)`
draws a subject from a `stage.Scene.render` the way a charcoal sketch is built:

1. **Placing lines**: long, light, a little wrong, mostly lost under the tone later.
2. **The big tonal blocks**: long broad strokes (the stick laid flat) over everything not in full
   light; the lit planes stay paper.
3. **The shadow shapes and the markings**, broad again and pressed harder.
4. **The darkest darks**: the core of the shadow, where forms overlap (`internal_edges`, from jumps in depth inside the outline), and the `darks` objects (inside ears, toe pads).
5. **Texture**, sparse: a few side strokes with the form, and with `fur` (0..1) short strokes along the growth, flicks across the outline, and the outline itself broken into locks.
6. **The outline**, found where it is in shadow and lost in the light.
7. **Accents** in compressed charcoal (`accents`: eyes, nose, beak, feet).
8. **Lights lifted** with the eraser.

| Argument | Meaning |
|---|---|
| `fade` | multiplies every tone: leave parts unfinished (a field fading toward an edge of the sheet) |
| `broad` | multiplies the width of the broad tonal strokes (1 is already the stick laid flat) |
| `body` | a value over the whole subject in the light too (0 a white thing, 0.2 a black bird whose own colour is dark) |
| `shade` | the value of the shadow side: 0.8 for a strong light, 0.6 to keep a pale coat pale in shadow |
| `dark_field` | an H × W field 0..1 of markings drawn dark whatever the light: patches on a coat, dark ears |
| `scale` | stroke size for a smaller or larger subject |

Values come from `values(B)`: the planes ranked as a draughtsman ranks them (the lit side in a few
light values, the turn, the core darkest, reflected light lifting the shadow side that faces down,
cast shadows), darkened by each object's own colour so a black nose or a dark ear reads in light.
Directions come from `B.flow`, which follows each part's long axis or a Thing's `grain`: give fur,
feathers and bark the grain they grow along.

`ground_shadow(sheet, B, ground, depth=0.8, subject=mask, under=0.6)` lays the cast shadow on a
stage's ground near the subject's feet with flat strokes and rubs it, plus the dark a subject keeps
right under itself.

## Making a subject read

The drawing is only as good as the 3D model's silhouette. Spend the rounds there:
render with `--study study.png` and check the shape before the strokes.

- Build an animal from ellipsoids and capsules melted with `k` (a few centimetres for a body, less
  for legs), in its own frame (forward, up, side) turned into the scene: see `Wp` and `ell` in the
  studies. Separate Things for parts you will treat differently (ears, eyes, pads, wings).
- Turn the head on its own (`HEAD_YAW` in the dog): a three-quarter head is what makes a face.
- Eyes must stand out of the skull or they vanish; a pupil and a lifted glint make them alive. An
  eye that is a black disc reads as a toy: keep the eye small with a light caught in it (the dog),
  or give a big eye a mid tone rubbed glossy, a ring, a dark pupil and a glint (the frog). Put the
  pupil on the ray to the camera so it looks out (`to_cam` in the frog).
- A smooth skin: draw the tone, then `smudge` the inside so the strokes melt into soft tone, then
  find each part's own edge with `contour` on its mask (arm, thigh, shin, pads).
- Mid-dark animals (a black bird): give the Thing a mid-grey colour rather than black, and lift the
  light along the edge of each feather with `lift`; the drawing goes dark enough on its own.
- Markings: build a `dark_field` from a few soft blobs projected from points on the model
  (`B.project`) with noise on their edge, clipped to the body.
- Thin parts (legs, toes, a beak) read only if they are given their own Thing and drawn as accents.
- Feathers: one thin ellipsoid blade each, fanned from the wrist (`blade` in the crow).

## Limits

- Anatomy is the bottleneck: a model of ellipsoids and rounded boxes gives a dog, frog or bird
  that reads at sketch level, but the poses are stiffer than a hand would draw them, and details
  (a frog's fingers wrapping the bark) need more parts than the studies use.
- The tonal strokes follow the stage's flow field, so they wrap the form evenly; a hand puts the
  big strokes where they explain the form (down a leg, round a chest) and leaves the rest. The
  studies get closer by choosing `grain` per part.
- The stage's light is 0 across the whole shadow side, so gradation in shadow comes from normals
  only; deep occlusion inside the form is drawn from depth jumps, not traced.
- Render time at 1600 px: about 30 s for the dog or frog and 60 s for the crow (70 feather blades),
  most of it the stage trace.
