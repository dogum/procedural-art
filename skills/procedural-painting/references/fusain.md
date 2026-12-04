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

There are two ways to give it a subject. **From a 3D stage** (above): `draw_subject` reads the form
from the stage's buffers; quick to set up, but the drawing is only as good as the model's silhouette.
**By parts** (see [Drawing by parts](#drawing-by-parts)): the study authors each part's outline and
how it is drawn, back to front, the way a draughtsman builds an animal; slower to write, far better
anatomy. The three studies are drawn by parts: `studies/sketch_dog.py` (a terrier: soft-edged coat
masses, locks of fur, a bearded muzzle, drop ears), `studies/sketch_frog.py` (smooth skin with crisp
edges, a folded leg, fingers and toes with pads wrapping the bark, a built eye), `studies/sketch_crow.py`
(a black bird, every feather its own mass with a lifted light edge, laid in overlapping rows). The
round-1 stage versions are kept in `docs/compare/charcoal-animals/claude/`. Each study takes
`--out --height --film --study --seed`.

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

`draw_subject(sheet, B, mask, fade=1, fur=0, accents=(), darks=(), scale=1, broad=1, body=0, shade=0.8, dark_field=None, lines=True, ao=0, core_rub=0)`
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
| `ao` | darken the hollows the stage's depth finds (`occlusion(B, mask)`: creases, under the jaw, between toes) as part of the darkest darks |
| `core_rub` | rub the core of the shadow smooth with the stump after the darks |

Values come from `values(B)`: the planes ranked as a draughtsman ranks them (the lit side in a few
light values, the turn, the core darkest, reflected light lifting the shadow side that faces down,
cast shadows), darkened by each object's own colour so a black nose or a dark ear reads in light.
Directions come from `B.flow`, which follows each part's long axis or a Thing's `grain`: give fur,
feathers and bark the grain they grow along.

`ground_shadow(sheet, B, ground, depth=0.8, subject=mask, under=0.6)` lays the cast shadow on a
stage's ground near the subject's feet with flat strokes and rubs it, plus the dark a subject keeps
right under itself.

## Drawing by parts

The study names each part of the subject and lays it down back to front; each call takes points in
picture units. The light comes from `Sheet._light2` (default upper left, `(-0.6, -0.8)`).

| Call | What it does |
|---|---|
| `mass(outline, value=0.4, model=0.35, relief=1, pools=(), flow=None, over=0, crease=0, fade=1, stroke=0.02, length=6, rub=0.6, dust=0.9, grain=0.3, pressure=1.2, density=0.5, smooth=True, join=None, soft=0)` | A part blocked in as a mass, returned as a `Part`. The outline (smoothed unless `smooth=False`) is raised into a rounded form (a height from the distance to its edge, `relief` 1 round .. 0 flat), lit, and its planes ranked as a draughtsman ranks them: the lit side in a few light values, the shadow shape a step darker with its core darkest and a little light thrown back at the edge (`model` how strongly; `value` the local value). `pools` add dark (+) or light (−) where the study wants it: `(x, y, rx, ry, amount[, degrees])`. Laid as rubbed dust, then the side of the stick along `flow` (degrees; `[(x, y, degrees), ...]` anchors; an H × W field; or `None` to wrap the outline) in the shadow, then the stump, then a few grain strokes. `over` lifts what is under it first (a part in front hides what is behind), `crease` lays a dark on what is behind right against its edge, `join` (a Part or outline) models it as one form with a part it runs on into, `soft` rubs its edge out so coat parts melt into one another (leave 0 for a smooth skin's crisp edge). |
| `Part.tufts(count, length, curl, width, pressure, bunch=3, fringe=0, light=0.15, where=None, grow=(0, 1), spread=0.05)` | Locks of fur: a few hairs from one root along the part's flow, curling one way and tapering, pressed by the part's value (more where it is darker). `fringe` lets that share run out over the outline; `light` that share lifted pale; `grow` picks which way an axial flow grows. |
| `Part.edge(pressure=0.9, width=0.003, lost=0.3)` | The part's outline found with the tip where it turns from the light and lost where the light hits it. |
| `between(a, b, n, width=0.004, pressure=0.6, span=(0.3, 0.95), broad=False)` | Strokes pulled between two guide curves: cross-contours that wrap a form, the run of a branch's bark. |
| `digit(path, width, pad, value=0.45, hold=None)` | A finger or toe: a tapering tube to a round pad, its lit top lifted and a contact dark under it toward `hold` (the surface it grips). |
| `feather(shaft, vanes=(lead, trail), value=0.75, barb=40, light_edge=0.55, over=0.85, crease=0.5, sheen=0)` | One feather: a curved shaft with two vanes of unequal width and a rounded tip, its strokes running out from the shaft at `barb` degrees, the shaft lifted pale and the trailing edge lifted light where it lies over the next. Lay a wing outer primaries first, then each inner one over it, then the secondaries, then rows of coverts. |
| `eye(c, rx, ry, angle=0, iris=0.5, pupil=(0.5, 0.5), lid=0.9, flecks=16, catch=(-0.35, -0.42))` | An eye: the globe darker under the lid, flecks out from the pupil, the pupil in compressed charcoal (`(0.72, 0.34)` for a frog's lens), the lid heavy above and light below, a catchlight back to clean paper. |
| `tube(path, radii)`, `oval(c, rx, ry, angle)`, `smooth_path(pts)`, `resample(P, step)`, `mask_of(sheet, outline)` | Outlines for limbs, toes, twigs and round parts; curves; masks. |
| `guide_field(sheet, anchors)` | An angle field from a few `(x, y, degrees)` anchors, blended by distance (axial). |
| `completion(sheet, cx, cy, rx, ry, soft=0.35, ragged=0.35)` | How finished each point is: 1 about the centre of interest falling to 0 toward the margins along a noisy edge. Pass it as a part's `fade` so the drawing stops the way a hand stops. |

A workable order: what is behind (a far leg, a tail, a twig) at a lower `fade`, the big masses
(body, haunch, head with `join`), the limbs in front with `over` and `crease`, the coat (`tufts`),
then the face (nose and pupils in compressed charcoal, the mouth with `stroke`, the eyes with
`eye`), the edges with `Part.edge`, and the ground. Frame a subject that lies along a slope (a
frog on a branch) in its own coordinates: `F(u, v)` in the frog study.

## Learned from

The drawing-by-parts layer came from studying the answers OpenAI Codex (Astra) and Gemini (Neon)
gave to the same brief (`docs/compare/charcoal-animals/`); their code stays as they published it,
and these are fusain's own reimplementations of the ideas.

- **OpenAI Codex (Astra)**: author each part of the animal by hand as a silhouette and model its
  tone from that silhouette, with pools of dark and light where the form needs them (`mass`, `pools`);
  stroke directions from a few anchors blended by distance (`guide_field`, `flow=[...]` anchors);
  hair laid as small curved bundles rather than single strokes (`tufts`); cross-contour hatching
  pulled between two guide curves (`between`); fingers and toes as tapered tubes ending in pads
  with a lifted top and a dark contact under them (`digit`); a built eye with flecks, a lens
  pupil, lids and a catchlight (`eye`); parts composited back to front so the one in front hides
  the one behind (`over`).
- **Gemini (Neon)**: occlusion and overlap creases as the darkest darks (`occlusion`, `ao=` in
  `draw_subject`, `crease` on a mass); a noise-modulated completion field so the drawing is left
  unfinished toward the margins (`completion`); the core of the shadow rubbed smooth with the stump
  (`core_rub`, the rub inside `mass`); lost-and-found contours weighted by the light (`Part.edge`);
  crisp boundaries for smooth skins and part boundaries that stop strokes bleeding across parts
  (masses confine their strokes; `soft` only where a coat should melt); a dedicated eye pass.

## Making a stage subject read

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

- From a stage, anatomy is the bottleneck: a model of ellipsoids and rounded boxes gives a dog, frog
  or bird that reads at sketch level, but the poses are stiffer than a hand would draw them. Drawing
  by parts fixes the anatomy at the cost of authoring every outline; its masses are modelled as
  rounded forms from their outline only, so a flat or hollow part needs `relief` and `pools`.
- Masses still show their outline more than a hand's would; `soft` and `join` hide the seams.
- The tonal strokes follow the stage's flow field, so they wrap the form evenly; a hand puts the
  big strokes where they explain the form (down a leg, round a chest) and leaves the rest. The
  studies get closer by choosing `grain` per part.
- The stage's light is 0 across the whole shadow side, so gradation in shadow comes from normals
  only; deep occlusion inside the form is drawn from depth jumps, not traced.
- Render time at 1600 px (1200 × 1600): about 15 s for the dog, 20 s for the frog, 35 s for the
  crow (about 80 feathers, each its own mass); the stage studies took 30 to 60 s, most of it the trace.
