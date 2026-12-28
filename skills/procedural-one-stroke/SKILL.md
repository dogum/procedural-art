---
name: procedural-one-stroke
description: Draw a whole picture as ONE continuous line that never lifts, and film it being drawn, with code and no generative image model. You place every point of the line by hand (position, pressure, width) in a small text file; a simulated medium does only the physics - oil on linen, scratchboard, one dip of ink on absorbent paper, pencil, or watercolour with moving water. Use whenever someone asks for a one-line or single-line drawing, one continuous brush stroke, a picture made "without lifting the pen", an enso, a line that runs out of ink, or a film or animation of a picture being drawn in one go in ink, pencil, oil, watercolour or scratchboard. Also for more pieces in the style of the one-stroke squirrel, koala, starfish, eagle or reef. Not for paintings built from many strokes or repainted photos (procedural-painting), for vector line art or SVG icons, or for prints of real mountains (procedural-terrain-art).
license: Apache-2.0
metadata:
  version: "1.2.0"
  homepage: https://dogum.github.io/procedural-art/one-stroke/
---

# One stroke, never lifted

The tool touches the sheet once and leaves it once. Everything between is a single line, and **you are the hand**: you type where it goes, point by point. The code joins your points with a smooth wrist motion and simulates what paint, ink, graphite, water or a scratching nib would do along the way. It never decides what is drawn.

`SK` below is this skill's folder.

| File | What it is |
|---|---|
| `scripts/onestroke.py` | `check` (is it one line?), `look` (the finished sheet), `film` (the line being drawn, with the tool) |
| `scripts/media/*.c` | The five media and the drawn tools. Compiled on first use with `cc`, `gcc` or `clang` |
| `studies/*.stroke` | Ten finished pieces, two in each medium. Each is the whole picture as text: read one in your medium before writing your own |
| `references/composing.md` | Choosing a subject for a medium, planning the route, and how fur, feathers, petals, trees and water are done in one line |
| `references/media.md` | The `.stroke` format, every directive, and what each medium simulates |

Requirements: Python 3 with numpy, scipy and pillow, a C compiler, and ffmpeg for films. Work in a writable folder and call scripts by path.

## The rules

Keep these; they are what makes the piece what it is.

- **One line.** Never lift, never jump. `onestroke.py check` fails a stroke that has a gap, a zero width or pressure, or leaves the sheet.
- **Your points, not a generator's.** Do not write a script that emits the points (no noise, no loops over angles, no tracing an image). Place them by looking at the picture and correcting it. If the user wants generated line art, this is the wrong skill.
- **Say what is prepared.** The scratchboard's colour, damp corners of watercolour paper and the size of the ink dip exist before the line starts. Tell the user.
- **Say what a real hand could not do.** In oil the brush is fed new colours while it stays down, which no real brush does. The other four could be done in principle.

## How a piece is made

1. **Match the subject to the medium.** The best pieces let the physics tell the story: a rose is a spiral (oil), a firework's rays go out and come back (scratchboard), an enso is one dip (ink), a tree is walked depth first (pencil), trees fade as the brush empties (watercolour). `references/composing.md` has more. If the user names a subject that fights the medium, say so in a sentence and do it anyway.
2. **Plan the route in words.** Where the line starts, what it does in which order, where it ends, and how it gets from one thing to the next without an ugly crossing. The first and last touch are the two places people look: give them a reason.
3. **Know what covers what.** In oil, later paint covers earlier paint, so work back to front. In the other four nothing covers anything: ink, graphite and watercolour only get darker and scratched black never comes back, so shapes must stop short of each other.
4. **Write the first `.stroke` file**, part by part, each part with a `pace` in seconds. Rough is fine.
5. **Look, and look again.** `look --grid` shows coordinates; `--until PART` stops early; `--crop` shows full size. Name what is wrong as a drawing (the muzzle is too long, the tail reads as a saw blade), fix those points, and look again. Expect four to eight rounds. Most of the quality is made here.
6. **Check, then film once.** Films take one to five minutes and go on from where they stopped if the shell is killed.

```bash
python $SK/scripts/onestroke.py look  heron.stroke --cells 1 --grid --out look.png        # a quick draft with coordinates
python $SK/scripts/onestroke.py look  heron.stroke --crop 300,400,800,900 --out face.png   # a detail at full size
python $SK/scripts/onestroke.py check heron.stroke                                         # points, length, time per part, any gap
python $SK/scripts/onestroke.py film  heron.stroke --out heron.mp4 --still heron.png       # 1080 x 1350, 30 fps, plus a 2160 x 2700 still
```

## A .stroke file

```
medium ink                      -- oil, scratchboard, ink, pencil or watercolour
title Sleeping cat, one circle
seconds 20                      -- how long the hand takes in all
dip 128000                      -- ink only: how much the brush holds

part asleep                     -- names are for you, `check` and `look --until`
pace 5                          -- seconds this part gets, relative to the others
212 704 3; 220 684 7; 238 670 10; 258 676 9        -- x y width [pressure 0..1]
```

The sheet is 1080 wide and 1350 high with y going down. `load` sets the pressure for points that do not give one; `--` starts a comment. Width means pressing for a brush, tilting for a pencil and rolling the nib onto its edge for scratchboard. Colours (`color`, `paint A B feed`) are for oil; `board`, `mix`, `wet`, `lead` and `dip` set up the others. All of it is in `references/media.md`.

## The five media

| Medium | What the line does | Suits | Studies |
|---|---|---|---|
| `oil` | Thick opaque paint with ridges; later covers earlier; `paint a b` loads two colours side by side, so a form turns from light to shadow in one pass | Petals, waves, fur over a dark base, anything that is ribbons of paint | `rose_from_the_outside_in`, `squirrel_at_sunrise` |
| `scratchboard` | Takes black away from colour underneath. Narrow is a point, wide is a comb of fine lines | Things that glow: fireworks, deep sea, feathers, night | `fireworks_over_the_harbour`, `reef_at_night` |
| `ink` | One dip. Starts black and creeping into the fibres, ends as split grey hair | One big sweep with a little drawing before it | `sleeping_cat_enso`, `starfish_one_dip` |
| `pencil` | Tone from pressure, tilt and crossing itself; the point goes blunt | Texture and branching: trees, fur, wrinkles | `winter_oak_depth_first`, `sleeping_koala` |
| `watercolour` | One brushload that thins as it goes, in water that keeps moving; edges bloom where the paper is damp | Fog, distance, birds and boats left as white paper | `pines_into_fog`, `bald_eagle` |

## Delivering

Show the film and the still, and offer the `.stroke` file: it is the drawing. The first frame is a blank sheet, so suggest the still as a cover when it will be posted. Say in a line what the first and last touch are, what was prepared before the line began, and anything you could not get right.

## Limits

Say so when a request lands here.

- Faces, hands, lettering and likenesses. One line that cannot lift has to cross a face to reach the other eye; keep faces small, closed-eyed or in profile.
- Anatomy is only as good as the points you place. There is no 3D stage behind this skill; for figures and interiors use `procedural-painting`.
- Every link between two parts shows. Hide it in a shadow, a horizon or a wet passage, or let it be seen on purpose.
- The brush holds what you say it holds, and the studies are generous. A real brush might run dry sooner.
- Portrait 4:5 only (1080 x 1350 units). `--height` scales it.
