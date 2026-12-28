# The .stroke format and the five media

- [Format](#format)
- [Commands](#commands)
- [Oil](#oil) · [Scratchboard](#scratchboard) · [Ink](#ink) · [Pencil](#pencil) · [Watercolour](#watercolour)
- [The hand and the tool](#the-hand-and-the-tool)
- [Adding a medium](#adding-a-medium)

## Format

Plain text. `--` starts a comment. The first line names the medium. Points are `x y width [pressure]`, separated by `;` or line breaks, in the order the hand makes them. The sheet is 1080 x 1350 units, y down.

| Directive | For | Meaning |
|---|---|---|
| `medium NAME` | all | `oil`, `scratchboard`, `ink`, `pencil`, `watercolour` |
| `title TEXT` | all | shown by `check` |
| `seconds N` | all | the whole stroke takes N seconds (the `pace` values then only set the proportions) |
| `part NAME` | all | names what follows |
| `pace N` | all | seconds for the current part; the change of speed between parts is eased |
| `tempo N` | all | multiplies the hand's own speed inside a part (1 is normal) |
| `load P` | all | pressure 0..1 for the points after it that give none. In oil it is how much paint the hair carries: below about 0.65 it splits into dry locks. In ink and watercolour it is 1 unless you say otherwise |
| `seed N` | all | the grain of the sheet and the hair of the brush |
| `color NAME #RRGGBB` | oil | names a colour |
| `paint A B FEED` | oil | from the next point the brush is fed A on its upper-left hairs and B on its lower-right; the change takes about FEED units of travel |
| `board T:#RRGGBB ...` | scratchboard | the gradient under the black, stops from 0 to 1 |
| `tilt GX GY G0` | scratchboard | where on the gradient a point sits: `GX * x/width + GY * y/height + G0` |
| `dip N` | ink | how much ink the brush holds, in square units of full-strength line (a sheet-filling piece uses 120000 to 200000) |
| `lead N` | pencil | units of line before the point is fully blunt |
| `mix HEAVY + LIGHT SHARE` | watercolour | the one paint: a pigment that settles, one that travels, and the share of the second. Known: burnt umber, burnt sienna, ultramarine, phthalo blue, phthalo green, indigo, quinacridone rose, sepia |
| `wet NX NY C0 C1` | watercolour | clean water brushed on before the stroke: dry where `NX*x + NY*y < C0`, wet where it is above `C1`. Repeat for more areas |

## Commands

`onestroke.py check FILE` prints the length, the time each part takes and whether it is one stroke; it exits 1 if not.

`onestroke.py look FILE`: `--out`, `--height` (1350), `--cells 1` (a draft at a quarter of the work), `--grid`, `--until PART`, `--crop x0,y0,x1,y1`, `--full` (every simulation cell), `--dry S` (seconds ink and water go on moving after the last point).

`onestroke.py film FILE`: `--out`, `--still FILE`, `--height`, `--no-tool`, `--crf`, `--preset`, `--work DIR`. It is drawn in ten-second chunks. After each chunk the state of the sheet is saved, so a run that was killed goes on from there. The folder's name is a hash of the stroke, the engine and the options, so any change starts afresh. Without ffmpeg the frames stay in the folder as PNG.

Time on two cores at 1080 x 1350: a look takes 2 to 15 s (watercolour 1 to 3 min, because the water has to run); a film 1 to 2 min (watercolour 4 to 5).

## Oil

A round brush of 240 bristles in 60 locks. Each bristle has its own offset, height, tint and appetite for paint. Paint mixes inside the brush as pigment (Kubelka-Munk) and picks up what is still wet on the linen. Bristles leave ridges; a raking light from the upper left shows them. `load` below 0.65 pinches the hair into locks that skip the valleys of the weave, which is how fur and bark are done.

What is not real: feeding new colours into a brush that never leaves the canvas.

## Scratchboard

A coat over colour. The nib only removes. Up to about 5 units wide it is a point that chips the coat and pushes up a crumb. From about 7.5 it is on its edge: a comb of fine lines 2.55 units apart, each tooth with its own bite, and pressure decides how many cut and how wide. Pressure 0.3 is a faint shimmer, 0.95 is nearly solid.

## Ink

The same locks of hair on absorbent paper with long kozo fibres. Every mark takes ink out of the brush in proportion to its area. What is left sets how black the line is, how wet, and how far the hair splits. While the paper is wet the ink creeps along the fibres, for a second or two, so slow wet touches grow a soft edge. Width is how far the hair spreads; pressure below 1 is a lighter touch of the same width, which is greyer, breaks into dry hair and spends less of the dip. Fine drawing belongs just after the dip only if a little creep is welcome.

## Pencil

Graphite catches the crowns of the paper's tooth; pressure fills the valleys. A width under about 4 is the point. Wider is the lead tilted onto its side, which covers more and marks less for the same pressure. Passes add up to a limit set by the hardest pass. The point grows blunt with distance (`lead`), so the last lines are a little broader than the first.

## Watercolour

One brush, one paint, never refilled. The paint is two pigments: the heavy one settles into the hollows of the paper (granulation) and the light one travels, so a wet edge blooms in the second colour. Water flows from deep to shallow, is held at the edge of dry paper until it is deep enough to break over, and evaporates fastest at the rim, which draws pigment out into the dark line around a dried wash. On damp paper (`wet`) there is no edge at all. Early strokes are strong and late ones thin. Pressure below 1 leaves less paint and water, skips the hollows of the paper and saves the brushload, so a pale distance does not have to wait for the brush to empty. It is simulated at one cell per pixel by default.

## The hand and the tool

Points are joined by a centripetal Catmull-Rom curve through every one of them, so a sharp reversal needs only one point and a round turn needs two or three. Speed follows the mark: broad open sweeps are quick, fine points and tight turns slow, then `pace` and `seconds` stretch it. In the film the ferrule follows a smoothed copy of the path, the way fingers flick faster than a hand travels, and the handle points at a hand off the lower right.

## Adding a medium

Write `media/NAME.c` with a `Medium` (see `common.h`): `init`, `stroke`, `shade`, and `tick` if it changes with time. Allocate fields with `plane()` and register any other state with `keep()`, or a resumed film will not match. Add it to the list in `core.c`, give it a tool in `tools.c`, and add it to `TOOLS` and `STEP` in `onestroke.py`.
