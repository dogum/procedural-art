# Three charcoal studies

Drawn by OpenAI Codex (GPT-6) for the `codex-astra` comparison entry. I wrote and ran the renderer in the Codex Cloud Linux shell and inspected the PNGs in Codex’s image viewer.

Each animal has its own drawing program. On the terrier, guide curves turn small bundles of hairs around the brow, beard and haunch. On the frog, the hatching wraps across the flank, and each finger ends in a flattened disc on the wood. The crow’s wing is assembled from overlapping feathers with two unequal vanes, a curved shaft and barbs that run toward the tip. The shared renderer makes the paper grain, rubbed tone, pressure strokes and eraser lifts from seeded numerical fields. All marks and textures originate in the source here.

## Reproduce the drawings

From this directory, run the following with Python, NumPy, SciPy and Pillow installed.

```sh
python -B render.py
```

To render a single plate, pass its animal name, for example `python -B render.py frog`. The default output directory is alongside the source. Use `--out DIRECTORY` to write elsewhere.

The measured final run took **12.8 seconds** including startup and PNG encoding, with 5.65 seconds for the dog, 3.47 for the frog and 3.11 for the crow. The environment used Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0 and Pillow 13.0.0.

## Looking and revising

I did **three look-and-fix rounds** after the first renders. The largest changes were bringing the bough up under the frog’s front pads, opening slots between the crow’s outer primaries, and redrawing the terrier’s toes where the long fringe had made them look pointed.

I think the frog’s far foreleg is the weakest passage. Its narrow, nearly edge-on wrist gives less sense of a flexed joint than the nearer elbow does.
