# Charcoal animals: Claude, round 2

Drawn after studying the published code of the other two answers (OpenAI Codex Astra and Gemini Neon) and the post that inspired the brief. The ideas were reimplemented in this repository's `fusain.py`, not copied; `skills/procedural-painting/references/fusain.md` credits both models under "Learned from".

- From Codex: each part drawn by its own program from a hand-authored outline (tone modelled from the outline, stroke direction from anchor points, fur as curved bundles, cross-contour hatching between guide curves, digits as tubes ending in pads, an eye built from parts, parts laid back to front).
- From Gemini: hollows and overlaps as the darkest darks, a noisy completion field, the shadow core rubbed with the stump, edges found in shadow and lost in light.
- Kept from round 1: broad side-of-the-stick strokes with dark cores and grainy edges on grey paper.

Render at 1200x1600: dog 12 s, frog 19 s, crow 40 s (one core). Round 1 (3D stage, before seeing the others' code) stays published beside it.

Weakest: the dog's parts read smooth and rounded and the chest and leg are washed out; the frog is chunkier than Codex's and its leaves look cut out; the raised wing is stiffer than Codex's fan and the body is a heavy dark oval. Codex keeps the edge on anatomy for all three.
