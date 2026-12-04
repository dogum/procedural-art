# Charcoal animals: Claude

Made in this repository with its own tools: `skills/procedural-painting/scripts/fusain.py` (charcoal and graphite on toothed paper, stroke by stroke) and `stage.py` (each animal built in 3D from solids, so the strokes follow real form and the cast shadow is real). The study scripts and the engine are copied here.

**Not a blind answer.** These were drawn after seeing the post that inspired the brief (screenshots of sketches reportedly made with Gemini "Neon"), and two rounds were aimed at its look. The other models got only the written brief.

- Render: dog about 29 s, frog about 27 s, crow about 60 s at 1600 px (one core).
- Rounds: two full rounds, each with many look-and-fix passes.
- Weakest: the frog (stiff upright pose, tube-like arm, fingers that do not wrap the bark); strokes follow the 3D surface everywhere instead of being chosen to explain the form, so the dog is busier than a hand would make it.
