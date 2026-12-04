# Same brief, different models

A brief goes to several models word for word; their answers are rendered by the same harness and shown side by side, with credit, at https://dogum.github.io/procedural-art/compare/.

## Running a brief on another model

1. Pick a brief in `compare/briefs/` (`python scripts/compare.py list`).
2. Print the paste-ready instructions and paste them into the other model's session (a Codex or Gemini cloud session on this repository, or any agent with a shell):

   ```bash
   python scripts/compare.py prompt charcoal-animals --model "Gemini"
   ```

   They tell the model to work on its own branch, `compare/<model>/<brief>`, to put its output, its source and a `NOTES.md` in `compare/answers/<brief>/<model>/`, and to push. The brief itself is quoted exactly.
3. Bring the answer in and render it here the same way as every other answer:

   ```bash
   git fetch origin compare/gemini/charcoal-animals
   git checkout FETCH_HEAD -- compare/answers/charcoal-animals/gemini
   python scripts/compare.py add charcoal-animals compare/answers/charcoal-animals/gemini \
       --model "Gemini" --version "4 Neon" --via "Gemini cloud session" --turns 3 --branch compare/gemini/charcoal-animals
   python scripts/compare.py build
   ```

   A canvas answer is rendered with `skills/procedural-canvas/scripts/render_headless.js`: render time, page errors, and whether a second render is identical. An image answer is shown as it was delivered.

## Fairness

- Every model gets the same text, including the rules: no generative image model, no downloaded images, as many rounds of looking at its own output as it likes.
- Record what you know: model and version, the tool it ran in, the date, how many rounds. The page shows them.
- Answers are kept as delivered. If one needs a fix to run at all, say so in `--notes`.
- Pieces made in this repository with its skills say so: they had tools the others did not.
