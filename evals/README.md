# Evals

Behavioural tests for the skills, run with [`claude plugin eval`](https://code.claude.com/docs/en/plugin-evals):

- `should-trigger/`: requests a skill must pick up. Graders check that the right skill fired, that the image file exists, and (with regex checks over the run trace) that it used real coordinates, the right style, the water flags or a JSON scene; an LLM judge then looks at the PNG itself.
- `should-not-trigger/`: near misses (Blender settings, a Midjourney prompt, a QGIS how-to, a plain fact). Graders assert no skill fired.

Each case runs with and without the plugin, so the report shows what the skills add.

```bash
claude plugin eval . --allow-tools Write Bash
claude plugin eval . --allow-tools Write Bash --case "x-header-rainier" --runs 1 --ablation none   # one case, cheap
```

The trigger cases render small drafts and need Python with `requirements.txt` installed and network access to AWS Terrain Tiles. Runs bill to your account. `evals/results/` is gitignored.

Each skill also carries skill-creator evals in `skills/<name>/evals/` (`evals.json` with expectations, `trigger_evals.json` with 20 should/shouldn't-trigger queries for description tuning).

### Routing only

The rendering cases need the shell tool, and the harness gives the shell tool only inside its OS sandbox (bubblewrap and socat on Linux). Where that sandbox cannot run, or cannot write inside a container, check routing alone: without `Bash` the skills cannot render, but every case still records which skill fired, and the canvas case still writes and judges its HTML file.

```bash
claude plugin eval . --allow-tools Write --runs 3 --ablation none   # read the skill-fired / no-skill graders
```

Last run (3 Dec 2026, 3 runs per case): every should-trigger case fired its own skill 3 times out of 3, including `photoreal-lake-no-ai` (procedural-realism) beside the new `single-file-canvas-lake` (procedural-canvas); no should-not-trigger case fired any skill. The canvas case also passed its file and self-contained checks 3 times out of 3. The `one-stroke-ink-fish` case was added later and has not been run with the harness yet.
