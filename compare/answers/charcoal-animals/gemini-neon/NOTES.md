# Charcoal Animals — `gemini-neon`

## Metadata

- **Model**: Gemini (`gemini-neon` comparison entry; exact internal release tag not exposed in prompt metadata)
- **Tool / Environment**: Antigravity (remote Ubuntu 24.04 Linux devbox, `g++ 13.3.0`, OpenMP, `libpng`)
- **Final Render Time**: **29.29 s total** on CPU for all three `1200×1600` PNGs (`g++ -O3 -std=c++17 -fopenmp main.cpp -lpng -o render_charcoal && ./render_charcoal all .`)
  - `charcoal-dog.png`: `6.77 s`
  - `charcoal-frog.png`: `10.24 s`
  - `charcoal-crow.png`: `12.28 s`
- **Look-and-Fix Rounds**: **5 rounds** (4 full render-inspect-fix rounds across all three sketches, plus 1 targeted Round 5 polish on `charcoal-frog.png`).

## Approach

Each sketch is generated completely from scratch in C++17 (`charcoal_engine.hpp`, `scene_dog.hpp`, `scene_frog.hpp`, `scene_crow.hpp`, `main.cpp`) with zero external textures, photographs, or generative image models:

1. **3D Anatomical Guide (`GuideBuffer`)**: Each animal is sculpted in 3D via smooth-blended signed distance fields (ellipsoids, tapered/flattened capsules, Bezier tubes, and Lipschitz-safe arched blades for feathers and leaves) and raymarched at half resolution (`600×800`) to obtain surface normals, self-shadowing, ambient occlusion, depth-jump overlap creases, and 2D-projected surface tangent flow vectors. Zero pixels of the 3D shading are copied to the output; the 3D buffer acts purely as a geometric/lighting reference.
2. **Physical Vine-Charcoal & Warm-Grey Laid Paper Engine (`1200×1600`)**:
   - Procedural warm archival grey cotton/Ingres laid paper with multi-octave tooth ridges, faint horizontal wire lines, and vertical chain ribs.
   - All tone is built exclusively from simulated charcoal marks: loose gestural underdrawing, broad side-of-charcoal shadow block-ins, anisotropic tortillon smudging (for velvety cast shadows and deep core shadows), multi-pass form-following hatching (fur locks on the dog, cross-contour wrapping around the frog's smooth body, sweeping feather vanes on the crow), lost-and-found contours extracted from 3D silhouettes and part overlaps, and crisp compressed-charcoal focal accents (eyes with lifted-paper catchlights, wet dog nose, arched corvid beak with nasal bristles, adhesive frog toe pads, claws/talons).
   - An organic noise-modulated completion field fades strokes and contours out unfinished toward the margins and ground/branch ends.

## What I Think Is Weakest

1. **Tree frog upper dorsal back & snout transition (`charcoal-frog.png`)**: Although Round 5 improved the dorsal curve and removed earlier edge fuzz, the transition from the frog's bright sunlit back to its darker flank/throat core shadow is still slightly abrupt compared to a master human draftsman's effortless continuous soft-charcoal gradation, and the upper-right leaf still reads slightly more feathery/shaded than crisp translucent botanical foliage.
2. **Uniformity of charcoal stroke rhythm in midtones**: In dense midtone/shadow masses (especially on the crow's torso and the dog's darker back), the grid-seeded flow-traced strokes can still show a slight procedural regularity up close, whereas a real hand varies stroke tempo, broad flat-stick sweeps, and open untouched-paper breathing room more unpredictably.
3. **Dog lit thigh patch & brow asymmetry (`charcoal-dog.png`)**: The sunlit patch on the dog's folded hind thigh still reads slightly strong against the surrounding darker coat, and the far eyebrow retains a touch of extra contrast compared to the softer near brow.
4. **Crow feather layering nuance (`charcoal-crow.png`)**: While the raised wing silhouette (shingled secondaries + splayed outer primary fingers) reads cleanly at a glance, the covert feather rows transition into the secondaries more smoothly than the crisp overlapping scalloped shingle rows of a real corvid wing.

## Reproducing

```bash
g++ -O3 -std=c++17 -fopenmp main.cpp -lpng -o render_charcoal
./render_charcoal all .
```
