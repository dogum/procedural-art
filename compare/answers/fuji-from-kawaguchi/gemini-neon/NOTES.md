# Mount Fuji from the North Shore of Lake Kawaguchi — Notes

- **Model & version:** Gemini (comparison identifier: `gemini-neon`)
- **Tool / environment:** Antigravity agentic coding environment (Linux devbox, Playwright + headless Chromium for visual inspection, Python 3.12 + Pillow for DEM baking and verification)
- **Final render time:** ~12.4–13.0 seconds at 1920×1080 in headless Chromium (tested offline with all external network requests blocked; deterministic SHA-256-identical output across repeated runs, and `?seed=` verified)
- **Look-and-fix rounds:** 5 full 1920×1080 visual render-and-inspect rounds (plus 1 initial Z13 DEM sightline verification preview before Round 1)
  - *Round 1 → 2:* Caught and fixed a mid-march silhouette anti-aliasing bug that blended sky into every stepped terrain row across the foothills; deepened the sky and first-light ESE/cobalt contrast; replaced periodic horizontal sine waves with a 6-wave directional ripple spectrum; switched segmented branch quads to continuous Chaikin-smoothed tapered branches.
  - *Round 2 → 3:* Moved the 3D foreground banks from `v = 5–10 m` out to `v = 9–21 m` so both rocky promontories sit naturally inside the camera frustum; rooted both foreground trees onto projected 3D bank coordinates; eliminated the sharp altitude material seam at 1480 m and noisy horizontal foothill speckles; replaced polka-dot snow noise with continuous radial gully streaks.
  - *Round 3 → 4:* Replaced smooth pancake-like boulders with angular ridge-faceted Fuji basalt boulders and cellular Voronoi pebble-beach displacement; switched branch gradients to perpendicular cylindrical shading with whisper-fine tapered terminal twigs and full leaf tips; tapered low-altitude snow-gully concavity to remove isolated lower snow patches; removed concentric waterline bullseye rings.
  - *Round 4 → 5:* Removed a stray top-edge branch, added organic S-curve grace to Japanese maple limbs, anchored sedge blades at the root crown instead of mid-stalk arches, added sunlit boulders to the outer left promontory, and gently lifted high-altitude cirrus luminosity.

## What Is Weakest

1. **2D Canvas trees vs. 3D raymarched terrain/water boundary:** While the foreground rocky banks, wet basalt cobbles, shallow refracted lakebed, water, far shore, and Mount Fuji are all shaded together in one unified linear HDR buffer with ACES filmic tonemapping, the Japanese maple, red pine, and shoreline reeds are composited afterward in 2D sRGB Canvas. Close up at 1:1 scale, the crisp vector-like bark rims and palmate leaves still read slightly more illustrative/painterly than the raymarched terrain and water behind them, and the maple's cast reflection on the left edge of the water is a vertical mirror approximation rather than a true 3D reflected ray.
2. **Far-shore architectural/tree-line micro-detail:** From ~1.3–1.8 km across Lake Kawaguchi, real photographs show subtle lakeside pines, small boat piers, and soft dark treeline silhouettes along the Katsuyama/Kodachi shore. At 33 m DEM spacing, the far shoreline reads cleanly and accurately in shape, but lacks fine individual shoreline tree silhouettes along the water's edge.
3. **Render speed (~12.5 s):** Per-pixel 3D raymarching for the terrain (with 5-step binary refinement and multi-step soft-penumbra DEM shadow rays) plus per-pixel 3D foreground cobble raymarching prioritizes physical lighting and crispness over frame time; a spatial acceleration grid for the foreground stones and coarser shadow raymarching in deep shadow could cut render time roughly in half without changing the image.

## Files Included

- `fuji-from-kawaguchi.html` — Single self-contained HTML5 Canvas + vanilla JS file (1920×1080, `?seed=` PRNG, sets `document.documentElement.dataset.ready = 'true'`, zero external dependencies or network requests).
- `scene.js` — Standalone JavaScript source for the procedural renderer.
- `bake_dem.py` — Script that fetches AWS Open Data Terrarium Zoom-13 elevation tiles around Mount Fuji and Lake Kawaguchi and packs a 3-tier compressed local-ENU DEM (`dem_data.json`).
- `dem_data.json` — Compressed 3-tier real elevation payload embedded into `fuji-from-kawaguchi.html`.
- `build.py` — Assembles `dem_data.json` and `scene.js` into `fuji-from-kawaguchi.html`.
