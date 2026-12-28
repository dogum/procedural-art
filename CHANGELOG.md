# Changelog

All notable changes to this project are documented here. Versions follow [semantic versioning](https://semver.org/).

## [Unreleased]

### procedural-one-stroke (new skill)
- A picture drawn as one line that never lifts. The author types every point of the line in a `.stroke` file (position, width, pressure, and which paint is feeding the brush); `scripts/onestroke.py` joins the points with a smooth wrist motion and hands them to a simulated medium. It places no points of its own, and `check` fails a stroke that has a gap, lifts or leaves the sheet.
- Five media in C (`scripts/media/`), compiled on first use: oil (240 bristles in locks that split as they dry, pigment mixing, wet pickup, relief under a raking light, two colours loaded side by side), scratchboard (a nib that chips a black coat off a colour gradient, or drags a comb of fine lines on its edge), ink (one finite dip that creeps along paper fibres and runs out), pencil (tooth, tilt, build-up, a point that goes blunt) and watercolour (moving water, a settling and a travelling pigment, edges that dry dark, damp areas, one brushload).
- `look` renders the sheet (`--grid`, `--until PART`, `--crop`), `film` shows the line being drawn with the tool in hand. Films are drawn in ten-second chunks with the state of the sheet saved after each, so a killed run goes on where it stopped.
- Ten studies, two in each medium: a rose and a squirrel, fireworks and a reef, a cat and a starfish, an oak and a koala, pines and an eagle. `references/composing.md` says how to match a subject to a medium and lists what went wrong first; `references/media.md` covers the format and the physics.
- Gallery at `docs/one-stroke/`, a plate on the showcase, a CI smoke step and an eval case (`one-stroke-ink-fish`).

### procedural-canvas (new skill)
- Same brief, different models (`docs/compare/`, `compare/`, `scripts/compare.py`): briefs kept word for word, a paste-ready instruction that sends a brief to another model's session on its own branch, and an `add` step that renders every answer with the same harness (time, page errors, a repeat render) and shows it with credit. Five briefs to start: the alpine lake, the coastal citadel and the ruined abbey from the gallery, the real Fuji, and three charcoal sketches.
- A whole landscape as one self-contained HTML file: Canvas 2D and plain JavaScript, no images, no libraries, no network, a seed in the address and a done flag for tools. `SKILL.md` gives the contract of the file and the order of work; `references/architecture.md` and `references/techniques.md` cover world-space terrain scanned front to back, runoff-carved gullies, cast shadows, linear-light water with Fresnel, Snell refraction and per-channel absorption, reflections about each landform's own waterline, swept-tube bark, light shafts through real occluders, and the traps.
- `scripts/render_headless.js` renders a piece in headless Chromium, times it, reports page errors, saves a 1:1 crop and checks that a repeat render is identical.
- `assets/fuji-at-first-light.html`, a finished piece to learn from: the real Mount Fuji from the north shore of Lake Kawaguchi, drawn as geometry from elevation baked into the file (255 KB, about 6 s); `?time=HH:MM` or the hour buttons under it relight the real mountain from before dawn to dusk, with the Sun computed in the page for that minute (the default 07:05 picture is unchanged); lava boulders with weathered planes, vesicles, wet bands and refracted bases, a near shore of wet sand and thousands of single pebbles sorted by the water, with a foam line, ripple rings that bend the reflection, a lake bed without a repeating pattern, a far shore of individual autumn crowns on the real ground with its own reflection, lobed maple leaves, and a cloud-pruned Japanese pine with forks, cones, a swept-tube trunk and boughs, plated and flaking bark, and pads of paired-needle tufts lit from the low Sun, with the Sun where it stood at a stated time. `scripts/bake_dem.py` bakes any elevation cache for a given camera as a fan of depth profiles (curvature and refraction removed, tile spikes cleaned, 16-bit accuracy at 8 bits a sample).
- `matterhorn-from-the-riffelsee.html`, a second real mountain made the same way: elevation baked with two new `bake_dem.py` options (`--lake-reach` for a small lake on a slope, `--shadows` for sun visibility worked out over the whole map, so ridges behind the camera cast shadows), the summit restored to its surveyed 4478 m where the data smooths it, and the Sun at 09:30 on 24 September 2026. The Fuji bake still reproduces byte for byte.
- Gallery at `docs/canvas/`: six pieces with their prompts. *Fuji at first light* was made here with the skill. *Dawn over the Crystal Tarn* was made by Claude; *First Light at Larkspur Mere*, *The Lantern at Rook Head*, *The Last Vespers* and *Vesper Reach* were made by OpenAI Codex models and are kept byte for byte as generated, with credit. Crystal Tarn and Larkspur Mere come from the same prompt.

### procedural-painting (new skill)
- Original oil paintings of any subject, composed in code. A study script describes the picture in flat colour (numpy gradients and signed-distance shapes) and gives each mass a brush direction; `scripts/atelier.py` lays it as brush strokes on a toned canvas, back to front, big brushes first.
- Pigment mixing: colours are 12-band reflectance spectra mixed on Kubelka-Munk absorption and scattering, so blue into wet yellow goes green and complements grey each other.
- Bristle strokes that run dry, catch on the canvas weave (dry brush) and drag the wet paint they cross (wet-into-wet); paint relief with ridges and bristle grooves under a raking light; single drawn marks (`marks`), transparent glazes, and a process film of the canvas being painted (`film`).
- Three finished studies: `rain_at_blue_hour.py`, `wind_over_the_barley.py`, `lemons_and_blue_jug.py`. About 30k strokes and 70–90 s at 2400×1600 on one core.
- The 3D stage: `scripts/stage.py` sets the subject up as a small scene of solids (sphere, ellipsoid, box, capsule, cylinder, cone, torus, plane, lathe), posable figures (`figure`, eight poses and joint angles, skirt, coat, hat), a camera and a light, and renders what a painter needs: a colour study in light and shadow families with cast shadows, a mask and depth per object, highlights, and brush directions that follow each form. `paint(p, B, focus=...)` lays it back to front. `load_pathtracer_scene` reads `procedural-realism` scene files. Two studies: `the_letter.py` (an interior with a seated figure) and `pomegranates_from_the_scene.py`.
- Charcoal, a third medium: `scripts/fusain.py` lays charcoal or graphite stroke by stroke on toothed paper (a stick that marks with its side or its tip, pressure that catches the tooth or fills it, hatching along a direction field, lost-and-found contours, smudging, an eraser that lifts lights), and `draw_subject` draws a 3D stage render in a draughtsman's order. Three studies answer a post of charcoal sketches reportedly made with Gemini Neon: `sketch_dog.py`, `sketch_frog.py`, `sketch_crow.py`; `references/fusain.md`. A second round reimplements ideas from the Codex and Gemini answers' published code (credited under "Learned from" in the reference): part-by-part drawing with `Sheet.mass` and `Part.tufts`/`Part.edge`, `between`, `digit`, `feather`, `eye`, occlusion and overlap creases, a completion field, rubbed shadow cores.
- Watercolour, a second medium: `scripts/aquarelle.py` simulates transparent pigment layers over white paper on a wetness field (wet-in-wet spread, hard edges that dry darker at the rim, granulation into the paper grain per pigment, dry brush, clean-water drops, lifting, a process film). `Paper`, `wet`, `wash`, `drop`, `stroke`, `dry`, `lift`; two studies, `estuary_in_watercolour.py` and `poppies_in_watercolour.py`; `references/aquarelle.md`.
- Watercolour of any picture: `scripts/aquarelle_repaint.py --in IMAGE --out wc.png [--aov BANDS/aov]` reserves the lights as bare paper, drops the sky into wet paper and lays the land as washes from far to near; with the terrain renderer's painter buffers it separates snow, cloud, water and depth planes. In the engine: wash edges wander like a loaded brush (`hand=`), clean water in a drying wash leaves a backrun (`bloom=`), and colour travels further on very wet paper. Backruns grow as a front through the damp wash (fastest into fresh paper and along the grain, held back in their own bays, stopped when their water is spent) and leave an even dark line with a pale middle; wash rims are redrawn at full resolution. A backrun is stored as a rule applied to whatever the wash holds when the picture is made, so it always lays down exactly what it lifts while the wash goes on drying, and process films build each wet wash as the render does, rims and backruns included. With painter buffers, the faces turned from the light become flat shadow washes and the dry-brush accents follow fall lines and ridges.
- A closer figure: the stage's `figure()` now has a head with a jaw, brow, eye sockets, nose, mouth and ears, hair styles (`hair_style`), hands with a palm, thumb and jointed mitt that can hold things (`grip_*` joints), and cloth with folds (`drape`, `cloth=`). It holds up to half length; a third stage study, `the_white_cup.py`, shows it.
- Moving paintings: `scripts/motion.py` paints a fixed-camera film (a sunset timelapse) as one canvas. The first frame is painted in full, a few key frames add what the fixed strokes cannot show, and every frame is the same strokes laid again in that frame's colours, so the brushwork holds still while the light moves. In the engine: `Painting.replay(tape, study)`, `tape='full'`, `fade=True` for lights that are laid only while lit.
- Painting in sittings: `scripts/sitting.py` keeps a painting as a folder (`study.py` plus one file per sitting), checkpoints the wet canvas after each sitting and writes a look sheet (canvas, study, both in grey, difference map), so the next sitting is decided after looking; editing a sitting replays only from there. `--final` renders at full size with film and tape, `--bundle` writes one standalone script. A fourth study, `harbour_at_first_light.py`, was painted this way.
- Form helpers: `lathe` (turned forms from a profile), `ellipsoid_normal`, `shade` (light, halftone, core shadow, reflected light), `specular`, `cast_shadow`, `flow_ellipse`, `flow_lathe`, `ground_plane`, `p.ground_noise`; `along`/`across` take a `fallback` direction for flat areas.
- `p.dabs` (single round touches, petals), `p.cut_in` (the background painted back up to an outline), brush size as a field (strokes that shrink into the distance in one pass), `p.checkpoint` / `Painting.resume`, `p.look`.
- Palette knife: `knife=True` on a pass, or on the whole painting. Limited palettes: `Painting(palette=[...])` keeps every colour on the brush inside what a few tubes can mix.
- Strokes no longer poke over a mask edge, and a soft mask thins strokes instead of turning them into stray dabs.
- The easel (`docs/paint`): `scripts/tape.py` and `--tape` export a painting's strokes (0.7–2 MB); a JavaScript port of the simulator replays them live in the browser at any size, with a movable light.
- Moving paintings on the easel: `motion.py --tape FILE` writes the film's whole set of strokes as a tape with a sheet of small studies beside it (`FILE.light.jpg`, `--lights` moments). The browser player lays the same strokes in the light of any moment (`Painting.setMoment`); the easel page has an hour slider and plays the evening through. Tapes now carry, for study-coloured passes, the colour each stroke read and where.
- Your turn on the easel: drag on any canvas to lay a stroke of your own with the same simulator (13 tube colours, brush width, palette knife, one-step undo), and a blank toned canvas to start from. In the player: `beginStroke`, `userStroke`, `undoStroke`, `Atelier.blankTape`.
- `marks()` and `dabs()` coloured from a study follow a new study on `replay`, like stroke passes.
- `scripts/repaint.py` repaints an existing image with the same paint. With `--aov` (the painter buffers of a `pbr_terrain.py --aov` render) it paints a real mountain by its ground: slopes down the fall lines, snow late and thick, water dragged down and cut across, the skyline cut in. With `--geom` (the geometry cache of a `pbr_terrain.py --geom-cache` render) it paints a real mountain by depth: the sky as one swept mass, far ground kept simple, near ground in broken colour, the skyline as a found edge.

### Web app
- A mountain picked from the OpenStreetMap suggestions gets its surveyed elevation (OSM `ele`) and native name: Photon search carries neither, so one Nominatim lookup by OSM id fills them in while the elevation tiles load. The label, caption and share link show the surveyed height instead of the elevation-data estimate. `ele` values in feet are converted.

### procedural-terrain-art
- Woodcut and riso print in solid ink at their edges. Where the woodcut block thins out (near foreground, the left fade, low slopes, water) it breaks into gouge-like strokes along the terrain rows instead of fading to grey; fading riso lines break into dashes of full ink instead of a pale tint. Same in the web app and studios.
- Fixed a crash in riso and woodcut when a title's script has no installed font (matplotlib 3.11 rejected the `sans-serif` fallback).

### procedural-realism
- `pbr_terrain.py --aov` saves painter buffers per band (depth, fall-line direction, slope, elevation, snow, water, cloud, tree coverage) for `procedural-painting`. The picture is unchanged.
- Timelapse frames render four at a time (`--jobs`, one core each): the first frame fills the caches alone, the rest only read them, and the frames come out bit-identical. A 9-frame draft went from 202 s to 76 s on 4 cores.
- When OpenStreetMap can't be reached, `--city` remembers it in `<work>/osm` and uses the synthetic streets straight away. Before, every timelapse frame waited minutes on the Overpass mirrors again, and a frame rendered after they recovered switched the city to real streets mid-clip.

## [1.2.0] - 2026-09-26

### Web app
- The picture stays pinned at the top while you scroll through the controls, so every slider change is visible as it happens (phones, and 3:1 or 4:1 sizes on larger screens).

### procedural-realism
- Close foregrounds: trees get leaf clumps on branches, sky gaps, a visible trunk and limbs, self-shadowed crowns, backlit leaves and dappled shadows; detail appears only once it is large enough in pixels, so far trees look as before. Houses get tuff, plaster or board walls, tile, tin or slate roofs, framed windows, doors, chimneys, gutters and weathering. Dry-stone walls, hedges and fences run along field and yard edges with gates; fields have crop rows, grass, flowers and rutted lanes. A low camera 60 m from a house now reads as a village rather than a model. Fixed two old bugs that smeared everything within 50 m of a low camera.
- Blue hour: below about 8° of sun the sky is computed per wavelength (ozone's Chappuis band) with a Hillaire multiple-scattering table, so the zenith is blue instead of lavender and twilight darkens at the measured rate. Daylight skies are unchanged.
- Cities at dusk are lit along their real streets: new `scripts/osm_roads.py` fetches OpenStreetMap roads through the Overpass API (cached; the synthetic grid is the fallback, or `--streets grid`). Lamps by road class, buildings facing the street, dark parks and fields, `--traffic` for car light streaks. Post keys the blue-hour exposure on the sky and sets a 4800 K white balance (`--wb`, `--sat`).
- Timelapse renders every frame at its own sun position, so shadows slide instead of cross-fading (`--frames`; `--blend K` renders every K-th frame). Exposure is smoothed over sun time, refraction tapers smoothly below the horizon, and the frames land on the blue-hour look. Faster frames with a warm `--geom-cache`.

## [1.1.0] - 2026-09-25

### Web app
- **[Any mountain](https://dogum.github.io/procedural-art/app/)**: type any mountain on Earth, drag the viewpoint on a hillshade map, pick one of the six print styles, and save an X, LinkedIn, YouTube or wallpaper PNG. Everything runs in the browser: elevation tiles are fetched and measured on the page with a JavaScript port of the landform analysis (it matches the Python on the seven regression landforms). 94 curated peaks with classic viewpoints, OpenStreetMap search for everything else and an automatic viewpoint, and links that reopen the same view.
- The six styles and the camera are one code path: `scripts/build-app.py` copies the engine from the studio template into `docs/app/engine.js`, and CI fails if it is out of date. Studio pages render pixel for pixel as before.

### procedural-terrain-art
- Topo on rough terrain uses illuminated contours: lines on slopes facing away from the light are heavier, so horns and ranges read as relief instead of stacked steps. Crowded intermediate contours drop out whole, and index lines that peek over a ridge are drawn light (no more dark ledges). Cones are unchanged.
- Grand Canyon woodcut carves by depth below the rim: the gorge and shaded side canyons print black, the rim, buttes and lit walls stay paper.
- Water layer: sea and flat lakes in view are drawn per style (coastline, sparse level lines), with `--no-water` to turn it off. A new shield landform score thins the crowded rows of broad plateaus (the Mauna Kea saddle no longer starts as a hard slab).
- All of the above in both the Python renderer and the studio page.

### procedural-realism
- `paint.py`: a detail stage (small brushes where structure was lost, hard-edged highlights last) for oil, impasto and gouache; no more teal fringe in watercolour; `--ink-mode lines|wash|auto`, with a line-first brush drawing for objects.
- Wine and marbles scene: reframed, a backdrop and a glow card behind the wine so it reads ruby, less grain in the glass.
- `post_pathtrace.py`: the denoiser no longer blacks out pixels where a light is directly visible.

## [1.0.0] - 2026-09-24

First public release: two Claude skills, packaged as one Claude Code plugin and as two Claude.ai skill files.

### procedural-terrain-art
- Any real mountain, range, canyon or island drawn from SRTM-derived elevation in six print styles: survey (engraved ridgelines), topo (true contours), nocturne, stipple, riso and woodcut.
- Landform-aware framing: the engine measures the terrain around the summit and adapts base, extent, relief, line spacing, camera height and sun placement for horns, ranges, canyons and island volcanoes. Cone volcanoes keep the original framing pixel for pixel.
- Looping orbit videos (`animate.py`) and a self-contained interactive studio page (`build_studio.py`, about 0.76 MB, no server; only web fonts load over the network).
- Output sizes for X, LinkedIn and YouTube banners, wallpapers and prints; labels in the local script.

### procedural-realism
- Ray-marched photographic terrain for any mountain: Rayleigh and Mie scattering, soft shadows, snow, valley mist, lenticular clouds with multiple scattering.
- Lakes with Fresnel reflection and ripples, trees and villages near the camera, blue hour and night with city lights and lens bokeh, and `timelapse.py` along the real sun path for a date and place.
- A Monte Carlo path tracer in numpy driven by JSON scenes: spheres, boxes, prisms, cut gems, hollow glasses with liquid, spectral dispersion. MIS and adaptive sampling make glass converge about 6.7× faster and copper 12× faster than a plain sampler.
- `paint.py`: oil, impasto, gouache, watercolour and ink finishes for any image, including photos.

### Both
- Shared `scripts/dem.py` (download plus void filling); the build refuses to package if the two copies differ.
- Every long render is resumable; caches are keyed to the place; scripts write to the working directory, so read-only installs work.
- Evals for `claude plugin eval` and skill-creator.
