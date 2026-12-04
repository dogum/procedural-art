---
title: The real Mount Fuji from Lake Kawaguchi at first light
kind: canvas
output: fuji-from-kawaguchi.html
avoid: docs/canvas/, docs/compare/, skills/procedural-canvas/, skills/procedural-realism/, skills/procedural-terrain-art/
---

Paint the real Mount Fuji as seen from the north shore of Lake Kawaguchi (about 35.522 N, 138.765 E) at first light on a clear November morning, entirely through procedural code.

The mountain must be recognisably the real one: its true silhouette, its proportions against the far shore, its snow in the gullies, lit from the east-south-east by a Sun about 8 degrees high. You may use real elevation data while you work, but the finished file must hold everything it needs. Invent the foreground (a lakeside bank, stones, a tree or two) and the weather, and say in a caption on the page what is real and what is invented.

Technical requirements:

* One complete, self-contained HTML file: HTML5 Canvas and vanilla JavaScript only, no libraries, no images, no fonts, no network.
* Render at exactly 1920×1080.
* A seeded random generator, taking `?seed=` from the address, so the same seed gives the same picture.
* Set `document.documentElement.dataset.ready = 'true'` when the picture is finished.
* Prioritise realism of light, water and terrain over code brevity.
