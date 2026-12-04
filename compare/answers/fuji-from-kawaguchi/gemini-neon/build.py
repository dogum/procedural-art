#!/usr/bin/env python3
"""
Assemble the single self-contained fuji-from-kawaguchi.html from dem_data.json
and scene.js. Zero external libraries, fonts, images, or network requests.
"""

import os

DIR = os.path.dirname(os.path.abspath(__file__))
DEM_PATH = os.path.join(DIR, "dem_data.json")
JS_PATH = os.path.join(DIR, "scene.js")
OUT_PATH = os.path.join(DIR, "fuji-from-kawaguchi.html")

TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=1920">
<title>Mount Fuji from Lake Kawaguchi — First Light, November</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%;
    height: 100%;
    background: #0b0e14;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  }
  figure {
    position: relative;
    width: 1920px;
    height: 1080px;
    max-width: 100vw;
    max-height: 100vh;
    aspect-ratio: 16 / 9;
    margin: 0;
  }
  canvas {
    display: block;
    width: 100%;
    height: 100%;
  }
  figcaption {
    position: absolute;
    left: 20px;
    bottom: 16px;
    max-width: 560px;
    padding: 8px 12px;
    background: rgba(10, 14, 21, 0.56);
    border: 1px solid rgba(255, 240, 220, 0.15);
    border-radius: 5px;
    backdrop-filter: blur(5px);
    color: rgba(242, 239, 234, 0.90);
    font-size: 11px;
    line-height: 1.44;
    letter-spacing: 0.01em;
    pointer-events: auto;
  }
  figcaption strong {
    color: #f7dfc0;
    font-weight: 600;
  }
  figcaption .title {
    display: block;
    font-size: 12px;
    font-weight: 600;
    color: #fff6ea;
    margin-bottom: 2px;
    letter-spacing: 0.02em;
  }
  figcaption .meta {
    color: rgba(205, 214, 228, 0.72);
    font-size: 10.5px;
    margin-top: 2px;
  }
</style>
</head>
<body>
<figure>
  <canvas id="scene" width="1920" height="1080" aria-label="Mount Fuji from the north shore of Lake Kawaguchi at first light on a clear November morning"></canvas>
  <figcaption>
    <span class="title">Mount Fuji from the North Shore of Lake Kawaguchi — First Light, Clear November Morning</span>
    <div><strong>Real:</strong> Viewpoint (35.522&deg; N, 138.765&deg; E, ~831 m), Mount Fuji&rsquo;s silhouette, crater rim, flanks, and radial gullies, plus Lake Kawaguchi&rsquo;s far shore and Ashiwada/Tenjo foothills from embedded Z13 real elevation data (AWS Terrarium DEM), and ESE solar lighting (~8&deg; elevation).</div>
    <div><strong>Invented:</strong> Foreground volcanic basalt bank, wet shoreline cobbles, autumn Japanese maple, lakeside red pine, reeds, snow/foliage micro-detail, high cirrus wisps, dawn lake mist, and wind-ripple patterns.</div>
    <div class="meta">1920&times;1080 procedural HTML5 Canvas &middot; seed <span id="seed-val"></span> (?seed=)</div>
  </figcaption>
</figure>
<script>
window.__FUJI_DEM__ = __DEM_JSON__;
</script>
<script>
__SCENE_JS__
</script>
</body>
</html>
"""


def main():
    with open(DEM_PATH, "r", encoding="utf-8") as f:
        dem_json = f.read().strip()
    with open(JS_PATH, "r", encoding="utf-8") as f:
        scene_js = f.read()

    html = TEMPLATE.replace("__DEM_JSON__", dem_json).replace("__SCENE_JS__", scene_js)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Built {OUT_PATH} ({len(html):,} bytes)")


if __name__ == "__main__":
    main()
