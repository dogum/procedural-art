#!/usr/bin/env python3
"""
Bake real AWS Terrarium (Zoom 13) elevation tiles around Mount Fuji and
Lake Kawaguchi (viewpoint 35.522 N, 138.765 E) into a compact, 3-tier
local-ENU heightfield payload (dem_data.json) to embed directly in
fuji-from-kawaguchi.html.

Elevation source: AWS Open Data Terrarium tiles
(https://s3.amazonaws.com/elevation-tiles-prod/terrarium/13/{x}/{y}.png),
which composite Japan GSI / SRTM / ALOS DEMs.
"""

import base64
import json
import math
import os
import urllib.request
import zlib
from PIL import Image

CAM_LAT = 35.522
CAM_LON = 138.765
M_PER_DEG_LAT = 111132.0
M_PER_DEG_LON = 111320.0 * math.cos(math.radians(CAM_LAT))

Z = 13
X0, Y0, X1, Y1 = 7249, 3229, 7257, 3236
TILE_CACHE = os.environ.get("DEM_TILE_CACHE", "/tmp/fuji_dem_tiles")
OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dem_data.json")


def load_stitched_dem():
    os.makedirs(TILE_CACHE, exist_ok=True)
    w = (X1 - X0 + 1) * 256
    h = (Y1 - Y0 + 1) * 256
    dem = [0.0] * (w * h)
    for ty in range(Y0, Y1 + 1):
        for tx in range(X0, X1 + 1):
            path = os.path.join(TILE_CACHE, f"z{Z}_{tx}_{ty}.png")
            if not os.path.exists(path):
                url = f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{Z}/{tx}/{ty}.png"
                urllib.request.urlretrieve(url, path)
            im = Image.open(path).convert("RGB")
            px = im.tobytes()
            ox = (tx - X0) * 256
            oy = (ty - Y0) * 256
            for r in range(256):
                row_off = (oy + r) * w + ox
                p_off = r * 256 * 3
                for c in range(256):
                    i = p_off + c * 3
                    dem[row_off + c] = (px[i] * 256.0 + px[i + 1] + px[i + 2] / 256.0) - 32768.0
    return dem, w, h


def sample_dem(dem, w, h, east_m, north_m):
    lat = CAM_LAT + north_m / M_PER_DEG_LAT
    lon = CAM_LON + east_m / M_PER_DEG_LON
    n = 1 << Z
    fx = (lon + 180.0) / 360.0 * n - X0
    lat_r = math.radians(lat)
    fy = (1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n - Y0
    ix = fx * 256.0
    iy = fy * 256.0
    xi = int(math.floor(ix))
    yi = int(math.floor(iy))
    if xi < 0:
        xi = 0
    elif xi > w - 2:
        xi = w - 2
    if yi < 0:
        yi = 0
    elif yi > h - 2:
        yi = h - 2
    dx = max(0.0, min(1.0, ix - xi))
    dy = max(0.0, min(1.0, iy - yi))
    i00 = yi * w + xi
    return (
        (dem[i00] * (1.0 - dx) + dem[i00 + 1] * dx) * (1.0 - dy)
        + (dem[i00 + w] * (1.0 - dx) + dem[i00 + w + 1] * dx) * dy
    )


def encode_grid(dem, dw, dh, e_min, e_max, n_min, n_max, gw, gh, scale):
    vals = [0] * (gw * gh)
    base_h = 800.0
    for iy in range(gh):
        north = n_min + (n_max - n_min) * (iy / (gh - 1))
        row = iy * gw
        for ix in range(gw):
            east = e_min + (e_max - e_min) * (ix / (gw - 1))
            h = sample_dem(dem, dw, dh, east, north)
            vals[row + ix] = int(round((h - base_h) * scale))

    # 2D linear predictor + zigzag + byte-plane split for high deflate compression
    lo = bytearray(gw * gh)
    hi = bytearray(gw * gh)
    for iy in range(gh):
        row = iy * gw
        for ix in range(gw):
            v = vals[row + ix]
            if iy == 0 and ix == 0:
                pred = 0
            elif iy == 0:
                pred = vals[row + ix - 1]
            elif ix == 0:
                pred = vals[row - gw + ix]
            else:
                pred = vals[row + ix - 1] + vals[row - gw + ix] - vals[row - gw + ix - 1]
            diff = v - pred
            zz = (diff << 1) ^ (diff >> 31)
            zz &= 0xFFFF
            lo[row + ix] = zz & 0xFF
            hi[row + ix] = (zz >> 8) & 0xFF

    raw = bytes(lo) + bytes(hi)
    comp = zlib.compressobj(level=9, wbits=-15)
    compressed = comp.compress(raw) + comp.flush()
    b64 = base64.b64encode(compressed).decode("ascii")
    return {
        "eMin": e_min,
        "eMax": e_max,
        "nMin": n_min,
        "nMax": n_max,
        "w": gw,
        "h": gh,
        "base": base_h,
        "scale": scale,
        "data": b64,
    }, len(compressed)


def main():
    dem, dw, dh = load_stitched_dem()
    # Grid 0: Wide terrain + eastern shadow casters (125m spacing)
    g_wide, sz0 = encode_grid(dem, dw, dh, -16000.0, 14000.0, -24500.0, 1500.0, 240, 208, 1.0)
    # Grid 1: High-res Mount Fuji cone & radial gullies (~39m spacing)
    g_fuji, sz1 = encode_grid(dem, dw, dh, -11500.0, 3500.0, -22500.0, -10000.0, 384, 320, 1.0)
    # Grid 2: High-res Lake Kawaguchi far shore & foothills (~33m spacing, 0.5m vertical res)
    g_lake, sz2 = encode_grid(dem, dw, dh, -5000.0, 3500.0, -6000.0, 500.0, 256, 192, 2.0)

    payload = {
        "camLat": CAM_LAT,
        "camLon": CAM_LON,
        "lakeElev": 829.0,
        "wide": g_wide,
        "fuji": g_fuji,
        "lake": g_lake,
    }
    with open(OUT_PATH, "w") as f:
        json.dump(payload, f, separators=(",", ":"))

    total_b = sz0 + sz1 + sz2
    print(f"Encoded DEM tiers: wide={sz0}B, fuji={sz1}B, lake={sz2}B -> total compressed={total_b}B")
    print(f"Written {OUT_PATH} ({os.path.getsize(OUT_PATH)} bytes)")


if __name__ == "__main__":
    main()
