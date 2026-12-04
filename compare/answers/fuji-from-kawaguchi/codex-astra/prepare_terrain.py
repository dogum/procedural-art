"""Rebuild the numeric terrain block in the painting from GSI elevation text tiles.

Run with Python 3 and NumPy. The painting itself needs only a browser.
    python prepare_terrain.py --cache /tmp/fuji-dem
"""
import argparse
import base64
import io
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import urllib.request
import zlib

import numpy as np


LAT, LON = 35.522, 138.765
AZIMUTH = math.radians(189)
STEP, HALF_WIDTH, DEPTH = 16, 8000, 24000
TILE = 256
WORLD = TILE * 2**14
SOURCE = "https://cyberjapandata.gsi.go.jp/xyz/dem/14"

def load_tile(cache, key):
    x, y = key
    file = cache / f"{x}-{y}.txt"
    if not file.exists():
        for attempt in range(4):
            try:
                with urllib.request.urlopen(f"{SOURCE}/{x}/{y}.txt", timeout=45) as response:
                    raw = response.read()
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
        file.write_bytes(raw)
    raw = file.read_bytes().replace(b"e", b"nan")
    return x, y, np.loadtxt(io.BytesIO(raw), delimiter=",", dtype=np.float32)

def terrain(cache):
    cache.mkdir(parents=True, exist_ok=True)
    x, z = np.meshgrid(np.arange(-HALF_WIDTH, HALF_WIDTH+STEP, STEP),
                       np.arange(0, DEPTH+STEP, STEP))
    east = x * math.cos(AZIMUTH) + z * math.sin(AZIMUTH)
    north = -x * math.sin(AZIMUTH) + z * math.cos(AZIMUTH)
    # Local WGS84 tangent coordinates to geodetic, using the ellipsoid's ECEF normal.
    a = 6378137.0
    e2 = 6.69437999014e-3
    phi = math.radians(LAT)
    n = a / math.sqrt(1-e2*math.sin(phi)**2)
    along = n * math.cos(phi) - north * math.sin(phi)
    up = n*(1-e2)*math.sin(phi) + north*math.cos(phi)
    lon = math.radians(LON) + np.arctan2(east, along)
    radius = np.hypot(along, east)
    lat = np.arctan2(up, radius*(1-e2))
    for _ in range(3):
        n = a / np.sqrt(1-e2*np.sin(lat)**2)
        lat = np.arctan2(up+e2*n*np.sin(lat), radius)
    px = WORLD*(.5+lon/(2*math.pi)) - .5
    py = WORLD*(.5-np.arcsinh(np.tan(lat))/(2*math.pi)) - .5
    tx0, tx1 = int(px.min())//TILE, (int(px.max())+1)//TILE
    ty0, ty1 = int(py.min())//TILE, (int(py.max())+1)//TILE
    mosaic = np.empty(((ty1-ty0+1)*TILE, (tx1-tx0+1)*TILE), dtype=np.float32)
    keys = [(i,j) for j in range(ty0,ty1+1) for i in range(tx0,tx1+1)]
    with ThreadPoolExecutor(max_workers=7) as pool:
        for i,j,data in pool.map(lambda key: load_tile(cache,key),keys):
            row, col = (j-ty0)*TILE, (i-tx0)*TILE
            mosaic[row:row+TILE,col:col+TILE] = data
    px -= tx0*TILE
    py -= ty0*TILE
    ix, iy = px.astype(int), py.astype(int)
    fx, fy = px-ix, py-iy
    h = ((1-fy)*((1-fx)*mosaic[iy,ix]+fx*mosaic[iy,ix+1])
         + fy*((1-fx)*mosaic[iy+1,ix]+fx*mosaic[iy+1,ix+1]))
    # GSI marks some water cells as missing. The only such values used in the
    # lake view belong to Kawaguchi, whose reference surface is about 830.5 m.
    return np.rint(np.nan_to_num(h,nan=830.5)*4).astype("<i2")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--html", type=Path, default=Path(__file__).with_name("fuji-from-kawaguchi.html"))
    args = parser.parse_args()
    h = terrain(args.cache)
    delta = h.copy()
    delta[:,1:] = np.diff(h,axis=1)
    block = base64.b64encode(zlib.compress(delta.tobytes(),9)).decode()
    html = args.html.read_text()
    begin = '<script type="application/octet-stream" id="elevations">'
    end = '</script>'
    before, after = html.split(begin, 1)
    _, after = after.split(end, 1)
    args.html.write_text(before+begin+block+end+after)
    print(f"Embedded {h.shape[1]} × {h.shape[0]} quarter-metre heights, {len(block):,} base64 characters.")

if __name__ == "__main__":
    main()
