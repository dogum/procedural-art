/*
 * Mount Fuji from the North Shore of Lake Kawaguchi (35.522 N, 138.765 E)
 * First light on a clear November morning — ESE Sun at ~8 degrees elevation.
 *
 * Pure vanilla JS + HTML5 Canvas procedural renderer (1920x1080).
 * Real terrain: 3-tier Z13 AWS Terrarium DEM embedded as compressed local-ENU heightfields.
 * Invented: foreground volcanic basalt bank & boulders, wet shoreline cobbles, lakeside reeds,
 *           autumn Japanese maple, Japanese red pine, November snow/foliage micro-detail,
 *           cirrus wisps, dawn lake mist, and morning water ripples.
 */
(async function () {
  'use strict';

  const W = 1920;
  const H = 1080;

  // ---------------------------------------------------------------------------
  // 1. Seeded PRNG (?seed= from URL)
  // ---------------------------------------------------------------------------
  function getSeedFromURL() {
    try {
      const params = new URLSearchParams(window.location.search);
      const raw = params.get('seed');
      if (raw !== null && raw.trim() !== '') {
        let h = 2166136261 >>> 0;
        for (let i = 0; i < raw.length; i++) {
          h ^= raw.charCodeAt(i);
          h = Math.imul(h, 16777619);
        }
        return h >>> 0;
      }
    } catch (_) {}
    return 20261114;
  }

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  const SEED = getSeedFromURL();
  const rng = mulberry32(SEED);

  const PERM = new Uint8Array(512);
  {
    const p = new Uint8Array(256);
    for (let i = 0; i < 256; i++) p[i] = i;
    for (let i = 255; i > 0; i--) {
      const j = (rng() * (i + 1)) | 0;
      const tmp = p[i]; p[i] = p[j]; p[j] = tmp;
    }
    for (let i = 0; i < 512; i++) PERM[i] = p[i & 255];
  }

  function vnoise(x, y) {
    const ix = Math.floor(x);
    const iy = Math.floor(y);
    const fx = x - ix;
    const fy = y - iy;
    const ux = fx * fx * (3 - 2 * fx);
    const uy = fy * fy * (3 - 2 * fy);
    const a = PERM[ix & 255];
    const b = PERM[(ix + 1) & 255];
    const y0 = iy & 255;
    const y1 = (iy + 1) & 255;
    const v00 = PERM[(a + y0) & 255];
    const v10 = PERM[(b + y0) & 255];
    const v01 = PERM[(a + y1) & 255];
    const v11 = PERM[(b + y1) & 255];
    return ((v00 + (v10 - v00) * ux) + ((v01 + (v11 - v01) * ux) - (v00 + (v10 - v00) * ux)) * uy) * (1 / 255);
  }

  function fbm2(x, y, octaves) {
    let sum = 0, amp = 0.5, freq = 1, norm = 0;
    for (let o = 0; o < octaves; o++) {
      sum += vnoise(x * freq, y * freq) * amp;
      norm += amp;
      const nx = x * 0.8 - y * 0.6;
      const ny = x * 0.6 + y * 0.8;
      x = nx; y = ny;
      freq *= 2.03;
      amp *= 0.5;
    }
    return sum / norm;
  }

  function ridgeFbm(x, y, octaves) {
    let sum = 0, amp = 0.5, freq = 1, norm = 0;
    for (let o = 0; o < octaves; o++) {
      const n = 1.0 - Math.abs(vnoise(x * freq, y * freq) * 2.0 - 1.0);
      sum += n * n * amp;
      norm += amp;
      const nx = x * 0.8 - y * 0.6;
      const ny = x * 0.6 + y * 0.8;
      x = nx; y = ny;
      freq *= 2.07;
      amp *= 0.5;
    }
    return sum / norm;
  }

  // Fast 2D cellular/pebble noise for realistic volcanic cobbles & gravel beach texture
  function pebbleNoise(x, y) {
    const ix = Math.floor(x), iy = Math.floor(y);
    const fx = x - ix, fy = y - iy;
    let d1 = 8.0, d2 = 8.0;
    for (let dy = -1; dy <= 1; dy++) {
      const yy = (iy + dy) & 255;
      for (let dx = -1; dx <= 1; dx++) {
        const xx = (ix + dx) & 255;
        const h1 = PERM[(PERM[xx] + yy) & 255] / 255;
        const h2 = PERM[(PERM[(xx + 37) & 255] + ((yy + 91) & 255)) & 255] / 255;
        const rx = dx + 0.15 + 0.7 * h1 - fx;
        const ry = dy + 0.15 + 0.7 * h2 - fy;
        const d = rx * rx + ry * ry;
        if (d < d1) { d2 = d1; d1 = d; }
        else if (d < d2) { d2 = d; }
      }
    }
    // Rounded cobble dome height: high at center of cell, creased at cell boundary
    return clamp(Math.sqrt(d2) - Math.sqrt(d1), 0, 1);
  }

  function clamp(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v); }
  function lerp(a, b, t) { return a + (b - a) * t; }
  function smoothstep(e0, e1, x) {
    const t = clamp((x - e0) / (e1 - e0), 0, 1);
    return t * t * (3 - 2 * t);
  }

  // ---------------------------------------------------------------------------
  // 2. Decode Embedded 3-Tier Real DEM
  // ---------------------------------------------------------------------------
  async function decodeDemGrid(meta) {
    const binStr = atob(meta.data);
    const bytes = new Uint8Array(binStr.length);
    for (let i = 0; i < binStr.length; i++) bytes[i] = binStr.charCodeAt(i);

    const ds = new DecompressionStream('deflate-raw');
    const writer = ds.writable.getWriter();
    writer.write(bytes);
    writer.close();
    const rawBuf = await new Response(ds.readable).arrayBuffer();
    const raw = new Uint8Array(rawBuf);

    const gw = meta.w, gh = meta.h, count = gw * gh;
    const vals = new Int32Array(count);
    const out = new Float32Array(count);
    const invScale = 1.0 / meta.scale;
    const base = meta.base;

    for (let iy = 0; iy < gh; iy++) {
      const row = iy * gw;
      for (let ix = 0; ix < gw; ix++) {
        const idx = row + ix;
        const zz = raw[idx] | (raw[count + idx] << 8);
        const diff = (zz >>> 1) ^ -(zz & 1);
        let pred = 0;
        if (iy === 0 && ix === 0) pred = 0;
        else if (iy === 0) pred = vals[idx - 1];
        else if (ix === 0) pred = vals[idx - gw];
        else pred = vals[idx - 1] + vals[idx - gw] - vals[idx - gw - 1];
        const v = pred + diff;
        vals[idx] = v;
        out[idx] = base + v * invScale;
      }
    }
    return {
      eMin: meta.eMin, eMax: meta.eMax,
      nMin: meta.nMin, nMax: meta.nMax,
      invE: (gw - 1) / (meta.eMax - meta.eMin),
      invN: (gh - 1) / (meta.nMax - meta.nMin),
      w: gw, h: gh, data: out
    };
  }

  const DEM_RAW = window.__FUJI_DEM__;
  const [G_WIDE, G_FUJI, G_LAKE] = await Promise.all([
    decodeDemGrid(DEM_RAW.wide),
    decodeDemGrid(DEM_RAW.fuji),
    decodeDemGrid(DEM_RAW.lake),
  ]);

  const LAKE_ELEV = DEM_RAW.lakeElev; // 829.0 m
  const FUJI_E = -3413;
  const FUJI_N = -17903;

  // Multi-scale real gully concavity from the high-res Fuji DEM
  const FUJI_CONC = new Float32Array(G_FUJI.w * G_FUJI.h);
  {
    const gw = G_FUJI.w, gh = G_FUJI.h, d = G_FUJI.data;
    const rings = [{ r: 2, w: 0.48 }, { r: 5, w: 0.34 }, { r: 10, w: 0.18 }];
    for (let iy = 10; iy < gh - 10; iy++) {
      const row = iy * gw;
      for (let ix = 10; ix < gw - 10; ix++) {
        const c = d[row + ix];
        if (c < 1300) continue;
        let conc = 0;
        for (let k = 0; k < rings.length; k++) {
          const r = rings[k].r;
          const rd = Math.round(r * 0.707);
          const avg = (
            d[row + ix - r] + d[row + ix + r] +
            d[(iy - r) * gw + ix] + d[(iy + r) * gw + ix] +
            d[(iy - rd) * gw + ix - rd] + d[(iy - rd) * gw + ix + rd] +
            d[(iy + rd) * gw + ix - rd] + d[(iy + rd) * gw + ix + rd]
          ) * 0.125;
          conc += (avg - c) * rings[k].w;
        }
        FUJI_CONC[row + ix] = conc;
      }
    }
  }

  function sampleGrid(g, e, n) {
    const fx = (e - g.eMin) * g.invE;
    const fy = (n - g.nMin) * g.invN;
    const ix = fx | 0, iy = fy | 0;
    const dx = fx - ix, dy = fy - iy;
    const idx = iy * g.w + ix;
    const d = g.data;
    const e0 = d[idx] + (d[idx + 1] - d[idx]) * dx;
    const e1 = d[idx + g.w] + (d[idx + g.w + 1] - d[idx + g.w]) * dx;
    return e0 + (e1 - e0) * dy;
  }

  function sampleFujiConcavity(e, n) {
    if (e <= G_FUJI.eMin + 400 || e >= G_FUJI.eMax - 400 ||
        n <= G_FUJI.nMin + 400 || n >= G_FUJI.nMax - 400) return 0;
    const fx = (e - G_FUJI.eMin) * G_FUJI.invE;
    const fy = (n - G_FUJI.nMin) * G_FUJI.invN;
    const ix = fx | 0, iy = fy | 0;
    const dx = fx - ix, dy = fy - iy;
    const idx = iy * G_FUJI.w + ix;
    const c0 = FUJI_CONC[idx] + (FUJI_CONC[idx + 1] - FUJI_CONC[idx]) * dx;
    const c1 = FUJI_CONC[idx + G_FUJI.w] + (FUJI_CONC[idx + G_FUJI.w + 1] - FUJI_CONC[idx + G_FUJI.w]) * dx;
    return c0 + (c1 - c0) * dy;
  }

  function getDemElev(e, n) {
    if (e > G_LAKE.eMin && e < G_LAKE.eMax - 1 && n > G_LAKE.nMin && n < G_LAKE.nMax - 1) {
      const m = Math.min(e - G_LAKE.eMin, G_LAKE.eMax - e, n - G_LAKE.nMin, G_LAKE.nMax - n);
      const hL = sampleGrid(G_LAKE, e, n);
      if (m > 350) return hL;
      const hW = sampleGrid(G_WIDE, e, n);
      return hW + (hL - hW) * clamp(m / 350, 0, 1);
    }
    if (e > G_FUJI.eMin && e < G_FUJI.eMax - 1 && n > G_FUJI.nMin && n < G_FUJI.nMax - 1) {
      const m = Math.min(e - G_FUJI.eMin, G_FUJI.eMax - e, n - G_FUJI.nMin, G_FUJI.nMax - n);
      const hF = sampleGrid(G_FUJI, e, n);
      if (m > 500) return hF;
      const hW = sampleGrid(G_WIDE, e, n);
      return hW + (hF - hW) * clamp(m / 500, 0, 1);
    }
    if (e > G_WIDE.eMin && e < G_WIDE.eMax - 1 && n > G_WIDE.nMin && n < G_WIDE.nMax - 1) {
      return sampleGrid(G_WIDE, e, n);
    }
    return LAKE_ELEV;
  }

  // Smooth sub-DEM micro-relief: radial volcanic gullies & scoria ribs on Fuji, soft canopy on foothills
  function getDetailedElev(e, n) {
    let h = getDemElev(e, n);
    if (h <= LAKE_ELEV + 1.4) return h;

    const fujiW = smoothstep(1350, 1950, h) * smoothstep(3745, 3420, h);
    if (fujiW > 0.001) {
      const de = e - FUJI_E;
      const dn = n - FUJI_N;
      const r = Math.hypot(de, dn);
      if (r > 280 && r < 12200) {
        const ang = Math.atan2(de, dn);
        // Radial erosion gullies + volcanic scoria ribs radiating cleanly downslope
        const radial = (vnoise(ang * 34.0 + 2.7, r * 0.00032) - 0.5) * 20.0
                     + (vnoise(ang * 78.0 + 6.9, r * 0.00068) - 0.5) * 9.0;
        const crag = (vnoise(e * 0.0048, n * 0.0048) - 0.5) * 8.5;
        h += (radial + crag) * fujiW;
      }
    }

    const footW = smoothstep(LAKE_ELEV + 2.5, LAKE_ELEV + 18.0, h) * smoothstep(1750, 1250, h);
    if (footW > 0.001) {
      h += (vnoise(e * 0.014, n * 0.014) - 0.5) * 5.0 * footW;
    }
    return h;
  }

  // ---------------------------------------------------------------------------
  // 3. Camera & Solar Astronomy Setup
  // ---------------------------------------------------------------------------
  const CAM_ALT = LAKE_ELEV + 2.2;
  const CAM_AZ = 189.2 * Math.PI / 180;
  const CAM_PITCH = 0.55 * Math.PI / 180;
  const FOV_X = 46.5 * Math.PI / 180;
  const FOCAL = (W * 0.5) / Math.tan(FOV_X * 0.5);

  const FWD_X = Math.cos(CAM_PITCH) * Math.sin(CAM_AZ);
  const FWD_Y = Math.cos(CAM_PITCH) * Math.cos(CAM_AZ);
  const FWD_Z = Math.sin(CAM_PITCH);

  const RIGHT_X = Math.cos(CAM_AZ);
  const RIGHT_Y = -Math.sin(CAM_AZ);
  const RIGHT_Z = 0;

  const UP_X = -Math.sin(CAM_PITCH) * Math.sin(CAM_AZ);
  const UP_Y = -Math.sin(CAM_PITCH) * Math.cos(CAM_AZ);
  const UP_Z = Math.cos(CAM_PITCH);

  const F2_X = Math.sin(CAM_AZ);
  const F2_Y = Math.cos(CAM_AZ);

  // Sun: East-South-East (~117.5 deg), 8.0 degrees altitude (November first light)
  const SUN_AZ = 117.5 * Math.PI / 180;
  const SUN_EL = 8.0 * Math.PI / 180;
  const SUN_X = Math.cos(SUN_EL) * Math.sin(SUN_AZ);
  const SUN_Y = Math.cos(SUN_EL) * Math.cos(SUN_AZ);
  const SUN_Z = Math.sin(SUN_EL);

  // Luminous golden-rose November first light vs crisp cerulean sky shadow
  const SUN_COL_R = 4.65, SUN_COL_G = 2.46, SUN_COL_B = 1.12;
  const SKY_AMB_R = 0.12, SKY_AMB_G = 0.26, SKY_AMB_B = 0.65;
  const HORIZ_AMB_R = 0.25, HORIZ_AMB_G = 0.16, HORIZ_AMB_B = 0.13;

  // ---------------------------------------------------------------------------
  // 4. Physical Clear November Dawn Sky + Delicate High Cirrus
  // ---------------------------------------------------------------------------
  const cirrusSeedX = rng() * 50;
  const cirrusSeedY = rng() * 50;

  function evalSky(dx, dy, dz, out, off) {
    const el = Math.max(0.0, dz);
    const cosSun = clamp(dx * SUN_X + dy * SUN_Y + dz * SUN_Z, -1, 1);
    const sunAzDot = clamp(
      (dx * SUN_X + dy * SUN_Y) / (Math.hypot(dx, dy) * Math.hypot(SUN_X, SUN_Y) + 1e-6),
      -1, 1
    );
    const eastGlow = Math.pow(Math.max(0, sunAzDot * 0.5 + 0.5), 2.3);
    const westCool = Math.pow(Math.max(0, 0.5 - sunAzDot * 0.5), 1.5);

    const tEl = Math.pow(el, 0.44);
    let r = lerp(0.31, 0.020, tEl);
    let g = lerp(0.41, 0.090, tEl);
    let b = lerp(0.68, 0.395, tEl);

    const tLow = Math.exp(-el * 11.2);
    const tMid = Math.exp(-el * 3.9);
    const warmAmt = tLow * (0.28 + 1.62 * eastGlow) + tMid * (0.04 + 0.38 * eastGlow);
    r += warmAmt * 1.04;
    g += warmAmt * 0.46;
    b += warmAmt * 0.11;

    const beltAmt = Math.exp(-Math.pow((el - 0.036) / 0.048, 2)) * westCool * 0.26;
    r += beltAmt * 0.42;
    g += beltAmt * 0.18;
    b += beltAmt * 0.30;

    const mieWide = Math.pow(Math.max(0, cosSun), 5.0) * 0.46;
    const mieTight = Math.pow(Math.max(0, cosSun), 24.0) * 0.55;
    r += (mieWide * 1.10 + mieTight * 1.18) * 0.90;
    g += (mieWide * 0.56 + mieTight * 0.65) * 0.90;
    b += (mieWide * 0.18 + mieTight * 0.24) * 0.90;

    // Sparse delicate high-altitude cirrus wisps catching rose-gold dawn light
    if (el > 0.05) {
      const planeT = 1.0 / (el + 0.055);
      const cx = (dx * planeT) * 0.28 + cirrusSeedX;
      const cy = (dy * planeT) * 0.28 + cirrusSeedY;
      const wx = cx * 0.88 + cy * 0.47;
      const wy = -cx * 0.47 + cy * 0.88;
      const warp = fbm2(wx * 0.48, wy * 0.48, 3) * 1.7;
      const streak = fbm2(wx * 0.28 + warp * 0.38, wy * 2.55 + warp * 0.42, 4);
      const patch = fbm2(wx * 0.14 + 8.1, wy * 0.20 + 3.4, 3);
      let cloud = smoothstep(0.56, 0.78, streak * 0.72 + patch * 0.42);
      cloud *= smoothstep(0.05, 0.15, el) * smoothstep(0.50, 0.18, el);
      if (cloud > 0.002) {
        const lit = 0.62 + 1.02 * eastGlow + 0.45 * Math.max(0, cosSun);
        const cr = 1.28 * lit + 0.16;
        const cg = 0.72 * lit + 0.15;
        const cb = 0.44 * lit + 0.22;
        const a = clamp(cloud * 0.64, 0, 0.68);
        r = lerp(r, cr, a);
        g = lerp(g, cg, a);
        b = lerp(b, cb, a);
      }
    }

    out[off] = r;
    out[off + 1] = g;
    out[off + 2] = b;
  }

  // ---------------------------------------------------------------------------
  // 5. Crisp November Aerial Perspective & Far-Shore Morning Mist
  // ---------------------------------------------------------------------------
  function applyAtmosphere(r, g, b, dist, hitZ, dx, dy, dz, isWater) {
    const avgAlt = Math.max(0, ((CAM_ALT + hitZ) * 0.5) - LAKE_ELEV);
    const airDensity = Math.exp(-avgAlt / 2300.0);
    const tau = (dist / 74000.0) * airDensity;

    const trR = Math.exp(-tau * 0.62);
    const trG = Math.exp(-tau * 0.92);
    const trB = Math.exp(-tau * 1.48);

    const cosSun = clamp(dx * SUN_X + dy * SUN_Y + dz * SUN_Z, -1, 1);
    const eastFactor = Math.pow(Math.max(0, cosSun * 0.5 + 0.5), 2.5);

    const inR = 0.16 + 0.48 * eastFactor;
    const inG = 0.26 + 0.24 * eastFactor;
    const inB = 0.55 + 0.06 * eastFactor;

    r = r * trR + inR * (1.0 - trR);
    g = g * trG + inG * (1.0 - trG);
    b = b * trB + inB * (1.0 - trB);

    if (dist > 750 && hitZ < LAKE_ELEV + 72) {
      const hAbove = Math.max(0, hitZ - LAKE_ELEV);
      const mistAlt = Math.exp(-hAbove / 18.0) * smoothstep(72, 16, hAbove);
      const mistDist = smoothstep(800, 1450, dist) * smoothstep(5500, 1900, dist);
      const mx = (dx * dist) * 0.00055 + 3.1;
      const my = (dy * dist) * 0.00055 + 7.8;
      const wisps = smoothstep(0.38, 0.80, fbm2(mx, my, 3));
      const mistAmt = clamp(mistAlt * mistDist * (0.04 + 0.21 * wisps) * (isWater ? 0.32 : 0.84), 0, 0.24);
      const mR = 0.58 + 0.42 * eastFactor;
      const mG = 0.50 + 0.22 * eastFactor;
      const mB = 0.60 + 0.05 * eastFactor;
      r = lerp(r, mR, mistAmt);
      g = lerp(g, mG, mistAmt);
      b = lerp(b, mB, mistAmt);
    }

    return [r, g, b];
  }

  // ---------------------------------------------------------------------------
  // 6. Soft-Penumbra DEM Shadow Raymarching
  // ---------------------------------------------------------------------------
  function computeTerrainShadow(e, n, z) {
    let minShadow = 1.0;
    let t = 55.0;
    const maxT = 13500.0;
    const k = 7.2;
    while (t < maxT) {
      const se = e + SUN_X * t;
      const sn = n + SUN_Y * t;
      const rayZ = z + SUN_Z * t - (t * t) * 7.848e-8;
      if (rayZ > 3820) break;
      const th = getDemElev(se, sn);
      const diff = rayZ - th;
      if (diff < -1.0) return 0.0;
      const s = (k * diff) / t;
      if (s < minShadow) minShadow = s;
      if (minShadow < 0.01) return 0.0;
      t += Math.max(48.0, t * 0.09);
    }
    return clamp(minShadow, 0, 1);
  }

  // ---------------------------------------------------------------------------
  // 7. Physically-Based Surface Shading (Seamless Forest -> Volcanic Scoria -> Radial Snow)
  // ---------------------------------------------------------------------------
  function shadeTerrain(e, n, z, dist, dx, dy, dz) {
    const eps = Math.max(12.0, dist * 0.0014);
    const hL = getDetailedElev(e - eps, n);
    const hR = getDetailedElev(e + eps, n);
    const hD = getDetailedElev(e, n - eps);
    const hU = getDetailedElev(e, n + eps);
    let nx = (hL - hR) / (2 * eps);
    let ny = (hD - hU) / (2 * eps);
    let nz = 1.0;
    const invLen = 1.0 / Math.hypot(nx, ny, nz);
    nx *= invLen; ny *= invLen; nz *= invLen;

    const slope = Math.acos(clamp(nz, 0, 1));
    const ndotl0 = Math.max(0, nx * SUN_X + ny * SUN_Y + nz * SUN_Z);
    const shadow = ndotl0 > 0.002 ? computeTerrainShadow(e, n, z + 3.5) : 0.0;

    // 1) Forested foothills (Mt. Tenjo, Ashiwada, Katsuyama, Fuji lower apron)
    const patch = fbm2(e * 0.00095 + 3.1, n * 0.00095 + 7.4, 3);
    const subPatch = fbm2(e * 0.0032 + 1.2, n * 0.0032 + 5.8, 2);
    const crown = vnoise(e * 0.028, n * 0.028);

    const autumnZone = smoothstep(2050, 1350, z);
    const autumnAmt = smoothstep(0.45, 0.74, patch * 0.75 + subPatch * 0.25) * autumnZone;
    const larchZone = smoothstep(1450, 1750, z) * smoothstep(2250, 1920, z);
    const larchAmt = smoothstep(0.48, 0.75, patch) * larchZone * 0.65;

    const evR = 0.020, evG = 0.038, evB = 0.027;
    const decR = lerp(0.115, 0.155, subPatch);
    const decG = lerp(0.052, 0.088, subPatch);
    const decB = lerp(0.022, 0.028, subPatch);

    let forestR = lerp(evR, decR, clamp(autumnAmt + larchAmt, 0, 0.85));
    let forestG = lerp(evG, decG, clamp(autumnAmt + larchAmt, 0, 0.85));
    let forestB = lerp(evB, decB, clamp(autumnAmt + larchAmt, 0, 0.85));

    const crownAtten = smoothstep(11000, 1400, dist);
    const crownShade = lerp(1.0, 0.76 + 0.48 * crown, crownAtten);
    forestR *= crownShade;
    forestG *= crownShade;
    forestB *= crownShade;

    if (z < LAKE_ELEV + 8.0) {
      const shT = smoothstep(LAKE_ELEV + 8.0, LAKE_ELEV + 1.2, z);
      forestR = lerp(forestR, 0.056, shT * 0.68);
      forestG = lerp(forestG, 0.052, shT * 0.68);
      forestB = lerp(forestB, 0.048, shT * 0.68);
    }

    if (dist < 6000 && z < 1650) {
      const bn = (crown - 0.5) * 0.20 * smoothstep(6000, 1200, dist);
      nx = clamp(nx + bn, -1, 1);
      ny = clamp(ny - bn * 0.6, -1, 1);
      const il = 1.0 / Math.hypot(nx, ny, nz);
      nx *= il; ny *= il; nz *= il;
    }

    let albR = forestR, albG = forestG, albB = forestB;
    let snowAmt = 0.0;

    // 2) Mount Fuji volcanic scoria & continuous radial snow-in-gullies
    if (z > 1550) {
      const de = e - FUJI_E;
      const dn = n - FUJI_N;
      const rad = Math.hypot(de, dn);
      const ang = Math.atan2(de, dn);

      const conc = sampleFujiConcavity(e, n);
      // Continuous radial gullies (chutes) reaching cleanly upward into the summit cap (NO isolated lower blobs!)
      const radialChute1 = (vnoise(ang * 24.0 + 1.4, rad * 0.00014) - 0.46) * 2.0;
      const radialChute2 = (vnoise(ang * 56.0 + 5.2, rad * 0.00024) - 0.48) * 2.0;
      const smoothVar = fbm2(ang * 6.5 + 2.1, rad * 0.00020, 3);

      // Taper concavity snow-holding bonus cleanly below 2250m so gullies taper naturally to sharp snow fingers
      const gullyAltFade = smoothstep(1920, 2400, z);
      const aspectShift = (nx * 110.0) - (ny * 82.0);
      const gullyBonus = (Math.max(0, conc) * 44.0 + Math.max(0, radialChute1) * 255.0 + Math.max(0, radialChute2) * 115.0) * gullyAltFade;
      const ridgeLoss = Math.max(0, -conc) * 34.0
                      + Math.max(0, -radialChute1) * 145.0
                      + Math.max(0, slope - 0.48) * 1020.0;
      const effSnowZ = z + gullyBonus - ridgeLoss + aspectShift + (smoothVar - 0.5) * 145.0;

      snowAmt = smoothstep(2455, 2705, effSnowZ);

      // Upper summit snow mantle with exposed dark cliff ribs on steepest crater facets
      const capFill = smoothstep(3200, 3560, z) * smoothstep(0.68, 0.36, slope);
      snowAmt = Math.max(snowAmt, capFill * 0.90);
      if (z > 3460 && slope > 0.58) {
        snowAmt *= smoothstep(0.86, 0.56, slope);
      }

      // Detailed radial volcanic basalt/scoria striations & warm iron-oxidized tuff bands
      const scoriaStreak = vnoise(ang * 54.0 + 3.1, rad * 0.00038);
      const fineScoria = vnoise(ang * 120.0 + 1.1, rad * 0.00085);
      const ironBand = smoothstep(0.42, 0.78, vnoise(ang * 16.0, z * 0.0068));
      const rockR = lerp(0.048, 0.105, scoriaStreak * 0.7 + fineScoria * 0.3) + ironBand * 0.042;
      const rockG = lerp(0.042, 0.078, scoriaStreak * 0.7 + fineScoria * 0.3) + ironBand * 0.016;
      const rockB = lerp(0.048, 0.084, scoriaStreak * 0.7 + fineScoria * 0.3) + ironBand * 0.006;

      // Subtle radial micro-normal bump on dark bare volcanic scoria slopes for crisp raking texture!
      const bareScoria = (1.0 - snowAmt) * smoothstep(2150, 2550, z);
      if (bareScoria > 0.05) {
        const sb = (fineScoria - 0.5) * 0.22 * bareScoria;
        nx = clamp(nx + sb, -1, 1);
        ny = clamp(ny - sb * 0.5, -1, 1);
        const il = 1.0 / Math.hypot(nx, ny, nz);
        nx *= il; ny *= il; nz *= il;
      }

      const treeLine = 2280 + (smoothVar - 0.5) * 170 - Math.max(0, conc) * 12.0;
      const bareW = smoothstep(treeLine - 280, treeLine + 140, z);
      const baseR = lerp(forestR, rockR, bareW);
      const baseG = lerp(forestG, rockG, bareW);
      const baseB = lerp(forestB, rockB, bareW);

      albR = lerp(baseR, 0.92, snowAmt);
      albG = lerp(baseG, 0.94, snowAmt);
      albB = lerp(baseB, 0.99, snowAmt);
    }

    const ndotlFinal = Math.max(0, nx * SUN_X + ny * SUN_Y + nz * SUN_Z);
    const wrap = snowAmt > 0.1
      ? Math.max(0, (nx * SUN_X + ny * SUN_Y + nz * SUN_Z + 0.13) / 1.13) * 0.13 * snowAmt
      : 0.0;
    const directFactor = (ndotlFinal + wrap) * shadow;

    const skyVis = 0.44 + 0.56 * nz;
    const eastFace = clamp(nx * 0.6 - ny * 0.4 + 0.5, 0, 1);
    const ambR = SKY_AMB_R * skyVis + HORIZ_AMB_R * eastFace * 0.34;
    const ambG = SKY_AMB_G * skyVis + HORIZ_AMB_G * eastFace * 0.34;
    const ambB = SKY_AMB_B * skyVis + HORIZ_AMB_B * eastFace * 0.34;

    let r = albR * (SUN_COL_R * directFactor + ambR);
    let g = albG * (SUN_COL_G * directFactor + ambG);
    let b = albB * (SUN_COL_B * directFactor + ambB);

    if (snowAmt > 0.25 && shadow > 0.25 && ndotlFinal > 0.05) {
      const hx = SUN_X - dx, hy = SUN_Y - dy, hz = SUN_Z - dz;
      const hl = 1.0 / Math.hypot(hx, hy, hz);
      const ndoth = Math.max(0, (nx * hx + ny * hy + nz * hz) * hl);
      const spec = Math.pow(ndoth, 34.0) * 0.24 * snowAmt * shadow;
      r += SUN_COL_R * spec;
      g += SUN_COL_G * spec;
      b += SUN_COL_B * spec;
    }

    return applyAtmosphere(r, g, b, dist, z, dx, dy, dz, false);
  }

  // ---------------------------------------------------------------------------
  // 8. Render Sky + Real-DEM Terrain
  // ---------------------------------------------------------------------------
  const hdr = new Float32Array(W * H * 3);
  const shoreRow = new Int32Array(W);
  const shoreDist = new Float32Array(W);

  const tmpSky = new Float32Array(3);
  for (let y = 0; y < H; y++) {
    const sy = (H * 0.5 - y) / FOCAL;
    const rowOff = y * W * 3;
    for (let x = 0; x < W; x++) {
      const sx = (x - W * 0.5) / FOCAL;
      let rx = FWD_X + RIGHT_X * sx + UP_X * sy;
      let ry = FWD_Y + RIGHT_Y * sx + UP_Y * sy;
      let rz = FWD_Z + RIGHT_Z * sx + UP_Z * sy;
      const invL = 1.0 / Math.hypot(rx, ry, rz);
      evalSky(rx * invL, ry * invL, Math.max(0, rz * invL), hdr, rowOff + x * 3);
    }
  }

  function projectElevToRow(el, cosAngX) {
    return H * 0.5 - FOCAL * Math.tan(el - CAM_PITCH) / cosAngX;
  }

  for (let col = 0; col < W; col++) {
    const sx = (col - W * 0.5) / FOCAL;
    const angX = Math.atan(sx);
    const cosAngX = Math.cos(angX);
    const rayAz = CAM_AZ + angX;
    const hdx = Math.sin(rayAz);
    const hdy = Math.cos(rayAz);

    let minRow = H;
    let foundShore = false;
    let sRow = Math.floor(projectElevToRow(0, cosAngX));
    let sDist = 1600.0;
    let silRowF = H;
    let silRGB = null;

    let d = 140.0;
    let prevD = d;

    while (d < 25200.0) {
      const e = hdx * d;
      const n = hdy * d;
      const h = getDetailedElev(e, n);
      const isLand = h > LAKE_ELEV + 1.25;

      if (isLand) {
        const hApp = h - (d * d) * 7.848e-8;
        const el = Math.atan2(hApp - CAM_ALT, d);
        const rowF = projectElevToRow(el, cosAngX);
        const rowI = Math.ceil(rowF);

        if (!foundShore) {
          foundShore = true;
          const waterEl = Math.atan2(LAKE_ELEV - (d * d) * 7.848e-8 - CAM_ALT, d);
          sRow = clamp(Math.round(projectElevToRow(waterEl, cosAngX)), 0, H - 1);
          sDist = d;
          minRow = Math.min(minRow, sRow);
        }

        if (rowF < silRowF) silRowF = rowF;

        if (rowI < minRow) {
          const topY = Math.max(0, rowI);
          const botY = Math.min(H, minRow);
          for (let py = topY; py < botY; py++) {
            const targetEl = CAM_PITCH + Math.atan((H * 0.5 - py) * cosAngX / FOCAL);
            let lo = prevD, hi = d;
            for (let it = 0; it < 5; it++) {
              const mid = 0.5 * (lo + hi);
              const mh = getDetailedElev(hdx * mid, hdy * mid) - (mid * mid) * 7.848e-8;
              const mel = Math.atan2(mh - CAM_ALT, mid);
              if (mel >= targetEl) hi = mid;
              else lo = mid;
            }
            const hitD = 0.5 * (lo + hi);
            const he = hdx * hitD;
            const hn = hdy * hitD;
            const hz = getDetailedElev(he, hn);

            const rsy = (H * 0.5 - py) / FOCAL;
            let vdx = FWD_X + RIGHT_X * sx + UP_X * rsy;
            let vdy = FWD_Y + RIGHT_Y * sx + UP_Y * rsy;
            let vdz = FWD_Z + RIGHT_Z * sx + UP_Z * rsy;
            const il = 1.0 / Math.hypot(vdx, vdy, vdz);
            vdx *= il; vdy *= il; vdz *= il;

            const colRGB = shadeTerrain(he, hn, hz, hitD, vdx, vdy, vdz);
            const off = (py * W + col) * 3;
            hdr[off]     = colRGB[0];
            hdr[off + 1] = colRGB[1];
            hdr[off + 2] = colRGB[2];
            if (py === topY) silRGB = colRGB;
          }
          minRow = topY;
        }
      }

      prevD = d;
      d += Math.max(9.0, d * 0.0022);
    }

    if (silRGB && silRowF > 0 && silRowF < minRow) {
      const aaY = Math.floor(silRowF);
      const cov = clamp(1.0 - (silRowF - aaY), 0, 1);
      if (aaY >= 0 && aaY < H) {
        const off = (aaY * W + col) * 3;
        hdr[off]     = lerp(hdr[off],     silRGB[0], cov);
        hdr[off + 1] = lerp(hdr[off + 1], silRGB[1], cov);
        hdr[off + 2] = lerp(hdr[off + 2], silRGB[2], cov);
      }
    }

    shoreRow[col] = sRow;
    shoreDist[col] = sDist;
  }

  const reflSrc = new Float32Array(hdr);

  // ---------------------------------------------------------------------------
  // 9. Physically-Based Lake Kawaguchi Water + Craggy Volcanic Basalt Banks & Stones
  // ---------------------------------------------------------------------------
  function bankHeightBase(u, v) {
    const lu = (u + 6.4) / 4.35;
    const lv = (v - 12.6) / 7.3;
    const leftWarp = (fbm2(u * 0.34 + 2.1, v * 0.34 + 4.3, 2) - 0.5) * 0.42;
    const leftLobe = 1.0 - Math.hypot(lu, lv) + leftWarp * 0.34;

    const ru = (u - 6.2) / 3.35;
    const rv = (v - 11.4) / 5.3;
    const rightWarp = (fbm2(u * 0.38 + 7.4, v * 0.38 + 1.8, 2) - 0.5) * 0.38;
    const rightLobe = 1.0 - Math.hypot(ru, rv) + rightWarp * 0.32;

    const lobe = Math.max(leftLobe, rightLobe * 0.85);
    const micro = (fbm2(u * 1.15 + 1.7, v * 1.15 + 6.3, 2) - 0.5) * 0.12;
    if (lobe > 0) return lobe * 0.88 + micro;
    return Math.max(-1.6, lobe * 0.88 + micro * 0.28);
  }

  function bankHeight(u, v) {
    let h = bankHeightBase(u, v);
    if (h > -0.25) {
      // Crisp multi-scale Fuji volcanic cobble/pebble shoreline texture (NOT smooth clay!)
      const cobble1 = pebbleNoise(u * 3.8 + 1.2, v * 3.8 + 2.9);
      const cobble2 = pebbleNoise(u * 9.5 + 4.7, v * 9.5 + 1.1);
      const shW = smoothstep(0.65, 0.0, Math.abs(h - 0.08));
      h += (cobble1 * 0.055 + cobble2 * 0.024) * (0.45 + 0.55 * shW);
    }
    return h;
  }

  const leftStones = [];
  const rightStones = [];
  function addStone(u, v, rx, ry, rz, rot, mossAmt, tint, seedId) {
    const st = {
      u, v, rx, ry, rz,
      maxR: Math.max(rx, ry) * 1.25,
      cosR: Math.cos(rot), sinR: Math.sin(rot),
      mossAmt, tint, seedId,
      baseZ: Math.max(-0.16, bankHeightBase(u, v) - rz * 0.32)
    };
    if (u < 0) leftStones.push(st);
    else rightStones.push(st);
  }

  // Craggy, taller, angular-faceted Fuji volcanic basalt boulders (higher rz/rx -> real boulders, NOT pancakes!)
  addStone(-4.85, 14.5, 0.78, 0.64, 0.62, 0.25, 0.65, 0.88, 1);
  addStone(-3.85, 15.8, 0.66, 0.52, 0.52, -0.32, 0.52, 0.82, 2);
  addStone(-3.12, 14.2, 0.56, 0.44, 0.42, 0.58, 0.35, 0.92, 3);
  addStone(-5.30, 17.2, 0.74, 0.58, 0.56, 0.14, 0.58, 0.85, 4);
  addStone(-4.20, 18.2, 0.50, 0.38, 0.36, -0.22, 0.32, 0.84, 5);
  addStone(-2.55, 12.6, 0.48, 0.36, 0.34, 0.40, 0.28, 0.86, 6);
  // Half-submerged wet basalt shoreline stones on left (catching warm ESE first-light rim!)
  addStone(-2.35, 14.8, 0.56, 0.42, 0.42, 0.45, 0.28, 0.86, 7);
  addStone(-3.18, 17.6, 0.52, 0.38, 0.34, -0.48, 0.20, 0.84, 8);
  addStone(-1.90, 13.0, 0.46, 0.34, 0.30, 0.22, 0.16, 0.84, 9);
  addStone(-3.88, 19.2, 0.44, 0.34, 0.26, 0.65, 0.10, 0.82, 10);
  addStone(-2.12, 11.4, 0.40, 0.30, 0.26, -0.30, 0.14, 0.84, 11);
  // Mossy rock right beside maple trunk root base to anchor the tree naturally
  addStone(-4.00, 13.3, 0.50, 0.38, 0.36, 0.32, 0.55, 0.86, 12);

  // Right rocky cobble spit boulders (craggy volcanic lava rocks!)
  addStone(4.65, 12.8, 0.70, 0.54, 0.52, -0.28, 0.48, 0.85, 21);
  addStone(3.85, 12.0, 0.54, 0.42, 0.38, 0.35, 0.30, 0.80, 22);
  addStone(3.18, 11.4, 0.40, 0.30, 0.26, -0.45, 0.14, 0.78, 23);
  addStone(4.35, 14.4, 0.56, 0.42, 0.36, 0.18, 0.26, 0.88, 24);
  addStone(3.55, 13.7, 0.38, 0.30, 0.25, 0.52, 0.10, 0.78, 25);
  addStone(5.45, 14.0, 0.66, 0.50, 0.46, -0.15, 0.42, 0.90, 26);
  addStone(2.80, 10.6, 0.34, 0.26, 0.20, 0.60, 0.06, 0.76, 27);
  addStone(3.92, 15.4, 0.36, 0.28, 0.22, -0.38, 0.08, 0.80, 28);

  // Scatter 90 natural dark volcanic cobbles & rocks along both banks
  for (let i = 0; i < 90; i++) {
    const onLeft = rng() < 0.58;
    const v = 9.0 + rng() * 11.2;
    const u = onLeft ? (-6.6 + rng() * 4.8) : (2.6 + rng() * 4.4);
    const bh = bankHeightBase(u, v);
    if (bh > -0.20 && bh < 0.70) {
      const s = 0.11 + Math.pow(rng(), 1.9) * 0.32;
      addStone(u, v, s * (1.0 + rng() * 0.38), s * (0.76 + rng() * 0.30), s * (0.62 + rng() * 0.34),
        rng() * Math.PI, bh > 0.14 ? rng() * 0.35 : 0.0, 0.72 + rng() * 0.32, 40 + i);
    }
  }

  function evalBankAndStones(u, v) {
    let h = bankHeight(u, v);
    let isStone = 0, moss = 0, tint = 1.0;
    const list = u < -1.2 ? leftStones : (u > 2.0 ? rightStones : null);
    if (list && v > 8.2 && v < 21.0) {
      for (let i = 0; i < list.length; i++) {
        const st = list[i];
        const du = u - st.u;
        if (Math.abs(du) > st.maxR) continue;
        const dv = v - st.v;
        if (Math.abs(dv) > st.maxR) continue;
        const lu = (du * st.cosR + dv * st.sinR) / st.rx;
        const lv = (-du * st.sinR + dv * st.cosR) / st.ry;
        const r2 = lu * lu + lv * lv;
        if (r2 < 1.0) {
          // Angular-faceted volcanic basalt dome (ridge-faceted profile, NOT smooth clay dome!)
          const domeNorm = Math.pow(1.0 - r2, 0.42);
          const angFacet = ridgeFbm(u * 3.8 + st.seedId * 2.1, v * 3.8 + st.seedId * 1.3, 2);
          const fineCrag = vnoise(u * 14.0 + st.seedId, v * 14.0);
          const facet = 0.76 + 0.36 * angFacet + 0.12 * (fineCrag - 0.5);
          const sh = st.baseZ + domeNorm * st.rz * facet;
          if (sh > h) {
            h = sh;
            isStone = 1;
            moss = st.mossAmt * smoothstep(0.28, 0.75, domeNorm);
            tint = st.tint;
          }
        }
      }
    }
    return { h, isStone, moss, tint };
  }

  // Organic silky calm-morning Lake Kawaguchi ripple spectrum
  const waveSeed = rng() * 100;
  const WAVES = [
    { kx:  0.22, ky: 0.62, w: 0.25, ph: rng() * 6.28 },
    { kx: -0.35, ky: 0.88, w: 0.22, ph: rng() * 6.28 },
    { kx:  0.52, ky: 1.32, w: 0.17, ph: rng() * 6.28 },
    { kx: -0.74, ky: 1.85, w: 0.13, ph: rng() * 6.28 },
    { kx:  1.05, ky: 2.75, w: 0.10, ph: rng() * 6.28 },
    { kx: -1.38, ky: 3.80, w: 0.08, ph: rng() * 6.28 },
    { kx:  0.68, ky: 5.10, w: 0.05, ph: rng() * 6.28 }
  ];

  function waterWaveNormal(e, n, dist) {
    // Organic calm glassy slicks (nagi) meandering through gentle wind cat's-paws
    const windPatch = smoothstep(0.36, 0.80, fbm2(e * 0.0020 + waveSeed, n * 0.0052 + waveSeed * 0.6, 3));
    const amp = 0.0012 + 0.0074 * windPatch;

    const farCalm = smoothstep(2200, 140, dist) * 0.65 + 0.35;
    let gx = 0, gy = 0;

    const warp = (fbm2(e * 0.036 + 1.3, n * 0.058 + 4.7, 2) - 0.5) * 3.4;

    for (let i = 0; i < WAVES.length; i++) {
      const wv = WAVES[i];
      const kLen = Math.hypot(wv.kx, wv.ky);
      const atten = 1.0 / (1.0 + dist * kLen * 0.0032);
      if (atten < 0.03) continue;
      const arg = e * wv.kx + n * wv.ky + warp * (0.45 + i * 0.14) + wv.ph;
      const d = Math.cos(arg) * wv.w * amp * farCalm * atten;
      gx += wv.kx * d;
      gy += wv.ky * d;
    }

    // Subtle silky foreground capillary sheen (< 120m) so calm foreground water still feels liquid
    if (dist < 120) {
      const aFine = (0.0015 + 0.0038 * windPatch) * smoothstep(120, 8, dist);
      const eps = 0.09;
      const f0 = vnoise(e * 0.72 + 2.3, n * 1.9 + 4.1);
      const fx = vnoise((e + eps) * 0.72 + 2.3, n * 1.9 + 4.1);
      const fy = vnoise(e * 0.72 + 2.3, (n + eps) * 1.9 + 4.1);
      gx += ((fx - f0) / eps) * aFine;
      gy += ((fy - f0) / eps) * aFine;
    }

    const invL = 1.0 / Math.hypot(gx, gy, 1.0);
    return [-gx * invL, -gy * invL, invL];
  }

  function sampleRefl(fx, fy) {
    const x0 = clamp(Math.floor(fx), 0, W - 2);
    const y0 = clamp(Math.floor(fy), 0, H - 2);
    const tx = clamp(fx - x0, 0, 1);
    const ty = clamp(fy - y0, 0, 1);
    const i00 = (y0 * W + x0) * 3;
    const i10 = i00 + 3;
    const i01 = i00 + W * 3;
    const i11 = i01 + 3;
    const w00 = (1 - tx) * (1 - ty);
    const w10 = tx * (1 - ty);
    const w01 = (1 - tx) * ty;
    const w11 = tx * ty;
    return [
      reflSrc[i00] * w00 + reflSrc[i10] * w10 + reflSrc[i01] * w01 + reflSrc[i11] * w11,
      reflSrc[i00 + 1] * w00 + reflSrc[i10 + 1] * w10 + reflSrc[i01 + 1] * w01 + reflSrc[i11 + 1] * w11,
      reflSrc[i00 + 2] * w00 + reflSrc[i10 + 2] * w10 + reflSrc[i01 + 2] * w01 + reflSrc[i11 + 2] * w11
    ];
  }

  const fgMask = new Uint8Array(W * H);
  const sunU = SUN_X * RIGHT_X + SUN_Y * RIGHT_Y;
  const sunV = SUN_X * F2_X + SUN_Y * F2_Y;

  for (let col = 0; col < W; col++) {
    const sRow = shoreRow[col];
    const sx = (col - W * 0.5) / FOCAL;

    for (let y = sRow; y < H; y++) {
      const sy = (H * 0.5 - y) / FOCAL;
      let vdx = FWD_X + RIGHT_X * sx + UP_X * sy;
      let vdy = FWD_Y + RIGHT_Y * sx + UP_Y * sy;
      let vdz = FWD_Z + RIGHT_Z * sx + UP_Z * sy;
      const il = 1.0 / Math.hypot(vdx, vdy, vdz);
      vdx *= il; vdy *= il; vdz *= il;
      if (vdz >= -1e-5) continue;

      const tWater = (LAKE_ELEV - CAM_ALT) / vdz;
      if (tWater <= 0) continue;

      const we = vdx * tWater;
      const wn = vdy * tWater;
      const u = we * RIGHT_X + wn * RIGHT_Y;
      const v = we * F2_X + wn * F2_Y;

      let hitBank = false;
      let bankU = u, bankV = v, bankH = -1.0;
      let bankMat = null;

      // Fast early-out: only march 3D bank/boulders near actual shoreline regions!
      const nearBank = (v < 23.0 && v > 6.0 && (u < -1.0 || u > 1.8));
      if (nearBank && bankHeightBase(u, v) > -0.58) {
        const tStart = Math.max(5.0, tWater - 4.4);
        const steps = 14;
        const dt = (tWater - tStart) / steps;
        let tCur = tStart;
        let prevDiff = 10.0;
        for (let s = 0; s <= steps; s++) {
          const pe = vdx * tCur;
          const pn = vdy * tCur;
          const pz = CAM_ALT + vdz * tCur - LAKE_ELEV;
          const pu = pe * RIGHT_X + pn * RIGHT_Y;
          const pv = pe * F2_X + pn * F2_Y;
          const evalB = evalBankAndStones(pu, pv);
          const diff = pz - evalB.h;
          if (diff <= 0 && evalB.h > 0.002) {
            const frac = prevDiff / (prevDiff - diff + 1e-6);
            const tHit = tCur - dt * (1 - clamp(frac, 0, 1));
            const he = vdx * tHit;
            const hn = vdy * tHit;
            bankU = he * RIGHT_X + hn * RIGHT_Y;
            bankV = he * F2_X + hn * F2_Y;
            bankMat = evalBankAndStones(bankU, bankV);
            bankH = bankMat.h;
            hitBank = true;
            break;
          }
          prevDiff = diff;
          tCur += dt;
        }
      }

      const off = (y * W + col) * 3;

      if (hitBank && bankH > 0.002) {
        fgMask[y * W + col] = 1;
        const eps = 0.025;
        const dhu = (evalBankAndStones(bankU + eps, bankV).h - evalBankAndStones(bankU - eps, bankV).h) / (2 * eps);
        const dhv = (evalBankAndStones(bankU, bankV + eps).h - evalBankAndStones(bankU, bankV - eps).h) / (2 * eps);
        let nx = -(dhu * RIGHT_X + dhv * F2_X);
        let ny = -(dhu * RIGHT_Y + dhv * F2_Y);
        let nz = 1.0;
        const nl = 1.0 / Math.hypot(nx, ny, nz);
        nx *= nl; ny *= nl; nz *= nl;

        // Crisp volcanic basalt grain + pebble variation
        const grain = fbm2(bankU * 18.0, bankV * 18.0, 3);
        const cob = pebbleNoise(bankU * 3.8 + 1.2, bankV * 3.8 + 2.9);
        const macro = fbm2(bankU * 2.1 + 5.1, bankV * 2.1 + 2.3, 2);

        let ar, ag, ab;
        if (bankMat.isStone) {
          // Authentic dark Fuji volcanic basalt/andesite rock (charcoal-slate, cool grey & iron hints)
          const t = bankMat.tint * (0.65 + 0.55 * grain);
          ar = 0.072 * t;
          ag = 0.070 * t;
          ab = 0.072 * t;
          // Subtle pale lichen specks & velvety green-olive moss on dry boulder crowns
          if (bankMat.moss > 0.05 && bankH > 0.16) {
            const mW = clamp(bankMat.moss * smoothstep(0.30, 0.72, grain + 0.14), 0, 0.80);
            ar = lerp(ar, 0.054, mW);
            ag = lerp(ag, 0.088, mW);
            ab = lerp(ab, 0.028, mW);
          }
        } else {
          // Dark volcanic basaltic cobble/gravel shoreline transitioning to mossy autumn earth & fallen leaf litter!
          const dryT = smoothstep(0.10, 0.36, bankH);
          const cobShade = 0.58 + 0.72 * cob;
          const wetR = 0.046 * cobShade, wetG = 0.045 * cobShade, wetB = 0.046 * cobShade;

          // Rich dark volcanic earth + mossy patches + warm autumn grass/leaf litter on upper bank
          const mossPatch = smoothstep(0.42, 0.74, macro);
          let dryR = lerp(0.078, 0.058, mossPatch);
          let dryG = lerp(0.072, 0.082, mossPatch);
          let dryB = lerp(0.058, 0.036, mossPatch);
          if (bankU < 0) {
            const leafLitter = smoothstep(0.56, 0.82, fbm2(bankU * 3.4, bankV * 3.4, 2)) * 0.42;
            dryR = lerp(dryR, 0.165, leafLitter);
            dryG = lerp(dryG, 0.052, leafLitter);
            dryB = lerp(dryB, 0.028, leafLitter);
          }
          ar = lerp(wetR, dryR * (0.72 + 0.52 * grain), dryT);
          ag = lerp(wetG, dryG * (0.72 + 0.52 * grain), dryT);
          ab = lerp(wetB, dryB * (0.72 + 0.52 * grain), dryT);
        }

        const wetness = smoothstep(0.16, 0.015, bankH);
        const wetDark = lerp(1.0, 0.42, wetness);
        ar *= wetDark; ag *= wetDark; ab *= wetDark;

        // Local boulder self-shadowing toward ESE sun
        let fgShadow = 1.0;
        for (let st = 0.12; st < 2.2; st += 0.22) {
          const sh = evalBankAndStones(bankU + sunU * st, bankV + sunV * st).h;
          const rz = bankH + SUN_Z * st;
          if (sh > rz + 0.015) { fgShadow = 0.0; break; }
          fgShadow = Math.min(fgShadow, clamp((rz - sh) * 7.0 / st, 0, 1));
        }

        // Dappled sunlight filtering through the overhanging left Japanese maple
        if (bankU < -1.8) {
          const dapple = smoothstep(0.32, 0.72, fbm2(bankU * 0.95 + 2.1, bankV * 0.95 + 4.3, 2));
          fgShadow *= lerp(0.34, 0.95, dapple);
        }

        const ndotl = Math.max(0, nx * SUN_X + ny * SUN_Y + nz * SUN_Z);
        const skyVis = 0.48 + 0.52 * nz;
        const baseAo = bankMat.isStone ? smoothstep(0.0, 0.14, bankH - bankHeightBase(bankU, bankV) + 0.08) * 0.45 + 0.55 : 1.0;

        let r = ar * (SUN_COL_R * ndotl * fgShadow + SKY_AMB_R * skyVis * baseAo + HORIZ_AMB_R * 0.25 * baseAo);
        let g = ag * (SUN_COL_G * ndotl * fgShadow + SKY_AMB_G * skyVis * baseAo + HORIZ_AMB_G * 0.25 * baseAo);
        let b = ab * (SUN_COL_B * ndotl * fgShadow + SKY_AMB_B * skyVis * baseAo + HORIZ_AMB_B * 0.25 * baseAo);

        if (wetness > 0.05) {
          const hx = SUN_X - vdx, hy = SUN_Y - vdy, hz = SUN_Z - vdz;
          const hl = 1.0 / Math.hypot(hx, hy, hz);
          const ndoth = Math.max(0, (nx * hx + ny * hy + nz * hz) * hl);
          const wetSpec = Math.pow(ndoth, 56.0) * 0.78 * wetness * fgShadow;
          const skyGloss = Math.pow(Math.max(0, 1.0 - Math.max(0, -(nx * vdx + ny * vdy + nz * vdz))), 3.0) * 0.24 * wetness;
          r += SUN_COL_R * wetSpec + 0.40 * skyGloss;
          g += SUN_COL_G * wetSpec + 0.46 * skyGloss;
          b += SUN_COL_B * wetSpec + 0.64 * skyGloss;
        }

        hdr[off] = r;
        hdr[off + 1] = g;
        hdr[off + 2] = b;
        continue;
      }

      // ---- LAKE KAWAGUCHI WATER PIXEL ----
      const wNorm = waterWaveNormal(we, wn, tWater);
      let wnx = wNorm[0], wny = wNorm[1], wnz = wNorm[2];

      let nearShoreDepth = 1.6;
      if (v < 25.0 && v > 5.0) {
        const bedH = bankHeightBase(u, v);
        if (bedH > -1.55) {
          nearShoreDepth = clamp(-evalBankAndStones(u, v).h, 0.0, 1.6);
          // Delicate thin capillary meniscus clinging right to the wet waterline (NO concentric bullseyes!)
          if (nearShoreDepth < 0.035) {
            const men = smoothstep(0.035, 0.0, nearShoreDepth) * 0.045;
            wnx += men * 0.35;
            wny += men * 0.85;
            const wl = 1.0 / Math.hypot(wnx, wny, wnz);
            wnx *= wl; wny *= wl; wnz *= wl;
          }
        }
      }

      const vdotn = vdx * wnx + vdy * wny + vdz * wnz;
      let rx = vdx - 2.0 * vdotn * wnx;
      let ry = vdy - 2.0 * vdotn * wny;
      let rz = vdz - 2.0 * vdotn * wnz;
      if (rz < 0.001) rz = 0.001;

      const rFwd = rx * FWD_X + ry * FWD_Y + rz * FWD_Z;
      const rRight = rx * RIGHT_X + ry * RIGHT_Y + rz * RIGHT_Z;
      const rUp = rx * UP_X + ry * UP_Y + rz * UP_Z;

      let reflR, reflG, reflB;
      if (rFwd > 0.05) {
        const px = W * 0.5 + (rRight / rFwd) * FOCAL;
        let py = H * 0.5 - (rUp / rFwd) * FOCAL;
        const colIdx = clamp(Math.round(px), 0, W - 1);
        const maxReflY = shoreRow[colIdx] - 1.5;
        if (py > maxReflY) py = maxReflY;
        const samp = sampleRefl(px, py);
        reflR = samp[0];
        reflG = samp[1];
        reflB = samp[2];
      } else {
        evalSky(rx, ry, rz, tmpSky, 0);
        reflR = tmpSky[0]; reflG = tmpSky[1]; reflB = tmpSky[2];
      }

      const shoreDark = smoothstep(0, 6, y - sRow);
      reflR *= lerp(0.56, 0.89, shoreDark);
      reflG *= lerp(0.58, 0.91, shoreDark);
      reflB *= lerp(0.64, 0.94, shoreDark);

      const cosTheta = clamp(-vdotn, 0, 1);
      const fresnel = clamp(0.04 + 0.96 * Math.pow(1.0 - cosTheta, 4.3), 0, 0.96);

      // Deep cold volcanic lake water + crystal-clear shallow refracted volcanic cobbles near shores
      let bodyR = 0.010, bodyG = 0.025, bodyB = 0.046;
      if (nearShoreDepth < 1.25) {
        const bedCob = pebbleNoise(u * 4.2 + 1.2, v * 4.2 + 2.9);
        const bedR = 0.056 * (0.62 + 0.76 * bedCob);
        const bedG = 0.054 * (0.62 + 0.76 * bedCob);
        const bedB = 0.048 * (0.62 + 0.76 * bedCob);
        const fade = smoothstep(1.25, 0.0, nearShoreDepth);
        const absR = Math.exp(-nearShoreDepth * 2.5) * fade;
        const absG = Math.exp(-nearShoreDepth * 1.45) * fade;
        const absB = Math.exp(-nearShoreDepth * 1.15) * fade;
        const bedLit = 0.44 + 0.34 * smoothstep(-3.0, 1.0, u);
        bodyR = lerp(bodyR, bedR * bedLit, absR);
        bodyG = lerp(bodyG, bedG * bedLit, absG);
        bodyB = lerp(bodyB, bedB * bedLit, absB);
      }

      let r = lerp(bodyR, reflR, fresnel);
      let g = lerp(bodyG, reflG, fresnel);
      let b = lerp(bodyB, reflB, fresnel);

      const hx = SUN_X - vdx, hy = SUN_Y - vdy, hz = SUN_Z - vdz;
      const hl = 1.0 / Math.hypot(hx, hy, hz);
      const ndoth = Math.max(0, (wnx * hx + wny * hy + wnz * hz) * hl);
      const glint = Math.pow(ndoth, 220.0) * 1.35 * smoothstep(2200, 120, tWater);
      r += SUN_COL_R * glint;
      g += SUN_COL_G * glint;
      b += SUN_COL_B * glint;

      const atm = applyAtmosphere(r, g, b, tWater, LAKE_ELEV, vdx, vdy, vdz, true);
      hdr[off] = atm[0];
      hdr[off + 1] = atm[1];
      hdr[off + 2] = atm[2];
    }
  }

  // ---------------------------------------------------------------------------
  // 10. Filmic ACES Tonemapping + Subtle Film Dither -> Main Canvas
  // ---------------------------------------------------------------------------
  const canvas = document.getElementById('scene');
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');
  const imgData = ctx.createImageData(W, H);
  const pxData = imgData.data;

  function acesFilm(x) {
    const a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0, 1);
  }

  const EXPOSURE = 1.06;
  for (let i = 0, p = 0; i < W * H; i++, p += 4) {
    const j = i * 3;
    const dither = (((i * 1664525 + 1013904223) >>> 24) / 255 - 0.5) * (1.1 / 255);
    let r = acesFilm(hdr[j] * EXPOSURE);
    let g = acesFilm(hdr[j + 1] * EXPOSURE);
    let b = acesFilm(hdr[j + 2] * EXPOSURE);
    r = Math.pow(r, 1 / 2.2) + dither;
    g = Math.pow(g, 1 / 2.2) + dither;
    b = Math.pow(b, 1 / 2.2) + dither;
    pxData[p]     = clamp(Math.round(r * 255), 0, 255);
    pxData[p + 1] = clamp(Math.round(g * 255), 0, 255);
    pxData[p + 2] = clamp(Math.round(b * 255), 0, 255);
    pxData[p + 3] = 255;
  }
  ctx.putImageData(imgData, 0, 0);

  // ---------------------------------------------------------------------------
  // 11. Botanically-Realistic Foreground Trees & Grounded Shoreline Reeds
  // ---------------------------------------------------------------------------
  function projectLocalBank(u, v, h) {
    const pe = u * RIGHT_X + v * F2_X;
    const pn = u * RIGHT_Y + v * F2_Y;
    const pz = LAKE_ELEV + h - CAM_ALT;
    const cFwd = pe * FWD_X + pn * FWD_Y + pz * FWD_Z;
    const cRight = pe * RIGHT_X + pn * RIGHT_Y + pz * RIGHT_Z;
    const cUp = pe * UP_X + pn * UP_Y + pz * UP_Z;
    return [W * 0.5 + (cRight / cFwd) * FOCAL, H * 0.5 - (cUp / cFwd) * FOCAL, cFwd];
  }

  function drawMapleLeaf(c, x, y, size, angle, fillStyle, strokeStyle) {
    c.save();
    c.translate(x, y);
    c.rotate(angle);
    c.fillStyle = fillStyle;
    c.beginPath();
    c.moveTo(0, 0);
    const lobes = [
      { a: -1.68, l: 0.48, w: 0.14 },
      { a: -0.82, l: 0.85, w: 0.18 },
      { a:  0.00, l: 1.00, w: 0.20 },
      { a:  0.82, l: 0.85, w: 0.18 },
      { a:  1.68, l: 0.48, w: 0.14 }
    ];
    for (let i = 0; i < lobes.length; i++) {
      const lb = lobes[i];
      const ca = Math.cos(lb.a - Math.PI * 0.5);
      const sa = Math.sin(lb.a - Math.PI * 0.5);
      const px = -sa, py = ca;
      const tipX = ca * size * lb.l;
      const tipY = sa * size * lb.l;
      const midX = ca * size * lb.l * 0.45;
      const midY = sa * size * lb.l * 0.45;
      const hw = size * lb.w;
      c.quadraticCurveTo(midX - px * hw, midY - py * hw, tipX, tipY);
      c.quadraticCurveTo(midX + px * hw, midY + py * hw, ca * size * 0.20, sa * size * 0.20);
    }
    c.closePath();
    c.fill();
    if (strokeStyle) {
      c.strokeStyle = strokeStyle;
      c.lineWidth = Math.max(0.45, size * 0.04);
      c.stroke();
    }
    c.restore();
  }

  // True cylindrical-shaded smooth organic branch (perpendicular light-to-shadow cross-section,
  // silky Chaikin curves, organic bark texture, NEVER flat chopped ends!)
  function drawSmoothBranch(c, pts, wStart, wEnd, barkDark, barkMid, barkLit, flareBase) {
    if (pts.length < 2) return;
    let sp = pts;
    for (let pass = 0; pass < 3; pass++) {
      const next = [sp[0]];
      for (let i = 0; i < sp.length - 1; i++) {
        const p0 = sp[i], p1 = sp[i + 1];
        next.push([lerp(p0[0], p1[0], 0.25), lerp(p0[1], p1[1], 0.25)]);
        next.push([lerp(p0[0], p1[0], 0.75), lerp(p0[1], p1[1], 0.75)]);
      }
      next.push(sp[sp.length - 1]);
      sp = next;
    }

    const leftPts = [];
    const rightPts = [];
    for (let i = 0; i < sp.length; i++) {
      const t = i / (sp.length - 1);
      const flare = flareBase ? (1.0 + 0.30 * Math.exp(-t * 8.5)) : 1.0;
      const r = lerp(wStart, wEnd, Math.pow(t, 0.85)) * 0.5 * flare;
      const pPrev = sp[Math.max(0, i - 1)];
      const pNext = sp[Math.min(sp.length - 1, i + 1)];
      let tx = pNext[0] - pPrev[0];
      let ty = pNext[1] - pPrev[1];
      const tl = Math.hypot(tx, ty) || 1;
      tx /= tl; ty /= tl;
      const nx = -ty, ny = tx;
      leftPts.push([sp[i][0] + nx * r, sp[i][1] + ny * r]);
      rightPts.push([sp[i][0] - nx * r, sp[i][1] - ny * r]);
    }

    c.save();
    // Base dark shadowed bark body
    c.beginPath();
    c.moveTo(leftPts[0][0], leftPts[0][1]);
    for (let i = 1; i < leftPts.length; i++) c.lineTo(leftPts[i][0], leftPts[i][1]);
    for (let i = rightPts.length - 1; i >= 0; i--) c.lineTo(rightPts[i][0], rightPts[i][1]);
    c.closePath();
    c.fillStyle = barkDark;
    c.fill();
    c.clip();

    // True cylindrical cross-section lighting: shift strokes toward the ESE sun vector (-0.82, -0.57) in screen space!
    // Mid-tone warm bark offset slightly sunward (left & up)
    c.lineCap = 'round';
    c.lineJoin = 'round';
    c.strokeStyle = barkMid;
    for (let i = 0; i < sp.length - 1; i++) {
      const t = i / (sp.length - 1);
      const r = lerp(wStart, wEnd, Math.pow(t, 0.85)) * 0.5;
      if (r < 0.7) continue;
      c.lineWidth = r * 1.15;
      c.beginPath();
      c.moveTo(sp[i][0] - r * 0.35, sp[i][1] - r * 0.25);
      c.lineTo(sp[i + 1][0] - r * 0.35, sp[i + 1][1] - r * 0.25);
      c.stroke();
    }

    // Crisp warm golden ESE sunlit rim on the sunward edge of every trunk, limb & twig
    c.strokeStyle = barkLit;
    c.globalAlpha = 0.72;
    for (let i = 0; i < sp.length - 1; i++) {
      const t = i / (sp.length - 1);
      const r = lerp(wStart, wEnd, Math.pow(t, 0.85)) * 0.5;
      if (r < 0.9) continue;
      c.lineWidth = Math.max(0.9, r * 0.42);
      c.beginPath();
      c.moveTo(sp[i][0] - r * 0.72, sp[i][1] - r * 0.42);
      c.lineTo(sp[i + 1][0] - r * 0.72, sp[i + 1][1] - r * 0.42);
      c.stroke();
    }

    // Organic longitudinal bark fissures on thicker trunks & primary limbs
    if (wStart > 12) {
      c.globalAlpha = 0.32;
      c.strokeStyle = '#0d0b0e';
      c.lineWidth = 1.1;
      const grooves = wStart > 28 ? 6 : 3;
      for (let f = 0; f < grooves; f++) {
        const offFrac = (f / (grooves - 1) - 0.5) * 0.75;
        c.beginPath();
        for (let i = 0; i < sp.length; i++) {
          const t = i / (sp.length - 1);
          const r = lerp(wStart, wEnd, Math.pow(t, 0.85)) * 0.5;
          const wob = Math.sin(i * 0.48 + f * 2.3) * 1.6;
          const fx = sp[i][0] + offFrac * r + wob;
          const fy = sp[i][1];
          if (i === 0) c.moveTo(fx, fy);
          else c.lineTo(fx, fy);
        }
        c.stroke();
      }
    }
    c.restore();
  }

  const treeCanvas = document.createElement('canvas');
  treeCanvas.width = W;
  treeCanvas.height = H;
  const tctx = treeCanvas.getContext('2d');

  // Root positions projected directly from 3D left rocky bank!
  const pineRootU = -6.05, pineRootV = 15.8;
  const pineRootPos = projectLocalBank(pineRootU, pineRootV, Math.max(0.22, bankHeightBase(pineRootU, pineRootV)));

  const mapleRootU = -4.25, mapleRootV = 13.6;
  const mapleRootPos = projectLocalBank(mapleRootU, mapleRootV, Math.max(0.28, bankHeightBase(mapleRootU, mapleRootV)));

  // --- Secondary Tree: Weathered Lakeside Japanese Red Pine (Akamatsu) on Far-Left Bank ---
  function drawJapanesePine(c) {
    const rx = pineRootPos[0];
    const ry = pineRootPos[1];
    // Ground contact ambient occlusion shadow beneath pine base
    c.fillStyle = 'rgba(12, 14, 18, 0.45)';
    c.beginPath();
    c.ellipse(rx + 6, ry + 8, 28, 8, 0, 0, Math.PI * 2);
    c.fill();

    // Sinuous weathered pine trunk leaning gently out along the far-left rocky bend
    const trunk = [
      [rx - 6, ry + 10],
      [rx + 2, ry - 52],
      [rx + 12, ry - 122],
      [rx + 4, ry - 195],
      [rx - 14, ry - 268],
      [rx - 26, ry - 338],
      [rx - 14, ry - 404]
    ];
    drawSmoothBranch(c, trunk, 28, 4.5, '#251a18', '#523428', '#b0724f', true);

    // Sweeping curved pine boughs tapering cleanly to fine tips inside the needle cushions
    const boughs = [
      { pts: [[rx + 6, ry - 196], [rx + 46, ry - 204], [rx + 92, ry - 220], [rx + 128, ry - 216]], w0: 8.5, w1: 1.2 },
      { pts: [[rx - 10, ry - 264], [rx + 32, ry - 276], [rx + 78, ry - 290], [rx + 114, ry - 284]], w0: 7.5, w1: 1.2 },
      { pts: [[rx - 14, ry - 266], [rx - 54, ry - 274], [rx - 96, ry - 288]], w0: 7.0, w1: 1.2 },
      { pts: [[rx - 24, ry - 334], [rx + 18, ry - 348], [rx + 64, ry - 358]], w0: 6.5, w1: 1.0 },
      { pts: [[rx - 24, ry - 334], [rx - 64, ry - 346], [rx - 102, ry - 356]], w0: 6.0, w1: 1.0 },
      { pts: [[rx - 14, ry - 402], [rx + 22, ry - 418], [rx + 56, ry - 422]], w0: 5.0, w1: 1.0 }
    ];
    for (const b of boughs) {
      drawSmoothBranch(c, b.pts, b.w0, b.w1, '#2b1d19', '#5d392b', '#b87852', true);
    }

    // Lush sculptural layered Japanese pine needle cushions (Akamatsu)
    const pads = [
      { x: rx + 118, y: ry - 220, rx: 52, ry: 17 },
      { x: rx + 68,  y: ry - 216, rx: 46, ry: 15 },
      { x: rx + 104, y: ry - 288, rx: 54, ry: 18 },
      { x: rx + 52,  y: ry - 284, rx: 48, ry: 16 },
      { x: rx - 74,  y: ry - 288, rx: 52, ry: 17 },
      { x: rx + 48,  y: ry - 358, rx: 50, ry: 16 },
      { x: rx - 76,  y: ry - 356, rx: 52, ry: 17 },
      { x: rx + 36,  y: ry - 422, rx: 52, ry: 17 },
      { x: rx - 20,  y: ry - 414, rx: 50, ry: 17 }
    ];

    for (const pad of pads) {
      // Deep shadowed needle mass core for authentic volumetric depth
      c.fillStyle = 'rgba(14, 24, 19, 0.72)';
      c.beginPath();
      c.ellipse(pad.x + 2, pad.y + 4, pad.rx * 0.76, pad.ry * 0.68, 0, 0, Math.PI * 2);
      c.fill();

      const count = Math.round(pad.rx * 6.0);
      for (let i = 0; i < count; i++) {
        const a = rng() * Math.PI * 2;
        const rr = Math.pow(rng(), 0.56);
        const nx = pad.x + Math.cos(a) * pad.rx * rr;
        const ny = pad.y + Math.sin(a) * pad.ry * rr;
        const sunSide = clamp((pad.x - nx) / (pad.rx * 1.4) + (pad.y - ny) / (pad.ry * 1.4) + 0.25, 0, 1);
        const lit = sunSide > 0.48 && rng() < 0.66;
        if (lit) {
          c.strokeStyle = rng() < 0.44 ? 'rgba(104, 114, 56, 0.90)' : 'rgba(62, 82, 48, 0.90)';
        } else {
          c.strokeStyle = rng() < 0.55 ? 'rgba(16, 28, 22, 0.94)' : 'rgba(26, 42, 32, 0.90)';
        }
        c.lineWidth = 1.25;
        const fan = -Math.PI * 0.5 + (rng() - 0.5) * 1.75;
        const len = 7.5 + rng() * 9.0;
        c.beginPath();
        c.moveTo(nx, ny);
        c.lineTo(nx + Math.cos(fan) * len, ny + Math.sin(fan) * len);
        c.stroke();
      }
    }
  }

  // --- Hero Tree: Graceful Layered Autumn Japanese Maple (Iroha-Momiji) ---
  const mapleLeafClusters = [];

  function growMapleBranch(c, x, y, angle, length, width, depth) {
    const segs = Math.max(5, Math.round(length / 22));
    const pts = [[x, y]];
    let cx = x, cy = y, ca = angle;
    const curveSign = rng() < 0.5 ? -1 : 1;
    const curveAmp = depth === 1 ? 0.14 : 0.18;
    for (let i = 1; i <= segs; i++) {
      const t = i / segs;
      const step = length / segs;
      // Graceful calligraphic S-curve characteristic of Japanese maples (iroha-momiji)
      ca += Math.sin(t * Math.PI * 1.45) * curveAmp * curveSign + (rng() - 0.5) * 0.11;
      if (depth >= 1 && Math.cos(ca) > 0.15 && Math.sin(ca) < 0.14) ca += 0.015;
      cx += Math.cos(ca) * step;
      cy += Math.sin(ca) * step;
      pts.push([cx, cy]);
    }

    // Decide cleanly whether this branch spawns children or terminates in a whisper-fine tapered twig!
    const willStop = (depth >= 4 || width < 1.9 || (cx > 495 && cy > 200));
    const endW = willStop ? 0.65 : width * 0.58;
    drawSmoothBranch(c, pts, width, endW, '#221b1d', '#3e3332', '#8e7160', depth <= 2);

    // Always place natural foliage spray on terminal tips & depth>=2 branches so ZERO bare chopped sticks appear!
    if (willStop || depth >= 2) {
      if (cy < 580) {
        const rx = (willStop ? 36 : 30) + rng() * 28;
        const ry = (willStop ? 17 : 14) + rng() * 12;
        mapleLeafClusters.push({ x: cx, y: cy, rx, ry, depth });
        if (pts.length > 2 && (willStop || rng() < 0.68)) {
          const mp = pts[pts.length >> 1];
          if (mp[1] < 570) {
            mapleLeafClusters.push({ x: mp[0], y: mp[1], rx: rx * 0.78, ry: ry * 0.80, depth });
          }
        }
      }
    }

    if (willStop) {
      // Add 2 whisper-fine dark-red terminal maple twiglets radiating gently into the leaf spray
      for (let t = 0; t < 2; t++) {
        const ta = ca + (t === 0 ? -0.38 : 0.38) + (rng() - 0.5) * 0.22;
        const tl = 18 + rng() * 20;
        drawSmoothBranch(c, [[cx, cy], [cx + Math.cos(ta) * tl * 0.55, cy + Math.sin(ta) * tl * 0.55], [cx + Math.cos(ta) * tl, cy + Math.sin(ta) * tl]],
          Math.max(1.2, endW * 1.4), 0.45, '#2a1d1f', '#4a3232', '#8a5d4f', false);
      }
      return;
    }

    const nChildren = depth === 1 ? 3 : 2;
    for (let k = 0; k < nChildren; k++) {
      const idx = Math.min(pts.length - 1, Math.max(1, Math.floor(pts.length * (0.48 + 0.52 * (k / Math.max(1, nChildren - 1))))));
      const sp = pts[idx];
      const spread = (k - (nChildren - 1) * 0.5) * (0.58 - depth * 0.06) + (rng() - 0.5) * 0.18;
      let childAng = ca + spread;
      if (sp[1] > 420 && Math.sin(childAng) > 0.18) childAng -= 0.34;
      growMapleBranch(
        c, sp[0], sp[1],
        childAng,
        length * (0.64 + rng() * 0.15),
        width * (0.55 + rng() * 0.10),
        depth + 1
      );
    }
  }

  function drawHeroJapaneseMaple(c) {
    const mx = mapleRootPos[0];
    const my = mapleRootPos[1];

    // Soft grounded contact shadow beneath trunk base & roots on mossy bank
    c.fillStyle = 'rgba(8, 10, 14, 0.62)';
    c.beginPath();
    c.ellipse(mx + 14, my + 10, 58, 14, 0, 0, Math.PI * 2);
    c.fill();

    // Organic leaning maple trunk rooted naturally into mossy boulders
    const mainTrunk = [
      [mx, my + 14],
      [mx + 8, my - 56],
      [mx + 18, my - 138],
      [mx + 22, my - 224],
      [mx + 16, my - 312],
      [mx + 14, my - 398],
      [mx + 28, my - 484],
      [mx + 50, my - 566],
      [mx + 76, my - 638]
    ];
    drawSmoothBranch(c, mainTrunk, 44, 11, '#201a1c', '#3d3231', '#907260', true);

    // Subtle organic surface roots hugging the bank contour
    drawSmoothBranch(c, [[mx - 4, my - 4], [mx - 22, my + 8], [mx - 46, my + 14]], 15, 3, '#1e1819', '#342b2a', '#70584b', true);
    drawSmoothBranch(c, [[mx + 8, my - 2], [mx + 30, my + 10], [mx + 54, my + 15]], 14, 2.8, '#1e1819', '#342b2a', '#6d5549', true);

    // Graceful spreading Japanese maple primary limbs framing the upper-left vista
    growMapleBranch(c, mx + 14, my - 365, -0.28, 165, 12.5, 1);
    growMapleBranch(c, mx + 16, my - 445, -0.46, 205, 13.5, 1);
    growMapleBranch(c, mx + 36, my - 532, -0.34, 230, 13.0, 1);
    growMapleBranch(c, mx + 74, my - 632, -0.82, 195, 10.5, 1);
    growMapleBranch(c, mx + 72, my - 634, -0.14, 205, 10.0, 1);
    growMapleBranch(c, mx + 18, my - 420, -2.36, 180, 12.0, 1);
    growMapleBranch(c, mx + 16, my - 325, -2.56, 150, 10.0, 1);

    // Delicate upper-left corner bough emerging cleanly from off-frame left
    growMapleBranch(c, 55, 85, 0.12, 195, 8.2, 2);

    // Airy, lace-like photographic November Japanese maple foliage in 3 depth/lighting layers
    for (const cl of mapleLeafClusters) {
      const nLeaves = Math.round(cl.rx * 0.72);
      for (let i = 0; i < nLeaves; i++) {
        const a = rng() * Math.PI * 2;
        const rr = Math.pow(rng(), 0.62);
        const lx = cl.x + Math.cos(a) * cl.rx * rr;
        const ly = cl.y + Math.sin(a) * cl.ry * rr + 3;
        const sz = 7.0 + rng() * 8.0;
        const col = rng() < 0.55 ? 'rgba(50, 12, 17, 0.88)' : 'rgba(74, 16, 19, 0.86)';
        drawMapleLeaf(c, lx, ly, sz, rng() * Math.PI * 2, col, null);
      }
    }

    for (const cl of mapleLeafClusters) {
      const nLeaves = Math.round(cl.rx * 0.82);
      for (let i = 0; i < nLeaves; i++) {
        const a = rng() * Math.PI * 2;
        const rr = Math.pow(rng(), 0.68);
        const lx = cl.x + Math.cos(a) * cl.rx * rr - 2;
        const ly = cl.y + Math.sin(a) * cl.ry * rr - 1;
        const sz = 6.8 + rng() * 8.0;
        const pick = rng();
        const col = pick < 0.46 ? 'rgba(116, 20, 18, 0.88)'
                  : pick < 0.82 ? 'rgba(148, 31, 21, 0.86)'
                  : 'rgba(168, 46, 23, 0.84)';
        drawMapleLeaf(c, lx, ly, sz, rng() * Math.PI * 2, col, 'rgba(38, 9, 9, 0.24)');
      }
    }

    for (const cl of mapleLeafClusters) {
      const nLeaves = Math.round(cl.rx * 0.44);
      for (let i = 0; i < nLeaves; i++) {
        const a = (rng() - 0.5) * Math.PI * 1.35 + Math.PI;
        const rr = (0.35 + rng() * 0.72);
        const lx = cl.x + Math.cos(a) * cl.rx * rr - 5;
        const ly = cl.y + Math.sin(a) * cl.ry * rr - 4;
        const sz = 6.5 + rng() * 7.8;
        const pick = rng();
        const col = pick < 0.46 ? 'rgba(192, 56, 24, 0.88)'
                  : pick < 0.80 ? 'rgba(216, 88, 28, 0.86)'
                  : 'rgba(238, 142, 48, 0.84)';
        drawMapleLeaf(c, lx, ly, sz, rng() * Math.PI * 2, col, 'rgba(255, 210, 130, 0.22)');
      }
    }
  }

  drawJapanesePine(tctx);
  drawHeroJapaneseMaple(tctx);

  // Soft rippled reflection of overhanging maple foliage into calm left water
  {
    const reflCanvas = document.createElement('canvas');
    reflCanvas.width = W;
    reflCanvas.height = H;
    const rctx = reflCanvas.getContext('2d');
    const waterAnchorY = mapleRootPos[1] - 10;
    rctx.save();
    rctx.translate(0, waterAnchorY * 2);
    rctx.scale(1, -0.78);
    rctx.globalAlpha = 0.24;
    rctx.drawImage(treeCanvas, 0, 0);
    rctx.restore();

    const rData = rctx.getImageData(0, 0, W, H).data;
    const mainData = ctx.getImageData(0, 0, W, H);
    const md = mainData.data;
    for (let y = 590; y < H; y++) {
      const rippleDx = Math.round(Math.sin(y * 0.24 + 1.3) * 4.5 + Math.sin(y * 0.61) * 2.2);
      const row = y * W;
      for (let x = 0; x < 680; x++) {
        if (fgMask[row + x] === 1 || y < shoreRow[x] + 4) continue;
        const sx = clamp(x + rippleDx, 0, W - 1);
        const si = (row + sx) * 4;
        const a = (rData[si + 3] / 255) * smoothstep(680, 260, x);
        if (a > 0.004) {
          const di = (row + x) * 4;
          md[di]     = Math.round(lerp(md[di],     rData[si] * 0.64, a));
          md[di + 1] = Math.round(lerp(md[di + 1], rData[si + 1] * 0.64, a));
          md[di + 2] = Math.round(lerp(md[di + 2], rData[si + 2] * 0.72, a));
        }
      }
    }
    ctx.putImageData(mainData, 0, 0);
  }

  ctx.drawImage(treeCanvas, 0, 0);

  // --- Bank-Rooted November Shoreline Reeds & Golden Backlit Susuki Plumes ---
  function drawGroundedReedClump(c, centerU, centerV, count, maxHeightM, leanBias) {
    for (let i = 0; i < count; i++) {
      const ru = centerU + (rng() - 0.5) * 1.45;
      const rv = centerV + (rng() - 0.5) * 1.35;
      const bh = bankHeightBase(ru, rv);
      if (bh < 0.02) continue;

      const base = projectLocalBank(ru, rv, bh);
      const bx = base[0], by = base[1], dist = base[2];
      if (bx < -40 || bx > W + 40 || by < 640 || by > H + 60) continue;

      const pxH = (maxHeightM * (0.42 + rng() * 0.68) / dist) * FOCAL;
      const lean = (leanBias + (rng() - 0.5) * 0.55) * pxH * 0.42;
      const midX = bx + lean * 0.42;
      const midY = by - pxH * 0.56;
      const tipX = bx + lean;
      const tipY = by - pxH;

      const lit = rng() < 0.56;
      const wBase = clamp(2.1 * (11.0 / dist), 0.9, 2.4);
      c.fillStyle = lit ? 'rgba(188, 142, 78, 0.85)' : 'rgba(54, 42, 28, 0.88)';
      c.beginPath();
      c.moveTo(bx - wBase * 0.5, by);
      c.quadraticCurveTo(midX - wBase * 0.25, midY, tipX, tipY);
      c.quadraticCurveTo(midX + wBase * 0.25, midY, bx + wBase * 0.5, by);
      c.closePath();
      c.fill();

      // Natural basal grass/sedge blades fanning gracefully from the root crown (NOT mid-stalk arches!)
      if (rng() < 0.72) {
        const nBlades = 1 + (rng() < 0.45 ? 1 : 0);
        for (let b = 0; b < nBlades; b++) {
          const bH = pxH * (0.30 + rng() * 0.36);
          const side = (rng() - 0.5) * 2.2;
          const bLit = rng() < 0.48;
          c.strokeStyle = bLit ? 'rgba(156, 118, 62, 0.76)' : 'rgba(42, 36, 24, 0.82)';
          c.lineWidth = Math.max(0.75, wBase * 0.62);
          c.beginPath();
          c.moveTo(bx + (rng() - 0.5) * 3, by + 1);
          c.quadraticCurveTo(bx + side * bH * 0.35, by - bH * 0.85, bx + side * bH * 0.82, by - bH * 0.38);
          c.stroke();
        }
      }

      if (rng() < 0.38 && pxH > 55) {
        const plumeLen = pxH * (0.18 + rng() * 0.13);
        const pAng = Math.atan2(tipY - midY, tipX - midX);
        for (let f = 0; f < 16; f++) {
          const t = f / 15;
          const px = tipX - Math.cos(pAng) * plumeLen * t;
          const py = tipY - Math.sin(pAng) * plumeLen * t;
          const spread = (1.0 - t * 0.42) * (6 + rng() * 7);
          const fAng = pAng + (rng() - 0.5) * 1.25;
          c.strokeStyle = rng() < 0.62
            ? 'rgba(248, 224, 174, 0.56)'
            : 'rgba(212, 176, 122, 0.44)';
          c.lineWidth = 0.8;
          c.beginPath();
          c.moveTo(px, py);
          c.lineTo(px + Math.cos(fAng) * spread, py + Math.sin(fAng) * spread);
          c.stroke();
        }
      }
    }
  }

  // Grounded grasses & reeds tucking naturally around trunk base & both rocky banks
  drawGroundedReedClump(ctx, -3.55, 16.4, 36, 1.02, 0.22);
  drawGroundedReedClump(ctx, -4.55, 13.8, 36, 0.82, 0.16);
  drawGroundedReedClump(ctx, -2.85, 12.8, 28, 0.84, 0.28);

  drawGroundedReedClump(ctx, 4.45, 13.6, 38, 1.02, -0.22);
  drawGroundedReedClump(ctx, 3.65, 12.2, 32, 0.90, -0.18);
  drawGroundedReedClump(ctx, 5.25, 12.4, 34, 1.12, -0.28);

  // Fallen autumn maple leaves resting on wet dark volcanic boulders & floating near left shore
  for (let i = 0; i < 34; i++) {
    const lu = -5.8 + rng() * 4.4;
    const lv = 10.6 + rng() * 8.4;
    const bh = evalBankAndStones(lu, lv).h;
    const isFloat = bh <= 0.002;
    const pos = projectLocalBank(lu, lv, Math.max(0.005, bh + 0.012));
    const fx = pos[0], fy = pos[1], dist = pos[2];
    if (fx < 10 || fx > 680 || fy < 740 || fy > H - 15) continue;
    const sz = clamp((0.11 / dist) * FOCAL * (0.75 + rng() * 0.55), 5.0, 12.5);
    const col = rng() < 0.48 ? 'rgba(154, 34, 22, 0.92)'
              : rng() < 0.82 ? 'rgba(196, 70, 26, 0.90)'
              : 'rgba(104, 20, 18, 0.92)';
    ctx.save();
    ctx.translate(fx, fy);
    ctx.scale(1.0, 0.44);
    if (isFloat) {
      ctx.strokeStyle = 'rgba(235, 224, 206, 0.18)';
      ctx.lineWidth = 1.0;
      ctx.beginPath();
      ctx.arc(0, 0, sz * 1.15, 0, Math.PI * 2);
      ctx.stroke();
    }
    drawMapleLeaf(ctx, 0, 0, sz, rng() * Math.PI * 2, col, 'rgba(28, 8, 8, 0.30)');
    ctx.restore();
  }

  const seedSpan = document.getElementById('seed-val');
  if (seedSpan) seedSpan.textContent = String(SEED);

  document.documentElement.dataset.ready = 'true';
})();
