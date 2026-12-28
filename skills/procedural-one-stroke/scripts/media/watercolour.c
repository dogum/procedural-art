// Watercolour: one loaded brush, one paint made of two pigments, and water that goes on moving after the brush.
// The heavy pigment settles into the paper; the light one travels, so wet edges bloom in its colour. A puddle's
// rim dries first and pulls paint out to it. White is paper nobody painted.
#include "common.h"
#if defined(__SSE__)
#include <immintrin.h>
#define FLUSH_DENORMALS() _mm_setcsr(_mm_getcsr() | 0x8040)
#else
#define FLUSH_DENORMALS() (void)0
#endif
static const float EPS = 0.012f;
static float *water, *wa, *wb, *da, *db, *paper, *grain, *fine, *n1, *n2, *n3;   // w = in the water, d = dried; a heavy, b light
static float KA[3], KB[3], share;
static struct { double used; float x, y; int down; } st;

// opt: K of the heavy pigment (3), K of the light one (3), share of light, then areas brushed with clean water
// first, each (nx ny c0 c1): dry where nx*x + ny*y < c0, wet where it is > c1
static void init(const float *opt, int nopt) {
  memcpy(KA, opt, sizeof KA), memcpy(KB, opt + 3, sizeof KB), share = opt[6];
  water = plane(1), wa = plane(1), wb = plane(1), da = plane(1), db = plane(1), paper = plane(1), grain = plane(1), fine = plane(1);
  n1 = plane(1), n2 = plane(1), n3 = plane(1);
  memset(&st, 0, sizeof st), keep(&st, sizeof st);
  add_noise(paper, 5.0f * S, 0.34f), add_noise(paper, 2.7f * S, 0.44f), add_noise(paper, 1.5f * S, 0.22f);
  add_noise(grain, 140 * S, 0.6f), add_noise(grain, 45 * S, 0.4f), add_noise(fine, 1.01f, 1.0f);
  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++) {
      size_t i = (size_t)y * W + x;
      paper[i] = clampf((paper[i] - 0.5f) * 1.7f + 0.5f, 0, 1);
      float m = 0, py = y / S - (grain[i] - 0.5f) * 187.2f;   // the edge of the damp wanders
      for (const float *o = opt + 7; o + 4 <= opt + nopt; o += 4) m += sstep(o[2], o[3], o[0] * x / S + o[1] * py);
      water[i] = 0.80f * fminf(m, 1) * (0.75f + 0.5f * grain[i]);
      if (water[i] < 0.02f) water[i] = 0;
    }
}
static float left(void) { return 0.90f * expf(-st.used / 150000) + 0.10f * expf(-st.used / 900000); }

static void stroke(const float *s, int n, int *r) {
  rect_none(r);
  for (int i = 0; i < n; i++, s += SLEN) {
    float x = s[SX] * S, y = s[SY] * S, w = s[SWID] * S, R = w * 0.5f, ds = st.down ? hypotf(x - st.x, y - st.y) : 1;
    float light = 1 - clampf(s[SPRESS], 0, 1);   // a light touch: less paint and water, and it rides over the hollows of the paper
    st.x = x, st.y = y, st.down = 1, st.used += (ds / S) * (w / S) * (1 - 0.75f * light);
    float conc = 0.60f * expf(-st.used / 170000) + 0.074f * expf(-st.used / 1400000);   // the paint thins as the brush empties
    conc *= 1 - 0.75f * light;
    float wet = 0.55f + 0.45f * expf(-st.used / 700000), dry = 1 - wet;
    float hb = (0.40f + 0.45f * sstep(6 * S, 60 * S, w)) * wet * (1 - 0.50f * light), f = 1 - powf(0.10f, ds / (R * 1.2f));
    int x0 = clampf(x - R - 2, 0, W - 1), x1 = clampf(x + R + 2, 0, W - 1), y0 = clampf(y - R - 2, 0, H - 1), y1 = clampf(y + R + 2, 0, H - 1);
    for (int j = y0; j <= y1; j++)
      for (int k = x0; k <= x1; k++) {
        size_t q = (size_t)j * W + k;
        float d = hypotf(k - x, j - y) + (paper[q] - 0.5f) * 1.6f * S, in = 1 - sstep(R - 1.1f * S, R + 0.5f * S, d), e = d / R;
        if (in <= 0) continue;
        float a = f * in * sstep(0.02f, 0.30f, 1.10f - dry * 0.9f * (0.4f + 0.9f * e * e) - paper[q] * (0.55f * e + 0.90f * light));
        if (hb > water[q]) water[q] += (hb - water[q]) * a;
        wa[q] += conc * a * 0.62f, wb[q] += conc * a * 0.62f * share;
      }
    rect_add(r, x, y, R + 3 * S);
  }
  rect_clip(r);
}

static int tick(float dt, int *r) {
  int a0 = W, b0 = H, a1 = 0, b1 = 0;
#pragma omp parallel for reduction(min : a0, b0) reduction(max : a1, b1)
  for (int y = 0; y < H; y++) {
    const float *p = water + (size_t)y * W;
    for (int x = 0; x < W; x++)
      if (p[x] > EPS) {
        if (x < a0) a0 = x;
        if (x > a1) a1 = x;
        if (y < b0) b0 = y;
        if (y > b1) b1 = y;
      }
  }
  if (a1 <= a0) return 0;
#pragma omp parallel
  FLUSH_DENORMALS();
  int x0 = fmaxf(1, a0 - 4), y0 = fmaxf(1, b0 - 4), x1 = fminf(W - 1, a1 + 5), y1 = fminf(H - 1, b1 + 5);
  int step[3], sum = 0;
  for (int i = 0; i < 3; i++) step[i] = fmaxf(1, floorf((3 - i) * S + 0.5f)), sum += step[i] * step[i];
  float D = S * S * 14 / sum;
  for (int it = 0; it < 3; it++) {   // long steps first: they carry colour through water that is already joined up
    const int q0 = step[it], last = it == 2;
    const long o[4] = {-q0, q0, -(long)W * q0, (long)W * q0};
#pragma omp parallel for schedule(dynamic, 32)
    for (int y = y0; y < y1; y++)
      for (int x = x0; x < x1; x++) {
        size_t q = (size_t)y * W + x;
        float h0 = water[q], dh = 0, dna = 0, dnb = 0;
        if (x < q0 || y < q0 || x >= W - q0 || y >= H - q0) { n1[q] = h0, n2[q] = wa[q], n3[q] = wb[q]; continue; }
        float ca = h0 > EPS ? wa[q] / h0 : 0, cb = h0 > EPS ? wb[q] / h0 : 0;
        float p0 = h0 + 0.05f * paper[q] * (h0 < 0.25f ? h0 * 4 : 1);
        for (int k = 0; k < 4; k++) {
          size_t z = q + o[k];
          float h1 = water[z];
          if (h0 <= EPS && h1 <= EPS) continue;
          if (!last && (h0 <= EPS || h1 <= EPS)) continue;
          float F = 0.085f * D * (h1 + 0.05f * paper[z] * (h1 < 0.25f ? h1 * 4 : 1) - p0);   // + flows into this cell
          if (h0 <= EPS || h1 <= EPS) {   // dry paper holds the edge until the puddle is deep enough to break over it
            if (fmaxf(h0, h1) < 0.52f + 0.21f * (paper[q] + paper[z])) continue;
            F *= 0.35f;
          }
          float lim = 0.22f * (F > 0 ? h1 : h0);
          F = clampf(F, -lim, lim), dh += F;
          dna += F * 0.80f * (F > 0 ? (h1 > EPS ? wa[z] / h1 : 0) : ca), dnb += F * (F > 0 ? (h1 > EPS ? wb[z] / h1 : 0) : cb);
          if (h0 > EPS && h1 > EPS) {
            float g = D * sstep(0.02f, 0.40f, fminf(h0, h1));
            dna += 0.017f * g * (wa[z] - wa[q]), dnb += 0.052f * g * (wb[z] - wb[q]);
          }
        }
        n1[q] = h0 + dh, n2[q] = fmaxf(0, wa[q] + dna), n3[q] = fmaxf(0, wb[q] + dnb);
      }
#pragma omp parallel for
    for (int y = y0; y < y1; y++) {
      size_t q = (size_t)y * W + x0, b = (size_t)(x1 - x0) * 4;
      memcpy(water + q, n1 + q, b), memcpy(wa + q, n2 + q, b), memcpy(wb + q, n3 + q, b);
    }
  }
#pragma omp parallel for
  for (int y = y0; y < y1; y++)
    for (int x = x0; x < x1; x++) {
      size_t q = (size_t)y * W + x;
      if (water[q] <= 0 && wa[q] <= 0 && wb[q] <= 0) continue;
      int rim = (water[q - 1] <= EPS) + (water[q + 1] <= EPS) + (water[q - W] <= EPS) + (water[q + W] <= EPS);
      water[q] -= dt * (0.011f + 0.050f * rim) * (0.8f + 0.4f * grain[q]);
      if (water[q] <= EPS) {
        da[q] += wa[q], db[q] += wb[q], wa[q] = wb[q] = 0, water[q] = fmaxf(0, water[q]);
        continue;
      }
      float v = 1 - paper[q], t;   // the heavy pigment granulates: it drops into the valleys
      t = wa[q] * fminf(1, dt * (0.034f + 0.12f * v * v) * (1.4f - water[q])), wa[q] -= t, da[q] += t;
      t = wb[q] * dt * (0.018f + 0.030f * v), wb[q] -= t, db[q] += t;
      float lift = dt * 0.05f * water[q];
      t = da[q] * lift, da[q] -= t, wa[q] += t;
      t = db[q] * lift * 1.5f, db[q] -= t, wb[q] += t;
    }
  r[0] = x0, r[1] = y0, r[2] = x1, r[3] = y1;
  return 1;
}

static void shade(int x0, int y0, int x1, int y1, uint8_t *out) {
  static const float P[3] = {0.972f, 0.966f, 0.948f};
#pragma omp parallel for
  for (int y = y0; y < y1; y++)
    for (int x = x0; x < x1; x++) {
      size_t q = (size_t)y * W + x, up = q - (y > 0 ? W : 0) - (x > 0);
      float rel = (paper[q] - paper[up]) * 0.085f, wet = sstep(0.05f, 0.5f, water[q]);
      float a = wa[q] + da[q] * (0.86f + 0.28f * (1 - paper[q])), b = wb[q] + db[q];
      uint8_t *o = out + 3 * ((size_t)(y - y0) * (x1 - x0) + x - x0);
      for (int k = 0; k < 3; k++) o[k] = byte(P[k] * (1 + rel * (1 - 0.6f * wet)) * expf(-0.8f * (a * KA[k] + b * KB[k])) * (1 - 0.03f * wet) + 0.012f * wet);
    }
}
const Medium WATERCOLOUR = {"watercolour", init, stroke, tick, shade, left};
