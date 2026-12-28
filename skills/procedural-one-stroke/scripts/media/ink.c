// Ink: one dip of a soft brush on absorbent paper. The brush holds a fixed amount; every mark takes some,
// so the line goes from wet black that creeps into the fibres to grey, split, "flying white" hair.
#include "common.h"
#include "hair.h"
static float *ink, *wat, *perm, *tmp, *grain, *fine;
static struct { float used, x, y; int down, act[4]; } st;
static float dip;

static void init(const float *opt, int nopt) {
  dip = nopt ? opt[0] : 150000;
  grain = plane(1), fine = plane(1), ink = plane(1), wat = plane(1), perm = plane(1), tmp = plane(1);
  memset(&st, 0, sizeof st), st.act[0] = W, st.act[1] = H;
  keep(&st, sizeof st), keep(B, sizeof B);
  hairs();
  add_noise(grain, 5.0f * S, 0.35f), add_noise(grain, 2.0f * S, 0.35f), add_noise(grain, 0.9f * S, 0.30f);
  add_noise(fine, 0.5f * S + 0.5f, 1.0f);
  for (size_t i = 0; i < (size_t)W * H; i++) perm[i] = 0.07f + 2.3f * powf(fmaxf(0, grain[i] - 0.30f), 1.35f);
  for (int f = 0; f < 9000; f++) {   // long kozo fibres carry ink furthest
    float x = rnd() * W, y = rnd() * H, a = 6.28318f * rnd(), l = (10 + 34 * rnd()) * S, c = (rnd() - 0.5f) * 0.05f / S;
    float v = 0.5f + 0.6f * rnd();
    for (float t = 0; t < l; t += 0.7f, a += c) {
      int ix = x, iy = y;
      if (ix >= 0 && iy >= 0 && ix < W - 1 && iy < H - 1) {
        size_t q = (size_t)iy * W + ix;
        if (perm[q] < v) perm[q] = v;
        if (perm[q + 1] < v * 0.8f) perm[q + 1] = v * 0.8f;
      }
      x += cosf(a) * 0.7f, y += sinf(a) * 0.7f;
    }
  }
}
static float left(void) { return clampf(1 - st.used / dip, 0, 1); }

static void stroke(const float *s, int n, int *r) {
  rect_none(r);
  for (int i = 0; i < n; i++, s += SLEN) {
    float x = s[SX] * S, y = s[SY] * S, w = s[SWID] * S, R = w * 0.5f, ds = st.down ? hypotf(x - st.x, y - st.y) : 1;
    float light = 1 - clampf(s[SPRESS], 0, 1);   // a light touch: fewer hairs reach the paper and less ink leaves them
    st.x = x, st.y = y, st.down = 1;
    st.used += (ds / S) * (w / S) * (0.25f + 0.75f * left()) * (1 - 0.75f * light);   // every bit laid down leaves the brush
    float Q = left(), thin = 1 - sstep(8 * S, 30 * S, w);
    float load = 0.22f + 0.78f * sstep(-0.05f, 0.60f, Q), pinch = 0.25f + 0.75f * sstep(0.35f, 1.0f, load);
    float dens = (0.26f + 1.34f * powf(Q, 0.85f)) * (1 - 0.60f * light);
    load += (1 - load) * thin * 0.45f, load *= 1 - 0.55f * light;
    for (int b = 0; b < NB; b++) {
      const Hair *q = &B[b];
      float dx = q->cx + q->ox * pinch, dy = q->cy + q->oy * pinch;
      float rr = clampf(q->r * w, (0.75f + 0.35f * thin) * S, 4.2f * S);
      float bx = x + dx * (R - rr * 0.6f), by = y + dy * (R - rr * 0.6f);
      if (R < rr) bx = x + dx * R * 0.3f, by = y + dy * R * 0.3f;
      int x0 = fmaxf(0, bx - rr), x1 = fminf(W - 1, bx + rr + 1), y0 = fmaxf(0, by - rr), y1 = fminf(H - 1, by + rr + 1);
      float L = fmaxf(0.03f, 1 - (1 - load) * (0.5f + 1.9f * (1 - q->ink) * (1 - 0.5f * thin))), thr = 0.92f - 1.05f * L;
      float t = dens * (0.70f + 0.60f * q->ink), wt = Q * (0.35f + 0.65f * L);
      for (int j = y0; j <= y1; j++)
        for (int k = x0; k <= x1; k++) {
          float ex = k - bx, ey = j - by, d = (ex * ex + ey * ey) / (rr * rr);
          if (d >= 1) continue;
          size_t p = (size_t)j * W + k;
          float a = (1 - d) * sstep(thr - 0.14f, thr + 0.14f, grain[p]) * 0.32f;
          if (a < 0.003f) continue;
          if (t > ink[p]) ink[p] += (t - ink[p]) * a;
          if (wt > wat[p]) wat[p] += (wt - wat[p]) * a;
        }
    }
    rect_add(r, x, y, R + 5 * S);
  }
  rect_clip(r);
  for (int k = 0; k < 2; k++) {
    if (r[k] < st.act[k]) st.act[k] = r[k];
    if (r[k + 2] > st.act[k + 2]) st.act[k + 2] = r[k + 2];
  }
}

static int tick(float dt, int *r) {   // while the paper is wet, ink creeps along it
  if (st.act[2] <= st.act[0]) return 0;
  int x0 = fmaxf(1, st.act[0] - 8), y0 = fmaxf(1, st.act[1] - 8), x1 = fminf(W - 1, st.act[2] + 8), y1 = fminf(H - 1, st.act[3] + 8);
  int step[3], sum = 0;
  for (int i = 0; i < 3; i++) step[i] = fmaxf(1, floorf((4 >> i) * S / 2 + 0.5f)), sum += step[i] * step[i];
  float D = 0.23f * (S * S / 4) * 21 / sum, dry = expf(-dt / 2.4f);
  for (int it = 0; it < 3; it++)
    for (int ch = 0; ch < 2; ch++) {
      float *f = ch ? wat : ink;
      const int q0 = step[it];
      const long o[4] = {-q0, q0, -(long)W * q0, (long)W * q0};
#pragma omp parallel for
      for (int y = y0; y < y1; y++)
        for (int x = x0; x < x1; x++) {
          size_t q = (size_t)y * W + x;
          float a = wat[q], sum = 0;
          if (x < q0 || y < q0 || x >= W - q0 || y >= H - q0) { tmp[q] = f[q]; continue; }
          for (int k = 0; k < 4; k++) {
            size_t z = q + o[k];
            float m = fmaxf(a, wat[z]) - 0.10f;
            if (m > 0) sum += m * fminf(perm[q], perm[z]) * (f[z] - f[q]);
          }
          tmp[q] = f[q] + D * sum;
        }
#pragma omp parallel for
      for (int y = y0; y < y1; y++) memcpy(f + (size_t)y * W + x0, tmp + (size_t)y * W + x0, (x1 - x0) * 4);
    }
  int a0 = W, b0 = H, a1 = 0, b1 = 0;
#pragma omp parallel for reduction(min : a0, b0) reduction(max : a1, b1)
  for (int y = y0; y < y1; y++)
    for (int x = x0; x < x1; x++) {
      size_t q = (size_t)y * W + x;
      if ((wat[q] *= dry) > 0.09f) {
        if (x < a0) a0 = x;
        if (x > a1) a1 = x;
        if (y < b0) b0 = y;
        if (y > b1) b1 = y;
      }
    }
  r[0] = x0, r[1] = y0, r[2] = x1, r[3] = y1;
  st.act[0] = a0, st.act[1] = b0, st.act[2] = a1 > a0 ? a1 + 1 : a0, st.act[3] = b1 + 1;
  return 1;
}

static void shade(int x0, int y0, int x1, int y1, uint8_t *out) {
  static const float P[3] = {0.955f, 0.940f, 0.900f}, K[3] = {1.62f, 1.58f, 1.46f};
#pragma omp parallel for
  for (int y = y0; y < y1; y++)
    for (int x = x0; x < x1; x++) {
      size_t q = (size_t)y * W + x;
      float f = 0.965f + 0.030f * fine[q] + 0.045f * (perm[q] - 0.45f), d = ink[q] * (0.90f + 0.2f * grain[q]);
      float sheen = 0.018f * sstep(0.12f, 0.6f, wat[q]);
      uint8_t *o = out + 3 * ((size_t)(y - y0) * (x1 - x0) + x - x0);
      for (int k = 0; k < 3; k++) o[k] = byte(P[k] * f * expf(-d * K[k]) + sheen);
    }
}
const Medium INK = {"ink", init, stroke, tick, shade, left};
