// Scratchboard: a black coating over colour that was there before the line began. The nib only removes.
// Narrow = its point. Wide = rolled onto its edge, dragging a comb of fine lines; pressure decides how
// many teeth bite. Black that has gone cannot come back, so nothing can be drawn in front of anything.
#include "common.h"
static float *coat, *burr, *under, *grain, *fine, teeth[1024];
static struct { float x, y, nx, ny; int down; } nib;

// opt: gx gy g0, then stops of (t r g b): the board's gradient, t = gx * x/width + gy * y/height + g0
static void init(const float *opt, int nopt) {
  grain = plane(1), fine = plane(1), coat = plane(1), burr = plane(1), under = plane(3);
  nib.down = 0, nib.nx = 0, nib.ny = 1, keep(&nib, sizeof nib), keep(teeth, sizeof teeth);
  int stops = (nopt - 3) / 4;
  const float *st = opt + 3;
#pragma omp parallel for
  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++) {
      float t = clampf(opt[0] * x / W + opt[1] * y / H + opt[2], 0, 1);
      int i = 0;
      while (i < stops - 2 && t > st[4 * (i + 1)]) i++;
      const float *a = st + 4 * i, *b = a + 4;
      float f = clampf((t - a[0]) / (b[0] - a[0]), 0, 1), *u = under + 3 * ((size_t)y * W + x);
      for (int c = 1; c < 4; c++) u[c - 1] = a[c] + (b[c] - a[c]) * f;
    }
  add_noise(grain, 2.2f * S, 0.5f), add_noise(grain, 1.0f * S, 0.5f), add_noise(fine, 0.6f * S + 0.5f, 1.0f);
  for (size_t i = 0; i < (size_t)W * H; i++) coat[i] = 1;
  for (int i = 0; i < 1024; i++) teeth[i] = rnd();
}

static float comb(float u, float R, float p, float g) {   // u: distance across the edge of the nib, picture units
  const float pitch = 2.55f;
  float tp = u / pitch + 300.5f, e = fabsf(u) * S / R;
  int ti = tp;
  float off = fabsf(tp - ti - 0.5f) * pitch;
  float half = fminf(1, (p * 1.35f - teeth[ti & 1023] * 0.62f - 0.14f * e * e + 0.22f * (g - 0.5f)) * 1.02f);
  if (half <= 0) return 0;
  float b = 1 - sstep(half - 0.32f, half + 0.32f, off);
  return half < 0.32f ? b * half / 0.32f : b;
}

static void stroke(const float *s, int n, int *r) {
  rect_none(r);
  for (int i = 0; i < n; i++, s += SLEN) {
    float x = s[SX] * S, y = s[SY] * S, w = s[SWID] * S, p = s[SPRESS], R = w * 0.5f;
    if (nib.down) {   // the edge turns to lie across the direction of travel
      float dx = x - nib.x, dy = y - nib.y, d = hypotf(dx, dy);
      if (d > 1e-4f) {
        float nx = -dy / d, ny = dx / d;
        if (nx * nib.nx + ny * nib.ny < 0) nx = -nx, ny = -ny;
        nib.nx += (nx - nib.nx) * 0.35f, nib.ny += (ny - nib.ny) * 0.35f;
        d = hypotf(nib.nx, nib.ny) + 1e-6f, nib.nx /= d, nib.ny /= d;
      }
    }
    nib.x = x, nib.y = y, nib.down = 1;
    float blade = sstep(5.0f * S, 7.5f * S, w), pp = p + (1 - p) * blade, th = 0.92f - pp * 1.05f;
    int x0 = clampf(x - R - 3 * S, 0, W - 1), x1 = clampf(x + R + 3 * S + 1, 0, W - 1);
    int y0 = clampf(y - R - 3 * S, 0, H - 1), y1 = clampf(y + R + 3 * S + 1, 0, H - 1);
    for (int j = y0; j <= y1; j++)
      for (int k = x0; k <= x1; k++) {
        size_t q = (size_t)j * W + k;
        float ex = k - x, ey = j - y, d = hypotf(ex, ey) + (fine[q] - 0.5f) * 0.9f * S;   // it chips, it doesn't cut clean
        if (d > R + 2.5f * S) continue;
        float in = 1 - sstep(R - 0.7f * S, R + 0.35f * S, d);
        if (blade > 0) {
          if (fabsf(ex * nib.ny - ey * nib.nx) > 1.7f * S) in *= 1 - blade;
          else if (in > 0) in *= 1 - blade + blade * comb((ex * nib.nx + ey * nib.ny) / S, R, p, grain[q]);
        }
        if (in > 0.01f) {
          float t = 1 - in * sstep(th - 0.18f, th + 0.18f, grain[q] * 0.75f + 0.18f);
          if (t < coat[q]) coat[q] = t;
          burr[q] *= 1 - in;
        } else if (blade < 0.5f) {   // a crumb of coating pushed up beside the line
          float b = (1 - fabsf(d - R - 0.9f * S) / (1.1f * S)) * p * fine[q] * coat[q];
          if (b > burr[q]) burr[q] = b;
        }
      }
    rect_add(r, x, y, R + 4 * S);
  }
  rect_clip(r);
}

static void shade(int x0, int y0, int x1, int y1, uint8_t *out) {
  static const float black[3] = {1.02f, 0.96f, 1.22f};
#pragma omp parallel for
  for (int y = y0; y < y1; y++)
    for (int x = x0; x < x1; x++) {
      size_t q = (size_t)y * W + x, up = q - (y > 0 ? W : 0) - (x > 0);
      float g = burr[q] - burr[up], c = coat[q], ink = 0.050f + 0.022f * (fine[q] - 0.5f) + 0.014f * grain[q];
      float bl = burr[q] * 0.05f + (g > 0 ? g * 0.10f : g * 0.02f);
      uint8_t *o = out + 3 * ((size_t)(y - y0) * (x1 - x0) + x - x0);
      for (int k = 0; k < 3; k++) o[k] = byte((ink * black[k] + bl) * c + under[3 * q + k] * (0.93f + 0.10f * fine[q]) * (1 - c));
    }
}
const Medium SCRATCHBOARD = {"scratchboard", init, stroke, NULL, shade, NULL};
