#include "common.h"

int W, H;
float S;
static uint32_t rng;
static struct { void *p; size_t n; int owned; } kept[64];
static int nkept;
static const Medium *med, *const all[] = {&OIL, &SCRATCHBOARD, &INK, &PENCIL, &WATERCOLOUR};
static uint8_t *hi, *lo;   // the sheet as photographed: every cell, and at picture size
static int K, LW, LH;      // cells per output pixel, output size

float rnd(void) {
  rng ^= rng << 13, rng ^= rng >> 17, rng ^= rng << 5;
  return (rng >> 8) / 16777216.0f;
}
void keep(void *p, size_t n) { kept[nkept].p = p, kept[nkept].n = n, kept[nkept++].owned = 0; }
float *plane(int c) {
  float *p = calloc((size_t)W * H * c, sizeof(float));
  keep(p, (size_t)W * H * c * sizeof(float));
  kept[nkept - 1].owned = 1;
  return p;
}
void add_noise(float *out, float cell, float amp) {
  int gx = W / cell + 3, gy = H / cell + 3;
  float *q = malloc((size_t)gx * gy * sizeof(float));
  for (int i = 0; i < gx * gy; i++) q[i] = rnd();
#pragma omp parallel for
  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++) {
      float fx = x / cell, fy = y / cell;
      int ix = fx, iy = fy;
      fx -= ix, fy -= iy;
      fx = fx * fx * (3 - 2 * fx), fy = fy * fy * (3 - 2 * fy);
      const float *r = q + (size_t)iy * gx + ix;
      out[(size_t)y * W + x] += amp * ((r[0] * (1 - fx) + r[1] * fx) * (1 - fy) + (r[gx] * (1 - fx) + r[gx + 1] * fx) * fy);
    }
  free(q);
}

static void photograph(int *r) {
  int x0 = r[0] - r[0] % K, y0 = r[1] - r[1] % K, x1 = r[2] + (K - r[2] % K) % K, y1 = r[3] + (K - r[3] % K) % K;
  if (x1 > LW * K) x1 = LW * K;
  if (y1 > LH * K) y1 = LH * K;
  if (x1 <= x0 || y1 <= y0) return;
  int rw = x1 - x0;
  uint8_t *b = malloc((size_t)rw * (y1 - y0) * 3);
  med->shade(x0, y0, x1, y1, b);
#pragma omp parallel for
  for (int y = y0; y < y1; y++) memcpy(hi + 3 * ((size_t)y * W + x0), b + 3 * (size_t)(y - y0) * rw, 3 * rw);
#pragma omp parallel for
  for (int y = y0 / K; y < y1 / K; y++)
    for (int x = x0 / K; x < x1 / K; x++)
      for (int c = 0; c < 3; c++) {
        int s = 0;
        for (int j = 0; j < K; j++)
          for (int i = 0; i < K; i++) s += hi[3 * ((size_t)(y * K + j) * W + x * K + i) + c];
        lo[3 * ((size_t)y * LW + x) + c] = (s + K * K / 2) / (K * K);
      }
  free(b);
}

// w x h cells, s cells per picture unit, k cells per output pixel
int os_open(const char *name, int w, int h, float s, int k, uint32_t seed, const float *opt, int nopt) {
  for (int i = 0; i < nkept; i++)
    if (kept[i].owned) free(kept[i].p);
  nkept = 0, med = NULL;
  for (size_t i = 0; i < sizeof all / sizeof *all; i++)
    if (!strcmp(all[i]->name, name)) med = all[i];
  if (!med) return 0;
  W = w, H = h, S = s, rng = seed;
  K = k, LW = w / K, LH = h / K;
  hi = realloc(hi, (size_t)w * h * 3), lo = realloc(lo, (size_t)LW * LH * 3);
  med->init(opt, nopt);
  return 1;
}
void os_photo(void) { int r[4] = {0, 0, W, H}; photograph(r); }
void os_stroke(const float *s, int n, int look) {
  int r[4];
  med->stroke(s, n, r);
  if (look) photograph(r);
}
void os_tick(float dt, int look) {
  int r[4];
  if (med->tick && med->tick(dt, r) && look) photograph(r);
}
float os_left(void) { return med->left ? med->left() : 1; }
const uint8_t *os_sheet(void) { return hi; }
const uint8_t *os_picture(void) { return lo; }

size_t os_state(uint8_t *b, int load) {   // b NULL: how many bytes a checkpoint needs
  size_t n = 0;
  for (int i = 0; i < nkept; n += kept[i++].n)
    if (b) load ? memcpy(kept[i].p, b + n, kept[i].n) : memcpy(b + n, kept[i].p, kept[i].n);
  return n;
}
