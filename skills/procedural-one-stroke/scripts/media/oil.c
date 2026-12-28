// Oil: a round brush of 240 bristles in 60 locks on linen, fed with paint while it stays down.
#include "common.h"
#define NB 240
#define NK 60
typedef struct { float cx, cy, ox, oy, r, h, load, tint, lag, c[3]; } Bristle;
static Bristle B[NB];
static float *col, *hgt, *weave, *cover, *wet, *grain;   // paint colour, relief, threads, coverage, wetness, sizing
static float since;

static void init(const float *opt, int nopt) {
  (void)opt, (void)nopt;
  col = plane(3), hgt = plane(1), weave = plane(1), cover = plane(1), wet = plane(1), grain = plane(1);
  since = 0, keep(B, sizeof B), keep(&since, sizeof since);
  add_noise(grain, 9.0f * S, 0.30f), add_noise(grain, 4.0f * S, 0.30f), add_noise(grain, 1.7f * S, 0.40f);
  // linen: warp over weft, every thread a little thicker or thinner
  float pitch = 3.1f * S;
  int nx = W / pitch + 3, ny = H / pitch + 3;
  float *tx = malloc(nx * 4), *ty = malloc(ny * 4), *px = malloc(nx * 4);
  for (int i = 0; i < nx; i++) tx[i] = 0.72f + 0.5f * rnd(), px[i] = 6.28f * rnd();
  for (int i = 0; i < ny; i++) ty[i] = 0.72f + 0.5f * rnd(), rnd();
  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++) {
      float wx = fmaxf(0, x + 1.3f * S * sinf(y * 0.011f / S * 2 + px[(int)(x / pitch)] * 0.2f));
      float wy = fmaxf(0, y + 1.3f * S * sinf(x * 0.013f / S * 2));
      int ix = wx / pitch, iy = wy / pitch;
      float fx = sinf(3.14159f * (wx / pitch - ix)), fy = sinf(3.14159f * (wy / pitch - iy));
      float a = ((ix + iy) & 1) ? fx * tx[ix] * (0.55f + 0.45f * fy) : fy * ty[iy] * (0.55f + 0.45f * fx);
      size_t k = (size_t)y * W + x;
      weave[k] = a > 1 ? 1 : a;
      float g = 0.955f - 0.035f * (1 - weave[k]) + 0.012f * (rnd() - 0.5f);
      col[3 * k] = g, col[3 * k + 1] = g * 0.982f, col[3 * k + 2] = g * 0.945f;
    }
  free(tx), free(ty), free(px);
  // wet hair gathers into locks that share paint
  float ka[NK], kr[NK], kh[NK], kt[NK], kl[NK];
  for (int i = 0; i < NK; i++) {
    ka[i] = 6.28318f * (i + 0.7f * rnd()) * 0.381966f, kr[i] = powf((i + 0.5f) / NK, 0.45f);
    kh[i] = rnd(), kt[i] = rnd() - 0.5f, kl[i] = rnd();
  }
  for (int i = 0; i < NB; i++) {
    int k = i % NK;
    float a = 6.28318f * rnd(), r = 0.125f * sqrtf(rnd());
    Bristle *q = &B[i];
    q->cx = kr[k] * 0.92f * cosf(ka[k]), q->cy = kr[k] * 0.92f * sinf(ka[k]);
    q->ox = r * cosf(a), q->oy = r * sinf(a);
    q->r = 0.026f + 0.034f * rnd();
    q->h = 0.7f * kh[k] + 0.3f * rnd();
    q->load = powf(0.85f * kl[k] + 0.15f * rnd(), 1.7f);
    q->tint = 0.75f * kt[k] + 0.25f * (rnd() - 0.5f);
    q->lag = 0.4f + 1.4f * (0.6f * kl[k] + 0.4f * rnd());
    q->c[0] = q->c[1] = q->c[2] = -1;
  }
}

// paint blends inside the brush as pigment (Kubelka-Munk, one K/S per channel), not as light
static float kmix(float a, float b, float t) {
  float Ra = clampf(a * a, 0.004f, 0.985f), Rb = clampf(b * b, 0.004f, 0.985f);
  float Ka = (1 - Ra) * (1 - Ra) / (2 * Ra), Kb = (1 - Rb) * (1 - Rb) / (2 * Rb);
  float K = Ka + (Kb - Ka) * t, R = 1 + K - sqrtf(K * K + 2 * K);
  return 0.5f * sqrtf(R) + 0.5f * (a + (b - a) * t);
}

static void stroke(const float *s, int n, int *rect) {
  rect_none(rect);
  for (int i = 0; i < n; i++, s += SLEN) {
    float x = s[SX] * S, y = s[SY] * S, w = s[SWID] * S, load = s[SPRESS], R = w * 0.5f;
    float thin = 1 - sstep(10 * S, 34 * S, w);              // the point of the brush holds together
    float pinch = 0.25f + 0.75f * sstep(0.35f, 1.0f, load); // running dry, the hair splits into locks
    for (int b = 0; b < NB; b++) {
      Bristle *q = &B[b];
      float dx = q->cx + q->ox * pinch, dy = q->cy + q->oy * pinch;
      // side-loaded: paint A on the upper-left hairs, B on the lower-right
      float u = sstep(0.15f, 0.85f, clampf(0.5f + 0.5f * (dx * 0.45f + dy * 0.89f) + 0.55f * q->tint, 0, 1));
      float f = fminf(1, s[SFEED] * q->lag), tgt[3];
      for (int c = 0; c < 3; c++) tgt[c] = fminf(0.995f, kmix(s[SA + c], s[SB + c], u) * (1 + 0.17f * q->tint));
      if (q->c[0] < 0) memcpy(q->c, tgt, sizeof tgt);
      for (int c = 0; c < 3; c++) q->c[c] = kmix(q->c[c], tgt[c], f);
      float rr = clampf(q->r * w, (0.75f + 0.35f * thin) * S, 4.2f * S);
      float bx = x + dx * (R - rr * 0.6f), by = y + dy * (R - rr * 0.6f);
      if (R < rr) bx = x + dx * R * 0.3f, by = y + dy * R * 0.3f;
      int x0 = fmaxf(0, bx - rr), x1 = fminf(W - 1, bx + rr + 1), y0 = fmaxf(0, by - rr), y1 = fminf(H - 1, by + rr + 1);
      if (x0 > x1 || y0 > y1) continue;
      float L = fmaxf(0.03f, 1 - (1 - load) * (0.5f + 1.9f * (1 - q->load) * (1 - 0.5f * thin)));
      float thr = 1.02f - 1.25f * L;                         // a dry hair only touches the tops of the threads
      float edge = dx * dx + dy * dy, pr = 0, pg = 0, pb = 0, pw = 0;
      for (int j = y0; j <= y1; j++)
        for (int k = x0; k <= x1; k++) {
          float ex = k - bx, ey = j - by, d = (ex * ex + ey * ey) / (rr * rr);
          if (d >= 1) continue;
          size_t p = (size_t)j * W + k;
          float pk = fminf(1, hgt[p] * 0.75f);
          float tooth = weave[p] * (0.62f - 0.36f * cover[p]) + 0.36f * cover[p] * pk + 0.62f * (grain[p] - 0.2f);
          float a = (1 - d) * sstep(thr - 0.16f, thr + 0.16f, tooth) * 0.42f;
          if (a <= 0.002f) continue;
          float *C = col + 3 * p, wp = wet[p] * a;
          pr += C[0] * wp, pg += C[1] * wp, pb += C[2] * wp, pw += wp;
          for (int c = 0; c < 3; c++) C[c] += (q->c[c] - C[c]) * a;
          float ht = (0.10f + 1.15f * q->h + 0.55f * edge * edge) * (0.45f + 0.55f * L) * (0.55f + 0.45f * (1 - d));
          hgt[p] += (ht - hgt[p]) * a * 0.8f, cover[p] += (1 - cover[p]) * a, wet[p] += (1 - wet[p]) * a;
        }
      if (pw > 0.01f) {                                      // and it picks up what is still wet
        float t = pw / (pw + 90.0f * S) * 0.5f;
        q->c[0] = kmix(q->c[0], pr / pw, t), q->c[1] = kmix(q->c[1], pg / pw, t), q->c[2] = kmix(q->c[2], pb / pw, t);
      }
    }
    rect_add(rect, x, y, R + 6 * S);
  }
  rect_clip(rect);
}

static int tick(float dt, int *r) {
  (void)r;
  if ((since += dt) > 0.25f) {
    float k = expf(-since / 9);
    size_t n = (size_t)W * H;
#pragma omp parallel for
    for (size_t i = 0; i < n; i++) wet[i] *= k;
    since = 0;
  }
  return 0;
}

// raking light from the upper left over the relief of the paint
static float relief(int x, int y) {
  size_t p = (size_t)(y < 0 ? 0 : y >= H ? H - 1 : y) * W + (x < 0 ? 0 : x >= W ? W - 1 : x);
  return hgt[p] * 1.15f + weave[p] * (0.42f - 0.27f * cover[p]);
}
static void shade(int x0, int y0, int x1, int y1, uint8_t *out) {
#pragma omp parallel for
  for (int y = y0; y < y1; y++)
    for (int x = x0; x < x1; x++) {
      size_t p = (size_t)y * W + x;
      float g = (relief(x + 1, y) - relief(x - 1, y)) * 0.62f + (relief(x, y + 1) - relief(x, y - 1)) * 0.78f;
      float dif = clampf(1 + 0.30f * g, 0.72f, 1.16f), sp = g - 0.22f;
      sp = sp > 0 ? fminf(0.10f, sp * 0.16f * cover[p]) : 0;
      uint8_t *o = out + 3 * ((size_t)(y - y0) * (x1 - x0) + x - x0);
      for (int c = 0; c < 3; c++) o[c] = byte(col[3 * p + c] * (1 + (dif - 1) * 0.62f) + sp);
    }
}
const Medium OIL = {"oil", init, stroke, tick, shade, NULL};
