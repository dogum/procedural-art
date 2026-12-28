// Pencil: graphite on toothed paper. Pressure fills the tooth; tilting the lead (a wide mark) covers more and
// marks less; the point goes blunt as it travels. Passes add up and nothing lifts them again.
#include "common.h"
static float *gr, *tooth, *fine, lead;
static struct { float worn, x, y; int down; } st;

static void init(const float *opt, int nopt) {
  lead = nopt ? opt[0] : 60000;   // picture units of line before the point is fully blunt
  gr = plane(1), tooth = plane(1), fine = plane(1);
  memset(&st, 0, sizeof st), keep(&st, sizeof st);
  add_noise(tooth, 2.4f * S, 0.26f), add_noise(tooth, 1.25f * S, 0.40f), add_noise(tooth, 0.7f * S, 0.34f);
  add_noise(fine, 0.6f * S + 0.5f, 1.0f);
  for (size_t i = 0; i < (size_t)W * H; i++) tooth[i] = clampf((tooth[i] - 0.5f) * 1.7f + 0.5f, 0, 1);
}
static float left(void) { return 1 - fminf(1, st.worn / lead); }

static void stroke(const float *s, int n, int *r) {
  rect_none(r);
  for (int i = 0; i < n; i++, s += SLEN) {
    float x = s[SX] * S, y = s[SY] * S, p = s[SPRESS], ds = st.down ? hypotf(x - st.x, y - st.y) : 1;
    st.x = x, st.y = y, st.down = 1, st.worn += ds / S;
    float w = fmaxf(s[SWID], 1.7f + 1.5f * (1 - left())) * S, R = w * 0.5f;
    float wide = sstep(4 * S, 14 * S, w), press = p * (1 - 0.30f * wide);   // on its side the same force spreads out
    float A = 1 - powf(1 - clampf(0.20f + 0.75f * press, 0, 0.95f), ds / (R * (1.1f - 0.68f * wide)));
    float most = 0.40f + 0.62f * press + 0.10f * wide, thr = 0.76f - 1.02f * press - wide * (0.04f + 0.22f * press);
    int x0 = clampf(x - R - 1, 0, W - 1), x1 = clampf(x + R + 2, 0, W - 1), y0 = clampf(y - R - 1, 0, H - 1), y1 = clampf(y + R + 2, 0, H - 1);
    for (int j = y0; j <= y1; j++)
      for (int k = x0; k <= x1; k++) {
        float d = hypotf(k - x, j - y);
        if (d > R + 0.7f) continue;
        size_t q = (size_t)j * W + k;
        float a = A * (1 - sstep(R - (0.8f + 0.34f * R * wide), R + 0.7f, d)) * sstep(thr - 0.20f, thr + 0.20f, tooth[q] + 0.10f * (fine[q] - 0.5f));
        float g = fminf(1, most * (0.72f + 0.45f * tooth[q]));
        gr[q] += gr[q] < g ? (g - gr[q]) * a : (1 - gr[q]) * a * 0.10f;
      }
    rect_add(r, x, y, R + 2 * S);
  }
  rect_clip(r);
}

static void shade(int x0, int y0, int x1, int y1, uint8_t *out) {
  static const float P[3] = {0.962f, 0.952f, 0.925f}, K[3] = {0.135f, 0.137f, 0.150f};
#pragma omp parallel for
  for (int y = y0; y < y1; y++)
    for (int x = x0; x < x1; x++) {
      size_t q = (size_t)y * W + x, up = q - (y > 0 ? W : 0) - (x > 0);
      float rel = (tooth[q] - tooth[up]) * 0.055f, g = gr[q] * 0.97f;
      uint8_t *o = out + 3 * ((size_t)(y - y0) * (x1 - x0) + x - x0);
      for (int k = 0; k < 3; k++) {
        float v = P[k] * (1 + rel * (1 - g) + 0.012f * (fine[q] - 0.5f));
        o[k] = byte(v + (K[k] * (1 + 0.5f * rel) - v) * g);
      }
    }
}
const Medium PENCIL = {"pencil", init, stroke, NULL, shade, left};
