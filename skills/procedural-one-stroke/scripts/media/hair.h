// The hair of a soft brush (ink): locks that split apart as they run dry.
#define NB 240
#define NK 60
typedef struct { float cx, cy, ox, oy, r, ink; } Hair;
static Hair B[NB];
static void hairs(void) {
  float ka[NK], kr[NK], kl[NK];
  for (int i = 0; i < NK; i++) ka[i] = 6.28318f * (i + 0.7f * rnd()) * 0.381966f, kr[i] = powf((i + 0.5f) / NK, 0.45f), kl[i] = rnd();
  for (int i = 0; i < NB; i++) {
    int k = i % NK;
    float a = 6.28318f * rnd(), r = 0.125f * sqrtf(rnd());
    B[i].cx = kr[k] * 0.92f * cosf(ka[k]), B[i].cy = kr[k] * 0.92f * sinf(ka[k]);
    B[i].ox = r * cosf(a), B[i].oy = r * sinf(a);
    B[i].r = 0.026f + 0.034f * rnd(), B[i].ink = powf(0.85f * kl[k] + 0.15f * rnd(), 1.7f);
  }
}
