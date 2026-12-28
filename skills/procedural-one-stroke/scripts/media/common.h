// Shared by the five media. A medium is physics only: it is told where the hand is, how hard it
// presses and (oil) which paint feeds the brush. Nothing in this folder knows what is being drawn.
#ifndef ONESTROKE_COMMON_H
#define ONESTROKE_COMMON_H
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

extern int W, H;   // sheet in cells
extern float S;    // cells per picture unit (a picture is 1080 units wide)

// one hand sample, 12 floats: x y width pressure | paint A rgb | paint B rgb | feed | seconds
enum { SX, SY, SWID, SPRESS, SA, SB = 7, SFEED = 10, SDT = 11, SLEN = 12 };

float rnd(void);                                   // seeded, the same on every run
float *plane(int channels);                        // a zeroed W x H field, part of the checkpoint
void keep(void *p, size_t bytes);                  // any other state that has to survive a checkpoint
void add_noise(float *out, float cell, float amp); // smooth value noise

static inline float clampf(float x, float a, float b) { return x < a ? a : x > b ? b : x; }
static inline float sstep(float a, float b, float x) {
  float t = clampf((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
}
static inline uint8_t byte(float v) {
  int q = v * 255 + 0.5f;
  return q < 0 ? 0 : q > 255 ? 255 : q;
}
static inline void rect_none(int *r) { r[0] = W, r[1] = H, r[2] = r[3] = 0; }
static inline void rect_add(int *r, float x, float y, float R) {
  int a = x - R, b = y - R, c = x + R + 1, d = y + R + 1;
  if (a < r[0]) r[0] = a;
  if (b < r[1]) r[1] = b;
  if (c > r[2]) r[2] = c;
  if (d > r[3]) r[3] = d;
}
static inline void rect_clip(int *r) {
  if (r[0] < 0) r[0] = 0;
  if (r[1] < 0) r[1] = 0;
  if (r[2] > W) r[2] = W;
  if (r[3] > H) r[3] = H;
}

typedef struct {
  const char *name;
  void (*init)(const float *opt, int n);           // options from the stroke file
  void (*stroke)(const float *s, int n, int *r);   // lay n hand samples; r = cells touched
  int (*tick)(float dt, int *r);                   // time passes (ink spreads, water moves); 1 if r changed
  void (*shade)(int x0, int y0, int x1, int y1, uint8_t *rgb);
  float (*left)(void);                             // how loaded the tool still is, 0..1
} Medium;
extern const Medium OIL, SCRATCHBOARD, INK, PENCIL, WATERCOLOUR;
#endif
