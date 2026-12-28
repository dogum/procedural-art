// The tool in the film: drawn over the photographed sheet, never touching it. The hand sits off the lower right.
#include "common.h"
typedef struct { float at, r, g, b; } Stop;
typedef struct { float a0, w0, a1, w1, bulge; const Stop *g; } Part;   // a length of the tool, with half-widths
#define END 1900
static const Stop lacquer[] = {{0, .10, .05, .04}, {.28, .34, .14, .09}, {.42, .78, .46, .34}, {.52, .40, .16, .10}, {1, .09, .04, .04}},
  brass[] = {{0, .36, .31, .24}, {.25, .80, .72, .56}, {.40, 1, .97, .88}, {.55, .74, .64, .46}, {1, .27, .22, .16}},
  walnut[] = {{0, .12, .07, .04}, {.25, .42, .25, .13}, {.42, .86, .62, .38}, {.55, .52, .32, .17}, {1, .10, .06, .03}},
  chuck[] = {{0, .30, .30, .33}, {.35, .95, .95, .97}, {.55, .62, .63, .68}, {1, .18, .18, .21}},
  needle[] = {{0, .45, .46, .5}, {.4, 1, 1, 1}, {1, .40, .41, .46}},
  bamboo[] = {{0, .38, .27, .12}, {.22, .78, .62, .36}, {.40, .97, .86, .60}, {.55, .82, .66, .39}, {1, .32, .22, .10}},
  node[] = {{0, .28, .19, .08}, {.4, .80, .66, .42}, {1, .24, .16, .07}},
  collar[] = {{0, .10, .07, .05}, {.38, .46, .36, .28}, {.6, .18, .13, .10}, {1, .05, .04, .03}},
  hex[] = {{0, .03, .16, .13}, {.24, .05, .27, .21}, {.25, .09, .42, .33}, {.44, .20, .58, .46}, {.50, .52, .80, .70}, {.56, .12, .46, .36}, {.76, .08, .38, .30}, {.77, .03, .19, .15}, {1, .02, .11, .09}},
  cedar[] = {{0, .55, .38, .22}, {.3, .86, .67, .45}, {.45, .97, .84, .64}, {.7, .78, .58, .37}, {1, .45, .30, .17}},
  lead[] = {{0, .10, .10, .11}, {.4, .52, .52, .55}, {.6, .24, .24, .26}, {1, .07, .07, .08}},
  navy[] = {{0, .02, .02, .04}, {.26, .10, .12, .20}, {.40, .55, .60, .72}, {.50, .14, .16, .26}, {1, .01, .01, .03}},
  nickel[] = {{0, .34, .35, .38}, {.25, .80, .81, .84}, {.40, 1, 1, 1}, {.55, .68, .70, .74}, {1, .24, .25, .28}};
static const Part oil[] = {{88, 18, 420, 13, 3, lacquer}, {418, 13, END, 7, 0, lacquer}, {-4, 22, 92, 19, 0, brass}, {57, 20, 59, 20, 0, node}, {65, 20, 67, 20, 0, node}, {0, 0, 0, 0, 0, NULL}},
  nib[] = {{146, 12, 620, 11, 4, walnut}, {70, 9, 150, 12, 0, chuck}, {83, 9.7, 85, 9.7, 0, needle}, {91, 10, 93, 10, 0, needle}, {0, .7, 74, 3.4, 0, needle}, {0, 0, 0, 0, 0, NULL}},
  sumi[] = {{24, 19, END, 16, 0, bamboo}, {250, 19.4, 257, 19.4, 0, node}, {560, 18.6, 567, 18.6, 0, node}, {900, 18, 907, 18, 0, node}, {-5, 21.5, 28, 20.5, 0, collar}, {0, 0, 0, 0, 0, NULL}},
  pencil[] = {{90, 17, END, 17, 0, hex}, {24, 4.6, 95, 17.2, 0, cedar}, {0, 1.3, 28, 5.3, 0, lead}, {0, 0, 0, 0, 0, NULL}},
  wash[] = {{84, 18, END, 11, 0, navy}, {-4, 22, 90, 18.5, 0, nickel}, {55, 20, 57, 20, 0, node}, {63, 19.6, 65, 19.6, 0, node}, {0, 0, 0, 0, 0, NULL}};
static const Part *const kits[] = {oil, nib, sumi, pencil, wash};

static void tone(const Stop *g, float t, float *c) {
  while (g[1].at < t && g[1].at < 1) g++;
  float f = clampf((t - g[0].at) / (g[1].at - g[0].at), 0, 1);
  c[0] = g[0].r + (g[1].r - g[0].r) * f, c[1] = g[0].g + (g[1].g - g[0].g) * f, c[2] = g[0].b + (g[1].b - g[0].b) * f;
}
static float width(const Part *p, float a) {
  float f = clampf((a - p->a0) / (p->a1 - p->a0), 0, 1);
  return p->w0 + (p->w1 - p->w0) * f + p->bulge * 3 * f * (1 - f);
}
static float hair(float u, float belly, float tip) {   // half-width of the hair, ferrule (0) to contact (1) and past it
  if (u > 1) return 0;
  float v = 1 - u;
  return v * v * v * 21 + 3 * v * v * u * belly + 3 * v * u * u * fmaxf(tip, 4) + u * u * u * tip;
}

// frame: LW x LH rgb. kind 0..4. tip x y: contact. mouth x y: where the hair leaves the ferrule. angle: of the handle.
// w: width of the mark. air: 0 on the sheet .. 1 gone. dark: strength of the shadow. paint, body: colours of the hair.
void os_tool(uint8_t *f, int w_, int h_, int kind, float px, const float *o) {
  float tx = o[0], ty = o[1], ex = o[2], ey = o[3], ang = o[4], w = o[5], air = o[6], dark = o[7] * (1 - 0.7f * o[6]);
  const float *paint = o + 8, *body = o + 11;
  int soft = kind == 0 || kind == 2 || kind == 4;
  float press = fminf(w / 110, 1) * (air > 0 ? fmaxf(0, 1 - air * 12) : 1), tip = fmaxf(1.2f, w * 0.47f * (press > 0)), belly = 25 + 10 * press + fmaxf(0, w - 110) * 0.35f * (press > 0);
  float hx = tx - ex, hy = ty - ey, hl = hypotf(hx, hy) + 1e-3f;
  hx /= hl, hy /= hl;
  const Part *kit = kits[kind];
  for (int pass = 0; pass < 2; pass++) {   // the shadow, then the tool
    float a = ang + (pass ? 0 : 0.17f), ax = cosf(a), ay = sinf(a), nx = -ay, ny = ax;
    float ox = pass ? 0 : -air * 60, oy = pass ? 0 : air * 150;
    float bx = tx + (pass ? ex - tx : (ex - tx) * cosf(.17f) - (ey - ty) * sinf(.17f)) + ox, by = ty + (pass ? ey - ty : (ex - tx) * sinf(.17f) + (ey - ty) * cosf(.17f)) + oy;
    float sx = pass ? hx : hx * cosf(.17f) - hy * sinf(.17f), sy = pass ? hy : hx * sinf(.17f) + hy * cosf(.17f);
#pragma omp parallel for
    for (int y = 0; y < h_; y++) {
      float Y = (y + 0.5f) / px, reach = 24 + (pass ? 0 : 30 + air * 60);
      float m0 = (Y - by) * ax / ay + bx, half = reach / ay;   // where the axis crosses this row
      float lo = fminf(m0 - half, bx - 160), hi_ = fmaxf(m0 + half, bx + 60);
      if (Y > by + 60 && Y > ty + 90) lo = m0 - half, hi_ = m0 + half;
      int x0 = fmaxf(0, lo * px), x1 = fminf(w_, hi_ * px + 1);
      uint8_t *q = f + 3 * ((size_t)y * w_ + x0);
      for (int x = x0; x < x1; x++, q += 3) {
        float X = (x + 0.5f) / px, al = (X - bx) * ax + (Y - by) * ay, t = (X - bx) * nx + (Y - by) * ny, blur = 9 + air * 36 + fmaxf(0, al) * 0.012f;
        float u = ((X - bx) * sx + (Y - by) * sy) / hl, ht = (X - bx) * -sy + (Y - by) * sx, cap = tip * 0.95f;
        float hw = u <= 1 ? hair(fmaxf(u, 0), belly, tip) : cap * sqrtf(fmaxf(0, 1 - (u - 1) * (u - 1) * hl * hl / (cap * cap + 1e-3f)));
        if (!pass) {
          float c = 0;
          for (const Part *p = kit; p->g; p++)
            if (al > p->a0 - blur && al < p->a1 + blur) c = fmaxf(c, (1 - sstep(width(p, al) - blur, width(p, al) + blur, fabsf(t))) * sstep(p->a0 - blur, p->a0 + blur, al) * (1 - sstep(p->a1 - blur, p->a1 + blur, al)));
          if (soft && u > 0 && u < 1.2f) c = fmaxf(c, 1 - sstep(hw - blur * 0.8f, hw + blur * 0.8f, fabsf(ht)));
          for (int k = 0; k < 3; k++) q[k] = q[k] * (1 - dark * c) + 0.5f;
          continue;
        }
        if (soft && u > -0.05f && hw > 0) {
          float cov = clampf((hw - fabsf(ht)) * px + 0.5f, 0, 1);
          if (cov > 0) {
            float across = ht / (hw + 1e-3f), l = kind == 0 ? sstep(.05f, .75f, u) : .05f + .95f * sstep(.05f, .72f, u);
            float strand = sinf(across * 28) * 0.5f + sinf(across * 61 + 1.7f) * 0.3f, side = 1 - .30f * across * across - .16f * across + .05f * strand * (1.2f - .6f * u) * 2;
            for (int k = 0; k < 3; k++) q[k] = q[k] + ((clampf((body[k] + (paint[k] - body[k]) * l) * side, 0, 1) * 255) - q[k]) * cov + 0.5f;
          }
        }
        for (const Part *p = kit; p->g; p++) {
          float hw2 = width(p, al), cov = clampf((hw2 - fabsf(t)) * px + 0.5f, 0, 1) * clampf((al - p->a0) * px + 0.5f, 0, 1) * clampf((p->a1 - al) * px + 0.5f, 0, 1), c[3];
          if (cov <= 0) continue;
          if (p->g == node && kind != 2) cov *= 0.45f;
          tone(p->g, t / (2 * hw2) + 0.5f, c);
          for (int k = 0; k < 3; k++) q[k] = q[k] + (c[k] * 255 - q[k]) * cov + 0.5f;
        }
      }
    }
  }
}
