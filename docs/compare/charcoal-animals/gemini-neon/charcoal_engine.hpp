#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>
#include <png.h>

namespace charcoal {

constexpr int IMG_W = 1200;
constexpr int IMG_H = 1600;
constexpr int GUIDE_SCALE = 2; // 600x800 3D guide, 1200x1600 full-res charcoal canvas
constexpr int GUIDE_W = IMG_W / GUIDE_SCALE;
constexpr int GUIDE_H = IMG_H / GUIDE_SCALE;
constexpr float PI = 3.14159265358979323846f;

inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline float lerpf(float a, float b, float t) {
    return a + (b - a) * t;
}

inline float smoothstep(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0 + 1e-8f), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

struct Vec2 {
    float x = 0, y = 0;
    Vec2() = default;
    Vec2(float x_, float y_) : x(x_), y(y_) {}
    Vec2 operator+(const Vec2& o) const { return {x + o.x, y + o.y}; }
    Vec2 operator-(const Vec2& o) const { return {x - o.x, y - o.y}; }
    Vec2 operator*(float s) const { return {x * s, y * s}; }
    Vec2 operator/(float s) const { return {x / s, y / s}; }
    float dot(const Vec2& o) const { return x * o.x + y * o.y; }
    float len() const { return std::sqrt(x * x + y * y); }
    Vec2 norm() const {
        float l = len();
        return l > 1e-6f ? Vec2{x / l, y / l} : Vec2{1.0f, 0.0f};
    }
    Vec2 perp() const { return {-y, x}; }
};

struct Vec3 {
    float x = 0, y = 0, z = 0;
    Vec3() = default;
    Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator-() const { return {-x, -y, -z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    Vec3 operator/(float s) const { return {x / s, y / s, z / s}; }
    float dot(const Vec3& o) const { return x * o.x + y * o.y + z * o.z; }
    Vec3 cross(const Vec3& o) const {
        return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x};
    }
    float len2() const { return x * x + y * y + z * z; }
    float len() const { return std::sqrt(len2()); }
    Vec3 norm() const {
        float l = len();
        return l > 1e-6f ? Vec3{x / l, y / l, z / l} : Vec3{0.0f, 0.0f, 1.0f};
    }
};

inline Vec3 operator*(float s, const Vec3& v) { return v * s; }
inline Vec3 lerp3(const Vec3& a, const Vec3& b, float t) { return a + (b - a) * t; }

inline Vec3 bezier3(const Vec3& a, const Vec3& b, const Vec3& c, float t) {
    float u = 1.0f - t;
    return a * (u * u) + b * (2.0f * u * t) + c * (t * t);
}

inline Vec3 bezier3Deriv(const Vec3& a, const Vec3& b, const Vec3& c, float t) {
    return (b - a) * (2.0f * (1.0f - t)) + (c - b) * (2.0f * t);
}

inline Vec2 bezier2(const Vec2& a, const Vec2& b, const Vec2& c, float t) {
    float u = 1.0f - t;
    return a * (u * u) + b * (2.0f * u * t) + c * (t * t);
}

struct RNG {
    uint64_t state;
    explicit RNG(uint64_t seed = 1337ULL) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t nextU64() {
        uint64_t x = state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state = x;
        return x * 0x2545F4914F6CDD1DULL;
    }
    float nextf() { return float((nextU64() >> 40) & 0xFFFFFF) / float(0x1000000); }
    float range(float a, float b) { return a + (b - a) * nextf(); }
};

inline uint32_t hash2i(int x, int y, uint32_t seed = 0) {
    uint32_t h = uint32_t(x) * 374761393u + uint32_t(y) * 668265263u + seed * 1442695041u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return h ^ (h >> 16);
}

inline uint32_t hash3i(int x, int y, int z, uint32_t seed = 0) {
    uint32_t h = uint32_t(x) * 374761393u + uint32_t(y) * 668265263u +
                 uint32_t(z) * 2147483647u + seed * 1442695041u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return h ^ (h >> 16);
}

inline float vnoise2(float x, float y, uint32_t seed = 0) {
    int xi = (int)std::floor(x), yi = (int)std::floor(y);
    float xf = x - xi, yf = y - yi;
    float u = xf * xf * (3.0f - 2.0f * xf);
    float v = yf * yf * (3.0f - 2.0f * yf);
    auto h = [&](int ix, int iy) { return float(hash2i(ix, iy, seed) & 0xFFFF) / 65535.0f; };
    return lerpf(lerpf(h(xi, yi), h(xi + 1, yi), u), lerpf(h(xi, yi + 1), h(xi + 1, yi + 1), u), v);
}

inline float fbm2(float x, float y, int octaves = 4, uint32_t seed = 0) {
    float val = 0.0f, amp = 0.5f, freq = 1.0f, norm = 0.0f;
    for (int i = 0; i < octaves; ++i) {
        val += amp * vnoise2(x * freq, y * freq, seed + i * 101u);
        norm += amp; amp *= 0.5f; freq *= 2.03f;
    }
    return val / norm;
}

inline float vnoise3(const Vec3& p, uint32_t seed = 0) {
    int xi = (int)std::floor(p.x), yi = (int)std::floor(p.y), zi = (int)std::floor(p.z);
    float xf = p.x - xi, yf = p.y - yi, zf = p.z - zi;
    float u = xf * xf * (3.0f - 2.0f * xf);
    float v = yf * yf * (3.0f - 2.0f * yf);
    float w = zf * zf * (3.0f - 2.0f * zf);
    auto h = [&](int ix, int iy, int iz) { return float(hash3i(ix, iy, iz, seed) & 0xFFFF) / 65535.0f; };
    float x00 = lerpf(h(xi, yi, zi), h(xi + 1, yi, zi), u);
    float x10 = lerpf(h(xi, yi + 1, zi), h(xi + 1, yi + 1, zi), u);
    float x01 = lerpf(h(xi, yi, zi + 1), h(xi + 1, yi, zi + 1), u);
    float x11 = lerpf(h(xi, yi + 1, zi + 1), h(xi + 1, yi + 1, zi + 1), u);
    return lerpf(lerpf(x00, x10, v), lerpf(x01, x11, v), w);
}

inline float fbm3(const Vec3& p, int octaves = 3, uint32_t seed = 0) {
    float val = 0.0f, amp = 0.5f, freq = 1.0f, norm = 0.0f;
    for (int i = 0; i < octaves; ++i) {
        val += amp * vnoise3(p * freq, seed + i * 73u);
        norm += amp; amp *= 0.5f; freq *= 2.05f;
    }
    return val / norm;
}

// ---------- 3D SDF Primitives ----------

inline float smin(float a, float b, float k) {
    if (k <= 1e-5f) return std::min(a, b);
    float h = clampf(0.5f + 0.5f * (b - a) / k, 0.0f, 1.0f);
    return lerpf(b, a, h) - k * h * (1.0f - h);
}

inline float smax(float a, float b, float k) { return -smin(-a, -b, k); }

inline float sdSphere(const Vec3& p, const Vec3& c, float r) { return (p - c).len() - r; }

inline float sdEllipsoid(const Vec3& p, const Vec3& c, const Vec3& r) {
    Vec3 q = p - c;
    Vec3 q0{q.x / r.x, q.y / r.y, q.z / r.z};
    Vec3 q1{q.x / (r.x * r.x), q.y / (r.y * r.y), q.z / (r.z * r.z)};
    float k0 = q0.len(), k1 = q1.len();
    if (k1 < 1e-6f) return -std::min({r.x, r.y, r.z});
    return k0 * (k0 - 1.0f) / k1;
}

inline float sdEllipsoidBasis(const Vec3& p, const Vec3& c,
                              const Vec3& u, const Vec3& v, const Vec3& w,
                              const Vec3& r) {
    Vec3 d = p - c;
    return sdEllipsoid(Vec3{d.dot(u), d.dot(v), d.dot(w)}, Vec3{0, 0, 0}, r);
}

inline float sdTaperedCapsule(const Vec3& p, const Vec3& a, const Vec3& b,
                              float ra, float rb, float* outT = nullptr) {
    Vec3 ba = b - a, pa = p - a;
    float h = clampf(pa.dot(ba) / (ba.dot(ba) + 1e-8f), 0.0f, 1.0f);
    if (outT) *outT = h;
    return (pa - ba * h).len() - lerpf(ra, rb, h);
}

inline float sdFlatCapsule(const Vec3& p, const Vec3& a, const Vec3& b,
                           const Vec3& upHint, float widthA, float widthB,
                           float thickA, float thickB, float* outT = nullptr) {
    Vec3 ba = b - a;
    float L = ba.len();
    if (L < 1e-5f) return (p - a).len() - thickA;
    Vec3 axis = ba / L;
    Vec3 side = axis.cross(upHint);
    if (side.len() < 1e-4f) side = axis.cross(Vec3{0, 0, 1});
    side = side.norm();
    Vec3 normal = side.cross(axis).norm();

    Vec3 pa = p - a;
    float h = clampf(pa.dot(axis) / L, 0.0f, 1.0f);
    if (outT) *outT = h;
    Vec3 diff = p - (a + axis * (h * L));
    float dl = diff.dot(axis), ds = diff.dot(side), dn = diff.dot(normal);
    float rw = std::max(1e-4f, lerpf(widthA, widthB, h));
    float rt = std::max(1e-4f, lerpf(thickA, thickB, h));
    float re = 0.5f * (rw + rt);
    Vec3 q0{dl / re, ds / rw, dn / rt};
    Vec3 q1{dl / (re * re), ds / (rw * rw), dn / (rt * rt)};
    float k0 = q0.len(), k1 = q1.len();
    if (k1 < 1e-6f) return -std::min(rw, rt);
    return k0 * (k0 - 1.0f) / k1;
}

inline float sdBezierTube(const Vec3& p, const Vec3& a, const Vec3& b, const Vec3& c,
                          float ra, float rm, float rb, int segs = 6,
                          Vec3* outTan = nullptr, float* outT = nullptr) {
    float bestD = 1e9f, bestT = 0.0f;
    Vec3 bestTan{1, 0, 0};
    Vec3 prev = a;
    float prevR = ra;
    for (int i = 1; i <= segs; ++i) {
        float t0 = float(i - 1) / float(segs), t1 = float(i) / float(segs);
        Vec3 cur = bezier3(a, b, c, t1);
        float curR = (1.0f - t1) * (1.0f - t1) * ra + 2.0f * (1.0f - t1) * t1 * rm + t1 * t1 * rb;
        float lt = 0.0f;
        float d = sdTaperedCapsule(p, prev, cur, prevR, curR, &lt);
        if (d < bestD) {
            bestD = d;
            bestT = lerpf(t0, t1, lt);
            bestTan = (cur - prev).norm();
        }
        prev = cur; prevR = curR;
    }
    if (outTan) *outTan = bestTan;
    if (outT) *outT = bestT;
    return bestD;
}

// Solid arched blade SDF (for feathers and botanical leaves) with Lipschitz-safe distance
inline float sdBlade(const Vec3& p, const Vec3& a, const Vec3& b, const Vec3& c,
                     const Vec3& planeNorm, float maxWidth, float thick,
                     float baseFullness = 0.25f, float tipExp = 0.55f,
                     Vec3* outFlow = nullptr, float* outU = nullptr, float* outV = nullptr) {
    // Quick bounding sphere reject
    Vec3 mid = (a + c) * 0.5f;
    float boundR = (a - c).len() * 0.65f + (b - mid).len() * 0.6f + maxWidth + thick + 0.05f;
    float bd = (p - mid).len() - boundR;
    if (bd > 0.08f) return bd;

    float bestDist2 = 1e9f, bestT = 0.0f;
    Vec3 bestPos = a, bestTan = (b - a).norm();
    const int N = 7;
    Vec3 prev = a;
    for (int i = 1; i <= N; ++i) {
        float t0 = float(i - 1) / N, t1 = float(i) / N;
        Vec3 cur = bezier3(a, b, c, t1);
        Vec3 seg = cur - prev;
        float h = clampf((p - prev).dot(seg) / (seg.dot(seg) + 1e-8f), 0.0f, 1.0f);
        Vec3 q = prev + seg * h;
        float d2 = (p - q).len2();
        if (d2 < bestDist2) {
            bestDist2 = d2; bestT = lerpf(t0, t1, h); bestPos = q; bestTan = seg.norm();
        }
        prev = cur;
    }
    Vec3 side = bestTan.cross(planeNorm);
    if (side.len() < 1e-4f) side = bestTan.cross(Vec3{0, 0, 1});
    side = side.norm();
    Vec3 nrm = side.cross(bestTan).norm();

    Vec3 diff = p - bestPos;
    float along = diff.dot(bestTan);
    float across = diff.dot(side);
    float perp = diff.dot(nrm);

    float baseTaper = smoothstep(0.0f, 0.20f, bestT);
    float tipTaper = std::pow(clampf(1.0f - bestT, 0.0f, 1.0f), tipExp);
    float halfW = std::max(0.003f, maxWidth * (baseFullness + (1.0f - baseFullness) * baseTaper) * tipTaper);

    float uAcross = clampf(across / (halfW + 1e-5f), -1.2f, 1.2f);
    // Subtle natural arched cup across blade
    float arch = -0.10f * maxWidth * (uAcross * uAcross);
    float perpAdj = perp - arch;

    float dAcross = std::abs(across) - halfW;
    float dPerp = std::abs(perpAdj) - thick;
    float dEnd = std::abs(along) - 0.018f;

    float outside = Vec3{std::max(dAcross, 0.0f), std::max(dPerp, 0.0f), std::max(dEnd, 0.0f)}.len();
    float inside = std::min(std::max({dAcross, dPerp, dEnd}), 0.0f);

    if (outFlow) {
        float sgn = across >= 0.0f ? 1.0f : -1.0f;
        *outFlow = (bestTan * 0.86f + side * (0.34f * sgn)).norm();
    }
    if (outU) *outU = bestT;
    if (outV) *outV = across / (halfW + 1e-5f);
    // Conservative 0.78 factor guarantees raymarching never punches through arched blades!
    return (outside + inside) * 0.78f;
}

// ---------- 3D Guide Buffer (Half-Res 600x800, Queried at Full 1200x1600) ----------

struct SDFSample {
    float d = 1e6f;
    int partId = 0;
    float albedo = 0.55f;
    Vec3 flow{0, 1, 0};
    float roughness = 0.5f;
    float detailWeight = 0.0f;
};

inline void blendSample(SDFSample& dst, const SDFSample& src, float k) {
    float dNew = smin(dst.d, src.d, k);
    if (k <= 1e-5f) { if (src.d < dst.d) dst = src; return; }
    float h = clampf(0.5f + 0.5f * (dst.d - src.d) / k, 0.0f, 1.0f);
    dst.d = dNew;
    if (h > 0.5f) dst.partId = src.partId;
    dst.albedo = lerpf(dst.albedo, src.albedo, h);
    dst.flow = lerp3(dst.flow, src.flow, h).norm();
    dst.roughness = lerpf(dst.roughness, src.roughness, h);
    dst.detailWeight = std::max(dst.detailWeight, src.detailWeight * h);
}

inline void hardUnion(SDFSample& dst, const SDFSample& src) {
    if (src.d < dst.d) dst = src;
}

struct GuidePixel {
    bool hit = false;
    float z = -10.0f;
    Vec3 pos{0, 0, 0};
    Vec3 normal{0, 0, 1};
    float targetTone = 0.0f;
    float lightDot = 0.5f;
    float ao = 1.0f;
    float albedo = 0.5f;
    Vec2 flow{0, 1};
    int partId = 0;
    float castShadow = 0.0f;
    float edgeStrength = 0.0f;
    float foundFactor = 0.0f;
    float completion = 1.0f;
    float detailWeight = 0.0f;
    float roughness = 0.5f;
};

struct Camera {
    float cx = 600.0f, cy = 800.0f, scale = 520.0f, persp = 0.14f;

    Vec2 project(const Vec3& p) const {
        float k = 1.0f / (1.0f - persp * p.z);
        return {cx + p.x * scale * k, cy - p.y * scale * k};
    }

    void pixelRay(float px, float py, Vec3& ro, Vec3& rd) const {
        float u = (px - cx) / scale;
        float v = (cy - py) / scale;
        float camZ = 1.0f / persp;
        ro = Vec3{0.0f, 0.0f, camZ};
        rd = (Vec3{u, v, 0.0f} - ro).norm();
    }
};

struct GuideBuffer {
    int gw = GUIDE_W, gh = GUIDE_H;
    int w = IMG_W, h = IMG_H;
    std::vector<GuidePixel> px;
    Camera cam;
    Vec3 lightDir = Vec3{-0.58f, 0.62f, 0.52f}.norm();

    GuideBuffer() : px(GUIDE_W * GUIDE_H) {}
    GuidePixel& gAt(int gx, int gy) { return px[gy * gw + gx]; }
    const GuidePixel& gAt(int gx, int gy) const { return px[gy * gw + gx]; }

    // Access by full-res image coordinates (1200x1600)
    const GuidePixel& at(int x, int y) const {
        int gx = clampf(float(x / GUIDE_SCALE), 0.0f, float(gw - 1));
        int gy = clampf(float(y / GUIDE_SCALE), 0.0f, float(gh - 1));
        return px[gy * gw + gx];
    }
    bool inBounds(int x, int y) const { return x >= 0 && x < w && y >= 0 && y < h; }
};

struct ShadingParams {
    float toneGain = 1.0f;
    float contrast = 1.15f;
    float paperCutLow = 0.10f;  // rawDark below this stays pure untouched paper
    float paperCutHigh = 0.92f;
    float minAlbedoFloor = 0.0f; // >0 for dark subjects like crow so lit planes keep silvery sheen
};

template <typename SceneFn, typename ShadowFn, typename FadeFn>
void renderGuideBuffer(GuideBuffer& gb, const SceneFn& evalScene,
                       const ShadowFn& evalCastShadow, const FadeFn& evalCompletion,
                       float zStart = 2.0f, float zEnd = -1.6f,
                       ShadingParams shP = {}) {
    const int GW = gb.gw, GH = gb.gh;
    const Vec3 L = gb.lightDir.norm();

    #pragma omp parallel for schedule(dynamic, 6)
    for (int gy = 0; gy < GH; ++gy) {
        float fy = (float(gy) + 0.5f) * float(GUIDE_SCALE);
        for (int gx = 0; gx < GW; ++gx) {
            float fx = (float(gx) + 0.5f) * float(GUIDE_SCALE);
            GuidePixel& gp = gb.gAt(gx, gy);
            gp.completion = clampf(evalCompletion(fx, fy), 0.0f, 1.0f);

            Vec3 ro, rd;
            gb.cam.pixelRay(fx, fy, ro, rd);

            float tMin = (zStart - ro.z) / rd.z;
            float tMax = (zEnd - ro.z) / rd.z;
            if (tMin > tMax) std::swap(tMin, tMax);
            tMin = std::max(tMin, 0.1f);

            float t = tMin;
            bool hit = false;
            SDFSample hitS;
            Vec3 hitP;

            for (int step = 0; step < 84; ++step) {
                Vec3 p = ro + rd * t;
                SDFSample s = evalScene(p, false);
                if (s.d < 0.0024f) {
                    hit = true;
                    hitP = p;
                    hitS = evalScene(p, true);
                    break;
                }
                t += std::max(s.d * 0.85f, 0.0045f);
                if (t > tMax) break;
            }

            if (hit) {
                gp.hit = true;
                gp.pos = hitP;
                gp.z = hitP.z;
                gp.partId = hitS.partId;
                gp.albedo = hitS.albedo;
                gp.detailWeight = hitS.detailWeight;
                gp.roughness = hitS.roughness;

                // Tetrahedral normal
                const float eps = 0.004f;
                Vec3 e1{1, -1, -1}, e2{-1, -1, 1}, e3{-1, 1, -1}, e4{1, 1, 1};
                Vec3 n = (e1 * evalScene(hitP + e1 * eps, false).d +
                          e2 * evalScene(hitP + e2 * eps, false).d +
                          e3 * evalScene(hitP + e3 * eps, false).d +
                          e4 * evalScene(hitP + e4 * eps, false).d).norm();
                gp.normal = n;

                // Ambient occlusion (4 probes)
                float aoAcc = 0.0f, aoScale = 1.0f;
                for (int k = 1; k <= 4; ++k) {
                    float dist = 0.032f * float(k) * float(k);
                    float sd = evalScene(hitP + n * dist, false).d;
                    aoAcc += aoScale * clampf((dist - sd) / dist, 0.0f, 1.0f);
                    aoScale *= 0.65f;
                }
                gp.ao = clampf(1.0f - aoAcc * 0.56f, 0.12f, 1.0f);

                // Soft self-shadow march
                float sh = 1.0f, st = 0.032f;
                for (int k = 0; k < 20; ++k) {
                    float sd = evalScene(hitP + L * st, false).d;
                    if (sd < 0.0012f) { sh = 0.0f; break; }
                    sh = std::min(sh, 5.2f * sd / st);
                    st += clampf(sd, 0.028f, 0.15f);
                    if (st > 1.5f) break;
                }
                sh = clampf(sh, 0.0f, 1.0f);

                float ndl = n.dot(L);
                gp.lightDot = ndl;

                // Sculptural charcoal tonal model:
                // Smooth half-tone gradient from bright paper highlight through grainy midtone into velvety core shadow!
                float lit = std::max(0.0f, ndl) * (0.28f + 0.72f * sh);
                float halfTone = smoothstep(-0.20f, 0.72f, ndl) * (0.35f + 0.65f * sh);
                float coreBand = std::exp(-std::pow((ndl + 0.10f) / 0.36f, 2.0f)) * 0.16f;
                float reflected = smoothstep(-0.35f, -0.88f, ndl) * 0.15f * gp.ao;

                float lightVal = clampf(lit * 0.62f + halfTone * 0.28f + reflected + 0.08f * gp.ao, 0.0f, 1.0f);
                float intrinsicDark = 1.0f - hitS.albedo;
                float rawDark = clampf((1.0f - lightVal) * 0.74f + intrinsicDark * (0.50f - 0.26f * lit) + coreBand, 0.0f, 1.0f);
                rawDark = clampf(rawDark + (1.0f - gp.ao) * 0.40f, 0.0f, 1.0f);

                float shaped = smoothstep(shP.paperCutLow, shP.paperCutHigh, rawDark);
                float tone = std::pow(shaped, 1.0f / shP.contrast) * shP.toneGain;
                // Optional minimum subtle halftone floor for intrinsically dark subjects (e.g. crow)
                if (shP.minAlbedoFloor > 0.0f) {
                    float specMask = smoothstep(0.76f, 0.96f, lit); // narrow brightest gleam still reveals paper!
                    tone = std::max(tone, shP.minAlbedoFloor * (1.0f - specMask * 0.85f));
                }
                gp.targetTone = clampf(tone, 0.0f, 1.08f);

                // Project 3D surface tangent flow to 2D
                Vec3 f3 = hitS.flow - n * hitS.flow.dot(n);
                if (f3.len() < 1e-4f) {
                    f3 = n.cross(Vec3{0, 0, 1});
                    if (f3.len() < 1e-4f) f3 = Vec3{1, 0, 0};
                }
                f3 = f3.norm();
                Vec2 p0 = gb.cam.project(hitP);
                Vec2 p1 = gb.cam.project(hitP + f3 * 0.05f);
                Vec2 f2 = p1 - p0;
                gp.flow = (f2.len() > 1e-4f) ? f2.norm() : Vec2{1.0f, 0.0f};
            }

            gp.castShadow = clampf(evalCastShadow(fx, fy, gp), 0.0f, 1.0f);
        }
    }

    // Second pass: silhouette, internal overlap creases, and lost-and-found weights
    #pragma omp parallel for schedule(static)
    for (int gy = 2; gy < GH - 2; ++gy) {
        float fy = (float(gy) + 0.5f) * float(GUIDE_SCALE);
        for (int gx = 2; gx < GW - 2; ++gx) {
            float fx = (float(gx) + 0.5f) * float(GUIDE_SCALE);
            GuidePixel& gp = gb.gAt(gx, gy);
            if (!gp.hit) continue;

            float maxDz = 0.0f;
            bool isSil = false;
            bool partBoundary = false;
            int dirs[8][2] = {{1,0},{-1,0},{0,1},{0,-1},{1,1},{-1,-1},{1,-1},{-1,1}};
            for (auto& d : dirs) {
                const GuidePixel& nb = gb.gAt(gx + d[0], gy + d[1]);
                if (!nb.hit) {
                    isSil = true;
                    maxDz = std::max(maxDz, 1.0f);
                } else {
                    float dz = gp.z - nb.z;
                    if (dz > 0.045f) maxDz = std::max(maxDz, clampf(dz * 3.8f, 0.0f, 1.0f));
                    if (nb.partId != gp.partId && dz > 0.012f) partBoundary = true;
                }
            }

            float edge = 0.0f;
            if (isSil) edge = 1.0f;
            else if (partBoundary) edge = std::max(0.78f, maxDz);
            else if (maxDz > 0.25f) edge = maxDz * 0.85f;
            gp.edgeStrength = clampf(edge, 0.0f, 1.0f);

            // Lost-and-found contour modulation
            float shadowSide = smoothstep(0.42f, -0.35f, gp.lightDot);
            float underside = smoothstep(0.25f, -0.55f, gp.normal.y);
            float noiseBreak = fbm2(fx * 0.016f, fy * 0.016f, 3, 777);
            float found = shadowSide * 0.70f + underside * 0.26f +
                          (partBoundary ? 0.38f : 0.0f) +
                          gp.detailWeight * 0.55f +
                          (noiseBreak - 0.48f) * 0.45f;
            gp.foundFactor = clampf(found, 0.0f, 1.0f) * gp.completion;
        }
    }
}

// ---------- Warm Grey Paper & Physical Vine-Charcoal Canvas ----------

struct StrokeStyle {
    float width = 4.0f;
    float pressure = 0.45f;
    float graininess = 0.72f;
    float striations = 0.55f;
    float taperStart = 0.18f;
    float taperEnd = 0.24f;
    float jitter = 0.4f;
    bool compressed = false;
};

struct CharcoalCanvas {
    int w = IMG_W, h = IMG_H;
    std::vector<float> paperR, paperG, paperB;
    std::vector<float> tooth;
    std::vector<float> vine;
    std::vector<float> compressed;
    std::vector<float> smudged;

    explicit CharcoalCanvas(uint32_t paperSeed = 42)
        : paperR(IMG_W * IMG_H), paperG(IMG_W * IMG_H), paperB(IMG_W * IMG_H),
          tooth(IMG_W * IMG_H), vine(IMG_W * IMG_H, 0.0f),
          compressed(IMG_W * IMG_H, 0.0f), smudged(IMG_W * IMG_H, 0.0f) {
        generateWarmGreyPaper(paperSeed);
    }

    void generateWarmGreyPaper(uint32_t seed) {
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                float fx = float(x), fy = float(y);
                float fine1 = vnoise2(fx * 0.50f, fy * 0.50f, seed + 1);
                float fine2 = vnoise2(fx * 1.12f, fy * 1.12f, seed + 2);
                float med   = fbm2(fx * 0.085f, fy * 0.085f, 3, seed + 3);
                float macro = fbm2(fx * 0.007f, fy * 0.007f, 3, seed + 4);

                // Subtle Ingres laid-paper ribs (horizontal wire lines + faint vertical chain lines)
                float wobble = (fbm2(fx * 0.014f, fy * 0.014f, 2, seed + 5) - 0.5f) * 1.4f;
                float laidH = 0.5f + 0.5f * std::sin((fy + wobble) * (2.0f * PI / 5.4f));
                float chainV = std::pow(0.5f + 0.5f * std::cos((fx + wobble * 0.7f) * (2.0f * PI / 64.0f)), 10.0f);

                float t = fine1 * 0.40f + fine2 * 0.24f + med * 0.21f + laidH * 0.11f + chainV * 0.05f;
                t = clampf((t - 0.14f) / 0.74f, 0.0f, 1.0f);
                int idx = y * w + x;
                tooth[idx] = t;

                // Warm archival grey toned paper (~RGB 212, 206, 195)
                float edgeWarm = clampf((std::hypot((fx - w * 0.5f) / w, (fy - h * 0.5f) / h) - 0.34f) * 0.45f, 0.0f, 0.24f);
                float mottling = (macro - 0.5f) * 11.0f + (med - 0.5f) * 4.5f;
                float toothLight = (t - 0.5f) * 8.0f;
                float speck = vnoise2(fx * 0.85f, fy * 0.85f, seed + 9);
                float fiberDip = speck < 0.024f ? -11.0f : 0.0f;

                paperR[idx] = clampf(213.0f + mottling + toothLight + fiberDip - edgeWarm * 9.0f, 168.0f, 236.0f);
                paperG[idx] = clampf(207.0f + mottling * 0.96f + toothLight + fiberDip - edgeWarm * 10.0f, 162.0f, 230.0f);
                paperB[idx] = clampf(196.0f + mottling * 0.90f + toothLight + fiberDip - edgeWarm * 12.0f, 152.0f, 222.0f);
            }
        }
    }

    inline float totalPigment(int x, int y) const {
        int idx = y * w + x;
        return vine[idx] + compressed[idx] * 1.15f + smudged[idx] * 0.88f;
    }

    void drawStroke(const std::vector<Vec2>& pts, const StrokeStyle& st, RNG& rng,
                    const std::vector<float>* perPtPressure = nullptr) {
        if (pts.size() < 2) return;
        std::vector<float> cumLen(pts.size(), 0.0f);
        for (size_t i = 1; i < pts.size(); ++i) cumLen[i] = cumLen[i - 1] + (pts[i] - pts[i - 1]).len();
        float totalLen = cumLen.back();
        if (totalLen < 1.2f) return;

        uint32_t strokeSeed = uint32_t(rng.nextU64() & 0xFFFFF);
        float asym = rng.range(-0.35f, 0.35f);
        float phase = rng.range(0.0f, 20.0f);
        float stepPx = std::max(0.95f, std::min(2.0f, st.width * 0.30f));
        int nSteps = std::max(2, int(totalLen / stepPx));

        size_t segIdx = 0;
        for (int s = 0; s <= nSteps; ++s) {
            float u = float(s) / float(nSteps);
            float dist = u * totalLen;
            while (segIdx + 1 < pts.size() - 1 && cumLen[segIdx + 1] < dist) ++segIdx;
            float segL = std::max(1e-5f, cumLen[segIdx + 1] - cumLen[segIdx]);
            float lt = clampf((dist - cumLen[segIdx]) / segL, 0.0f, 1.0f);

            Vec2 pos = pts[segIdx] + (pts[segIdx + 1] - pts[segIdx]) * lt;
            Vec2 dir = (pts[segIdx + 1] - pts[segIdx]).norm();
            Vec2 perp = dir.perp();

            if (st.jitter > 0.01f) {
                float tr = (vnoise2(u * 9.0f + phase, float(strokeSeed & 255) * 0.13f, strokeSeed) - 0.5f) * 2.0f;
                pos = pos + perp * (tr * st.jitter);
            }

            float taper = 1.0f;
            if (st.taperStart > 1e-3f && u < st.taperStart) taper *= smoothstep(0.0f, st.taperStart, u);
            if (st.taperEnd > 1e-3f && u > 1.0f - st.taperEnd) taper *= smoothstep(1.0f, 1.0f - st.taperEnd, u);
            float ptP = (perPtPressure && perPtPressure->size() == pts.size())
                        ? lerpf((*perPtPressure)[segIdx], (*perPtPressure)[segIdx + 1], lt) : 1.0f;
            float breath = 0.82f + 0.36f * vnoise2(u * 4.5f + phase, 1.7f, strokeSeed + 7);
            float p = clampf(st.pressure * taper * ptP * breath, 0.0f, 1.0f);
            if (p < 0.008f) continue;

            float halfW = std::max(0.65f, st.width * 0.5f * (0.45f + 0.55f * taper));
            int rad = int(std::ceil(halfW)) + 1;
            int x0 = std::max(0, int(pos.x) - rad), x1 = std::min(w - 1, int(pos.x) + rad);
            int y0 = std::max(0, int(pos.y) - rad), y1 = std::min(h - 1, int(pos.y) + rad);

            float normDep = (stepPx / std::max(1.2f, halfW * 1.15f)) * 0.44f;
            if (st.compressed) normDep *= 1.48f;

            for (int py = y0; py <= y1; ++py) {
                for (int px = x0; px <= x1; ++px) {
                    Vec2 d{float(px) + 0.5f - pos.x, float(py) + 0.5f - pos.y};
                    float along = d.dot(dir), across = d.dot(perp);
                    float ua = across / halfW;
                    float ul = along / std::max(1.0f, stepPx * 1.15f);
                    float r2 = ua * ua + ul * ul;
                    if (r2 >= 1.0f) continue;

                    float uaShift = clampf(ua + asym * (1.0f - ua * ua), -1.0f, 1.0f);
                    float prof = (1.0f - r2) * (0.75f + 0.25f * (1.0f - std::abs(uaShift)));
                    if (st.striations > 0.01f && halfW > 1.3f) {
                        float stri = vnoise2(ua * 4.6f + phase, u * 3.5f + float(strokeSeed & 63), strokeSeed + 19);
                        prof *= lerpf(1.0f, 0.25f + 1.15f * stri, st.striations);
                    }

                    int idx = py * w + px;
                    float ridge = tooth[idx];
                    float threshLo = clampf(0.66f - 0.62f * p, 0.0f, 0.85f);
                    float catchTooth = smoothstep(threshLo, clampf(threshLo + 0.34f, 0.1f, 1.0f), ridge);
                    float grainFactor = lerpf(1.0f, 0.14f + 0.86f * catchTooth, st.graininess);

                    float dep = p * prof * grainFactor * normDep;
                    if (dep <= 1e-4f) continue;

                    if (st.compressed) {
                        float cur = compressed[idx];
                        compressed[idx] = clampf(cur + dep * (1.35f - 0.68f * cur), 0.0f, 1.45f);
                    } else {
                        float cur = vine[idx];
                        vine[idx] = clampf(cur + dep * (1.30f - 0.70f * cur), 0.0f, 1.38f);
                    }
                }
            }
        }
    }

    void drawBezierStroke(const Vec2& a, const Vec2& b, const Vec2& c,
                          const StrokeStyle& st, RNG& rng, int segs = 16) {
        std::vector<Vec2> pts;
        pts.reserve(segs + 1);
        for (int i = 0; i <= segs; ++i) pts.push_back(bezier2(a, b, c, float(i) / float(segs)));
        drawStroke(pts, st, rng);
    }

    void smudgePass(const std::vector<float>& mask, Vec2 smudgeDir, int radius, float strength) {
        smudgeDir = smudgeDir.norm();
        Vec2 perp = smudgeDir.perp();
        std::vector<float> newVine = vine;
        std::vector<float> newSmudge = smudged;

        #pragma omp parallel for schedule(static)
        for (int y = radius; y < h - radius; ++y) {
            for (int x = radius; x < w - radius; ++x) {
                int idx = y * w + x;
                float m = mask[idx] * strength;
                if (m < 0.01f) continue;

                float acc = 0.0f, wsum = 0.0f;
                for (int k = -radius; k <= radius; ++k) {
                    float wk = std::exp(-0.5f * std::pow(float(k) / (radius * 0.50f), 2.0f));
                    for (int j = -3; j <= 3; ++j) {
                        float wj = std::exp(-0.5f * std::pow(float(j) / 1.6f, 2.0f));
                        int sx = clampf(float(x) + smudgeDir.x * float(k) + perp.x * float(j), 0.0f, float(w - 1));
                        int sy = clampf(float(y) + smudgeDir.y * float(k) + perp.y * float(j), 0.0f, float(h - 1));
                        int sidx = sy * w + sx;
                        float wt = wk * wj;
                        acc += (vine[sidx] + smudged[sidx]) * wt;
                        wsum += wt;
                    }
                }
                float avg = acc / (wsum + 1e-6f);
                float toothVal = tooth[idx];
                float smudgeMod = 0.76f + 0.34f * toothVal;
                newVine[idx] = vine[idx] * (1.0f - m * 0.58f);
                newSmudge[idx] = clampf(lerpf(smudged[idx], avg * smudgeMod * 1.12f, m * 0.88f), 0.0f, 1.30f);
            }
        }
        vine.swap(newVine);
        smudged.swap(newSmudge);
    }

    void liftHighlight(Vec2 center, float rx, float ry, float angle, float strength) {
        float ca = std::cos(angle), sa = std::sin(angle);
        int rad = int(std::ceil(std::max(rx, ry))) + 2;
        int x0 = std::max(0, int(center.x) - rad), x1 = std::min(w - 1, int(center.x) + rad);
        int y0 = std::max(0, int(center.y) - rad), y1 = std::min(h - 1, int(center.y) + rad);
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                float dx = float(x) + 0.5f - center.x, dy = float(y) + 0.5f - center.y;
                float lx = (dx * ca + dy * sa) / (rx + 1e-4f);
                float ly = (-dx * sa + dy * ca) / (ry + 1e-4f);
                float r2 = lx * lx + ly * ly;
                if (r2 >= 1.0f) continue;
                float f = smoothstep(1.0f, 0.0f, std::sqrt(r2)) * strength;
                int idx = y * w + x;
                vine[idx] *= (1.0f - f);
                smudged[idx] *= (1.0f - f);
                compressed[idx] *= (1.0f - f * 0.92f);
            }
        }
    }

    bool savePNG(const std::string& filename) const {
        FILE* fp = std::fopen(filename.c_str(), "wb");
        if (!fp) return false;
        png_structp pngPtr = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
        if (!pngPtr) { std::fclose(fp); return false; }
        png_infop infoPtr = png_create_info_struct(pngPtr);
        if (!infoPtr) { png_destroy_write_struct(&pngPtr, nullptr); std::fclose(fp); return false; }
        if (setjmp(png_jmpbuf(pngPtr))) {
            png_destroy_write_struct(&pngPtr, &infoPtr); std::fclose(fp); return false;
        }
        png_init_io(pngPtr, fp);
        png_set_IHDR(pngPtr, infoPtr, w, h, 8, PNG_COLOR_TYPE_RGB,
                     PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
        png_write_info(pngPtr, infoPtr);

        std::vector<uint8_t> row(w * 3);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                int idx = y * w + x;
                float pR = paperR[idx], pG = paperG[idx], pB = paperB[idx];
                float aSm = 1.0f - std::exp(-smudged[idx] * 1.55f);
                float aV  = 1.0f - std::exp(-vine[idx] * 1.72f);
                float aC  = 1.0f - std::exp(-compressed[idx] * 2.35f);

                float r = lerpf(pR, 50.0f, aSm * 0.90f);
                float g = lerpf(pG, 48.0f, aSm * 0.90f);
                float b = lerpf(pB, 47.0f, aSm * 0.90f);

                r = lerpf(r, 32.0f, aV * 0.94f);
                g = lerpf(g, 31.0f, aV * 0.94f);
                b = lerpf(b, 30.0f, aV * 0.94f);

                r = lerpf(r, 15.0f, aC * 0.98f);
                g = lerpf(g, 14.0f, aC * 0.98f);
                b = lerpf(b, 14.0f, aC * 0.98f);

                row[x * 3 + 0] = uint8_t(clampf(std::round(r), 0.0f, 255.0f));
                row[x * 3 + 1] = uint8_t(clampf(std::round(g), 0.0f, 255.0f));
                row[x * 3 + 2] = uint8_t(clampf(std::round(b), 0.0f, 255.0f));
            }
            png_write_row(pngPtr, row.data());
        }
        png_write_end(pngPtr, nullptr);
        png_destroy_write_struct(&pngPtr, &infoPtr);
        std::fclose(fp);
        return true;
    }
};

// ---------- Master Vine-Charcoal Sketch Pipeline ----------

struct SketchParams {
    uint64_t seed = 1001;
    Vec2 castShadowDir = Vec2{0.92f, 0.35f}.norm();
    float castShadowIntensity = 1.0f;
    int smudgeRadius = 14;
    float smudgeStrength = 0.82f;
    float shadowMassSmudge = 0.52f;
    float hatchSpacing1 = 9.0f;
    float hatchSpacing2 = 7.0f;
    float hatchSpacing3 = 5.8f;
    float primaryLen = 62.0f;
    float secondaryLen = 42.0f;
    float fineLen = 28.0f;
    float primaryWidth = 7.2f;    // broader velvety vine charcoal!
    float secondaryWidth = 4.2f;
    float fineWidth = 2.2f;
    float crossAngleDeg = 28.0f;
    float contourBoost = 1.0f;
    float furFluff = 0.0f;
    bool strictBoundary = false;  // true for sleek smooth bodies like tree frog!
};

inline void traceFlowStroke(const GuideBuffer& gb, CharcoalCanvas& cv,
                            float sx, float sy, float halfLen, float angleOffsetRad,
                            float minTargetTone, const StrokeStyle& baseStyle,
                            RNG& rng, float maxDeficitRatio = 1.0f,
                            bool allowOutsideBleed = false, bool strictBoundary = false) {
    int ix = int(sx), iy = int(sy);
    if (!gb.inBounds(ix, iy)) return;
    const GuidePixel& startGP = gb.at(ix, iy);
    if (!startGP.hit || startGP.targetTone < minTargetTone || startGP.completion < 0.08f) return;
    if (strictBoundary) {
        int pad = std::max(2, int(baseStyle.width * 0.48f));
        if (!gb.inBounds(ix - pad, iy) || !gb.at(ix - pad, iy).hit ||
            !gb.inBounds(ix + pad, iy) || !gb.at(ix + pad, iy).hit ||
            !gb.inBounds(ix, iy - pad) || !gb.at(ix, iy - pad).hit ||
            !gb.inBounds(ix, iy + pad) || !gb.at(ix, iy + pad).hit) {
            return;
        }
    }

    float curPig = cv.totalPigment(ix, iy);
    float deficit = startGP.targetTone - curPig * 0.76f;
    if (deficit < 0.035f) return;

    float ca = std::cos(angleOffsetRad), sa = std::sin(angleOffsetRad);
    auto sampleDir = [&](float x, float y, Vec2 prevDir) -> Vec2 {
        int gx = clampf(x, 0.0f, float(gb.w - 1));
        int gy = clampf(y, 0.0f, float(gb.h - 1));
        const GuidePixel& gp = gb.at(gx, gy);
        if (!gp.hit) return prevDir;
        Vec2 rot{gp.flow.x * ca - gp.flow.y * sa, gp.flow.x * sa + gp.flow.y * ca};
        if (rot.dot(prevDir) < 0.0f) rot = rot * -1.0f;
        return (prevDir * 0.35f + rot * 0.65f).norm();
    };

    Vec2 initDir = Vec2{startGP.flow.x * ca - startGP.flow.y * sa,
                        startGP.flow.x * sa + startGP.flow.y * ca}.norm();

    const float step = 3.0f;
    int maxStepsEach = std::max(3, int(halfLen / step));
    std::vector<Vec2> fwdPts, bwdPts;
    std::vector<float> fwdP, bwdP;

    auto march = [&](Vec2 startDir, std::vector<Vec2>& outPts, std::vector<float>& outP) {
        Vec2 p{sx, sy}, d = startDir;
        int outCount = 0;
        for (int k = 1; k <= maxStepsEach; ++k) {
            d = sampleDir(p.x, p.y, d);
            float curl = (rng.nextf() - 0.5f) * 0.13f;
            d = Vec2{d.x - d.y * curl, d.y + d.x * curl}.norm();
            Vec2 nextP = p + d * step;
            int gx = int(nextP.x), gy = int(nextP.y);
            if (!gb.inBounds(gx, gy)) break;
            const GuidePixel& gp = gb.at(gx, gy);
            if (!gp.hit) {
                if (strictBoundary || !allowOutsideBleed || ++outCount > 2) break;
                p = nextP;
                outPts.push_back(p);
                outP.push_back(0.20f * startGP.completion);
                continue;
            }
            // When strictBoundary is on (sleek frog skin), stop slightly inside the silhouette
            // so the brush half-width never spills fuzzy hairs over the smooth edge!
            if (strictBoundary) {
                Vec2 lookAhead = nextP + d * std::max(step, baseStyle.width * 0.55f);
                int lx = int(lookAhead.x), ly = int(lookAhead.y);
                if (!gb.inBounds(lx, ly) || !gb.at(lx, ly).hit) break;
            }
            // Prevent bleeding across overlapping anatomical silhouettes
            float zLim = strictBoundary ? 0.16f : 0.26f;
            if (std::abs(gp.z - startGP.z) > zLim) break;
            if (strictBoundary && gp.partId != startGP.partId &&
                ((startGP.partId < 20) != (gp.partId < 20))) break;

            p = nextP;
            float locDef = clampf((gp.targetTone - cv.totalPigment(gx, gy) * 0.62f) / 0.52f, 0.0f, 1.0f);
            float pVal = clampf(gp.targetTone * (0.45f + 0.55f * locDef), 0.0f, 1.0f) * gp.completion;
            if (gp.targetTone < minTargetTone * 0.52f) {
                outPts.push_back(p);
                outP.push_back(pVal * 0.22f);
                break;
            }
            outPts.push_back(p);
            outP.push_back(pVal);
        }
    };

    march(initDir, fwdPts, fwdP);
    march(initDir * -1.0f, bwdPts, bwdP);

    std::vector<Vec2> pts;
    std::vector<float> press;
    pts.reserve(bwdPts.size() + 1 + fwdPts.size());
    press.reserve(pts.capacity());
    for (int i = int(bwdPts.size()) - 1; i >= 0; --i) { pts.push_back(bwdPts[i]); press.push_back(bwdP[i]); }
    pts.push_back({sx, sy});
    press.push_back(clampf(startGP.targetTone * maxDeficitRatio, 0.0f, 1.0f) * startGP.completion);
    for (size_t i = 0; i < fwdPts.size(); ++i) { pts.push_back(fwdPts[i]); press.push_back(fwdP[i]); }

    if (pts.size() < 3) return;
    StrokeStyle st = baseStyle;
    st.pressure *= clampf(0.55f + 0.78f * deficit, 0.28f, 1.25f);
    cv.drawStroke(pts, st, rng, &press);
}

inline void renderCharcoalSketch(const GuideBuffer& gb, CharcoalCanvas& cv, const SketchParams& sp) {
    RNG rng(sp.seed);
    const int W = gb.w, H = gb.h;

    // ---------------------------------------------------------
    // STAGE 1: Rich Smudged Cast Shadow (broad vine charcoal + tortillon smudge!)
    // ---------------------------------------------------------
    {
        std::vector<float> shadowMask(W * H, 0.0f);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const GuidePixel& gp = gb.at(x, y);
                if (gp.castShadow > 0.02f) {
                    shadowMask[y * W + x] = clampf(gp.castShadow * gp.completion * sp.castShadowIntensity, 0.0f, 1.0f);
                }
            }
        }

        // Broad velvety side-of-charcoal sweeps laying down rich cast shadow tone
        for (int pass = 0; pass < 2; ++pass) {
            int stepY = (pass == 0) ? 9 : 11;
            int stepX = (pass == 0) ? 12 : 14;
            for (int y = 10; y < H - 10; y += stepY) {
                for (int x = 10; x < W - 10; x += stepX) {
                    float s = shadowMask[y * W + x];
                    if (s < 0.05f) continue;
                    if (rng.nextf() > clampf(s * 1.55f, 0.15f, 0.95f)) continue;

                    float jx = float(x) + rng.range(-6.0f, 6.0f);
                    float jy = float(y) + rng.range(-5.0f, 5.0f);
                    float len = rng.range(45.0f, 130.0f) * (0.55f + 0.50f * s);
                    float ang = std::atan2(sp.castShadowDir.y, sp.castShadowDir.x) +
                                (pass == 1 ? rng.range(-0.32f, 0.32f) : rng.range(-0.14f, 0.14f));
                    Vec2 dir{std::cos(ang), std::sin(ang)};
                    Vec2 a{jx - dir.x * len * 0.5f, jy - dir.y * len * 0.5f};
                    Vec2 c{jx + dir.x * len * 0.5f, jy + dir.y * len * 0.5f};
                    Vec2 mid = (a + c) * 0.5f + dir.perp() * rng.range(-7.0f, 7.0f);

                    StrokeStyle st;
                    st.width = rng.range(12.0f, 24.0f);
                    st.pressure = clampf(s * rng.range(0.45f, 0.78f), 0.12f, 0.82f);
                    st.graininess = 0.80f;
                    st.striations = 0.58f;
                    st.taperStart = 0.25f;
                    st.taperEnd = 0.30f;
                    st.jitter = 0.65f;
                    cv.drawBezierStroke(a, mid, c, st, rng, 14);
                }
            }
        }

        // Two-pass directional tortillon smudge for unmistakable velvety rubbed charcoal shadow!
        cv.smudgePass(shadowMask, sp.castShadowDir, sp.smudgeRadius, sp.smudgeStrength);
        cv.smudgePass(shadowMask, Vec2{sp.castShadowDir.x * 0.85f + 0.2f, sp.castShadowDir.y * 0.85f - 0.15f}.norm(),
                      std::max(6, sp.smudgeRadius / 2), sp.smudgeStrength * 0.55f);

        // Crisp darker contact-shadow strokes directly underneath paws/feet/contact points
        for (int y = 8; y < H - 8; y += 7) {
            for (int x = 8; x < W - 8; x += 10) {
                float s = shadowMask[y * W + x];
                if (s < 0.45f) continue;
                if (rng.nextf() > 0.65f) continue;
                float jx = float(x) + rng.range(-4.0f, 4.0f);
                float jy = float(y) + rng.range(-3.0f, 3.0f);
                float len = rng.range(26.0f, 68.0f);
                float ang = std::atan2(sp.castShadowDir.y, sp.castShadowDir.x) + rng.range(-0.14f, 0.14f);
                Vec2 dir{std::cos(ang), std::sin(ang)};
                StrokeStyle st;
                st.width = rng.range(5.0f, 11.0f);
                st.pressure = clampf((s - 0.20f) * 0.90f, 0.20f, 0.82f);
                st.graininess = 0.68f;
                st.striations = 0.45f;
                cv.drawBezierStroke({jx - dir.x * len * 0.5f, jy - dir.y * len * 0.5f},
                                    {jx, jy + rng.range(-3.0f, 3.0f)},
                                    {jx + dir.x * len * 0.5f, jy + dir.y * len * 0.5f},
                                    st, rng, 10);
            }
        }
    }

    // ---------------------------------------------------------
    // STAGE 2: Broad Soft Side-of-Charcoal Block-in of Massed Shadow Planes
    // ---------------------------------------------------------
    {
        std::vector<float> bodyShadowMask(W * H, 0.0f);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const GuidePixel& gp = gb.at(x, y);
                if (gp.hit && gp.targetTone > 0.24f) {
                    bodyShadowMask[y * W + x] = smoothstep(0.22f, 0.72f, gp.targetTone) * gp.completion;
                }
            }
        }

        float step = 11.5f;
        for (float y = 12.0f; y < H - 12.0f; y += step) {
            for (float x = 12.0f; x < W - 12.0f; x += step) {
                float jx = x + rng.range(-step * 0.45f, step * 0.45f);
                float jy = y + rng.range(-step * 0.45f, step * 0.45f);
                int ix = clampf(jx, 0.0f, float(W - 1));
                int iy = clampf(jy, 0.0f, float(H - 1));
                const GuidePixel& gp = gb.at(ix, iy);
                if (!gp.hit || gp.targetTone < 0.22f) continue;
                if (rng.nextf() > gp.completion * 0.88f) continue;

                StrokeStyle st;
                st.width = rng.range(11.0f, 20.0f);
                st.pressure = rng.range(0.22f, 0.40f);
                st.graininess = 0.85f;
                st.striations = 0.62f;
                st.taperStart = 0.24f;
                st.taperEnd = 0.26f;
                st.jitter = 0.55f;
                traceFlowStroke(gb, cv, jx, jy, rng.range(30.0f, 60.0f),
                                rng.range(-0.10f, 0.10f), 0.20f, st, rng, 1.0f, false, sp.strictBoundary);
            }
        }

        // Soft velvety vine-charcoal smudge inside massed shadows so darks coalesce before crisp strokes!
        if (sp.shadowMassSmudge > 0.05f) {
            cv.smudgePass(bodyShadowMask, Vec2{0.55f, 0.83f}.norm(), 7, sp.shadowMassSmudge);
        }
    }

    // ---------------------------------------------------------
    // STAGE 3: Primary Broad Form-Following Vine Charcoal Strokes
    // ---------------------------------------------------------
    {
        float step = sp.hatchSpacing1;
        for (int sweep = 0; sweep < 2; ++sweep) {
            float off = sweep * step * 0.5f;
            for (float y = 8.0f + off; y < H - 8.0f; y += step) {
                for (float x = 8.0f + off; x < W - 8.0f; x += step) {
                    float jx = x + rng.range(-step * 0.45f, step * 0.45f);
                    float jy = y + rng.range(-step * 0.45f, step * 0.45f);
                    int ix = clampf(jx, 0.0f, float(W - 1));
                    int iy = clampf(jy, 0.0f, float(H - 1));
                    const GuidePixel& gp = gb.at(ix, iy);
                    if (!gp.hit || gp.targetTone < 0.12f) continue;

                    float prob = smoothstep(0.10f, 0.52f, gp.targetTone) * gp.completion;
                    if (rng.nextf() > prob) continue;

                    StrokeStyle st;
                    st.width = sp.primaryWidth * rng.range(0.75f, 1.35f);
                    st.pressure = rng.range(0.26f, 0.48f);
                    st.graininess = 0.78f;
                    st.striations = 0.54f;
                    st.taperStart = 0.20f;
                    st.taperEnd = 0.24f;
                    st.jitter = 0.42f;

                    float halfL = sp.primaryLen * 0.5f * rng.range(0.65f, 1.35f) * (0.65f + 0.35f * gp.completion);
                    traceFlowStroke(gb, cv, jx, jy, halfL, rng.range(-0.09f, 0.09f), 0.10f, st, rng,
                                    1.0f, sp.furFluff > 0.3f, sp.strictBoundary);
                }
            }
        }
    }

    // ---------------------------------------------------------
    // STAGE 4: Massed Darks & Cross-Contour Hatching in Shadow Cores
    // ---------------------------------------------------------
    {
        float step = sp.hatchSpacing2;
        float crossRad = sp.crossAngleDeg * (PI / 180.0f);
        for (int pass = 0; pass < 2; ++pass) {
            float off = pass * step * 0.5f;
            float sign = (pass == 0) ? 1.0f : -0.40f;
            for (float y = 8.0f + off; y < H - 8.0f; y += step) {
                for (float x = 8.0f + off; x < W - 8.0f; x += step) {
                    float jx = x + rng.range(-step * 0.45f, step * 0.45f);
                    float jy = y + rng.range(-step * 0.45f, step * 0.45f);
                    int ix = clampf(jx, 0.0f, float(W - 1));
                    int iy = clampf(jy, 0.0f, float(H - 1));
                    const GuidePixel& gp = gb.at(ix, iy);
                    if (!gp.hit || gp.targetTone < 0.44f) continue;

                    float prob = smoothstep(0.42f, 0.82f, gp.targetTone) * gp.completion;
                    if (rng.nextf() > prob) continue;

                    StrokeStyle st;
                    st.width = sp.secondaryWidth * rng.range(0.75f, 1.32f);
                    st.pressure = rng.range(0.40f, 0.70f);
                    st.graininess = 0.64f;
                    st.striations = 0.44f;
                    st.taperStart = 0.16f;
                    st.taperEnd = 0.22f;
                    st.jitter = 0.35f;
                    st.compressed = (gp.targetTone > 0.78f && rng.nextf() < 0.38f);

                    float halfL = sp.secondaryLen * 0.5f * rng.range(0.65f, 1.35f);
                    float angOff = (pass == 0 ? crossRad * sign : 0.0f) + rng.range(-0.08f, 0.08f);
                    traceFlowStroke(gb, cv, jx, jy, halfL, angOff, 0.36f, st, rng, 1.0f, false, sp.strictBoundary);
                }
            }
        }
    }

    // ---------------------------------------------------------
    // STAGE 5: Fine Form-Following Expressive Strokes
    // ---------------------------------------------------------
    {
        float step = sp.hatchSpacing3;
        for (float y = 6.0f; y < H - 6.0f; y += step) {
            for (float x = 6.0f; x < W - 6.0f; x += step) {
                float jx = x + rng.range(-step * 0.48f, step * 0.48f);
                float jy = y + rng.range(-step * 0.48f, step * 0.48f);
                int ix = clampf(jx, 0.0f, float(W - 1));
                int iy = clampf(jy, 0.0f, float(H - 1));
                const GuidePixel& gp = gb.at(ix, iy);
                if (!gp.hit || gp.targetTone < 0.22f) continue;

                float deficit = gp.targetTone - cv.totalPigment(ix, iy) * 0.64f;
                float prob = clampf(deficit * 1.05f + gp.roughness * 0.24f + gp.detailWeight * 0.42f, 0.0f, 0.80f) * gp.completion;
                if (rng.nextf() > prob) continue;

                StrokeStyle st;
                st.width = sp.fineWidth * rng.range(0.75f, 1.32f);
                st.pressure = rng.range(0.30f, 0.60f);
                st.graininess = 0.56f;
                st.striations = 0.34f;
                st.taperStart = 0.14f;
                st.taperEnd = 0.28f;
                st.jitter = 0.28f;
                st.compressed = (gp.detailWeight > 0.45f || (gp.targetTone > 0.82f && rng.nextf() < 0.42f));

                float halfL = sp.fineLen * 0.5f * rng.range(0.65f, 1.38f);
                traceFlowStroke(gb, cv, jx, jy, halfL, rng.range(-0.08f, 0.08f),
                                0.18f, st, rng, 1.0f, sp.furFluff > 0.25f, sp.strictBoundary);
            }
        }
    }

    // ---------------------------------------------------------
    // STAGE 6: Lost-and-Found Confident Contour Lines
    // ---------------------------------------------------------
    {
        std::vector<uint8_t> visited(gb.gw * gb.gh, 0);
        for (int gy = 3; gy < gb.gh - 3; gy += 2) {
            for (int gx = 3; gx < gb.gw - 3; gx += 2) {
                const GuidePixel& gp = gb.gAt(gx, gy);
                if (!gp.hit || gp.edgeStrength < 0.46f) continue;
                if (visited[gy * gb.gw + gx]) continue;

                float found = gp.foundFactor * sp.contourBoost;
                if (found < 0.24f) continue;

                std::vector<Vec2> chain;
                std::vector<float> press;
                int cx = gx, cy = gy;
                Vec2 lastDir{0, 0};
                int maxChain = int(rng.range(14.0f, 38.0f));

                for (int s = 0; s < maxChain; ++s) {
                    chain.push_back({(float(cx) + 0.5f) * float(GUIDE_SCALE), (float(cy) + 0.5f) * float(GUIDE_SCALE)});
                    const GuidePixel& cgp = gb.gAt(cx, cy);
                    press.push_back(clampf(cgp.foundFactor * cgp.edgeStrength * sp.contourBoost, 0.0f, 1.0f));

                    for (int dy = -1; dy <= 1; ++dy)
                        for (int dx = -1; dx <= 1; ++dx)
                            if (cx + dx >= 0 && cx + dx < gb.gw && cy + dy >= 0 && cy + dy < gb.gh)
                                visited[(cy + dy) * gb.gw + (cx + dx)] = 1;

                    int bestX = -1, bestY = -1;
                    float bestScore = -1e9f;
                    for (int dy = -2; dy <= 2; ++dy) {
                        for (int dx = -2; dx <= 2; ++dx) {
                            int r2 = dx * dx + dy * dy;
                            if (r2 < 2 || r2 > 5) continue;
                            int nx = cx + dx, ny = cy + dy;
                            if (nx < 2 || nx >= gb.gw - 2 || ny < 2 || ny >= gb.gh - 2) continue;
                            if (visited[ny * gb.gw + nx]) continue;
                            const GuidePixel& ngp = gb.gAt(nx, ny);
                            if (!ngp.hit || ngp.edgeStrength < 0.44f) continue;
                            if (ngp.foundFactor * sp.contourBoost < 0.18f) continue;
                            Vec2 d = Vec2{float(dx), float(dy)}.norm();
                            float align = (lastDir.len() > 0.5f) ? d.dot(lastDir) : 0.5f;
                            if (lastDir.len() > 0.5f && align < 0.25f) continue;
                            float score = ngp.edgeStrength + align * 1.15f;
                            if (score > bestScore) { bestScore = score; bestX = nx; bestY = ny; }
                        }
                    }
                    if (bestX < 0) break;
                    lastDir = Vec2{float(bestX - cx), float(bestY - cy)}.norm();
                    cx = bestX; cy = bestY;
                }

                if (chain.size() < 4) continue;
                std::vector<Vec2> smoothChain = chain;
                for (int iter = 0; iter < 2; ++iter) {
                    for (size_t i = 1; i + 1 < smoothChain.size(); ++i)
                        smoothChain[i] = (smoothChain[i - 1] + smoothChain[i] * 2.0f + smoothChain[i + 1]) * 0.25f;
                }

                Vec2 startDir = (smoothChain[0] - smoothChain[1]).norm();
                Vec2 endDir = (smoothChain.back() - smoothChain[smoothChain.size() - 2]).norm();
                smoothChain.insert(smoothChain.begin(), smoothChain.front() + startDir * rng.range(3.0f, 9.0f));
                press.insert(press.begin(), 0.08f);
                smoothChain.push_back(smoothChain.back() + endDir * rng.range(3.0f, 10.0f));
                press.push_back(0.08f);

                StrokeStyle st;
                st.width = rng.range(2.4f, 4.8f);
                st.pressure = rng.range(0.54f, 0.86f);
                st.graininess = 0.50f;
                st.striations = 0.26f;
                st.taperStart = 0.20f;
                st.taperEnd = 0.24f;
                st.jitter = 0.40f;
                st.compressed = (found > 0.65f);
                cv.drawStroke(smoothChain, st, rng, &press);

                if (found > 0.54f && rng.nextf() < 0.38f) {
                    std::vector<Vec2> restate = smoothChain;
                    Vec2 shift{rng.range(-3.5f, 3.5f), rng.range(-3.5f, 3.5f)};
                    for (auto& pt : restate) pt = pt + shift;
                    StrokeStyle st2 = st;
                    st2.width *= 0.68f;
                    st2.pressure *= 0.40f;
                    st2.compressed = false;
                    st2.graininess = 0.80f;
                    cv.drawStroke(restate, st2, rng, &press);
                }
            }
        }
    }
}

inline void drawCharcoalEye(CharcoalCanvas& cv, Vec2 pos, float rx, float ry,
                            float angle, Vec2 catchlightOffset, float catchlightR,
                            RNG& rng, bool verticalPupil = false, float hoodFraction = 0.0f) {
    float ca = std::cos(angle), sa = std::sin(angle);
    auto rot = [&](float lx, float ly) -> Vec2 {
        return {pos.x + lx * ca - ly * sa, pos.y + lx * sa + ly * ca};
    };

    // Subtle socket shadow halo
    for (int i = 0; i < 5; ++i) {
        std::vector<Vec2> arc;
        float a0 = -PI * 0.90f + rng.range(-0.10f, 0.10f);
        float a1 = -PI * 0.10f + rng.range(-0.10f, 0.10f);
        float radScale = 1.12f + 0.11f * i;
        for (int k = 0; k <= 12; ++k) {
            float a = lerpf(a0, a1, float(k) / 12.0f);
            arc.push_back(rot(std::cos(a) * rx * radScale, std::sin(a) * ry * radScale));
        }
        StrokeStyle st;
        st.width = rng.range(2.0f, 3.8f);
        st.pressure = 0.42f - 0.05f * i;
        st.graininess = 0.60f;
        st.compressed = (i < 2);
        cv.drawStroke(arc, st, rng);
    }

    // Iris/pupil fill
    if (verticalPupil) {
        // Tree frog: luminous light-to-mid iris framed by a crisp dark outer limbus & bold dark pupil!
        cv.liftHighlight(pos, rx * 0.92f, ry * 0.92f, angle, 0.72f);
        // Subtle radial shading inside iris (darker toward top hood)
        for (int r = 0; r < 3; ++r) {
            float frac = lerpf(0.75f, 1.02f, float(r) / 2.0f);
            std::vector<Vec2> loop;
            for (int k = 0; k <= 18; ++k) {
                float a = float(k) / 18.0f * 2.0f * PI;
                float ly = std::sin(a) * ry * frac;
                if (hoodFraction > 0.01f && ly < -ry * (1.0f - hoodFraction)) ly = -ry * (1.0f - hoodFraction);
                loop.push_back(rot(std::cos(a) * rx * frac, ly));
            }
            StrokeStyle st;
            st.width = (r == 2) ? 2.8f : 2.2f;
            st.pressure = (r == 2) ? 0.88f : 0.28f;
            st.graininess = 0.30f;
            st.compressed = (r == 2);
            st.taperStart = 0.04f; st.taperEnd = 0.04f;
            cv.drawStroke(loop, st, rng);
        }
        // Crisp bold vertical/oval dark pupil in center of luminous iris!
        for (int s = -2; s <= 2; ++s) {
            std::vector<Vec2> slit;
            for (int k = 0; k <= 12; ++k) {
                float u = lerpf(-0.66f, 0.70f, float(k) / 12.0f);
                float bulge = std::sqrt(std::max(0.0f, 1.0f - u * u));
                slit.push_back(rot(float(s) * rx * 0.13f * bulge, u * ry));
            }
            StrokeStyle st;
            st.width = std::max(2.6f, rx * 0.22f);
            st.pressure = 0.98f;
            st.graininess = 0.16f;
            st.compressed = true;
            cv.drawStroke(slit, st, rng);
        }
    } else {
        int rings = std::max(4, int(std::max(rx, ry) * 0.52f));
        for (int r = 0; r < rings; ++r) {
            float frac = float(r + 1) / float(rings);
            std::vector<Vec2> loop;
            for (int k = 0; k <= 18; ++k) {
                float a = float(k) / 18.0f * 2.0f * PI;
                float ly = std::sin(a) * ry * frac;
                if (hoodFraction > 0.01f && ly < -ry * (1.0f - hoodFraction)) {
                    ly = -ry * (1.0f - hoodFraction);
                }
                loop.push_back(rot(std::cos(a) * rx * frac, ly));
            }
            StrokeStyle st;
            st.width = std::max(2.0f, (rx / rings) * 2.1f);
            st.pressure = 0.88f;
            st.graininess = 0.26f;
            st.striations = 0.12f;
            st.compressed = true;
            st.taperStart = 0.05f; st.taperEnd = 0.05f;
            cv.drawStroke(loop, st, rng);
        }
    }

    // Crisp dark upper & lower eyelid lines
    {
        std::vector<Vec2> upperLid;
        for (int k = 0; k <= 14; ++k) {
            float a = lerpf(-PI * 0.95f, -PI * 0.05f, float(k) / 14.0f);
            float ly = std::sin(a) * ry * 1.08f;
            if (hoodFraction > 0.01f) ly = std::max(ly, -ry * (1.0f - hoodFraction * 0.85f));
            upperLid.push_back(rot(std::cos(a) * rx * 1.10f, ly));
        }
        StrokeStyle st;
        st.width = 2.8f; st.pressure = 0.96f; st.graininess = 0.22f; st.compressed = true;
        cv.drawStroke(upperLid, st, rng);

        std::vector<Vec2> lowerLid;
        for (int k = 0; k <= 10; ++k) {
            float a = lerpf(PI * 0.12f, PI * 0.88f, float(k) / 10.0f);
            lowerLid.push_back(rot(std::cos(a) * rx * 1.04f, std::sin(a) * ry * 1.04f));
        }
        st.width = 2.0f; st.pressure = 0.72f;
        cv.drawStroke(lowerLid, st, rng);
    }

    // Crisp lifted paper catchlight
    cv.liftHighlight(pos + catchlightOffset, catchlightR, catchlightR * 0.85f, -0.35f, 0.96f);
    cv.liftHighlight(pos - catchlightOffset * 0.80f, catchlightR * 0.58f, catchlightR * 0.42f, 0.35f, 0.42f);
}

} // namespace charcoal
