#pragma once

#include "charcoal_engine.hpp"

namespace charcoal {

inline void renderFrogScene(const std::string& outPath) {
    GuideBuffer gb;
    gb.cam.cx = 575.0f;
    gb.cam.cy = 815.0f;
    gb.cam.scale = 595.0f;
    gb.cam.persp = 0.14f;
    gb.lightDir = Vec3{-0.55f, 0.68f, 0.48f}.norm();

    // Key lifelike tree-frog landmarks in 3D (separated eyes + sleek extended snout!)
    const Vec3 eyeNearPos{0.155f, 0.342f, 0.215f};
    const Vec3 eyeFarPos {0.285f, 0.408f, 0.040f};
    const Vec3 snoutTip  {0.425f, 0.328f, 0.132f};

    // Front near hand wrist & 4 splayed slender fingers with round suction pads hugging near bark
    const Vec3 handNear{0.215f, -0.015f, 0.215f};
    const Vec3 fFingers[4] = {
        {0.340f,  0.075f, 0.170f},
        {0.365f, -0.008f, 0.195f},
        {0.308f, -0.098f, 0.195f},
        {0.205f, -0.128f, 0.180f}
    };
    // Far front hand gripping over top of branch
    const Vec3 handFar{0.345f, 0.142f, -0.032f};
    const Vec3 farFingers[3] = {
        {0.448f, 0.180f, -0.020f},
        {0.468f, 0.125f,  0.018f},
        {0.408f, 0.080f,  0.032f}
    };
    // Hind near foot & 4 long toes wrapping underside of branch
    const Vec3 hindFoot{-0.140f, -0.250f, 0.185f};
    const Vec3 hToes[4] = {
        { 0.032f, -0.205f, 0.190f},
        { 0.010f, -0.292f, 0.172f},
        {-0.070f, -0.352f, 0.145f},
        {-0.172f, -0.362f, 0.105f}
    };

    // Main gnarled diagonal branch sweeping from lower-left to upper-right
    const Vec3 brA{-1.18f, -0.82f, -0.09f};
    const Vec3 brB{ 0.02f, -0.10f,  0.02f};
    const Vec3 brC{ 1.06f,  0.48f, -0.08f};

    // Couple of clean, graceful botanical leaves (2 prominent leaves, zero collisions!)
    // Leaf 1: arching gracefully UP-AND-RIGHT from a slender petiole ahead of the frog
    const Vec3 l1A{ 0.56f, 0.23f, -0.05f};
    const Vec3 l1B{ 0.72f, 0.64f, -0.12f};
    const Vec3 l1C{ 1.00f, 0.84f, -0.20f};

    // Leaf 2: drooping gracefully DOWN-LEFT below the branch, fading unfinished toward bottom
    const Vec3 l2A{-0.40f, -0.34f, -0.07f};
    const Vec3 l2B{-0.64f, -0.68f, -0.12f};
    const Vec3 l2C{-0.34f, -1.06f, -0.20f};

    auto evalFrogScene = [&](const Vec3& p, bool fullAttr) -> SDFSample {
        if ((p - Vec3{0.0f, -0.06f, 0.0f}).len2() > 1.95f * 1.95f) return SDFSample{};

        SDFSample res;

        // 1. DIAGONAL GNARLED BRANCH + SLENDER PETIOLE TWIGS
        {
            Vec3 brTan;
            float brT = 0.0f;
            float dMain = sdBezierTube(p, brA, brB, brC, 0.148f, 0.114f, 0.044f, 10, &brTan, &brT);
            float bark = (fbm3(Vec3{p.x * 4.5f, p.y * 14.0f, p.z * 14.0f}, 3, 55) - 0.5f) * 0.013f;
            float dTwig1 = sdTaperedCapsule(p, Vec3{0.46f, 0.17f, -0.04f}, l1A, 0.022f, 0.013f);
            float dTwig2 = sdTaperedCapsule(p, Vec3{-0.30f, -0.26f, -0.04f}, l2A, 0.025f, 0.013f);
            float dBr = smin(dMain + bark, std::min(dTwig1, dTwig2), 0.020f);

            SDFSample s;
            s.d = dBr;
            s.partId = 20;
            s.albedo = 0.44f;
            s.roughness = 0.85f;
            if (fullAttr) s.flow = brTan;
            res = s;
        }

        // 2. TWO GRACEFUL BOTANICAL LEAVES
        {
            Vec3 fl1, fl2;
            float u1 = 0, v1 = 0, u2 = 0, v2 = 0;
            float dL1 = sdBlade(p, l1A, l1B, l1C, Vec3{-0.18f, 0.15f, 0.97f}.norm(),
                                0.188f, 0.020f, 0.18f, 0.62f, &fl1, &u1, &v1);
            float dL2 = sdBlade(p, l2A, l2B, l2C, Vec3{ 0.18f, -0.10f, 0.98f}.norm(),
                                0.192f, 0.020f, 0.18f, 0.62f, &fl2, &u2, &v2);

            auto addLeaf = [&](float d, int pid, const Vec3& fl, float v, float alb) {
                if (d < res.d) {
                    SDFSample s;
                    s.d = d;
                    s.partId = pid;
                    float midrib = std::exp(-std::pow(v / 0.10f, 2.0f)) * 0.08f;
                    s.albedo = clampf(alb + midrib, 0.30f, 0.86f);
                    s.roughness = 0.35f;
                    if (fullAttr) s.flow = fl;
                    res = s;
                }
            };
            addLeaf(dL1, 21, fl1, v1, 0.58f);
            addLeaf(dL2, 22, fl2, v2, 0.54f);
        }

        // 3. SLEEK SCULPTURAL TREE FROG BODY
        SDFSample frog;
        {
            // Sleek broad triangular-rounded head sloping cleanly into extended snout tip
            float dHead = sdFlatCapsule(p, Vec3{0.09f, 0.250f, 0.132f}, Vec3{0.365f, 0.315f, 0.132f},
                                        Vec3{-0.46f, 0.89f, 0.0f}, 0.145f, 0.086f, 0.092f, 0.048f);
            float dSnout = sdEllipsoid(p, Vec3{0.375f, 0.318f, 0.132f}, Vec3{0.078f, 0.046f, 0.074f});
            // Sleek soft vocal throat sac hugging cleanly toward branch (pale cream underside!)
            float dThroat = sdEllipsoid(p, Vec3{0.185f, 0.218f, 0.132f}, Vec3{0.112f, 0.056f, 0.096f});
            // Smooth gracefully arched back curving to sacral hump & tapered waist
            float dTorso = sdBezierTube(p, Vec3{0.14f, 0.245f, 0.13f},
                                        Vec3{-0.06f, 0.235f, 0.12f},
                                        Vec3{-0.33f, -0.065f, 0.07f},
                                        0.142f, 0.158f, 0.086f, 8);
            float dSacrum = sdEllipsoid(p, Vec3{-0.18f, 0.118f, 0.112f}, Vec3{0.114f, 0.090f, 0.108f});

            float dBody = smin(smin(dHead, dSnout, 0.044f), smin(dThroat, smin(dTorso, dSacrum, 0.052f), 0.055f), 0.055f);

            frog.d = dBody;
            frog.partId = 1;
            // Subtle darker smooth green back transitioning cleanly into pale cream belly & throat
            float bellyMask = smoothstep(0.16f, -0.02f, (p.y - (0.54f * p.x + 0.05f)));
            frog.albedo = lerpf(0.46f, 0.86f, bellyMask);
            frog.roughness = 0.18f;
            if (fullAttr) {
                // Strokes wrap smoothly AROUND the frog's cylindrical body & curved flanks!
                Vec3 spineAxis = Vec3{0.82f, 0.56f, 0.08f}.norm();
                Vec3 centerLine = lerp3(Vec3{-0.30f, -0.05f, 0.08f}, Vec3{0.36f, 0.31f, 0.13f},
                                        clampf((p.x + 0.32f) / 0.70f, 0.0f, 1.0f));
                Vec3 radial = (p - centerLine).norm();
                Vec3 wrap = spineAxis.cross(radial);
                if (wrap.len() < 0.1f) wrap = Vec3{-0.52f, 0.85f, 0.0f};
                frog.flow = wrap.norm();
            }
        }

        // 4. SEPARATED PROPORTIONAL TREE-FROG EYES WITH FLESHY EYELID HOODS!
        {
            float dLidN = sdEllipsoid(p, eyeNearPos + Vec3{-0.008f, 0.008f, -0.012f}, Vec3{0.055f, 0.050f, 0.052f});
            float dLidF = sdEllipsoid(p, eyeFarPos  + Vec3{-0.008f, 0.006f,  0.008f}, Vec3{0.052f, 0.048f, 0.048f});
            SDFSample lids;
            lids.d = std::min(dLidN, dLidF);
            lids.partId = 2;
            lids.albedo = 0.50f;
            lids.roughness = 0.22f;
            lids.detailWeight = 0.50f;
            if (fullAttr) lids.flow = Vec3{0.85f, 0.50f, 0.10f}.norm();
            blendSample(frog, lids, 0.030f);

            float dEyeN = sdSphere(p, eyeNearPos + Vec3{0.004f, -0.004f, 0.008f}, 0.042f);
            float dEyeF = sdSphere(p, eyeFarPos  + Vec3{0.004f, -0.004f, 0.004f}, 0.039f);
            SDFSample eyes;
            eyes.d = std::min(dEyeN, dEyeF);
            eyes.partId = 3;
            eyes.albedo = 0.45f; // luminous iris base!
            eyes.roughness = 0.12f;
            eyes.detailWeight = 1.0f;
            if (fullAttr) eyes.flow = Vec3{0.4f, 0.9f, 0.0f}.norm();
            hardUnion(frog, eyes);
        }

        // 5. NEAR FRONT ARM + SPLAYED FINGERS + ROUND SUCTION TOE PADS
        {
            float dUpper = sdTaperedCapsule(p, Vec3{0.065f, 0.165f, 0.200f}, Vec3{0.050f, 0.032f, 0.252f}, 0.045f, 0.036f);
            float dFore  = sdTaperedCapsule(p, Vec3{0.050f, 0.032f, 0.252f}, handNear, 0.036f, 0.028f);
            float dArm = smin(dUpper, dFore, 0.022f);

            float dFing = 1e6f;
            for (int i = 0; i < 4; ++i) {
                Vec3 mid = lerp3(handNear, fFingers[i], 0.55f) + Vec3{0.0f, 0.0f, 0.025f};
                float df = sdBezierTube(p, handNear, mid, fFingers[i], 0.015f, 0.012f, 0.010f, 4);
                float dPad = sdEllipsoid(p, fFingers[i], Vec3{0.024f, 0.023f, 0.015f});
                dFing = std::min(dFing, smin(df, dPad, 0.008f));
            }
            SDFSample s;
            s.d = smin(dArm, dFing, 0.014f);
            s.partId = 4;
            s.albedo = 0.60f;
            s.roughness = 0.22f;
            s.detailWeight = (dFing < dArm) ? 0.85f : 0.20f;
            if (fullAttr) {
                s.flow = (dFing < dArm) ? Vec3{0.78f, -0.55f, -0.2f}.norm()
                                        : Vec3{0.45f, 0.88f, 0.15f}.norm();
            }
            blendSample(frog, s, 0.024f);
        }

        // 6. FAR FRONT ARM + FINGERS GRIPPING TOP OF BRANCH
        {
            float dArm = sdTaperedCapsule(p, Vec3{0.15f, 0.19f, 0.02f}, handFar, 0.038f, 0.026f);
            float dFing = 1e6f;
            for (int i = 0; i < 3; ++i) {
                float df = sdTaperedCapsule(p, handFar, farFingers[i], 0.014f, 0.010f);
                float dPad = sdEllipsoid(p, farFingers[i], Vec3{0.022f, 0.021f, 0.014f});
                dFing = std::min(dFing, smin(df, dPad, 0.007f));
            }
            SDFSample s;
            s.d = smin(dArm, dFing, 0.012f);
            s.partId = 5;
            s.albedo = 0.54f;
            s.roughness = 0.25f;
            s.detailWeight = (dFing < dArm) ? 0.75f : 0.15f;
            if (fullAttr) s.flow = Vec3{0.85f, -0.45f, 0.20f}.norm();
            blendSample(frog, s, 0.020f);
        }

        // 7. NEAR FOLDED Z-SHAPED HIND LEG (THIGH -> KNEE -> SHIN -> ANKLE -> SPLAYED TOES WITH PADS!)
        {
            const Vec3 hip  {-0.275f, -0.025f, 0.135f};
            const Vec3 knee {-0.025f,  0.062f, 0.252f};
            const Vec3 ankle{-0.305f, -0.145f, 0.215f};

            float dThigh = sdFlatCapsule(p, hip, knee, Vec3{0, 0, 1}, 0.075f, 0.064f, 0.066f, 0.054f);
            float dShin  = sdTaperedCapsule(p, knee, ankle, 0.052f, 0.035f);
            float dTars  = sdTaperedCapsule(p, ankle, hindFoot, 0.033f, 0.026f);

            float dToes = 1e6f;
            for (int i = 0; i < 4; ++i) {
                Vec3 mid = lerp3(hindFoot, hToes[i], 0.55f) + Vec3{0.0f, -0.015f, 0.028f};
                float dt = sdBezierTube(p, hindFoot, mid, hToes[i], 0.014f, 0.011f, 0.009f, 4);
                float dPad = sdEllipsoid(p, hToes[i], Vec3{0.024f, 0.023f, 0.015f});
                dToes = std::min(dToes, smin(dt, dPad, 0.008f));
            }
            SDFSample s;
            s.d = smin(smin(dThigh, dShin, 0.018f), smin(dTars, dToes, 0.014f), 0.018f);
            s.partId = 6;
            s.albedo = 0.56f;
            s.roughness = 0.20f;
            s.detailWeight = (dToes < dTars) ? 0.85f : 0.25f;
            if (fullAttr) {
                s.flow = (dToes < dTars) ? Vec3{0.75f, -0.60f, -0.15f}.norm()
                                         : Vec3{-0.35f, 0.92f, 0.12f}.norm();
            }
            blendSample(frog, s, 0.026f);
        }

        // 8. FAR HIND LEG (tucked subtly behind lower branch)
        {
            float dFarThigh = sdTaperedCapsule(p, Vec3{-0.30f, -0.06f, -0.01f}, Vec3{-0.18f, -0.02f, -0.11f}, 0.056f, 0.044f);
            float dFarShin  = sdTaperedCapsule(p, Vec3{-0.18f, -0.02f, -0.11f}, Vec3{-0.36f, -0.22f, -0.06f}, 0.042f, 0.026f);
            SDFSample s;
            s.d = smin(dFarThigh, dFarShin, 0.015f);
            s.partId = 7;
            s.albedo = 0.48f;
            s.roughness = 0.25f;
            if (fullAttr) s.flow = Vec3{-0.35f, 0.92f, 0.0f}.norm();
            blendSample(frog, s, 0.022f);
        }

        hardUnion(res, frog);
        return res;
    };

    // Velvety smudged cast shadow directly on bark + soft atmospheric shadow under branch
    auto evalCastShadow = [&](float px, float py, const GuidePixel& gp) -> float {
        Vec2 b0 = gb.cam.project(brA);
        Vec2 b2 = gb.cam.project(brC);
        Vec2 bVec = b2 - b0;
        float bLen = bVec.len();
        Vec2 bDir = bVec / bLen;
        Vec2 bDown = Vec2{-bDir.y, bDir.x};
        if (bDown.y < 0.0f) bDown = bDown * -1.0f;

        Vec2 rel = Vec2{px, py} - b0;
        float t = rel.dot(bDir) / bLen;
        float perpDist = rel.dot(bDown);

        float alongFrog = smoothstep(0.18f, 0.36f, t) * smoothstep(0.80f, 0.54f, t);
        float belowBand = smoothstep(14.0f, 48.0f, perpDist) * smoothstep(145.0f, 52.0f, perpDist);
        float noiseM = 0.74f + 0.52f * fbm2(px * 0.009f, py * 0.012f, 3, 512);

        if (gp.hit && gp.partId != 20) return 0.0f;
        if (gp.hit && gp.partId == 20) {
            float onBark = smoothstep(0.24f, 0.40f, t) * smoothstep(0.75f, 0.54f, t) *
                           smoothstep(-35.0f, 40.0f, perpDist);
            return clampf(onBark * 0.68f * noiseM, 0.0f, 0.78f);
        }
        return clampf(alongFrog * belowBand * 0.78f * noiseM, 0.0f, 0.84f);
    };

    // Unfinished sketch fade-out toward outer branch tips, far leaf tips, and edges of sheet
    auto evalCompletion = [&](float px, float py) -> float {
        float n = (fbm2(px * 0.006f, py * 0.006f, 3, 811) - 0.5f) * 0.30f;
        float leftFade   = smoothstep(80.0f, 290.0f, px + n * 175.0f);
        float rightFade  = smoothstep(1155.0f, 940.0f, px + n * 175.0f);
        float bottomFade = smoothstep(1450.0f, 1180.0f, py + n * 185.0f);
        float topFade    = smoothstep(125.0f, 310.0f, py + n * 150.0f);
        return clampf(leftFade * rightFade * bottomFade * topFade, 0.05f, 1.0f);
    };

    ShadingParams shP;
    shP.toneGain = 0.98f;
    shP.contrast = 1.12f;
    shP.paperCutLow = 0.07f;
    shP.paperCutHigh = 0.92f;
    shP.minAlbedoFloor = 0.16f; // delicate airy halftone across smooth dorsal back while crown highlights remain pure paper!
    renderGuideBuffer(gb, evalFrogScene, evalCastShadow, evalCompletion, 1.4f, -1.2f, shP);

    // Give the frog's sleek lit dorsal silhouette & leaf rims a delicate, genuine lost-and-found edge
    // right on the TRUE 3D surface boundary (so the back and leaf outlines read cleanly without floating lines!)
    for (int gy = 2; gy < gb.gh - 2; ++gy) {
        float fy = (float(gy) + 0.5f) * float(GUIDE_SCALE);
        for (int gx = 2; gx < gb.gw - 2; ++gx) {
            float fx = (float(gx) + 0.5f) * float(GUIDE_SCALE);
            GuidePixel& gp = gb.gAt(gx, gy);
            if (!gp.hit || gp.edgeStrength < 0.65f) continue;
            float n = fbm2(fx * 0.014f, fy * 0.014f, 3, 991);
            if (gp.partId == 1 || gp.partId == 6) {
                // Frog dorsal back & thigh: organically broken lost-and-found contour (breathes in light, found in curves!)
                float minFound = smoothstep(0.32f, 0.72f, n) * 0.44f * gp.completion;
                gp.foundFactor = std::max(gp.foundFactor, minFound);
            } else if (gp.partId == 21 || gp.partId == 22) {
                // Botanical leaf edges: delicate lost-and-found rim
                float minFound = smoothstep(0.28f, 0.70f, n) * 0.42f * gp.completion;
                gp.foundFactor = std::max(gp.foundFactor, minFound);
            }
        }
    }

    CharcoalCanvas cv(202);
    RNG rng(30361);

    // STAGE 0: Light gestural branch construction lines fading off unfinished at ends!
    {
        StrokeStyle gst;
        gst.width = 2.2f; gst.pressure = 0.22f; gst.graininess = 0.85f;
        gst.striations = 0.35f; gst.taperStart = 0.28f; gst.taperEnd = 0.34f;

        Vec2 pA = gb.cam.project(brA), pB = gb.cam.project(brB), pC = gb.cam.project(brC);
        cv.drawBezierStroke(pA + Vec2{-40, 22}, pB + Vec2{0, -34}, pC + Vec2{36, -20}, gst, rng, 20);
        cv.drawBezierStroke(pA + Vec2{-24, 68}, pB + Vec2{14, 46}, pC + Vec2{24, 14}, gst, rng, 20);
    }

    // Core charcoal sketch pipeline — sleek velvety cross-contour strokes cleanly inside amphibian silhouette!
    SketchParams sp;
    sp.seed = 30362;
    sp.castShadowDir = Vec2{0.85f, -0.52f}.norm();
    sp.castShadowIntensity = 1.15f;
    sp.smudgeRadius = 18;
    sp.smudgeStrength = 0.88f;
    sp.shadowMassSmudge = 0.64f;
    sp.hatchSpacing1 = 7.2f;
    sp.hatchSpacing2 = 6.0f;
    sp.hatchSpacing3 = 5.4f;
    sp.primaryLen = 46.0f;
    sp.secondaryLen = 34.0f;
    sp.fineLen = 22.0f;
    sp.primaryWidth = 5.2f;
    sp.secondaryWidth = 3.2f;
    sp.fineWidth = 1.9f;
    sp.crossAngleDeg = 28.0f;
    sp.contourBoost = 1.15f;
    sp.furFluff = 0.0f;
    sp.strictBoundary = true; // silky smooth amphibian edges — zero fuzz!
    renderCharcoalSketch(gb, cv, sp);

    // STAGE 7: Botanical Leaf Veins, Bark Fissures & Lifelike Frog Focal Accents!
    {
        // 1. Crisp botanical leaf midribs (stopping cleanly inside tip!) & graceful curved lateral veins
        auto drawLeafDetails = [&](const Vec3& a, const Vec3& b, const Vec3& c, float widthScale, float alpha) {
            std::vector<Vec2> midPts;
            for (int i = 0; i <= 14; ++i) {
                float t = float(i) / 14.0f * 0.93f;
                midPts.push_back(gb.cam.project(bezier3(a, b, c, t)));
            }
            StrokeStyle mst;
            mst.width = 2.3f; mst.pressure = 0.66f * alpha; mst.graininess = 0.44f;
            mst.taperEnd = 0.45f; mst.compressed = (alpha > 0.7f);
            cv.drawStroke(midPts, mst, rng);

            StrokeStyle vst;
            vst.width = 1.4f; vst.pressure = 0.40f * alpha; vst.graininess = 0.56f; vst.taperEnd = 0.62f;
            for (int k = 2; k <= 10; k += 2) {
                float t = float(k) / 14.0f;
                Vec3 p3 = bezier3(a, b, c, t);
                Vec3 tan3 = bezier3Deriv(a, b, c, t).norm();
                Vec3 side3 = tan3.cross(Vec3{0, 0, 1}).norm();
                float wEnv = std::sin(t * PI) * widthScale;
                for (float sgn : {-1.0f, 1.0f}) {
                    Vec2 p0 = gb.cam.project(p3);
                    Vec2 p1 = gb.cam.project(p3 + side3 * (sgn * wEnv * 0.52f) + tan3 * (wEnv * 0.25f));
                    Vec2 p2 = gb.cam.project(p3 + side3 * (sgn * wEnv * 0.84f) + tan3 * (wEnv * 0.54f));
                    cv.drawBezierStroke(p0, p1, p2, vst, rng, 8);
                }
            }
        };
        drawLeafDetails(l1A, l1B, l1C, 0.168f, 0.90f);
        drawLeafDetails(l2A, l2B, l2C, 0.172f, 0.68f);

        // 3. Bark grain fissures along branch
        StrokeStyle barkSt;
        barkSt.width = 2.4f; barkSt.pressure = 0.52f; barkSt.graininess = 0.68f; barkSt.striations = 0.48f;
        for (int i = 0; i < 28; ++i) {
            float t0 = rng.range(0.12f, 0.86f);
            float t1 = clampf(t0 + rng.range(0.06f, 0.16f), 0.0f, 0.96f);
            float offY = rng.range(-0.072f, 0.062f);
            Vec3 p0 = bezier3(brA, brB, brC, t0) + Vec3{0, offY, 0.08f};
            Vec3 pm = bezier3(brA, brB, brC, 0.5f * (t0 + t1)) + Vec3{0, offY + rng.range(-0.015f, 0.015f), 0.08f};
            Vec3 p1 = bezier3(brA, brB, brC, t1) + Vec3{0, offY, 0.08f};
            Vec2 s0 = gb.cam.project(p0);
            int ix = clampf(s0.x, 0.0f, float(gb.w - 1)), iy = clampf(s0.y, 0.0f, float(gb.h - 1));
            if (!gb.at(ix, iy).hit || gb.at(ix, iy).partId != 20) continue;
            barkSt.pressure = rng.range(0.30f, 0.68f) * gb.at(ix, iy).completion;
            barkSt.compressed = (offY < -0.025f);
            cv.drawBezierStroke(s0, gb.cam.project(pm), gb.cam.project(p1), barkSt, rng, 10);
        }

        // 4. LUMINOUS LIFELIKE TREE-FROG EYES (Separated, hooded, bright iris ring, bold dark pupil, catchlight!)
        Vec2 eN = gb.cam.project(eyeNearPos + Vec3{0.004f, -0.004f, 0.008f});
        Vec2 eF = gb.cam.project(eyeFarPos  + Vec3{0.004f, -0.004f, 0.004f});
        drawCharcoalEye(cv, eN, 19.0f, 17.5f, -0.25f, Vec2{-6.5f, -5.0f}, 5.2f, rng, true, 0.22f);
        drawCharcoalEye(cv, eF, 14.5f, 15.0f, -0.18f, Vec2{-4.5f, -4.5f}, 4.0f, rng, true, 0.22f);

        // 5. Delicate sleek frog mouth cleft, tiny crisp nostril & tympanum ring
        StrokeStyle crisp;
        crisp.width = 2.6f; crisp.pressure = 0.90f; crisp.graininess = 0.22f; crisp.compressed = true;
        Vec2 sn2 = gb.cam.project(snoutTip);
        Vec2 mouthMid = gb.cam.project(Vec3{0.25f, 0.255f, 0.205f});
        Vec2 mouthEnd = gb.cam.project(Vec3{0.105f, 0.215f, 0.215f});
        cv.drawBezierStroke(sn2 + Vec2{-4, 10}, mouthMid + Vec2{0, 6}, mouthEnd + Vec2{0, 4}, crisp, rng, 12);

        Vec2 nos = gb.cam.project(Vec3{0.382f, 0.345f, 0.175f});
        cv.drawBezierStroke(nos + Vec2{-3, -1}, nos, nos + Vec2{3, 2}, crisp, rng, 4);

        {
            Vec2 tymp = eN + Vec2{-32.0f, 22.0f};
            std::vector<Vec2> arc;
            for (int k = 0; k <= 10; ++k) {
                float a = lerpf(-0.5f, 1.9f, float(k) / 10.0f);
                arc.push_back(tymp + Vec2{std::cos(a) * 13.0f, std::sin(a) * 12.0f});
            }
            StrokeStyle tst; tst.width = 1.8f; tst.pressure = 0.44f; tst.graininess = 0.48f;
            cv.drawStroke(arc, tst, rng);
        }

        // 6. Crisp dark gripping crescents under every round adhesive toe pad + tiny moist paper glint!
        auto drawPadAccent = [&](const Vec3& pad3) {
            Vec2 p2 = gb.cam.project(pad3);
            std::vector<Vec2> rim;
            for (int k = 0; k <= 12; ++k) {
                float a = lerpf(-0.12f, PI * 1.12f, float(k) / 12.0f);
                rim.push_back(p2 + Vec2{std::cos(a) * 14.5f, std::sin(a) * 12.5f});
            }
            StrokeStyle pst;
            pst.width = 2.6f; pst.pressure = 0.94f; pst.graininess = 0.20f; pst.compressed = true;
            cv.drawStroke(rim, pst, rng);
            cv.liftHighlight(p2 + Vec2{-3.8f, -3.5f}, 4.8f, 3.4f, -0.3f, 0.72f);
        };
        for (int i = 0; i < 4; ++i) drawPadAccent(fFingers[i]);
        for (int i = 0; i < 3; ++i) drawPadAccent(farFingers[i]);
        for (int i = 0; i < 4; ++i) drawPadAccent(hToes[i]);

        // 7. Clean moist dorsal paper sheen along back & upper folded thigh
        cv.liftHighlight(gb.cam.project(Vec3{0.02f, 0.30f, 0.16f}), 44.0f, 12.0f, -0.45f, 0.44f);
        cv.liftHighlight(gb.cam.project(Vec3{-0.11f, 0.10f, 0.22f}), 28.0f, 9.0f, -0.35f, 0.38f);
    }

    cv.savePNG(outPath);
}

} // namespace charcoal
