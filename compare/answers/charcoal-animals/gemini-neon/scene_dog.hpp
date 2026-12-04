#pragma once

#include "charcoal_engine.hpp"

namespace charcoal {

inline void renderDogScene(const std::string& outPath) {
    GuideBuffer gb;
    gb.cam.cx = 625.0f;
    gb.cam.cy = 790.0f;
    gb.cam.scale = 525.0f;
    gb.cam.persp = 0.15f;
    gb.lightDir = Vec3{-0.58f, 0.62f, 0.52f}.norm();

    // Key 3D canine anatomical landmarks
    const Vec3 nosePos{-0.495f, 0.555f, 0.525f};
    const Vec3 eyeFar{-0.335f, 0.665f, 0.415f};
    const Vec3 eyeNear{-0.135f, 0.648f, 0.458f};
    // Compact plush paws grounded cleanly under vertical forearms
    const Vec3 pawNearCenter{-0.13f, -0.845f, 0.34f};
    const Vec3 pawFarCenter{-0.38f, -0.825f, 0.19f};
    const Vec3 hindPawCenter{0.21f, -0.865f, 0.16f};

    auto evalDog = [&](const Vec3& p, bool fullAttr) -> SDFSample {
        if ((p - Vec3{0.05f, -0.05f, 0.08f}).len2() > 1.72f * 1.72f) return SDFSample{};

        float furMacro = (fbm3(p * 7.2f, 3, 11) - 0.5f) * 0.028f;
        float furFine  = (vnoise3(p * 18.0f, 23) - 0.5f) * 0.012f;
        float furDisp  = furMacro + furFine;

        SDFSample res;

        // 1. CRANIUM / SKULL
        {
            SDFSample s;
            s.d = sdEllipsoid(p, Vec3{-0.14f, 0.685f, 0.21f}, Vec3{0.220f, 0.205f, 0.230f}) + furDisp * 0.85f;
            s.partId = 1;
            s.albedo = 0.60f;
            s.roughness = 0.78f;
            if (fullAttr) {
                Vec3 rel = p - Vec3{-0.26f, 0.64f, 0.36f};
                s.flow = Vec3{rel.x * 0.55f, -0.45f + rel.y * 0.80f, -0.35f}.norm();
            }
            res = s;
        }

        // 2. FULLER MUZZLE / SNOUT + SHAGGY MUSTACHE & BEARD
        {
            float t = 0.0f;
            float dMuz = sdFlatCapsule(p, Vec3{-0.20f, 0.595f, 0.30f}, Vec3{-0.445f, 0.545f, 0.480f},
                                       Vec3{0, 1, 0}, 0.125f, 0.095f, 0.112f, 0.082f, &t);
            // Round fuller terrier mustache & scruffy chin beard
            float dMustL = sdEllipsoid(p, Vec3{-0.42f, 0.495f, 0.46f}, Vec3{0.085f, 0.068f, 0.082f});
            float dMustR = sdEllipsoid(p, Vec3{-0.33f, 0.480f, 0.44f}, Vec3{0.095f, 0.072f, 0.085f});
            float dBeard = sdTaperedCapsule(p, Vec3{-0.39f, 0.470f, 0.45f}, Vec3{-0.26f, 0.385f, 0.36f}, 0.082f, 0.062f);
            float dCheekR = sdEllipsoid(p, Vec3{0.02f, 0.545f, 0.24f}, Vec3{0.132f, 0.120f, 0.120f});
            float dCheekL = sdEllipsoid(p, Vec3{-0.31f, 0.540f, 0.23f}, Vec3{0.105f, 0.095f, 0.105f});

            float dScruff = smin(dMuz, smin(smin(dMustL, dMustR, 0.045f), smin(dBeard, smin(dCheekR, dCheekL, 0.05f), 0.045f), 0.05f), 0.055f);
            SDFSample s;
            s.d = dScruff + furDisp * 1.35f;
            s.partId = 2;
            s.albedo = lerpf(0.64f, 0.56f, t * 0.5f);
            s.roughness = 0.88f;
            if (fullAttr) {
                s.flow = Vec3{p.x > -0.22f ? 0.35f : -0.22f, -0.90f, 0.10f}.norm();
            }
            blendSample(res, s, 0.060f);
        }

        // 3. TWO GENTLE SHAGGY TERRIER EYEBROWS (softly blended, warm friendly expression)
        {
            float dBrowR = sdTaperedCapsule(p, Vec3{-0.175f, 0.720f, 0.405f}, Vec3{-0.045f, 0.710f, 0.365f}, 0.026f, 0.022f);
            float dBrowL = sdTaperedCapsule(p, Vec3{-0.380f, 0.722f, 0.340f}, Vec3{-0.285f, 0.730f, 0.382f}, 0.022f, 0.024f);
            SDFSample s;
            s.d = std::min(dBrowR, dBrowL) + furDisp * 0.90f;
            s.partId = 4;
            s.albedo = 0.62f;
            s.roughness = 0.85f;
            if (fullAttr) {
                s.flow = Vec3{p.x > -0.24f ? 0.82f : -0.80f, -0.35f, 0.20f}.norm();
            }
            blendSample(res, s, 0.036f);
        }

        // 4. WET DARK CANINE NOSE PAD
        {
            SDFSample s;
            s.d = sdEllipsoid(p, nosePos, Vec3{0.058f, 0.046f, 0.050f});
            s.partId = 5;
            s.albedo = 0.10f;
            s.roughness = 0.15f;
            s.detailWeight = 1.0f;
            if (fullAttr) s.flow = Vec3{0.4f, -0.8f, 0.3f}.norm();
            blendSample(res, s, 0.015f);
        }

        // 5. EYES (naturally tucked into shaggy sockets!)
        {
            float dEyeR = sdSphere(p, eyeNear, 0.038f);
            float dEyeL = sdSphere(p, eyeFar, 0.035f);
            SDFSample s;
            s.d = std::min(dEyeR, dEyeL);
            s.partId = 6;
            s.albedo = 0.06f;
            s.roughness = 0.10f;
            s.detailWeight = 1.0f;
            if (fullAttr) s.flow = Vec3{0.7f, -0.7f, 0.0f}.norm();
            hardUnion(res, s);
        }

        // 6. NATURAL TRIANGULAR-TIPPED HALF-FOLDED TERRIER EARS
        {
            // Near (right) ear: rises from right crown and drapes forward-down into a soft triangular tip
            float dEarRBase = sdFlatCapsule(p, Vec3{0.01f, 0.78f, 0.16f}, Vec3{0.125f, 0.905f, 0.13f},
                                            Vec3{0, 0, 1}, 0.072f, 0.082f, 0.028f, 0.026f);
            float dEarRFlap = sdFlatCapsule(p, Vec3{0.125f, 0.905f, 0.13f}, Vec3{0.195f, 0.585f, 0.24f},
                                            Vec3{0.5f, 0.0f, 0.85f}, 0.086f, 0.030f, 0.026f, 0.016f);
            float dEarR = smin(dEarRBase, dEarRFlap, 0.032f) + furDisp * 1.15f;

            // Far (left) ear: rises from left crown and tips outward-left softly
            float dEarLBase = sdFlatCapsule(p, Vec3{-0.26f, 0.80f, 0.12f}, Vec3{-0.365f, 0.945f, 0.08f},
                                            Vec3{0, 0, 1}, 0.065f, 0.076f, 0.026f, 0.024f);
            float dEarLFlap = sdFlatCapsule(p, Vec3{-0.365f, 0.945f, 0.08f}, Vec3{-0.475f, 0.775f, 0.17f},
                                            Vec3{-0.4f, 0.0f, 0.9f}, 0.076f, 0.028f, 0.024f, 0.015f);
            float dEarL = smin(dEarLBase, dEarLFlap, 0.032f) + furDisp * 1.10f;

            SDFSample s;
            s.d = std::min(dEarR, dEarL);
            s.partId = (dEarR < dEarL) ? 7 : 8;
            s.albedo = 0.42f;
            s.roughness = 0.88f;
            if (fullAttr) {
                s.flow = (dEarR < dEarL) ? Vec3{0.20f, -0.95f, 0.18f}.norm()
                                         : Vec3{-0.42f, -0.86f, 0.20f}.norm();
            }
            blendSample(res, s, 0.032f);
        }

        // 7. NECK, SHAGGY CHEST RUFF, RIBCAGE & SEATED BACK/RUMP
        {
            float dNeck = sdTaperedCapsule(p, Vec3{-0.06f, 0.52f, 0.14f}, Vec3{0.03f, 0.21f, 0.08f}, 0.172f, 0.225f);
            float dRuff = sdEllipsoid(p, Vec3{-0.12f, 0.21f, 0.20f}, Vec3{0.195f, 0.21f, 0.185f});
            Vec3 chestU = Vec3{0.88f, 0.47f, 0.0f}.norm();
            Vec3 chestV = Vec3{-0.47f, 0.88f, 0.0f}.norm();
            float dChest = sdEllipsoidBasis(p, Vec3{-0.01f, -0.02f, 0.05f}, chestU, chestV, Vec3{0, 0, 1},
                                            Vec3{0.265f, 0.350f, 0.260f});
            float dSpine = sdBezierTube(p, Vec3{0.06f, 0.18f, -0.02f},
                                        Vec3{0.23f, -0.22f, -0.10f},
                                        Vec3{0.32f, -0.61f, -0.14f},
                                        0.220f, 0.252f, 0.250f, 6);
            float dBelly = sdTaperedCapsule(p, Vec3{-0.04f, -0.20f, 0.04f}, Vec3{0.18f, -0.58f, -0.06f},
                                            0.205f, 0.195f);

            float dBody = smin(smin(dNeck, dRuff, 0.09f), smin(dChest, smin(dSpine, dBelly, 0.08f), 0.10f), 0.09f);
            SDFSample s;
            s.d = dBody + furDisp * 1.25f;
            s.partId = 9;
            float backDark = smoothstep(-0.08f, 0.34f, p.x) * smoothstep(-0.50f, 0.26f, p.y);
            s.albedo = lerpf(0.64f, 0.42f, backDark * 0.72f);
            s.roughness = 0.86f;
            if (fullAttr) {
                float sideMix = smoothstep(-0.15f, 0.28f, p.x);
                s.flow = lerp3(Vec3{-0.18f, -0.96f, 0.12f}, Vec3{0.34f, -0.91f, -0.15f}, sideMix).norm();
            }
            blendSample(res, s, 0.075f);
        }

        // 8. STURDY FLUFFY NEAR (RIGHT) FRONT LEG & COMPACT ROUNDED PAW
        {
            float dUpper = sdTaperedCapsule(p, Vec3{0.05f, 0.16f, 0.18f}, Vec3{0.08f, -0.18f, 0.19f}, 0.132f, 0.104f);
            // Straight sturdy shaggy forearm!
            float dFore  = sdTaperedCapsule(p, Vec3{0.08f, -0.18f, 0.19f}, Vec3{-0.05f, -0.78f, 0.27f}, 0.102f, 0.080f);
            // Compact rounded furry canine paw resting flat on ground!
            float dPaw   = sdEllipsoid(p, pawNearCenter, Vec3{0.095f, 0.058f, 0.110f});
            float dLeg   = smin(smin(dUpper, dFore, 0.048f), dPaw, 0.036f);
            SDFSample s;
            s.d = dLeg + furDisp * 1.05f;
            s.partId = 10;
            s.albedo = 0.58f; // subtle natural midtone so forearm doesn't look stark white!
            s.roughness = 0.84f;
            s.detailWeight = smoothstep(-0.76f, -0.88f, p.y) * 0.60f;
            if (fullAttr) {
                s.flow = (p.y < -0.78f) ? Vec3{-0.55f, -0.75f, 0.35f}.norm()
                                        : Vec3{-0.18f, -0.97f, 0.12f}.norm();
            }
            blendSample(res, s, 0.045f);
        }

        // 9. STURDY FLUFFY FAR (LEFT) FRONT LEG & COMPACT ROUNDED PAW
        {
            float dUpper = sdTaperedCapsule(p, Vec3{-0.18f, 0.10f, 0.08f}, Vec3{-0.21f, -0.22f, 0.09f}, 0.120f, 0.094f);
            float dFore  = sdTaperedCapsule(p, Vec3{-0.21f, -0.22f, 0.09f}, Vec3{-0.31f, -0.76f, 0.14f}, 0.092f, 0.072f);
            float dPaw   = sdEllipsoid(p, pawFarCenter, Vec3{0.086f, 0.054f, 0.096f});
            float dLeg   = smin(smin(dUpper, dFore, 0.045f), dPaw, 0.032f);
            SDFSample s;
            s.d = dLeg + furDisp * 1.00f;
            s.partId = 11;
            s.albedo = 0.54f;
            s.roughness = 0.82f;
            s.detailWeight = smoothstep(-0.74f, -0.86f, p.y) * 0.55f;
            if (fullAttr) s.flow = Vec3{-0.16f, -0.98f, 0.10f}.norm();
            blendSample(res, s, 0.040f);
        }

        // 10. FOLDED HIND HAUNCH (THIGH, STIFLE, HOCK & ROUNDED HIND PAW)
        {
            Vec3 tU = Vec3{0.75f, 0.66f, 0.0f}.norm();
            Vec3 tV = Vec3{-0.66f, 0.75f, 0.0f}.norm();
            float dThigh = sdEllipsoidBasis(p, Vec3{0.28f, -0.50f, 0.09f}, tU, tV, Vec3{0, 0, 1},
                                            Vec3{0.205f, 0.250f, 0.175f});
            float dShin  = sdTaperedCapsule(p, Vec3{0.22f, -0.56f, 0.16f}, Vec3{0.46f, -0.79f, -0.02f}, 0.118f, 0.075f);
            float dMeta  = sdTaperedCapsule(p, Vec3{0.45f, -0.82f, -0.01f}, Vec3{0.29f, -0.86f, 0.11f}, 0.068f, 0.060f);
            float dHPaw  = sdEllipsoid(p, hindPawCenter, Vec3{0.086f, 0.052f, 0.092f});
            float dHaunch = smin(smin(dThigh, dShin, 0.055f), smin(dMeta, dHPaw, 0.032f), 0.044f);
            SDFSample s;
            s.d = dHaunch + furDisp * 1.05f;
            s.partId = 12;
            s.albedo = 0.40f; // natural furry haunch highlight grading smoothly into shadow
            s.roughness = 0.84f;
            s.detailWeight = smoothstep(-0.78f, -0.89f, p.y) * 0.48f;
            if (fullAttr) {
                Vec3 rel = p - Vec3{0.24f, -0.44f, 0.12f};
                s.flow = Vec3{0.40f + rel.y * 0.35f, -0.88f, -0.20f}.norm();
            }
            blendSample(res, s, 0.055f);
        }

        // 11. BUSHY SCRUFFY CURLED TAIL
        {
            Vec3 tailTan;
            float dTail = sdBezierTube(p, Vec3{0.38f, -0.73f, -0.16f},
                                       Vec3{0.64f, -0.80f, -0.10f},
                                       Vec3{0.80f, -0.60f, 0.04f},
                                       0.084f, 0.078f, 0.042f, 7, &tailTan);
            SDFSample s;
            s.d = dTail + furDisp * 1.65f;
            s.partId = 13;
            s.albedo = 0.46f;
            s.roughness = 0.94f;
            if (fullAttr) s.flow = tailTan;
            blendSample(res, s, 0.040f);
        }

        return res;
    };

    // Rich, velvety, smudged cast shadow anchoring paws, haunch, and tail on the floor!
    auto evalCastShadow = [&](float px, float py, const GuidePixel& gp) -> float {
        if (gp.hit) return 0.0f;
        Vec2 pNear = gb.cam.project(pawNearCenter);
        Vec2 pFar  = gb.cam.project(pawFarCenter);
        Vec2 pHind = gb.cam.project(hindPawCenter);
        Vec2 pRump = gb.cam.project(Vec3{0.42f, -0.85f, -0.08f});

        // Broad cast shadow extending rightward and slightly forward from the sitting body
        float dx1 = (px - 725.0f) / 395.0f;
        float dy1 = (py - 1265.0f) / 86.0f;
        float broad = smoothstep(1.10f, 0.14f, std::hypot(dx1, dy1));

        auto blob = [&](float cx, float cy, float rx, float ry) {
            return smoothstep(1.0f, 0.08f, std::hypot((px - cx) / rx, (py - cy) / ry));
        };
        float contact = std::max({
            blob(pNear.x + 28.0f, pNear.y + 18.0f, 125.0f, 34.0f),
            blob(pFar.x + 26.0f,  pFar.y + 16.0f,  105.0f, 30.0f),
            blob(pHind.x + 38.0f, pHind.y + 18.0f, 145.0f, 36.0f),
            blob(pRump.x + 55.0f, pRump.y + 20.0f, 210.0f, 48.0f)
        });

        float noiseM = 0.74f + 0.52f * fbm2(px * 0.010f, py * 0.016f, 3, 404);
        float sh = clampf((broad * 0.62f + contact * 0.72f) * noiseM, 0.0f, 0.96f);
        sh *= smoothstep(1185.0f, 1228.0f, py);
        return sh;
    };

    // Unfinished sketch fade-out toward lower ground, outer tail, and paper edges
    auto evalCompletion = [&](float px, float py) -> float {
        float n = (fbm2(px * 0.006f, py * 0.006f, 3, 909) - 0.5f) * 0.30f;
        float bottomFade = smoothstep(1425.0f, 1245.0f, py + n * 185.0f);
        float rightFade  = smoothstep(1135.0f, 920.0f, px + n * 165.0f);
        float leftFade   = smoothstep(95.0f, 245.0f, px + n * 145.0f);
        float topFade    = smoothstep(115.0f, 265.0f, py + n * 125.0f);
        return clampf(bottomFade * rightFade * leftFade * topFade, 0.05f, 1.0f);
    };

    ShadingParams shP;
    shP.toneGain = 0.98f;
    shP.contrast = 1.05f;
    shP.paperCutLow = 0.055f;
    shP.paperCutHigh = 0.92f;
    shP.minAlbedoFloor = 0.05f;
    renderGuideBuffer(gb, evalDog, evalCastShadow, evalCompletion, 1.4f, -1.2f, shP);

    CharcoalCanvas cv(101);
    RNG rng(20261);

    // STAGE 0: Loose confident vine-charcoal construction lines & atmospheric edge marks
    {
        StrokeStyle gst;
        gst.width = 2.4f;
        gst.pressure = 0.24f;
        gst.graininess = 0.85f;
        gst.striations = 0.35f;
        gst.taperStart = 0.25f;
        gst.taperEnd = 0.32f;

        Vec2 headTop = gb.cam.project(Vec3{-0.12f, 0.94f, 0.20f});
        Vec2 shoulder = gb.cam.project(Vec3{0.08f, 0.24f, 0.02f});
        Vec2 rump = gb.cam.project(Vec3{0.44f, -0.78f, -0.16f});
        cv.drawBezierStroke(headTop + Vec2{20, -18}, shoulder + Vec2{32, -8}, rump + Vec2{28, 22}, gst, rng, 20);

        Vec2 chestTop = gb.cam.project(Vec3{-0.22f, 0.34f, 0.25f});
        Vec2 chestBot = gb.cam.project(Vec3{-0.18f, -0.42f, 0.16f});
        cv.drawBezierStroke(chestTop + Vec2{-14, -18}, Vec2{chestTop.x - 32, (chestTop.y + chestBot.y) * 0.5f},
                            chestBot + Vec2{10, 38}, gst, rng, 16);

        // Loose unfinished diagonal ground strokes fading off left & right!
        for (int i = 0; i < 9; ++i) {
            float gy = 1252.0f + rng.range(-12.0f, 52.0f);
            float gx0 = rng.range(160.0f, 440.0f);
            float gx1 = rng.range(780.0f, 1110.0f);
            StrokeStyle g2 = gst;
            g2.width = rng.range(2.2f, 6.5f);
            g2.pressure = rng.range(0.12f, 0.28f);
            cv.drawBezierStroke({gx0, gy + rng.range(-8.0f, 8.0f)},
                                {(gx0 + gx1) * 0.5f, gy + rng.range(-10.0f, 10.0f)},
                                {gx1, gy + rng.range(-8.0f, 8.0f)}, g2, rng, 14);
        }
    }

    // Core vine-charcoal sketch pipeline (broader, softer velvety vine charcoal!)
    SketchParams sp;
    sp.seed = 20262;
    sp.castShadowDir = Vec2{0.97f, 0.20f}.norm();
    sp.castShadowIntensity = 1.15f;
    sp.smudgeRadius = 16;
    sp.smudgeStrength = 0.84f;
    sp.shadowMassSmudge = 0.48f;
    sp.hatchSpacing1 = 8.4f;
    sp.hatchSpacing2 = 6.8f;
    sp.hatchSpacing3 = 5.4f;
    sp.primaryLen = 58.0f;
    sp.secondaryLen = 40.0f;
    sp.fineLen = 28.0f;
    sp.primaryWidth = 6.8f;
    sp.secondaryWidth = 3.8f;
    sp.fineWidth = 2.1f;
    sp.crossAngleDeg = 26.0f;
    sp.contourBoost = 0.86f;
    sp.furFluff = 0.90f;
    sp.strictBoundary = false;
    renderCharcoalSketch(gb, cv, sp);

    // STAGE 7: Expressive Scruffy Fur Tufts & Silhouette Flyaways!
    {
        for (int y = 190; y < 1340; y += 5) {
            for (int x = 210; x < 1070; x += 5) {
                const GuidePixel& gp = gb.at(x, y);
                if (!gp.hit || gp.edgeStrength < 0.54f) continue;
                if (gp.partId == 5 || gp.partId == 6) continue;
                if (rng.nextf() > 0.34f * gp.completion) continue;

                Vec2 p0{float(x), float(y)};
                Vec2 n2 = Vec2{gp.normal.x, -gp.normal.y}.norm();
                Vec2 tuftDir = (gp.flow * 0.62f + n2 * 0.58f).norm();
                float len = rng.range(13.0f, 36.0f) * (gp.partId == 2 || gp.partId == 13 ? 1.32f : 0.95f);
                Vec2 p1 = p0 + tuftDir * (len * 0.55f) + tuftDir.perp() * rng.range(-5.5f, 5.5f);
                Vec2 p2 = p0 + tuftDir * len + tuftDir.perp() * rng.range(-9.0f, 9.0f);

                StrokeStyle st;
                st.width = rng.range(1.6f, 3.4f);
                float shadowW = smoothstep(0.55f, -0.35f, gp.lightDot);
                st.pressure = clampf(0.18f + 0.56f * shadowW, 0.14f, 0.78f) * gp.completion;
                st.graininess = 0.64f;
                st.striations = 0.32f;
                st.taperStart = 0.10f;
                st.taperEnd = 0.58f;
                st.compressed = (shadowW > 0.68f && rng.nextf() < 0.42f);
                cv.drawBezierStroke(p0 - tuftDir * 5.0f, p1, p2, st, rng, 8);
            }
        }
    }

    // STAGE 8: Crisp Compressed-Charcoal Accents (Soulful Eyes, Wet Nose, Rounded Plush Paws, Whiskers)
    {
        // 1. Warm soulful terrier eyes (proportional, slightly hooded by shaggy brows!)
        Vec2 eNear2 = gb.cam.project(eyeNear);
        Vec2 eFar2  = gb.cam.project(eyeFar);
        drawCharcoalEye(cv, eNear2, 14.5f, 12.8f, -0.10f, Vec2{-5.0f, -4.5f}, 4.2f, rng, false, 0.14f);
        drawCharcoalEye(cv, eFar2,  12.0f, 11.5f,  0.08f, Vec2{-3.8f, -4.0f}, 3.4f, rng, false, 0.14f);

        // Individual shaggy terrier eyebrow wisps arching UP-AND-OUTWARD above each eye (no unibrow!)
        for (int side = 0; side < 2; ++side) {
            Vec2 base = (side == 0) ? eNear2 + Vec2{4, -14} : eFar2 + Vec2{-4, -14};
            float dirX = (side == 0) ? 1.0f : -1.0f;
            for (int k = 0; k < 12; ++k) {
                Vec2 a = base + Vec2{dirX * rng.range(-10.0f, 18.0f), rng.range(-8.0f, 2.0f)};
                Vec2 c = a + Vec2{dirX * rng.range(16.0f, 36.0f), -rng.range(4.0f, 18.0f)};
                Vec2 b = (a + c) * 0.5f + Vec2{0, -rng.range(3.0f, 9.0f)};
                StrokeStyle st;
                st.width = rng.range(1.4f, 2.6f);
                st.pressure = rng.range(0.32f, 0.68f);
                st.graininess = 0.52f;
                st.taperEnd = 0.58f;
                st.compressed = (k % 3 == 0);
                cv.drawBezierStroke(a, b, c, st, rng, 8);
            }
        }

        // Delicate airy lost-and-found crown fur wisps lightly suggesting the top of the head between the ears
        {
            Vec2 crL = gb.cam.project(Vec3{-0.26f, 0.87f, 0.16f});
            Vec2 crM = gb.cam.project(Vec3{-0.13f, 0.90f, 0.20f});
            Vec2 crR = gb.cam.project(Vec3{ 0.02f, 0.86f, 0.18f});
            for (int k = 0; k < 9; ++k) {
                float u = float(k) / 8.0f;
                Vec2 p0 = bezier2(crL, crM, crR, u) + Vec2{rng.range(-8.0f, 8.0f), rng.range(-4.0f, 8.0f)};
                Vec2 p1 = p0 + Vec2{rng.range(-16.0f, 16.0f), -rng.range(6.0f, 18.0f)};
                StrokeStyle cst;
                cst.width = rng.range(1.4f, 2.4f);
                cst.pressure = rng.range(0.16f, 0.34f);
                cst.graininess = 0.72f;
                cst.taperStart = 0.25f;
                cst.taperEnd = 0.62f;
                cv.drawBezierStroke(p0, (p0 + p1) * 0.5f + Vec2{rng.range(-4.0f, 4.0f), -2.0f}, p1, cst, rng, 7);
            }
        }

        // 2. Crisp dark wet canine nose pad with nostrils & top paper highlight
        Vec2 n2 = gb.cam.project(nosePos);
        for (int r = 0; r < 10; ++r) {
            float ry = lerpf(-15.0f, 17.0f, float(r) / 9.0f);
            float wSpan = (ry < 0.0f) ? lerpf(15.0f, 27.0f, (ry + 15.0f) / 15.0f)
                                      : lerpf(27.0f, 10.0f, ry / 17.0f);
            StrokeStyle st;
            st.width = 4.6f;
            st.pressure = (ry > -2.0f) ? 0.94f : 0.72f;
            st.graininess = 0.28f;
            st.compressed = true;
            cv.drawBezierStroke(n2 + Vec2{-wSpan, ry}, n2 + Vec2{0.0f, ry - 4.0f}, n2 + Vec2{wSpan, ry + 1.5f}, st, rng, 10);
        }
        StrokeStyle crisp;
        crisp.width = 3.2f; crisp.pressure = 0.98f; crisp.graininess = 0.16f; crisp.compressed = true;
        cv.drawBezierStroke(n2 + Vec2{-16, 1}, n2 + Vec2{-11, 8}, n2 + Vec2{-5, 5}, crisp, rng, 8);
        cv.drawBezierStroke(n2 + Vec2{15, 2},  n2 + Vec2{10, 9},  n2 + Vec2{4, 6},  crisp, rng, 8);
        cv.drawBezierStroke(n2 + Vec2{0, 14}, n2 + Vec2{1, 24}, n2 + Vec2{2, 34}, crisp, rng, 6);
        crisp.width = 2.6f;
        cv.drawBezierStroke(n2 + Vec2{-14, 36}, n2 + Vec2{14, 42}, n2 + Vec2{60, 35}, crisp, rng, 10);
        cv.liftHighlight(n2 + Vec2{-8.0f, -9.0f}, 10.5f, 5.2f, -0.25f, 0.78f);

        // 3. Natural rounded canine paw toe-creases curling DOWNWARD to the floor + dark contact shadow!
        auto drawCaninePaw = [&](Vec2 pawC, float sc) {
            StrokeStyle cst;
            cst.width = 2.6f * sc;
            cst.pressure = 0.90f;
            cst.graininess = 0.26f;
            cst.compressed = true;
            // 3 downward-curving dark creases separating the 4 plump rounded toes!
            float toeXs[3] = {-24.0f, -5.0f, 15.0f};
            for (int t = 0; t < 3; ++t) {
                float ox = toeXs[t] * sc;
                Vec2 top = pawC + Vec2{ox + 5.0f * sc, -2.0f * sc};
                Vec2 mid = pawC + Vec2{ox - 1.0f * sc, 10.0f * sc};
                Vec2 bot = pawC + Vec2{ox - 4.0f * sc, 21.0f * sc};
                cv.drawBezierStroke(top, mid, bot, cst, rng, 8);
            }
            // Ground contact crease firmly anchoring the plush paw onto the smudged shadow!
            cst.width = 4.2f * sc;
            cst.pressure = 0.92f;
            cv.drawBezierStroke(pawC + Vec2{-44.0f * sc, 22.0f * sc},
                                pawC + Vec2{0.0f * sc,   27.0f * sc},
                                pawC + Vec2{48.0f * sc,  21.0f * sc}, cst, rng, 10);
        };
        drawCaninePaw(gb.cam.project(pawNearCenter), 1.04f);
        drawCaninePaw(gb.cam.project(pawFarCenter),  0.94f);
        drawCaninePaw(gb.cam.project(hindPawCenter), 0.92f);

        // 4. Delicate crisp muzzle whiskers
        StrokeStyle wst;
        wst.width = 1.25f; wst.pressure = 0.50f; wst.graininess = 0.36f;
        wst.taperStart = 0.05f; wst.taperEnd = 0.68f; wst.compressed = true;
        for (int i = 0; i < 6; ++i) {
            Vec2 a = n2 + Vec2{rng.range(16.0f, 38.0f), rng.range(16.0f, 34.0f)};
            Vec2 c = a + Vec2{rng.range(42.0f, 84.0f), rng.range(6.0f, 30.0f)};
            cv.drawBezierStroke(a, (a + c) * 0.5f + Vec2{0, -6.0f}, c, wst, rng, 8);
        }
        for (int i = 0; i < 4; ++i) {
            Vec2 a = n2 + Vec2{rng.range(-26.0f, -14.0f), rng.range(14.0f, 28.0f)};
            Vec2 c = a + Vec2{-rng.range(36.0f, 68.0f), rng.range(10.0f, 28.0f)};
            cv.drawBezierStroke(a, (a + c) * 0.5f + Vec2{0, -4.0f}, c, wst, rng, 8);
        }
    }

    cv.savePNG(outPath);
}

} // namespace charcoal
