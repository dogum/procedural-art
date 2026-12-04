#pragma once

#include "charcoal_engine.hpp"

namespace charcoal {

inline void renderCrowScene(const std::string& outPath) {
    GuideBuffer gb;
    gb.cam.cx = 565.0f;
    gb.cam.cy = 830.0f;
    gb.cam.scale = 515.0f;
    gb.cam.persp = 0.14f;
    gb.lightDir = Vec3{-0.60f, 0.65f, 0.46f}.norm();

    // Key 3D corvid anatomical landmarks
    const Vec3 headCenter{-0.30f, 0.305f, 0.135f};
    const Vec3 eyePos    {-0.375f, 0.335f, 0.212f};
    const Vec3 beakBase  {-0.405f, 0.295f, 0.155f};
    const Vec3 beakTip   {-0.715f, 0.232f, 0.175f};

    // Raised near (right) wing skeletal joints
    const Vec3 shoulder{ 0.00f, 0.04f, 0.15f};
    const Vec3 elbow   { 0.14f, 0.24f, 0.13f};
    const Vec3 wrist   { 0.22f, 0.60f, 0.16f};
    const Vec3 handTip { 0.48f, 0.85f, 0.10f};

    // Authentic backward-bending avian leg joints (staggered natural stance!)
    const Vec3 nearHip  { 0.04f, -0.26f,  0.10f};
    const Vec3 nearAnkle{ 0.13f, -0.50f,  0.11f}; // intertarsal joint bends BACKWARD!
    const Vec3 nearFoot {-0.01f, -0.84f,  0.15f}; // tarsus angles FORWARD to ground!

    const Vec3 farHip   {-0.10f, -0.25f, -0.04f};
    const Vec3 farAnkle {-0.03f, -0.49f, -0.05f};
    const Vec3 farFoot  {-0.19f, -0.80f, -0.01f};

    struct FeatherSpec {
        Vec3 a, b, c;
        Vec3 norm;
        float width;
        float thick;
        float baseFull;
        float tipExp;
        float albedo;
    };

    // 7 iconic splayed primary flight feathers fanning upward-right from wrist/hand!
    // Outer primaries splay cleanly apart at their tips; inner primaries shingle smoothly into secondaries!
    std::vector<FeatherSpec> primaries;
    {
        const Vec3 roots[7] = {
            {0.46f, 0.83f, 0.10f},
            {0.42f, 0.78f, 0.11f},
            {0.37f, 0.73f, 0.12f},
            {0.33f, 0.67f, 0.13f},
            {0.29f, 0.61f, 0.14f},
            {0.26f, 0.56f, 0.14f},
            {0.23f, 0.51f, 0.14f}
        };
        const Vec3 tips[7] = {
            {0.62f, 1.24f, 0.04f},
            {0.77f, 1.18f, 0.03f},
            {0.89f, 1.07f, 0.02f},
            {0.96f, 0.91f, 0.01f},
            {0.96f, 0.74f, 0.01f},
            {0.90f, 0.58f, 0.01f},
            {0.82f, 0.43f, 0.02f}
        };
        for (int i = 0; i < 7; ++i) {
            Vec3 r = roots[i], t = tips[i];
            Vec3 mid = lerp3(r, t, 0.48f) + Vec3{-0.01f, 0.05f, 0.03f};
            // Wider bases that overlap cleanly, tapering cleanly to splayed outer primary fingers!
            float w = lerpf(0.052f, 0.088f, float(i) / 6.0f);
            float alb = lerpf(0.24f, 0.34f, float(i) / 6.0f);
            primaries.push_back({r, mid, t, Vec3{0.05f, -0.10f, 0.99f}.norm(), w, 0.016f, 0.58f, 0.52f, alb});
        }
    }

    // 9 broad, closely shingled secondary feathers forming a continuous sweeping dark wing sail!
    std::vector<FeatherSpec> secondaries;
    {
        for (int i = 0; i < 9; ++i) {
            float u = float(i) / 8.0f;
            Vec3 r = lerp3(Vec3{0.22f, 0.49f, 0.14f}, Vec3{0.06f, 0.12f, 0.12f}, u);
            Vec3 t = lerp3(Vec3{0.75f, 0.33f, 0.02f}, Vec3{0.42f, -0.16f, 0.06f}, u);
            Vec3 mid = lerp3(r, t, 0.50f) + Vec3{0.02f, 0.04f, 0.03f};
            float w = lerpf(0.098f, 0.110f, u); // wide overlapping vanes — NO jagged pine-needle gaps!
            secondaries.push_back({r, mid, t, Vec3{-0.08f, 0.12f, 0.99f}.norm(), w, 0.018f, 0.78f, 0.32f, lerpf(0.28f, 0.36f, u)});
        }
    }

    // Lush layered wing coverts smoothly overlapping the leading arch & base of flight feathers
    std::vector<FeatherSpec> coverts;
    {
        for (int i = 0; i < 8; ++i) {
            float u = float(i) / 7.0f;
            Vec3 r = bezier3(shoulder + Vec3{0.02f, 0.03f, 0.02f}, wrist + Vec3{-0.01f, 0.01f, 0.02f}, handTip, u * 0.88f);
            Vec3 t = r + lerp3(Vec3{0.28f, -0.04f, -0.01f}, Vec3{0.28f, 0.16f, -0.02f}, u);
            Vec3 mid = lerp3(r, t, 0.5f) + Vec3{0.0f, 0.03f, 0.03f};
            coverts.push_back({r, mid, t, Vec3{-0.15f, 0.25f, 0.95f}.norm(), 0.095f, 0.024f, 0.80f, 0.42f, 0.38f});
        }
    }

    // 6 smooth broad overlapping corvid tail rectrices forming a graceful wedged tail fan!
    std::vector<FeatherSpec> tailFeathers;
    {
        for (int i = 0; i < 6; ++i) {
            float u = float(i) / 5.0f;
            Vec3 r = Vec3{0.22f, -0.32f, -0.02f} + Vec3{0.01f * u, -0.02f * u, -0.015f * u};
            // Rounded corvid tail tip profile (central feathers slightly longer!)
            float tipReach = 1.0f - 0.10f * std::pow(2.0f * u - 1.0f, 2.0f);
            Vec3 tDir = lerp3(Vec3{0.64f, -0.32f, -0.07f}, Vec3{0.46f, -0.52f, -0.15f}, u);
            Vec3 t = r + tDir * tipReach;
            Vec3 mid = lerp3(r, t, 0.50f) + Vec3{0.02f, 0.02f, 0.01f};
            tailFeathers.push_back({r, mid, t, Vec3{0.18f, 0.42f, 0.89f}.norm(), 0.088f, 0.016f, 0.72f, 0.30f, lerpf(0.28f, 0.20f, u)});
        }
    }

    struct ToeSpec { Vec3 a, b, c; };
    std::vector<ToeSpec> nearToes = {
        {nearFoot, nearFoot + Vec3{-0.10f, -0.008f,  0.07f}, nearFoot + Vec3{-0.19f, -0.025f,  0.10f}},
        {nearFoot, nearFoot + Vec3{-0.14f, -0.008f,  0.01f}, nearFoot + Vec3{-0.24f, -0.025f,  0.00f}},
        {nearFoot, nearFoot + Vec3{-0.09f, -0.008f, -0.06f}, nearFoot + Vec3{-0.17f, -0.020f, -0.09f}},
        {nearFoot, nearFoot + Vec3{ 0.09f, -0.008f, -0.02f}, nearFoot + Vec3{ 0.16f, -0.025f, -0.04f}}
    };
    std::vector<ToeSpec> farToes = {
        {farFoot, farFoot + Vec3{-0.09f, -0.008f,  0.05f}, farFoot + Vec3{-0.17f, -0.020f,  0.07f}},
        {farFoot, farFoot + Vec3{-0.12f, -0.008f,  0.00f}, farFoot + Vec3{-0.22f, -0.020f, -0.01f}},
        {farFoot, farFoot + Vec3{-0.08f, -0.008f, -0.05f}, farFoot + Vec3{-0.15f, -0.018f, -0.08f}},
        {farFoot, farFoot + Vec3{ 0.08f, -0.008f, -0.02f}, farFoot + Vec3{ 0.14f, -0.020f, -0.04f}}
    };

    auto evalCrow = [&](const Vec3& p, bool fullAttr) -> SDFSample {
        if ((p - Vec3{0.15f, 0.15f, 0.04f}).len2() > 1.85f * 1.85f) return SDFSample{};

        float featherTex = (fbm3(p * 13.0f, 2, 31) - 0.5f) * 0.006f;
        SDFSample res;

        // 1. SLEEK FLAT-CROWNED CORVID HEAD & MUSCULAR NECK
        {
            // Intelligent slightly elongated flat-crowned corvid skull
            float dSkull = sdEllipsoid(p, headCenter, Vec3{0.155f, 0.115f, 0.116f});
            float dFore  = sdTaperedCapsule(p, Vec3{-0.28f, 0.340f, 0.135f}, Vec3{-0.43f, 0.320f, 0.155f}, 0.088f, 0.058f);
            float dNeck  = sdBezierTube(p, Vec3{-0.25f, 0.255f, 0.12f},
                                        Vec3{-0.24f, 0.105f, 0.13f},
                                        Vec3{-0.15f, -0.04f, 0.11f},
                                        0.106f, 0.128f, 0.172f, 6);
            float dHN = smin(smin(dSkull, dFore, 0.036f), dNeck, 0.048f) + featherTex * 0.7f;

            SDFSample s;
            s.d = dHN;
            s.partId = 1;
            // Luminous silvery-charcoal gloss on crown & cheek so the dark eye & beak pop crisply!
            float crownSheen = smoothstep(0.28f, 0.41f, p.y) * smoothstep(-0.14f, -0.40f, p.x);
            s.albedo = lerpf(0.26f, 0.56f, crownSheen);
            s.roughness = 0.42f;
            if (fullAttr) {
                s.flow = (p.y > 0.22f) ? Vec3{0.86f, -0.42f, -0.15f}.norm()
                                       : Vec3{0.28f, -0.94f, -0.10f}.norm();
            }
            res = s;
        }

        // 2. SHARP ARCHED CORVID BEAK + NASAL BRISTLES
        {
            // Sturdy base tapering smoothly along an arched culmen to a crisp pointed slightly hooked tip!
            float dUpper = sdBezierTube(p, Vec3{-0.390f, 0.312f, 0.155f},
                                        Vec3{-0.560f, 0.300f, 0.168f},
                                        beakTip,
                                        0.042f, 0.021f, 0.002f, 8);
            float dLower = sdBezierTube(p, Vec3{-0.390f, 0.258f, 0.155f},
                                        Vec3{-0.530f, 0.258f, 0.165f},
                                        beakTip + Vec3{0.024f, 0.005f, 0.0f},
                                        0.032f, 0.015f, 0.002f, 7);
            float dBristle = sdTaperedCapsule(p, Vec3{-0.385f, 0.334f, 0.155f}, Vec3{-0.495f, 0.320f, 0.165f}, 0.030f, 0.011f);

            float dBeak = smin(smin(dUpper, dLower, 0.008f), dBristle, 0.011f);
            SDFSample s;
            s.d = dBeak;
            s.partId = 2;
            s.albedo = 0.16f;
            s.roughness = 0.18f;
            s.detailWeight = 1.0f;
            if (fullAttr) s.flow = Vec3{-0.96f, -0.25f, 0.05f}.norm();
            blendSample(res, s, 0.016f);
        }

        // 3. GLOSSY DARK CORVID EYE
        {
            SDFSample s;
            s.d = sdSphere(p, eyePos, 0.032f);
            s.partId = 3;
            s.albedo = 0.05f;
            s.roughness = 0.10f;
            s.detailWeight = 1.0f;
            if (fullAttr) s.flow = Vec3{0.7f, -0.7f, 0.0f}.norm();
            hardUnion(res, s);
        }

        // 4. ATHLETIC CORVID BREAST, LONGER SLEEK TORSO, FOLDED FAR WING & DRUMSTICKS
        {
            Vec3 bU = Vec3{0.84f, -0.54f, 0.0f}.norm();
            Vec3 bV = Vec3{0.54f,  0.84f, 0.0f}.norm();
            float dTorso = sdEllipsoidBasis(p, Vec3{0.02f, -0.17f, 0.05f}, bU, bV, Vec3{0, 0, 1},
                                            Vec3{0.355f, 0.205f, 0.175f});
            float dBreast = sdEllipsoid(p, Vec3{-0.17f, -0.08f, 0.11f}, Vec3{0.175f, 0.195f, 0.155f});
            // Folded far wing neatly tucked on far flank
            float dFarWing = sdFlatCapsule(p, Vec3{-0.08f, 0.02f, -0.10f}, Vec3{0.42f, -0.44f, -0.14f},
                                           Vec3{0.5f, 0.8f, 0.2f}, 0.140f, 0.042f, 0.055f, 0.022f);
            // Fluffy feathered tibiotarsus ("drumsticks") tapering down to backward-angled ankle joints!
            float dDrumNear = sdTaperedCapsule(p, nearHip, nearAnkle, 0.095f, 0.036f);
            float dDrumFar  = sdTaperedCapsule(p, farHip,  farAnkle,  0.084f, 0.032f);

            float dBody = smin(smin(dTorso, dBreast, 0.075f), smin(dDrumNear, dDrumFar, 0.035f), 0.055f);
            dBody = smin(dBody, dFarWing, 0.038f) + featherTex;

            SDFSample s;
            s.d = dBody;
            s.partId = 4;
            // Silvery iridescent sheen along sunlit upper breast grading into deep velvety dark belly!
            float breastSheen = smoothstep(-0.20f, 0.10f, p.y) * smoothstep(0.05f, -0.34f, p.x);
            s.albedo = lerpf(0.24f, 0.52f, breastSheen);
            s.roughness = 0.52f;
            if (fullAttr) s.flow = Vec3{0.65f, -0.75f, -0.10f}.norm();
            blendSample(res, s, 0.055f);
        }

        // 5. SMOOTH BROAD LAYERED TAIL FAN (RECTRICES)
        {
            float bestD = 1e6f;
            Vec3 bestFlow{0.75f, -0.65f, 0.0f};
            float bestAlb = 0.22f;
            if ((p - Vec3{0.52f, -0.54f, -0.08f}).len2() < 0.65f * 0.65f) {
                for (const auto& f : tailFeathers) {
                    Vec3 fl;
                    float d = sdBlade(p, f.a, f.b, f.c, f.norm, f.width, f.thick, f.baseFull, f.tipExp, &fl);
                    if (d < bestD) { bestD = d; bestFlow = fl; bestAlb = f.albedo; }
                }
            }
            SDFSample s;
            s.d = bestD;
            s.partId = 5;
            s.albedo = bestAlb;
            s.roughness = 0.48f;
            if (fullAttr) s.flow = bestFlow;
            blendSample(res, s, 0.015f);
        }

        // 6. RAISED WING (SHINGLED CONTINUOUS SECONDARIES + DARK COVERTS + SPLAYED PRIMARY FINGERS!)
        if ((p - Vec3{0.46f, 0.48f, 0.08f}).len2() < 1.15f * 1.15f) {
            float dHum  = sdFlatCapsule(p, shoulder, elbow, Vec3{0, 0, 1}, 0.118f, 0.090f, 0.050f, 0.040f);
            float dFore = sdFlatCapsule(p, elbow, wrist, Vec3{0, 0, 1}, 0.086f, 0.070f, 0.038f, 0.032f);
            float dHand = sdFlatCapsule(p, wrist, handTip, Vec3{0, 0, 1}, 0.066f, 0.034f, 0.030f, 0.016f);
            // Subtle organic alula thumb feather tucked neatly along wrist bend
            float dAlula = sdBlade(p, wrist + Vec3{-0.01f, -0.01f, 0.02f},
                                   wrist + Vec3{-0.03f, 0.07f, 0.025f},
                                   wrist + Vec3{ 0.03f, 0.14f, 0.02f},
                                   Vec3{0, 0, 1}, 0.026f, 0.012f, 0.55f, 0.55f);
            float dArm = smin(smin(smin(dHum, dFore, 0.048f), dHand, 0.038f), dAlula, 0.020f) + featherTex;

            // Smoothly blend plush coverts with the leading wing edge!
            float bestCovD = 1e6f;
            Vec3 bestCovFl{0.65f, 0.72f, 0.0f};
            for (const auto& f : coverts) {
                Vec3 fl;
                float d = sdBlade(p, f.a, f.b, f.c, f.norm, f.width, f.thick, f.baseFull, f.tipExp, &fl);
                bestCovD = smin(bestCovD, d, 0.024f);
                if (d < bestCovD + 0.03f) bestCovFl = fl;
            }
            SDFSample wLead;
            wLead.d = smin(dArm, bestCovD, 0.028f);
            wLead.partId = 6;
            // Silvery-charcoal gloss along sunlit leading wing arch — deep velvet underneath!
            wLead.albedo = 0.50f;
            wLead.roughness = 0.52f;
            if (fullAttr) wLead.flow = lerp3(Vec3{0.52f, 0.84f, -0.10f}, bestCovFl, 0.55f).norm();
            blendSample(res, wLead, 0.040f);

            // Continuous shingled secondary wing sail (blended softly between neighbors for cohesive fan!)
            float secD = 1e6f;
            Vec3 bestSecFl{0.82f, -0.55f, 0.0f};
            float bestSecAlb = 0.28f;
            for (const auto& f : secondaries) {
                Vec3 fl;
                float d = sdBlade(p, f.a, f.b, f.c, f.norm, f.width, f.thick, f.baseFull, f.tipExp, &fl);
                if (d < secD) { bestSecFl = fl; bestSecAlb = f.albedo; }
                secD = smin(secD, d, 0.018f);
            }
            SDFSample secS;
            secS.d = secD;
            secS.partId = 8;
            secS.albedo = bestSecAlb;
            secS.roughness = 0.46f;
            if (fullAttr) secS.flow = bestSecFl;
            blendSample(res, secS, 0.022f);

            // Dramatic splayed outer primary flight feathers!
            float bestPriD = 1e6f;
            Vec3 bestPriFl{0.75f, 0.65f, 0.0f};
            float bestPriAlb = 0.24f;
            int bestPriIdx = 0;
            for (size_t i = 0; i < primaries.size(); ++i) {
                const auto& f = primaries[i];
                Vec3 fl;
                float u = 0.0f;
                float d = sdBlade(p, f.a, f.b, f.c, f.norm, f.width, f.thick, f.baseFull, f.tipExp, &fl, &u);
                if (d < bestPriD) {
                    bestPriD = d;
                    bestPriFl = fl;
                    bestPriAlb = lerpf(f.albedo + 0.06f, 0.12f, smoothstep(0.42f, 0.95f, u));
                    bestPriIdx = int(i);
                }
            }
            SDFSample priS;
            priS.d = bestPriD;
            priS.partId = 30 + bestPriIdx;
            priS.albedo = bestPriAlb;
            priS.roughness = 0.42f;
            priS.detailWeight = 0.38f;
            if (fullAttr) priS.flow = bestPriFl;
            hardUnion(res, priS);
        }

        // 7. SLENDER SCALY CORVID LEGS (WITH ANKLE KNOB), JOINTED TOES & TALONS
        {
            float dTarsN = sdTaperedCapsule(p, nearAnkle, nearFoot, 0.025f, 0.019f);
            float dTarsF = sdTaperedCapsule(p, farAnkle,  farFoot,  0.023f, 0.018f);
            // Subtle bony intertarsal ankle joint swelling
            float dAnkN = sdSphere(p, nearAnkle, 0.028f);
            float dAnkF = sdSphere(p, farAnkle,  0.025f);
            float dFeet = std::min(smin(dTarsN, dAnkN, 0.010f), smin(dTarsF, dAnkF, 0.010f));

            auto addToes = [&](const std::vector<ToeSpec>& toes) {
                for (const auto& t : toes) {
                    dFeet = smin(dFeet, sdBezierTube(p, t.a, t.b, t.c, 0.016f, 0.012f, 0.007f, 4), 0.008f);
                }
            };
            addToes(nearToes);
            addToes(farToes);

            SDFSample s;
            s.d = dFeet;
            s.partId = 10;
            s.albedo = 0.16f;
            s.roughness = 0.32f;
            s.detailWeight = 0.95f;
            if (fullAttr) s.flow = Vec3{-0.35f, -0.94f, 0.0f}.norm();
            hardUnion(res, s);
        }

        return res;
    };

    // Bold velvety smudged cast shadow anchoring both feet and sweeping rightward below the crow!
    auto evalCastShadow = [&](float px, float py, const GuidePixel& gp) -> float {
        if (gp.hit) return 0.0f;
        Vec2 fN = gb.cam.project(nearFoot);
        Vec2 fF = gb.cam.project(farFoot);

        float dx1 = (px - (fN.x + 150.0f)) / 360.0f;
        float dy1 = (py - (fN.y + 18.0f)) / 72.0f;
        float broad = smoothstep(1.10f, 0.14f, std::hypot(dx1, dy1));

        auto footBlob = [&](Vec2 f, float rx, float ry) {
            return smoothstep(1.0f, 0.08f, std::hypot((px - f.x - 16.0f) / rx, (py - f.y - 10.0f) / ry));
        };
        float contact = std::max(footBlob(fN, 145.0f, 30.0f), footBlob(fF, 125.0f, 26.0f));

        float noiseM = 0.74f + 0.52f * fbm2(px * 0.010f, py * 0.016f, 3, 616);
        float sh = clampf((broad * 0.64f + contact * 0.74f) * noiseM, 0.0f, 0.96f);
        sh *= smoothstep(1195.0f, 1235.0f, py);
        return sh;
    };

    // Unfinished sketch fade-out toward lower ground & outer paper margins
    auto evalCompletion = [&](float px, float py) -> float {
        float n = (fbm2(px * 0.006f, py * 0.006f, 3, 733) - 0.5f) * 0.28f;
        float bottomFade = smoothstep(1445.0f, 1260.0f, py + n * 180.0f);
        float rightFade  = smoothstep(1165.0f, 975.0f, px + n * 155.0f);
        float leftFade   = smoothstep(75.0f, 215.0f, px + n * 140.0f);
        float topFade    = smoothstep(80.0f, 215.0f, py + n * 140.0f);
        return clampf(bottomFade * rightFade * leftFade * topFade, 0.06f, 1.0f);
    };

    ShadingParams shP;
    shP.toneGain = 0.98f;
    shP.contrast = 1.15f;
    shP.paperCutLow = 0.08f;
    shP.paperCutHigh = 0.90f;
    shP.minAlbedoFloor = 0.06f; // luminous charcoal contrast: sunlit glossy planes glow subtly, shadows mass velvety dark!
    renderGuideBuffer(gb, evalCrow, evalCastShadow, evalCompletion, 1.4f, -1.2f, shP);

    CharcoalCanvas cv(303);
    RNG rng(40461);

    // STAGE 0: Confident gestural construction sweeps & loose fading ground strokes
    {
        StrokeStyle gst;
        gst.width = 2.4f;
        gst.pressure = 0.24f;
        gst.graininess = 0.85f;
        gst.striations = 0.32f;
        gst.taperStart = 0.25f;
        gst.taperEnd = 0.32f;

        cv.drawBezierStroke(gb.cam.project(shoulder) + Vec2{-20, 20},
                            gb.cam.project(wrist) + Vec2{-14, -18},
                            gb.cam.project(Vec3{0.78f, 1.18f, 0.02f}) + Vec2{28, -22}, gst, rng, 18);
        cv.drawBezierStroke(gb.cam.project(headCenter) + Vec2{-18, -12},
                            gb.cam.project(Vec3{0.04f, -0.14f, 0.05f}),
                            gb.cam.project(Vec3{0.82f, -0.76f, -0.14f}) + Vec2{36, 26}, gst, rng, 18);

        for (int i = 0; i < 9; ++i) {
            float gy = 1255.0f + rng.range(-10.0f, 48.0f);
            float gx0 = rng.range(150.0f, 410.0f);
            float gx1 = rng.range(790.0f, 1110.0f);
            StrokeStyle g2 = gst;
            g2.width = rng.range(2.0f, 6.0f);
            g2.pressure = rng.range(0.12f, 0.28f);
            cv.drawBezierStroke({gx0, gy + rng.range(-7.0f, 7.0f)},
                                {(gx0 + gx1) * 0.5f, gy + rng.range(-9.0f, 9.0f)},
                                {gx1, gy + rng.range(-7.0f, 7.0f)}, g2, rng, 14);
        }
    }

    // Core vine-charcoal sketch pipeline — bold sweeping feather strokes!
    SketchParams sp;
    sp.seed = 40462;
    sp.castShadowDir = Vec2{0.97f, 0.20f}.norm();
    sp.castShadowIntensity = 1.18f;
    sp.smudgeRadius = 16;
    sp.smudgeStrength = 0.84f;
    sp.shadowMassSmudge = 0.44f;
    sp.hatchSpacing1 = 7.8f;
    sp.hatchSpacing2 = 6.2f;
    sp.hatchSpacing3 = 5.0f;
    sp.primaryLen = 72.0f;
    sp.secondaryLen = 48.0f;
    sp.fineLen = 34.0f;
    sp.primaryWidth = 6.4f;
    sp.secondaryWidth = 3.6f;
    sp.fineWidth = 2.0f;
    sp.crossAngleDeg = 22.0f;
    sp.contourBoost = 1.06f;
    sp.furFluff = 0.0f;
    sp.strictBoundary = false;
    renderCharcoalSketch(gb, cv, sp);

    // STAGE 7: Crisp Feather Shafts, Gleaming Eye, Sharp Beak & Talons!
    {
        auto drawFeatherDetail = [&](const std::vector<FeatherSpec>& list, float shaftW, float press, bool isPrimary) {
            for (const auto& f : list) {
                std::vector<Vec2> spine;
                for (int k = 0; k <= 12; ++k) spine.push_back(gb.cam.project(bezier3(f.a, f.b, f.c, float(k) / 12.0f)));
                StrokeStyle sst;
                sst.width = shaftW;
                sst.pressure = press;
                sst.graininess = 0.34f;
                sst.compressed = isPrimary;
                sst.taperStart = 0.14f;
                sst.taperEnd = 0.42f;
                cv.drawStroke(spine, sst, rng);

                Vec2 tipDir = (spine.back() - spine[spine.size() - 3]).norm();
                Vec2 sideDir = tipDir.perp();
                for (int b = 0; b < (isPrimary ? 6 : 4); ++b) {
                    float t = rng.range(0.32f, 0.90f);
                    Vec2 p0 = gb.cam.project(bezier3(f.a, f.b, f.c, t));
                    float sgn = (b % 2 == 0) ? 1.0f : -1.0f;
                    Vec2 p1 = p0 + tipDir * rng.range(20.0f, 46.0f) + sideDir * (sgn * rng.range(6.0f, 15.0f));
                    StrokeStyle bst;
                    bst.width = rng.range(1.5f, 2.8f);
                    bst.pressure = rng.range(0.48f, 0.84f);
                    bst.graininess = 0.42f;
                    bst.taperEnd = 0.55f;
                    bst.compressed = isPrimary && (t > 0.52f);
                    cv.drawBezierStroke(p0, (p0 + p1) * 0.5f + sideDir * (sgn * 3.0f), p1, bst, rng, 8);
                }
            }
        };
        drawFeatherDetail(primaries,    2.2f, 0.88f, true);
        drawFeatherDetail(secondaries,  1.8f, 0.62f, false);
        drawFeatherDetail(tailFeathers, 2.0f, 0.72f, false);

        // 2. Intelligent gleaming dark crow eye + subtle pale brow sheen + pinpoint paper catchlight!
        Vec2 e2 = gb.cam.project(eyePos);
        cv.liftHighlight(e2 + Vec2{2.0f, -13.0f}, 24.0f, 8.5f, 0.15f, 0.46f);
        drawCharcoalEye(cv, e2, 14.0f, 13.0f, 0.0f, Vec2{-4.2f, -4.2f}, 4.4f, rng, false, 0.08f);

        // 3. CRISP SHARP ARCHED CORVID BEAK + NASAL BRISTLES
        Vec2 bBase2 = gb.cam.project(beakBase);
        Vec2 bTip2  = gb.cam.project(beakTip);
        StrokeStyle bst;
        bst.width = 2.8f; bst.pressure = 0.96f; bst.graininess = 0.18f; bst.compressed = true;
        bst.taperEnd = 0.45f;
        // Sleek arched culmen curve descending to sharp slightly overhanging tip!
        cv.drawBezierStroke(bBase2 + Vec2{8, -15},
                            Vec2{lerpf(bBase2.x, bTip2.x, 0.55f), lerpf(bBase2.y, bTip2.y, 0.55f) - 12.0f},
                            bTip2 + Vec2{-4, 2}, bst, rng, 14);
        // Crisp dark commissure (mouth line)
        bst.width = 2.4f;
        cv.drawBezierStroke(bBase2 + Vec2{16, 4},
                            Vec2{lerpf(bBase2.x, bTip2.x, 0.50f), lerpf(bBase2.y, bTip2.y, 0.50f) + 1.0f},
                            bTip2 + Vec2{-1, 1}, bst, rng, 14);
        // Clean lower mandible underside converging cleanly to sharp tip
        bst.width = 2.8f;
        cv.drawBezierStroke(bBase2 + Vec2{10, 17},
                            Vec2{lerpf(bBase2.x, bTip2.x, 0.48f), lerpf(bBase2.y, bTip2.y, 0.48f) + 9.0f},
                            bTip2 + Vec2{6, 1}, bst, rng, 12);

        // Corvid nasal bristle tuft over upper bill base
        StrokeStyle brSt;
        brSt.width = 1.6f; brSt.pressure = 0.86f; brSt.graininess = 0.32f; brSt.compressed = true;
        for (int i = 0; i < 8; ++i) {
            Vec2 a = bBase2 + Vec2{rng.range(-2.0f, 12.0f), rng.range(-15.0f, -5.0f)};
            Vec2 c = a + Vec2{-rng.range(24.0f, 44.0f), rng.range(-2.0f, 5.0f)};
            cv.drawBezierStroke(a, (a + c) * 0.5f + Vec2{0, -2.5f}, c, brSt, rng, 6);
        }
        // Crisp glossy highlight along upper beak ridge
        cv.liftHighlight(Vec2{lerpf(bBase2.x, bTip2.x, 0.50f), lerpf(bBase2.y, bTip2.y, 0.50f) - 6.5f},
                         28.0f, 3.6f, 0.18f, 0.72f);

        // 4. CRISP DARK SCALY LEGS, BENT ANKLES, JOINTED TOES & CURVED TALONS
        auto drawFootAccents = [&](const Vec3& ankle, const Vec3& foot, const std::vector<ToeSpec>& toes, float scale) {
            Vec2 a2 = gb.cam.project(ankle);
            Vec2 f2 = gb.cam.project(foot);
            StrokeStyle lst;
            lst.width = 3.2f * scale; lst.pressure = 0.94f; lst.graininess = 0.22f; lst.compressed = true;
            cv.drawBezierStroke(a2 + Vec2{5, 0}, (a2 + f2) * 0.5f + Vec2{4, 0}, f2 + Vec2{4, 0}, lst, rng, 10);

            StrokeStyle scSt;
            scSt.width = 1.4f; scSt.pressure = 0.68f; scSt.compressed = true;
            for (int k = 1; k <= 7; ++k) {
                Vec2 p = a2 + (f2 - a2) * (float(k) / 8.0f);
                cv.drawBezierStroke(p + Vec2{-7, -1}, p, p + Vec2{7, 1}, scSt, rng, 4);
            }
            for (const auto& t : toes) {
                Vec2 p0 = gb.cam.project(t.a);
                Vec2 p1 = gb.cam.project(t.b);
                Vec2 p2 = gb.cam.project(t.c);
                StrokeStyle tst;
                tst.width = 2.8f * scale; tst.pressure = 0.95f; tst.graininess = 0.20f; tst.compressed = true;
                cv.drawBezierStroke(p0, p1 + Vec2{0, -3}, p2, tst, rng, 8);
                Vec2 dir = (p2 - p1).norm();
                Vec2 clTip = p2 + Vec2{dir.x * 13.0f, 11.0f};
                tst.width = 2.2f * scale; tst.taperEnd = 0.65f;
                cv.drawBezierStroke(p2, p2 + Vec2{dir.x * 8.0f, 2.0f}, clTip, tst, rng, 6);
            }
        };
        drawFootAccents(nearAnkle, nearFoot, nearToes, 1.0f);
        drawFootAccents(farAnkle,  farFoot,  farToes,  0.90f);

        // 5. Narrow glossy paper gleam on crown ridge & upper wrist arch (paper left for lights!)
        cv.liftHighlight(gb.cam.project(Vec3{-0.31f, 0.395f, 0.16f}), 24.0f, 6.5f, 0.18f, 0.48f);
        cv.liftHighlight(gb.cam.project(Vec3{0.21f, 0.61f, 0.18f}), 24.0f, 7.5f, -0.78f, 0.45f);
    }

    cv.savePNG(outPath);
}

} // namespace charcoal
