// Dedicated ink post-processing passes for Way::Fast (built-in `ink`, `ink_indigo`, `ink_sepia` ONLY):
//   INK_CLEAN : seals 1-2 px sky pinholes in rock seams & removes isolated crumbs/specks while preserving
//               continuous dark cracks, thin ropes/staves/birds, crimson accents, and smooth mist gradients.
//   INK_AA    : morphological contour antialiasing (up to 12-px span search along edge tangents) on clean
//               flat ink tones, followed by crisp 4K sheet-locked rice-paper tooth & gentle vignette.
import film;
#if INK_AA
import names;
#endif

struct PictureFrame
{
    uint2 size;
    float samples;
    float pixel;
    float4 right;
    float4 middle;
    float4 up;
    FilmMoment moment;
    float time;
    uint4 spared;
    float unit;
    float4 sun;
    float focus;
    uint  objects;
    uint2 half_size;
    uint2 qtr_size;
    uint2 _pad2;
    float4 cam_pos;
    float4 wind;
};
ConstantBuffer<PictureFrame> picture;

uint pictureIndex(int2 p)
{
    p = clamp(p, int2(0), int2(picture.size) - 1);
    return uint(p.y) * picture.size.x + uint(p.x);
}

float ink_luma(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }

#if INK_CLEAN
StructuredBuffer<float4> ink_in;
RWStructuredBuffer<float4> ink_out;

float4 read_ink(int2 p)
{
    return ink_in[pictureIndex(p)];
}

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= picture.size)) return;
    int2 p = int2(id.xy);
    uint at = pictureIndex(p);
    float4 c0 = ink_in[at];
    float f0 = c0.a;

    // Water passes straight through untouched.
    if (f0 > 1.5 && f0 < 2.5)
    {
        ink_out[at] = c0;
        return;
    }

    // Gather 3x3 neighborhood.
    float4 n[9];
    float  lum[9];
    float  lmin = 1e9, lmax = -1e9;
    int solid8 = 0;
    int rock8  = 0;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy)
    {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx)
        {
            int idx = (dy + 1) * 3 + (dx + 1);
            float4 v = read_ink(p + int2(dx, dy));
            n[idx] = v;
            float l = ink_luma(v.rgb);
            lum[idx] = l;
            lmin = min(lmin, l);
            lmax = max(lmax, l);
            if (idx != 4)
            {
                if (v.a > 0.5 && (v.a < 1.5 || v.a > 2.5)) solid8 += 1;
                if (v.a > 0.5 && v.a < 1.5) rock8 += 1;
            }
        }
    }

    // 0. Absorb tiny enclosed dark-rock / pine-crown tone islands (< ~6*unit px across) into their surrounding mass
    //    so small facets & swaying crown tips never pop black<->grey from frame to frame.
    //    Protects sky, water, warm accents (`f0 > 2.5`), bright blossoms (`l0 > 0.54`), vivid green leaves, and cracks.
    if (f0 > 0.5 && f0 < 1.5)
    {
        float l0 = lum[4];
        bool is_bright_leaf = (c0.g - c0.r > 0.12) && (l0 > 0.34);
        if (l0 < 0.54 && !is_bright_leaf)
        {
            int rr = clamp(int(round(3.2 * picture.unit)), 2, 6);
            static const int2 R8[8] = {
                int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1),
                int2(1, 1), int2(-1, -1), int2(1, -1), int2(-1, 1)
            };
            int same_r = 0;
            int other_r = 0;
            int sky_r = 0;
            bool same_dir[8];
            float3 other_sum = float3(0.0);
            [unroll]
            for (int ri = 0; ri < 8; ++ri)
            {
                float4 rv = read_ink(p + R8[ri] * rr);
                same_dir[ri] = false;
                if (rv.a < 0.5)
                {
                    sky_r += 1;
                }
                else if (rv.a > 0.5 && rv.a < 1.5)
                {
                    float rl = ink_luma(rv.rgb);
                    if (abs(rl - l0) < 0.075)
                    {
                        same_r += 1;
                        same_dir[ri] = true;
                    }
                    else if (rl < 0.54)
                    {
                        other_r += 1;
                        other_sum += rv.rgb;
                    }
                }
            }
            bool opp_same = (same_dir[0] && same_dir[1]) || (same_dir[2] && same_dir[3])
                         || (same_dir[4] && same_dir[5]) || (same_dir[6] && same_dir[7]);
            if (same_r <= 1 && other_r >= 5 && sky_r <= 2 && !opp_same)
            {
                // Snap cleanly to the surrounding rock/crown tone (pick ring tap closest to other_sum mean).
                float3 target_c = other_sum / float(other_r);
                float target_l = ink_luma(target_c);
                float3 best_c = target_c;
                float best_d = 1e9;
                [unroll]
                for (int ri = 0; ri < 8; ++ri)
                {
                    float4 rv = read_ink(p + R8[ri] * rr);
                    if (rv.a > 0.5 && rv.a < 1.5)
                    {
                        float rl = ink_luma(rv.rgb);
                        if (abs(rl - l0) >= 0.075 && rl < 0.54)
                        {
                            float d = abs(rl - target_l);
                            if (d < best_d) { best_d = d; best_c = rv.rgb; }
                        }
                    }
                }
                ink_out[at] = float4(best_c, 1.0);
                return;
            }
        }
    }

    // Smooth regions (e.g. mist gradients on far stacks, flat ink planes, sky washes) need zero cleanup.
    if (lmax - lmin < 0.075)
    {
        ink_out[at] = c0;
        return;
    }

    // 1. Seal 1-2 px sky pinholes & hairline white slits trapped inside rock cladding seams.
    if (f0 < 0.5)
    {
        bool l1 = n[3].a > 0.5 && n[3].a < 1.5;
        bool r1 = n[5].a > 0.5 && n[5].a < 1.5;
        bool u1 = n[1].a > 0.5 && n[1].a < 1.5;
        bool d1 = n[7].a > 0.5 && n[7].a < 1.5;
        float4 fl2 = read_ink(p + int2(-2, 0));
        float4 fr2 = read_ink(p + int2( 2, 0));
        float4 fu2 = read_ink(p + int2(0, -2));
        float4 fd2 = read_ink(p + int2(0,  2));
        bool bridge_h = (l1 || (fl2.a > 0.5 && fl2.a < 1.5)) && (r1 || (fr2.a > 0.5 && fr2.a < 1.5));
        bool bridge_v = (u1 || (fu2.a > 0.5 && fu2.a < 1.5)) && (d1 || (fd2.a > 0.5 && fd2.a < 1.5));

        if (rock8 >= 5 || (bridge_h && (u1 || d1)) || (bridge_v && (l1 || r1)))
        {
            // Fill pinhole with the darkest solid rock neighbor so seams seal cleanly.
            float3 best_c = c0.rgb;
            float best_l = 1e9;
            [unroll]
            for (int i = 0; i < 9; ++i)
            {
                if (i == 4) continue;
                if (n[i].a > 0.5 && n[i].a < 1.5 && lum[i] < best_l)
                {
                    best_l = lum[i];
                    best_c = n[i].rgb;
                }
            }
            if (best_l < 1e8)
            {
                ink_out[at] = float4(best_c, 1.0);
                return;
            }
        }
        ink_out[at] = c0;
        return;
    }

    // 2. Kill single isolated 1-pixel dark crumbs floating in the sky (ropes/staves/birds always have >= 2 solid neighbors).
    if (solid8 <= 1)
    {
        float3 sky_sum = float3(0.0);
        float sky_n = 0.0;
        [unroll]
        for (int i = 0; i < 9; ++i)
        {
            if (i != 4 && n[i].a < 0.5) { sky_sum += n[i].rgb; sky_n += 1.0; }
        }
        if (sky_n > 0.0)
        {
            ink_out[at] = float4(sky_sum / sky_n, 0.0);
            return;
        }
    }

    // 3. Remove isolated specks & small flickering tone islands inside solid rock/foliage (`f0 == 1.0`).
    // Protect crimson accents (`f0 == 3.0`) and continuous thin dark cracks.
    if (f0 > 0.5 && f0 < 1.5 && rock8 >= 4)
    {
        float l0 = lum[4];
        int same = 0;
        float rock_sum_l = 0.0;
        [unroll]
        for (int i = 0; i < 9; ++i)
        {
            if (i == 4) continue;
            if (n[i].a > 0.5 && n[i].a < 1.5)
            {
                rock_sum_l += lum[i];
                if (abs(lum[i] - l0) < 0.075) same += 1;
            }
        }
        float mean_rock_l = rock_sum_l / float(rock8);

        // Preserve thin connected dark ink cracks (connected across opposite sides of center).
        bool mN = abs(lum[1] - l0) < 0.075, mS = abs(lum[7] - l0) < 0.075;
        bool mW = abs(lum[3] - l0) < 0.075, mE = abs(lum[5] - l0) < 0.075;
        bool mNW = abs(lum[0] - l0) < 0.075, mSE = abs(lum[8] - l0) < 0.075;
        bool mNE = abs(lum[2] - l0) < 0.075, mSW = abs(lum[6] - l0) < 0.075;
        bool is_connected_dark_line = (l0 < mean_rock_l - 0.08)
            && ((mN && mS) || (mW && mE) || (mNW && mSE) || (mNE && mSW));

        // 3a: 1-2 px isolated speck inside rock.
        bool kill_speck = (same <= 2) && !is_connected_dark_line;

        // 3b: Tiny isolated 2x2..3x3 clump (bright seam crumb OR detached dark pepper dot) inside rock (5x5 majority check).
        if (!kill_speck && !is_connected_dark_line && abs(l0 - mean_rock_l) > 0.07)
        {
            int same5 = 0;
            int other5 = 0;
            for (int dy5 = -2; dy5 <= 2; ++dy5)
            {
                for (int dx5 = -2; dx5 <= 2; ++dx5)
                {
                    float4 qv = read_ink(p + int2(dx5, dy5));
                    if (qv.a < 0.5 || qv.a > 1.5) continue;
                    float ql = ink_luma(qv.rgb);
                    if (abs(ql - l0) < 0.075) same5 += 1;
                    else other5 += 1;
                }
            }
            if (same5 <= 10 && other5 >= 11) kill_speck = true;
        }

        if (kill_speck)
        {
            // Replace with the rock neighbor closest to the mean rock luminance (clean majority tone).
            float3 best_c = c0.rgb;
            float best_d = 1e9;
            [unroll]
            for (int i = 0; i < 9; ++i)
            {
                if (i == 4) continue;
                if (n[i].a > 0.5 && n[i].a < 1.5 && abs(lum[i] - l0) >= 0.075)
                {
                    float d = abs(lum[i] - mean_rock_l);
                    if (d < best_d)
                    {
                        best_d = d;
                        best_c = n[i].rgb;
                    }
                }
            }
            ink_out[at] = float4(best_c, 1.0);
            return;
        }
    }

    ink_out[at] = c0;
}
#endif

#if INK_AA
StructuredBuffer<float4> ink_in;
#if OUTPUT_U8
RWStructuredBuffer<uint> result_rgba8;
#else
RWStructuredBuffer<float3> result;
RWStructuredBuffer<float3> result_linear;
float to_linear(float v) { return v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4); }
#endif

float3 read_rgb(int2 p) { return ink_in[pictureIndex(p)].rgb; }

float3 sample_bilinear(float2 pf)
{
    int2 p0 = int2(floor(pf));
    float2 f = pf - float2(p0);
    float3 c00 = read_rgb(p0);
    float3 c10 = read_rgb(p0 + int2(1, 0));
    float3 c01 = read_rgb(p0 + int2(0, 1));
    float3 c11 = read_rgb(p0 + int2(1, 1));
    return lerp(lerp(c00, c10, f.x), lerp(c01, c11, f.x), f.y);
}

// Sheet-locked 2D rice-paper tooth (applied AFTER edge AA so AA sees clean flat ink tones).
float post_hash2(int2 p, uint salt)
{
    uint h = uint(p.x) * 374761393u ^ uint(p.y) * 668265263u ^ salt * 1442695041u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    return float((h ^ (h >> 16u)) & 0x00ffffffu) * (2.0 / 16777215.0) - 1.0;
}
float post_noise2(float2 p, uint salt)
{
    int2 i = int2(floor(p));
    float2 f = p - float2(i);
    float2 u = f * f * (3.0 - 2.0 * f);
    float a = post_hash2(i, salt);
    float b = post_hash2(i + int2(1, 0), salt);
    float c = post_hash2(i + int2(0, 1), salt);
    float d = post_hash2(i + int2(1, 1), salt);
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}
float post_paper_grain(float2 pixel)
{
    float2 p = pixel / max(picture.unit, 0.25);
    float2 r1 = float2(p.x * 0.80 - p.y * 0.60, p.x * 0.60 + p.y * 0.80);
    float2 r2 = float2(p.x * 0.53 + p.y * 0.85, -p.x * 0.85 + p.y * 0.53);
    float tooth = 0.55 * post_noise2(r1 * (1.0 / 18.0), 7001u)
                + 0.45 * post_noise2(r2 * (1.0 / 42.0) + float2(13.7, 5.1), 7003u);
    float fiber = post_noise2(float2(p.x * (1.0 / 72.0), p.y * (1.0 / 14.0)), 7103u) * 0.008;
    return 1.0 + (0.011 * tooth + fiber) * filmValue(LOOK_GRAIN);
}

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= picture.size)) return;
    int2 p = int2(id.xy);
    uint at = pictureIndex(p);

    float3 rgbM = read_rgb(p);
    float lumaM  = ink_luma(rgbM);
    float lumaN  = ink_luma(read_rgb(p + int2( 0, -1)));
    float lumaS  = ink_luma(read_rgb(p + int2( 0,  1)));
    float lumaW  = ink_luma(read_rgb(p + int2(-1,  0)));
    float lumaE  = ink_luma(read_rgb(p + int2( 1,  0)));

    float lumaMin = min(lumaM, min(min(lumaN, lumaS), min(lumaW, lumaE)));
    float lumaMax = max(lumaM, max(max(lumaN, lumaS), max(lumaW, lumaE)));
    float lumaRange = lumaMax - lumaMin;

    float3 col = rgbM;
    // Morphological contour AA along edges with contrast >= 0.05 (smooth mist gradients untouched!).
    if (lumaRange >= max(0.035, lumaMax * 0.065))
    {
        float lumaNW = ink_luma(read_rgb(p + int2(-1, -1)));
        float lumaNE = ink_luma(read_rgb(p + int2( 1, -1)));
        float lumaSW = ink_luma(read_rgb(p + int2(-1,  1)));
        float lumaSE = ink_luma(read_rgb(p + int2( 1,  1)));

        float lumaNS = lumaN + lumaS;
        float lumaWE = lumaW + lumaE;
        float edgeHorz = abs(-2.0 * lumaW + lumaNW + lumaSW)
                       + abs(-2.0 * lumaM + lumaNS) * 2.0
                       + abs(-2.0 * lumaE + lumaNE + lumaSE);
        float edgeVert = abs(-2.0 * lumaN + lumaNW + lumaNE)
                       + abs(-2.0 * lumaM + lumaWE) * 2.0
                       + abs(-2.0 * lumaS + lumaSW + lumaSE);
        bool isHorz = edgeHorz >= edgeVert;

        float luma1 = isHorz ? lumaN : lumaW;
        float luma2 = isHorz ? lumaS : lumaE;
        float grad1 = abs(luma1 - lumaM);
        float grad2 = abs(luma2 - lumaM);
        bool is1Steepest = grad1 >= grad2;
        float gradScaled = 0.25 * max(grad1, grad2);

        float stepSign = is1Steepest ? -1.0 : 1.0;
        float lumaLocalAvg = 0.5 * (lumaM + (is1Steepest ? luma1 : luma2));

        float2 posB = float2(p);
        if (isHorz) posB.y += stepSign * 0.5;
        else        posB.x += stepSign * 0.5;
        float2 offNP = isHorz ? float2(1.0, 0.0) : float2(0.0, 1.0);

        static const float STEPS[10] = { 1.0, 1.0, 1.0, 1.0, 1.0, 1.5, 2.0, 2.0, 2.0, 4.0 };
        float2 posN = posB - offNP;
        float2 posP = posB + offNP;
        float lumaEndN = ink_luma(sample_bilinear(posN)) - lumaLocalAvg;
        float lumaEndP = ink_luma(sample_bilinear(posP)) - lumaLocalAvg;
        bool doneN = abs(lumaEndN) >= gradScaled;
        bool doneP = abs(lumaEndP) >= gradScaled;

        for (uint s = 0; s < 10 && !(doneN && doneP); ++s)
        {
            if (!doneN)
            {
                posN -= offNP * STEPS[s];
                lumaEndN = ink_luma(sample_bilinear(posN)) - lumaLocalAvg;
                doneN = abs(lumaEndN) >= gradScaled;
            }
            if (!doneP)
            {
                posP += offNP * STEPS[s];
                lumaEndP = ink_luma(sample_bilinear(posP)) - lumaLocalAvg;
                doneP = abs(lumaEndP) >= gradScaled;
            }
        }

        float distN = isHorz ? (float(p.x) - posN.x) : (float(p.y) - posN.y);
        float distP = isHorz ? (posP.x - float(p.x)) : (posP.y - float(p.y));
        bool isDirN = distN < distP;
        float distMin = min(distN, distP);
        float spanLen = max(distN + distP, 1.0);
        float lumaEndMin = isDirN ? lumaEndN : lumaEndP;

        bool goodSpan = ((lumaM - lumaLocalAvg) < 0.0) != (lumaEndMin < 0.0);
        float pixelOffset = goodSpan ? (0.5 - distMin / spanLen) : 0.0;

        // Gentle subpixel smoothing for 1-px micro-steps without softening flat interiors or crisp lines.
        float lumaAvg3x3 = (2.0 * (lumaNS + lumaWE) + lumaNW + lumaNE + lumaSW + lumaSE) * (1.0 / 12.0);
        float subpixA = saturate(abs(lumaAvg3x3 - lumaM) / max(lumaRange, 1e-4));
        float subpixB = (-2.0 * subpixA + 3.0) * subpixA * subpixA;
        float subpixOffset = subpixB * subpixB * 0.38;

        float finalOffset = max(pixelOffset, subpixOffset);
        float2 samplePos = float2(p) + (isHorz ? float2(0.0, stepSign * finalOffset) : float2(stepSign * finalOffset, 0.0));
        col = sample_bilinear(samplePos);
    }

    // Apply subtle organic sheet-locked rice-paper tooth (zero regular grid grain, attenuated on water) and gentle vignette.
    float surf_flag = ink_in[at].a;
    float grain_w = (surf_flag > 1.5 && surf_flag < 2.5) ? 0.15 : 1.0;
    col = saturate(col * lerp(1.0, post_paper_grain(float2(id.xy)), grain_w));
    float2 uv = (float2(id.xy) + 0.5) / float2(picture.size);
    float2 qv = uv - 0.5;
    float vig = 1.0 - 0.055 * dot(qv, qv);
    col = saturate(col * vig);

#if OUTPUT_U8
    uint3 q = uint3(round(col * 255.0));
    result_rgba8[at] = q.x | (q.y << 8u) | (q.z << 16u) | 0xff000000u;
#else
    result[at] = col;
    result_linear[at] = float3(to_linear(col.r), to_linear(col.g), to_linear(col.b));
#endif
}
#endif
