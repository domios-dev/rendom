// Hardware RayQuery compute baker for 3D Light Grid zones (L1 SH + 8x8 octahedral Chebyshev).
// - LG_PASS == 0: Probe relocation & inside-solid culling (32 deterministic Fibonacci rays/probe).
// - LG_PASS == 1: Multi-bounce deterministic SH + 8x8 Chebyshev bake (`bake.rays` Fibonacci rays/probe).
//   Reads previous-bounce `lg_sh` via `sampleLightGridSurface` when `bake.bounce_idx > 0`.
//   Strictly deterministic: zero cross-frame history; identical on every machine and render order.
#define LIGHT_GRID_BAKE 1
#include "fog.slang"
#include "fast_gbuf.slang"
#include "fast_shadows.slang"
#include "water_reflection.slang"
#if LG_PASS != 0
#include "light_grid.slang"
#endif

StructuredBuffer<LookStage> stage;
StructuredBuffer<Lamp> lamps;
StructuredBuffer<Spot> spots;

struct LightGridBakeParams
{
    float3 box_min;
    float  spacing;
    float3 step;
    float  max_dist;
    uint3  dims;
    uint   probe_count;
    uint   rays;
    uint   bounce_idx;
    uint   seed;
    uint   flags;      // bit 0: include_sky, bit 1: include_key, bit 2: include_emissive
    uint4  lamp_mask;        // 128-bit mask of lamps whose bounce is baked (mixed + baked)
    uint4  baked_direct_mask;// 128-bit mask of LightMode::Baked lamps whose direct light is also baked
};

ConstantBuffer<LightGridBakeParams> bake;

#if LG_PASS == 0
RWStructuredBuffer<float4> lg_offsets_out;
#elif LG_PASS == 1
RWStructuredBuffer<uint4> lg_sh_out;
RWStructuredBuffer<uint>  lg_vis_out;
#else
RWStructuredBuffer<uint4> lg_sh_out;
#endif

static const float LG_GOLDEN_ANGLE = 2.39996322972865332; // pi * (3 - sqrt(5))

float3 lgFibDir(uint i, uint n, float rot_phi, float z_jitter)
{
    float y = 1.0 - 2.0 * (float(i) + z_jitter) / float(n);
    float r = sqrt(max(0.0, 1.0 - y * y));
    float phi = float(i) * LG_GOLDEN_ANGLE + rot_phi;
    return float3(r * cos(phi), r * sin(phi), y);
}

uint lgHash(uint a, uint b)
{
    uint x = a * 747796405u + b * 2891336453u + 277803737u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    return (x >> 22u) ^ x;
}

bool lgLampIncluded(uint idx)
{
    if (idx >= 128u) return false;
    return ((bake.lamp_mask[idx >> 5u] >> (idx & 31u)) & 1u) != 0u;
}

bool lgLampBakedDirect(uint idx)
{
    if (idx >= 128u) return false;
    return ((bake.baked_direct_mask[idx >> 5u] >> (idx & 31u)) & 1u) != 0u;
}

uint lgFindNamed(uint object_id)
{
    uint low = 0u, high = frame.objects;
    while (low < high)
    {
        uint mid = (low + high) >> 1u;
        uint other = refl_named[mid].object;
        if (other == object_id) return mid;
        if (object_id < other) high = mid;
        else low = mid + 1u;
    }
    return frame.objects;
}

#if LG_PASS != 0
uint lgOctBin8x8(float3 dir)
{
    float2 uv = saturate(lgOctEncode(dir));
    uint2 ij = min(uint2(uv * float(LIGHT_GRID_OCT_RES)), uint2(LIGHT_GRID_OCT_RES - 1u));
    return ij.y * LIGHT_GRID_OCT_RES + ij.x;
}
#endif

// Traces ONLY static geometry (landed TLAS + planes) so moving figures/doors never bake silhouettes.
WaterReflectionHit lgTraceStatic(RayDesc ray, out bool hit_backface)
{
    WaterReflectionHit hit = { ray.TMax, 0u, 0u, 0u, float3(1.0), float3(0.0, 0.0, 1.0) };
    hit_backface = false;
    if (sparams.has_landed != 0u)
    {
        RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
        q.TraceRayInline(landed, RAY_FLAG_NONE, SHADOW_MASK, ray);
        q.Proceed();
        if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
        {
            reflect_accel_hit(q.CommittedInstanceID(), q.CommittedPrimitiveIndex(),
                              q.CommittedGeometryIndex(), q.CommittedRayT(),
                              q.CommittedTriangleBarycentrics(), true, hit);
            // Determine front/back from the outward geometric normal (invariant to BLAS triangle winding).
            hit_backface = dot(hit.normal, ray.Direction) > 0.0;
        }
    }
    for (uint i = 0u; i < sparams.planes; ++i)
    {
        PlaneRest plane = planes[i];
        if ((plane.seen & SHADOW_MASK & 15u) == 0u) continue;
        float3 o = rotateBack(plane.turn, ray.Origin - plane.middle);
        float3 w = rotateBack(plane.turn, ray.Direction);
        if (abs(w.z) < 1e-8) continue;
        float t = (0.5 * plane.size.z - o.z) / w.z;
        if (t <= ray.TMin || t >= hit.distance || any(abs(o.xy + w.xy * t) > 0.5 * plane.size.xy)) continue;
        hit_backface = (w.z > 0.0);
        hit = { t, plane.object, 0u, plane.object, float3(1.0), rotate(plane.turn, float3(0.0, 0.0, 1.0)) };
    }
    return hit;
}

float lgTraceStaticShadow(float3 from, float3 way, float far)
{
    if (far <= 0.0) return 1.0;
    RayDesc desc = { from, 0.0, way, far };
    if (sparams.has_landed != 0u)
    {
        RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
        q.TraceRayInline(landed, RAY_FLAG_NONE, SHADOW_MASK, desc);
        q.Proceed();
        if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) return 0.0;
    }
    if (sparams.planes != 0u && anyPlaneHit(from, way, far)) return 0.0;
    return 1.0;
}

#if LG_PASS == 0
// Pass 0: Probe relocation & inside-solid detection.
[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint p = id.x;
    if (p >= bake.probe_count) return;

    uint xy = bake.dims.x * bake.dims.y;
    uint pz = p / xy;
    uint rem = p - pz * xy;
    uint py = rem / bake.dims.x;
    uint px = rem - py * bake.dims.x;
    float3 base_pos = bake.box_min + float3(px, py, pz) * bake.step;

    const uint N = 32u;
    float max_off = 0.42 * bake.spacing;
    float min_clear = 0.18 * bake.spacing;

    uint back_count = 0u;
    float closest_back = 1e9;
    float3 closest_back_dir = float3(0.0);
    float closest_front = 1e9;
    float3 closest_front_n = float3(0.0);
    float3 farthest_front_dir = float3(0.0);
    float farthest_front_d = 0.0;

    for (uint i = 0u; i < N; ++i)
    {
        float3 dir = lgFibDir(i, N, 0.37, 0.5);
        RayDesc r = { base_pos, 0.0, dir, bake.spacing * 1.5 };
        bool back = false;
        WaterReflectionHit h = lgTraceStatic(r, back);
        if (h.object == 0u)
        {
            if (bake.spacing * 1.5 > farthest_front_d)
            {
                farthest_front_d = bake.spacing * 1.5;
                farthest_front_dir = dir;
            }
            continue;
        }
        if (back)
        {
            back_count++;
            if (h.distance < closest_back)
            {
                closest_back = h.distance;
                closest_back_dir = dir;
            }
        }
        else
        {
            if (h.distance < closest_front)
            {
                closest_front = h.distance;
                closest_front_n = dot(h.normal, dir) > 0.0 ? -h.normal : h.normal;
            }
            if (h.distance > farthest_front_d)
            {
                farthest_front_d = h.distance;
                farthest_front_dir = dir;
            }
        }
    }

    float3 offset = float3(0.0);
    float valid = 1.0;

    if (back_count > N / 4u)
    {
        // Probe sits inside a solid wall/pillar: try pushing out along shortest exit.
        if (closest_back + 0.08 <= max_off)
        {
            offset = closest_back_dir * min(closest_back + 0.08, max_off);
            // Verify relocated point is now in open air.
            uint b2 = 0u;
            for (uint i = 0u; i < 16u; ++i)
            {
                float3 dir = lgFibDir(i, 16u, 1.13, 0.5);
                RayDesc r = { base_pos + offset, 0.0, dir, bake.spacing };
                bool back = false;
                WaterReflectionHit h = lgTraceStatic(r, back);
                if (h.object != 0u && back) b2++;
            }
            if (b2 > 4u)
            {
                offset = float3(0.0);
                valid = 0.0;
            }
        }
        else
        {
            valid = 0.0;
        }
    }
    else if (closest_front < min_clear)
    {
        // Nudge probe slightly off the wall surface to eliminate grid ripples on jambs/walls.
        float3 push = normalize(closest_front_n + 0.25 * farthest_front_dir);
        float dist_push = min(min_clear - closest_front + 0.04, max_off);
        RayDesc check_r = { base_pos, 0.0, push, dist_push + 0.05 };
        bool back = false;
        WaterReflectionHit ch = lgTraceStatic(check_r, back);
        if (ch.object == 0u || ch.distance > dist_push + 0.04)
        {
            offset = push * dist_push;
        }
    }

    lg_offsets_out[p] = float4(offset, valid);
}
#elif LG_PASS == 1
// Pass 1: Deterministic Fibonacci-sphere multi-bounce L1 SH + 8x8 octahedral Chebyshev bake.
[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint p = id.x;
    if (p >= bake.probe_count) return;

    float4 off = lg_offsets[p];
    if (off.w <= 0.5)
    {
        lg_sh_out[2u * p + 0u] = uint4(0u);
        lg_sh_out[2u * p + 1u] = uint4(0u);
        if (bake.bounce_idx == 0u)
        {
            uint vbase = p * LIGHT_GRID_OCT_SIZE;
            uint zero_mom = lgPackHalf2(float2(0.0, 0.0));
            for (uint b = 0u; b < LIGHT_GRID_OCT_SIZE; ++b) lg_vis_out[vbase + b] = zero_mom;
        }
        return;
    }

    uint xy = bake.dims.x * bake.dims.y;
    uint pz = p / xy;
    uint rem = p - pz * xy;
    uint py = rem / bake.dims.x;
    uint px = rem - py * bake.dims.x;
    float3 probe_pos = bake.box_min + float3(px, py, pz) * bake.step + off.xyz;

    LookStage st = stage[0];
    uint n_rays = max(bake.rays, 64u);
    uint h_seed = lgHash(p ^ (bake.bounce_idx * 1664525u), bake.seed);
    float rot_phi = TURN * (float(h_seed & 65535u) / 65536.0);
    float z_jit   = 0.25 + 0.5 * (float(h_seed >> 16u) / 65536.0);

    bool inc_sky      = (bake.flags & 1u) != 0u;
    bool inc_key      = (bake.flags & 2u) != 0u;
    bool inc_emissive = (bake.flags & 4u) != 0u;

    float3 sum_L0  = float3(0.0);
    float3 sum_L1x = float3(0.0);
    float3 sum_L1y = float3(0.0);
    float3 sum_L1z = float3(0.0);
    float  sum_sky = 0.0;

    float bin_d[LIGHT_GRID_OCT_SIZE];
    float bin_d2[LIGHT_GRID_OCT_SIZE];
    float bin_cnt[LIGHT_GRID_OCT_SIZE];
    if (bake.bounce_idx == 0u)
    {
        for (uint b = 0u; b < LIGHT_GRID_OCT_SIZE; ++b)
        {
            bin_d[b] = 0.0;
            bin_d2[b] = 0.0;
            bin_cnt[b] = 0.0;
        }
    }

    for (uint i = 0u; i < n_rays; ++i)
    {
        float3 way = lgFibDir(i, n_rays, rot_phi, z_jit);
        RayDesc ray = { probe_pos, 0.0, way, bake.max_dist };
        bool hit_back = false;
        WaterReflectionHit hit = lgTraceStatic(ray, hit_back);

        float clamped_d = hit.object == 0u ? bake.max_dist : min(hit.distance, bake.max_dist);
        if (bake.bounce_idx == 0u)
        {
            uint bin = lgOctBin8x8(way);
            // Backface hits clamp to 0 distance so probes never leak through walls.
            float vis_d = hit_back ? 0.0 : clamped_d;
            bin_d[bin]   += vis_d;
            bin_d2[bin]  += vis_d * vis_d;
            bin_cnt[bin] += 1.0;
        }

        float3 L = float3(0.0);
        if (hit.object == 0u)
        {
            sum_sky += 1.0;
            if (inc_sky)
            {
                L = sky_light(st.sky, way) + moon_glow(st.moon, way)
                    + st.sky.fill * lerp(1.0, 0.5 + 0.5 * way.z, st.sky.fill_up);
            }
        }
        else if (!hit_back)
        {
            float3 place = probe_pos + way * hit.distance;
            float3 normal = dot(hit.normal, way) > 0.0 ? -hit.normal : hit.normal;
            float3 colour = float3(0.0);
            float3 glow = float3(0.0);

            uint obj = lgFindNamed(hit.object);
            if (obj < frame.objects)
            {
                Named n = refl_named[obj];
                if (n.family == PLAIN)
                {
                    Plain pl = refl_plain[n.slot];
                    colour = hit.colour * pl.colour * (1.0 - pl.metal);
                    glow = pl.glow;
                }
                else if (n.family == STONE)
                {
                    Stone stone = refl_stone[n.slot];
                    colour = hit.colour * 0.5 * (stone.colour_dark + stone.colour_light);
                }
                else if (n.family == PANE)
                {
                    Pane pn = refl_pane[n.slot];
                    colour = hit.colour * 0.01;
                    glow = hit.colour * glowing(pn.warmth) * pane_light(hit.seed, pn);
                }
                else if (n.family == 1001u)
                {
                    colour = hit.colour * refl_mesh_look[n.slot].tint;
                }
            }
            if (!inc_emissive || any(sparams.shadow_carriers == hit.object)) glow = float3(0.0);

            float3 light = float3(0.0);
            float3 origin = place + 0.01 * normal;
            bool lit_albedo = any(colour > 1e-5);

            // Direct sun/key light (physical Lambert cosine nl matches final truth).
            if (lit_albedo && inc_key && st.key.strength > 0.0)
            {
                float3 kw = way_of(st.key);
                float nl = dot(normal, kw);
                if (nl > 0.0 && pool_of(st.key, place) > 0.0)
                {
                    float vis = lgTraceStaticShadow(origin, kw, FARTHEST);
                    light += far_light(st.key, place) * (vis * nl);
                }
            }

            // Direct spot lights (included only when key/static lights are active).
            if (lit_albedo && inc_key && frame.spots > 0u)
            {
                uint ms = min(frame.spots, 8u);
                for (uint si = 0u; si < ms; ++si)
                {
                    Spot sp = spots[si];
                    if (sp.strength <= 0.0) continue;
                    float3 sc = spot_light(sp, place);
                    if (!any(sc > 1e-5)) continue;
                    float3 to = sp.place - origin;
                    float dd = length(to);
                    if (dd < 1e-3) continue;
                    float3 lw = to / dd;
                    float nl = dot(normal, lw);
                    if (nl <= 0.0) continue;
                    float vis = lgTraceStaticShadow(origin, lw, max(dd - sp.size, 1e-3));
                    light += sc * (vis * nl);
                }
            }

            // Standing mixed/baked lamps (filtered by bake.lamp_mask; live lamps excluded!).
            if (lit_albedo && frame.lamps > 0u)
            {
                uint ml = min(frame.lamps, 64u);
                for (uint li = 0u; li < ml; ++li)
                {
                    if (!lgLampIncluded(li)) continue;
                    Lamp lp = lamps[li];
                    if (!any(lp.power > 1e-5)) continue;
                    float3 to = lp.place - origin;
                    float d2 = dot(to, to);
                    float dd = sqrt(max(d2, 1e-6));
                    float3 lw = to / dd;
                    float nl = dot(normal, lw);
                    if (nl <= 0.0) continue;
                    float3 lc = lp.power / (PI * max(d2, lp.radius * lp.radius + 1e-4));
                    if (any(lp.across != 0.0))
                    {
                        float3 pn = normalize(cross(lp.across, lp.along));
                        lc *= abs(dot(pn, lw));
                    }
                    if (brightness(lc) * nl < 1e-4) continue;
                    float vis = lgTraceStaticShadow(origin, lw, max(dd - lp.radius, 1e-3));
                    light += lc * (vis * nl);
                }
            }

            // Multi-bounce: feed previous bounce's 3D Light Grid SH into this hit!
            if (lit_albedo && bake.bounce_idx > 0u)
            {
                LightGridSample prev = sampleLightGridSurface(place, normal, -way);
                if (prev.coverage > 0.0)
                {
                    light += prev.irradiance * prev.coverage;
                }
            }

            L = colour * light + glow;
            // Gentle firefly clamp to keep f16 SH stable without darkening bounce.
            float peak = max(L.r, max(L.g, L.b));
            if (peak > 64.0) L *= 64.0 / peak;
        }

        sum_L0  += L;
        sum_L1x += L * way.x;
        sum_L1y += L * way.y;
        sum_L1z += L * way.z;
    }

    float inv_n = rcp(float(n_rays));
    float3 L0  = sum_L0  * inv_n;
    float3 L1x = sum_L1x * inv_n;
    float3 L1y = sum_L1y * inv_n;
    float3 L1z = sum_L1z * inv_n;
    float  sky_vis = saturate(sum_sky * inv_n);

    // For LightMode::Baked lamps, also inject direct light into the probe's L0/L1 SH
    // (direct shading of these lamps is attenuated by 1 - lg.coverage in shade.slang).
    if (frame.lamps > 0u)
    {
        uint ml = min(frame.lamps, 64u);
        for (uint li = 0u; li < ml; ++li)
        {
            if (!lgLampBakedDirect(li)) continue;
            Lamp lp = lamps[li];
            if (!any(lp.power > 1e-5)) continue;
            float3 to = lp.place - probe_pos;
            float d2 = dot(to, to);
            float dd = sqrt(max(d2, 1e-6));
            float3 lw = to / dd;
            float3 lc = lp.power / (PI * max(d2, lp.radius * lp.radius + 1e-4));
            if (any(lp.across != 0.0))
            {
                float3 pn = normalize(cross(lp.across, lp.along));
                lc *= abs(dot(pn, lw));
            }
            if (brightness(lc) < 1e-4) continue;
            float vis = lgTraceStaticShadow(probe_pos, lw, max(dd - lp.radius, 1e-3));
            if (vis <= 0.0) continue;
            // Point-source SH projection: a unit directional irradiance E from lw has
            // L0 = E / 4, L1 = (E / 2) * lw under our Geomerics L0/L1 convention.
            float3 dL = lc * (vis * 0.25);
            L0  += dL;
            L1x += dL * (2.0 * lw.x);
            L1y += dL * (2.0 * lw.y);
            L1z += dL * (2.0 * lw.z);
        }
    }

    lg_sh_out[2u * p + 0u] = uint4(
        lgPackHalf2(float2(L0.r,  L0.g)),
        lgPackHalf2(float2(L0.b,  sky_vis)),
        lgPackHalf2(float2(L1x.r, L1x.g)),
        lgPackHalf2(float2(L1x.b, 0.0))
    );
    lg_sh_out[2u * p + 1u] = uint4(
        lgPackHalf2(float2(L1y.r, L1y.g)),
        lgPackHalf2(float2(L1y.b, 0.0)),
        lgPackHalf2(float2(L1z.r, L1z.g)),
        lgPackHalf2(float2(L1z.b, 0.0))
    );

    if (bake.bounce_idx == 0u)
    {
        uint vbase = p * LIGHT_GRID_OCT_SIZE;
        for (uint b = 0u; b < LIGHT_GRID_OCT_SIZE; ++b)
        {
            float md, md2;
            if (bin_cnt[b] > 0.5)
            {
                md  = bin_d[b]  / bin_cnt[b];
                md2 = bin_d2[b] / bin_cnt[b];
            }
            else
            {
                // Fill any empty 8x8 octahedral bin from its 4-connected neighbors.
                uint bx = b % LIGHT_GRID_OCT_RES;
                uint by = b / LIGHT_GRID_OCT_RES;
                float sd = 0.0, sd2 = 0.0, sc = 0.0;
                int2 offs[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
                for (int k = 0; k < 4; ++k)
                {
                    int2 q = clamp(int2(bx, by) + offs[k], int2(0), int2(LIGHT_GRID_OCT_RES - 1u));
                    uint qb = uint(q.y) * LIGHT_GRID_OCT_RES + uint(q.x);
                    sd  += bin_d[qb];
                    sd2 += bin_d2[qb];
                    sc  += bin_cnt[qb];
                }
                if (sc > 0.5) { md = sd / sc; md2 = sd2 / sc; }
                else { md = bake.max_dist; md2 = bake.max_dist * bake.max_dist; }
            }
            lg_vis_out[vbase + b] = lgPackHalf2(float2(md, md2));
        }
    }
}
#else
// Pass 2: Geometry-aware (exact static line-of-sight) 3x3x3 probe SH smoothing pass.
// Runs only at bake time (0.00 ms runtime cost): eliminates Monte Carlo clouds on flat walls
// and small emissive panels while strictly blocking any leak across thin walls or pillars.
[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint p = id.x;
    if (p >= bake.probe_count) return;

    float4 off_p = lg_offsets[p];
    if (off_p.w <= 0.5)
    {
        lg_sh_out[2u * p + 0u] = lg_sh[2u * p + 0u];
        lg_sh_out[2u * p + 1u] = lg_sh[2u * p + 1u];
        return;
    }

    uint xy = bake.dims.x * bake.dims.y;
    uint pz = p / xy;
    uint rem = p - pz * xy;
    uint py = rem / bake.dims.x;
    uint px = rem - py * bake.dims.x;
    float3 pos_p = bake.box_min + float3(px, py, pz) * bake.step + off_p.xyz;

    float3 sum_L0 = float3(0.0);
    float3 sum_L1x = float3(0.0);
    float3 sum_L1y = float3(0.0);
    float3 sum_L1z = float3(0.0);
    float  sum_sky = 0.0;
    float  sum_w = 0.0;

    for (int dz = -1; dz <= 1; ++dz)
    for (int dy = -1; dy <= 1; ++dy)
    for (int dx = -1; dx <= 1; ++dx)
    {
        int3 qi = int3(int(px) + dx, int(py) + dy, int(pz) + dz);
        if (any(qi < 0) || any(qi >= int3(bake.dims))) continue;
        uint q = (uint(qi.z) * bake.dims.y + uint(qi.y)) * bake.dims.x + uint(qi.x);
        float4 off_q = lg_offsets[q];
        if (off_q.w <= 0.5) continue;

        float w = exp(-0.55 * float(dx * dx + dy * dy + dz * dz));
        if (q != p)
        {
            float3 pos_q = bake.box_min + float3(qi) * bake.step + off_q.xyz;
            float3 delta = pos_q - pos_p;
            float dist = length(delta);
            if (dist > 1e-4)
            {
                float3 dir = delta / dist;
                // Two-way static LOS check: zero leak across any thin wall, pillar, or plane.
                if (lgTraceStaticShadow(pos_p, dir, dist) < 0.5 ||
                    lgTraceStaticShadow(pos_q, -dir, dist) < 0.5)
                {
                    continue;
                }
            }
        }

        float3 L0, L1x, L1y, L1z;
        float sky_vis;
        lgDecodeProbeSH(q, L0, sky_vis, L1x, L1y, L1z);
        sum_L0  += w * L0;
        sum_L1x += w * L1x;
        sum_L1y += w * L1y;
        sum_L1z += w * L1z;
        sum_sky += w * sky_vis;
        sum_w   += w;
    }

    float inv_w = rcp(max(sum_w, 1e-6));
    float3 L0  = sum_L0  * inv_w;
    float3 L1x = sum_L1x * inv_w;
    float3 L1y = sum_L1y * inv_w;
    float3 L1z = sum_L1z * inv_w;
    float  sky_vis = saturate(sum_sky * inv_w);

    lg_sh_out[2u * p + 0u] = uint4(
        lgPackHalf2(float2(L0.r,  L0.g)),
        lgPackHalf2(float2(L0.b,  sky_vis)),
        lgPackHalf2(float2(L1x.r, L1x.g)),
        lgPackHalf2(float2(L1x.b, 0.0))
    );
    lg_sh_out[2u * p + 1u] = uint4(
        lgPackHalf2(float2(L1y.r, L1y.g)),
        lgPackHalf2(float2(L1y.b, 0.0)),
        lgPackHalf2(float2(L1z.r, L1z.g)),
        lgPackHalf2(float2(L1z.b, 0.0))
    );
}
#endif
