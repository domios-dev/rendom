// Shared GPU structs, scene wind evaluation, hierarchical branch bending, IGN dither,
// and stylized taiga/foliage lighting for `Way::Fast` instanced foliage & far LODs.
import random;

static const float FOLIAGE_TAU = 6.28318530718;
static const uint FOLIAGE_NO_BRANCH = 0xffffu;
static const uint FOLIAGE_MAX_DEPTH = 4u;

struct FoliageCam
{
    float3 eye;
    float z_near;
    float3 right;
    float inv_half_x;
    float3 forward;
    float inv_half_y;
    float3 up;
    float shift_x;
    float shift_y;
    float pixel_per_m; // Camera::pixel_size(1.0, height)
    uint width;
    uint height;
    float4 planes[6];  // 6 world-space inward frustum planes (n.xyz, d: dot(n, p) + d >= -r)
};

struct FoliageLight
{
    float3 sun_dir;
    float sun_strength;
    float3 sun_colour;
    float shadow_bias;
    float3 sky_horizon;
    float sky_strength;
    float3 sky_zenith;
    float fog_density;
    float3 fog_colour;
    float fog_start;
    float3 shadow_origin;
    float shadow_inv_half; // 1.0 / half_extent_m
    float3 shadow_right;
    float shadow_far;
    float3 shadow_up;
    float shadow_enabled;
    float3 shadow_fwd;
    float shadow_ground;
};

struct FoliageWind
{
    float4 mean_time;     // [mean_wind.xyz, time_seconds]
    float4 travel_speed;  // [travel.xyz, scalar_speed]
    float4 gust_params;   // [gust_strength, gust_size, irregularity, turbulence]
    float4 height_params; // [ground, ref_h, height_exp, asfloat(seed)]
    uint4 counts;         // [source_count, obstacle_count, has_wind, far_mode (0=voxel,1=impostor)]
};

struct FoliageWindSrc
{
    float4 positionRadius;
    float4 axisHeight;
    float4 speeds;
};

struct FoliageBrush
{
    float4 centerRadius;
    float4 velocityStrength;
};

// 48 bytes per copy (50k trees + 1M plants = 50.4 MB VRAM).
struct FoliageInstance
{
    float4 place_scale;    // [world_x, world_y, world_z, uniform_scale]
    float4 turn;           // unit quaternion [x, y, z, w]
    uint4 colour_meta;     // [packed_tint_rgb, species_id, seed, flags]
};

// Emitted per visible instance in a LOD bucket (16 bytes).
struct VisibleInstance
{
    uint instance_id;
    float fade;            // [0..1] dither coverage weight
    float width_boost;     // >= 1.0 density-preserving grass/fern width boost
    uint mode;             // 0 = solid, 1 = fade_in (ign < fade), 2 = fade_out (ign >= 1 - fade)
};

struct FoliageSpeciesInfo
{
    float4 bounds_min_r;   // [min.xyz, bounding_sphere_radius]
    float4 bounds_max_h;   // [max.xyz, height]
    float4 root_stiff;     // [root_pivot.xyz, species_stiffness]
    float4 wind_tuning;    // [damping, flutter_hz, tear_speed, pale_underside]
    uint4 lod_counts;      // [near_indices, mid_indices, fine_voxels, coarse_voxels]
    uint4 lod_offsets;     // [near_first_idx, mid_first_idx, fine_first_vox, coarse_first_vox]
    uint4 branch_meta;     // [first_branch, branch_count, brushes_flag, impostor_index]
    float4 voxel_dims_rad; // [dims.x, dims.y, dims.z, coarse_scale]
    float4 impostor_info;  // [center.xyz, radius]
    uint4 impostor_grid;   // [grid, tile_size, hemisphere, near_first_corner]
    uint4 mid_corner_off;  // [mid_first_corner, near_part_first, mid_part_first, species_flags]
};

struct GpuWindCorner
{
    uint branch_and_along;
    uint params_and_flags;
    uint trunk_and_dx;
    uint dy_and_dz;
};

struct GpuWindBranch
{
    float4 pivot_radius;
    float4 axis_length;
    float4 props;
    uint4 hierarchy;
};

struct FoliageVoxelGpu
{
    uint cell_packed;
    uint coverage_xyz_leaf;
    uint albedo_rough;
    uint normal_spread;
    uint wind_meta;
    uint subcell_offset; // 4 packed signed i8 bytes
    float radius_scale;
    float ao;
};

float folHashUnit(uint h)
{
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return float(h & 0x00ffffffu) / 16777216.0;
}

// Spatial Interleaved Gradient Noise (Jimenez 2014) — deterministic, static, zero flicker!
float ignDither(float2 pixel)
{
    return frac(52.9829189 * frac(dot(pixel, float2(0.06711056, 0.00583715))));
}

bool passFadeDither(float2 pixel, float fade, uint mode)
{
    if (mode == 0u || fade >= 0.999) return true;
    if (fade <= 0.001) return false;
    float d = ignDither(pixel);
    return mode == 1u ? (d < fade) : (d >= (1.0 - fade));
}

float3 folQuatRotate(float4 q, float3 v)
{
    float3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

float3 folQuatRotateBack(float4 q, float3 v)
{
    float4 inv = float4(-q.xyz, q.w);
    return folQuatRotate(inv, v);
}

float3 folRotateAxis(float3 v, float3 axis, float angle)
{
    if (abs(angle) < 1e-6) return v;
    float s = sin(angle);
    float c = cos(angle);
    return v * c + cross(axis, v) * s + axis * dot(axis, v) * (1.0 - c);
}

void folBendPivot(inout float3 p, inout float3 n, float3 pivot, float3 branch_axis, float3 wind_vec, float angle)
{
    if (abs(angle) < 1e-6) return;
    float ax_l2 = dot(branch_axis, branch_axis);
    float w_l2 = dot(wind_vec, wind_vec);
    if (ax_l2 < 1e-10 || w_l2 < 1e-10) return;
    float3 u_ax = branch_axis * rsqrt(ax_l2);
    float3 u_w = wind_vec * rsqrt(w_l2);
    float3 cross_ax = cross(u_ax, u_w);
    float3 up_bend = cross(float3(0.0, 0.0, 1.0), u_w);
    float alignment = dot(u_ax, u_w);
    // Windward boughs (alignment < 0) fold cleanly back downwind; cross/lee boughs sweep & stream.
    float3 raw = alignment < 0.0
        ? (cross_ax * 0.45 + up_bend * 0.55)
        : (cross_ax * 0.78 + up_bend * 0.22);
    float l2 = dot(raw, raw);
    if (l2 < 1e-10) return;
    float3 ax = raw * rsqrt(l2);
    float aero = 0.58 + 0.42 * length(cross_ax);
    float eff_angle = angle * aero;
    p = pivot + folRotateAxis(p - pivot, ax, eff_angle);
    n = normalize(folRotateAxis(n, ax, eff_angle));
}

float2 folArcStep(float len, float ang)
{
    if (abs(ang) < 1e-4)
        return float2(len * (1.0 - ang * ang / 6.0), len * (ang * 0.5));
    return float2(len * sin(ang) / ang, len * (1.0 - cos(ang)) / ang);
}

// Exact inextensible C1-arc cantilever bend: preserves branch arc length identically (0% stretching!).
void folBendCantilever(
    inout float3 p,
    inout float3 n,
    float3 pivot,
    float3 branch_axis,
    float br_len,
    float3 wind_vec,
    float angle,
    float s_eval,
    float stiff_foot
)
{
    if (abs(angle) < 1e-6 || br_len < 1e-4) return;
    float ax_l2 = dot(branch_axis, branch_axis);
    float w_l2 = dot(wind_vec, wind_vec);
    if (ax_l2 < 1e-10 || w_l2 < 1e-10) return;
    float3 u_ax = branch_axis * rsqrt(ax_l2);
    float3 u_w = wind_vec * rsqrt(w_l2);
    float3 cross_ax = cross(u_ax, u_w);
    float aero = 0.58 + 0.42 * length(cross_ax);
    float eff_angle = angle * aero;

    float3 w_perp = u_w - u_ax * dot(u_w, u_ax);
    float wp_l2 = dot(w_perp, w_perp);
    float3 b_dir;
    if (wp_l2 > 1e-6)
    {
        b_dir = w_perp * rsqrt(wp_l2);
    }
    else
    {
        float3 fb = abs(u_ax.z) < 0.9 ? float3(0.0, 0.0, -1.0) : float3(1.0, 0.0, 0.0);
        b_dir = normalize(fb - u_ax * dot(fb, u_ax));
    }
    float3 rot_axis = normalize(cross(u_ax, b_dir));

    float s = clamp(s_eval, 0.0, br_len);
    float u0 = clamp(stiff_foot, 0.0, 0.8);
    float l0 = u0 * br_len;
    float l1 = max(br_len - l0, 1e-5);
    float theta0 = u0 > 1e-4 ? (eff_angle * 0.12) : 0.0;
    float theta1 = eff_angle - theta0;

    float3 c_pos;
    float phi;
    if (l0 > 1e-4 && s <= l0)
    {
        phi = theta0 * (s / l0);
        float2 st = folArcStep(s, phi);
        c_pos = pivot + u_ax * st.x + b_dir * st.y;
    }
    else if (l0 > 1e-4)
    {
        float2 st0 = folArcStep(l0, theta0);
        float3 c0 = pivot + u_ax * st0.x + b_dir * st0.y;
        float sn0 = sin(theta0);
        float cs0 = cos(theta0);
        float3 t0 = u_ax * cs0 + b_dir * sn0;
        float3 b0 = -u_ax * sn0 + b_dir * cs0;
        float s1 = s - l0;
        float a1 = theta1 * (s1 / l1);
        float2 st1 = folArcStep(s1, a1);
        c_pos = c0 + t0 * st1.x + b0 * st1.y;
        phi = theta0 + a1;
    }
    else
    {
        phi = eff_angle * (s / br_len);
        float2 st = folArcStep(s, phi);
        c_pos = pivot + u_ax * st.x + b_dir * st.y;
    }

    float3 anchor_rest = pivot + u_ax * s;
    float3 local_off = p - anchor_rest;
    p = c_pos + folRotateAxis(local_off, rot_axis, phi);
    n = normalize(folRotateAxis(n, rot_axis, phi));
}

float3 folUnpackTint(uint packed)
{
    float3 r = float3(uint3(packed, packed >> 10u, packed >> 20u) & 1023u) / 1023.0;
    return r * r;
}

float3 folUnfoldOct16(uint packed)
{
    float2 p = max(float2(int2(int(packed) << 16, int(packed)) >> 16) / 32767.0, -1.0);
    float3 n = float3(p, 1.0 - abs(p.x) - abs(p.y));
    float back = max(-n.z, 0.0);
    n.xy -= select(n.xy >= 0.0, float2(back), float2(-back));
    return normalize(n);
}

float3 folUnfoldOct8(int nx_i, int ny_i)
{
    float2 p = float2(float(nx_i), float(ny_i)) / 127.0;
    float3 n = float3(p, 1.0 - abs(p.x) - abs(p.y));
    float back = max(-n.z, 0.0);
    n.xy -= select(n.xy >= 0.0, float2(back), float2(-back));
    return normalize(n);
}

float4 folProjectWorld(FoliageCam cam, float3 w)
{
    float3 rel = w - cam.eye;
    float d = dot(rel, cam.forward);
    float cx = (dot(rel, cam.right) - cam.shift_x * d) * cam.inv_half_x;
    float cy = -(dot(rel, cam.up) - cam.shift_y * d) * cam.inv_half_y;
    return float4(cx, cy, cam.z_near, d);
}

float folShelterFactor(float3 place, float2 way, FoliageWindSrc s)
{
    float3 d = place - s.positionRadius.xyz;
    float3 halfSize = s.axisHeight.xyz;
    float2 side = float2(-way.y, way.x);
    float deep = dot(halfSize.xy, abs(way));
    float wide = dot(halfSize.xy, abs(side));
    float lee = dot(d.xy, way) - deep;
    float core = max(0.0, wide - max(lee, 0.0) * 0.085);
    float edges = 1.0 - smoothstep(core * 0.66, core + 0.22 * halfSize.z, abs(dot(d.xy, side)));
    float top = 1.0 - smoothstep(0.54 * halfSize.z, 1.12 * halfSize.z, d.z);
    float tail = smoothstep(-0.2 * halfSize.z, 0.25 * halfSize.z, lee)
        * (1.0 - smoothstep(2.52 * halfSize.z, 9.0 * halfSize.z, lee));
    return 1.0 - 0.95 * edges * top * tail;
}

// Fast coherent gust wave + scene wind sources (GustFront, Vortex, Shelter) for instanced forests.
float3 folEvalWindAt(
    FoliageWind fw,
    StructuredBuffer<FoliageWindSrc> sources,
    float3 world_p,
    float time_offset,
    out float3 mean_out
)
{
    float3 base_mean = fw.mean_time.xyz;
    float time = fw.mean_time.w + time_offset;
    float3 travel = fw.travel_speed.xyz + base_mean * time_offset;
    float scalar_speed = fw.travel_speed.w;
    float gust_strength = fw.gust_params.x;
    float gust_size = max(fw.gust_params.y, 0.5);
    float irreg = fw.gust_params.z;
    float ground = fw.height_params.x;
    float ref_h = max(fw.height_params.y, 0.5);
    float h_exp = fw.height_params.z;

    float h_fac = min(pow(max((world_p.z - ground) / ref_h, 0.02), h_exp), 1.35);
    float3 mean = base_mean * h_fac;
    mean_out = mean;
    if (fw.counts.z == 0u) return float3(0.0);

    float3 vel = mean;
    if (scalar_speed > 1e-4)
    {
        float3 adv = (world_p - travel) / gust_size;
        // Travelling multi-octave gust wave visible rolling across 50,000 trees!
        float g1 = sin(adv.x * 1.37 + adv.y * 0.91 - time * irreg * 0.65);
        float g2 = sin(adv.x * 0.53 - adv.y * 1.49 - time * irreg * 0.41 + 1.7);
        float gust = 0.62 * g1 + 0.38 * g2;
        vel = mean * (1.0 + gust * gust_strength);
        float3 side = float3(-mean.y, mean.x, 0.0);
        vel += side * (0.22 * gust_strength * sin(adv.x * 2.1 + adv.y * 1.7 + time * 1.1));
    }

    float above = max(0.0, world_p.z - ground);
    uint src_count = fw.counts.x;
    uint i = 0u;
    for (; i < src_count; ++i)
    {
        FoliageWindSrc src = sources[i];
        if (src.speeds.w == 4.0) break;
        float radius = max(src.positionRadius.w, 0.05);
        float3 axis = src.axisHeight.xyz;
        // Account for gust-front advection when evaluating lagged time_offset (rebound!).
        float3 src_pos = src.positionRadius.xyz + (src.speeds.w == 1.0 ? axis * (src.speeds.y * time_offset) : float3(0.0));
        float3 delta = world_p - src_pos;
        if (src.speeds.w == 1.0)
        {
            // GustFront travelling wave: visible front rolling across a wood & grass!
            float across = dot(delta, axis) / radius;
            float ridge = max(1.0 - across * across, 0.0);
            float h_env = saturate(1.0 - above / max(src.axisHeight.w, 1.0) * 0.35);
            vel += axis * (src.speeds.x * ridge * ridge * h_env);
        }
        else if (src.speeds.w == 0.0)
        {
            float axial = dot(delta, axis);
            float3 radial = (delta - axis * axial) / radius;
            float rf = max(1.0 - dot(radial, radial), 0.0);
            float rise = 2.0 * axial / max(src.axisHeight.w, 0.05);
            float hf = max(1.0 - rise * rise, 0.0);
            float fade = rf * hf;
            float3 v = cross(axis, radial) * src.speeds.x - radial * src.speeds.y + axis * src.speeds.z;
            vel += v * (fade * fade);
        }
    }
    if (i < src_count && length(vel.xy) > 1e-4)
    {
        float2 way = normalize(vel.xy);
        for (; i < src_count; ++i)
        {
            float sf = folShelterFactor(world_p, way, sources[i]);
            vel *= sf;
            mean_out *= sf;
        }
    }
    return vel;
}

// Stylized sunlight + sky + backlit leaf translucency + aerial fog matching `shade.slang`.
float3 folShade(
    FoliageLight L,
    float3 world_p,
    float3 eye,
    float3 albedo,
    float3 normal,
    float roughness,
    float translucency,
    float ao,
    float shadow_vis
)
{
    float3 to_eye = eye - world_p;
    float dist = max(length(to_eye), 1e-4);
    float3 view = to_eye / dist;
    // Flip normals only for thin two-sided foliage blades/needles, never solid wood bark.
    float3 n = (translucency > 0.01 && dot(normal, view) < 0.0) ? -normal : normal;
    float3 sun = normalize(L.sun_dir);

    // Direct sun: soften diffuse contrast when roughness is high (middle/far boughs & voxels)
    // and keep sunlit warm foliage rich ochre/gold instead of clipping red-pink!
    float calm = saturate((roughness - 0.82) * 8.0);
    float wrap_k = lerp(0.22 * translucency, 0.44, calm);
    float wrap_nl = saturate((dot(n, sun) + wrap_k) / (1.0 + wrap_k));
    wrap_nl = lerp(wrap_nl, lerp(0.24, 0.84, wrap_nl), calm * 0.65);
    float direct_scale = translucency > 0.01 ? 0.78 : 1.0;
    float3 direct = albedo * L.sun_colour * (L.sun_strength * direct_scale * wrap_nl * shadow_vis);

    if (translucency > 0.01 && shadow_vis > 0.01)
    {
        float back = pow(saturate(dot(-view, sun)), 3.0) * 0.65 + 0.35 * saturate(-dot(normal, sun));
        direct += albedo * float3(0.95, 0.96, 0.72) * L.sun_colour * (L.sun_strength * translucency * back * shadow_vis * lerp(0.28, 0.14, calm));
    }

    // Hemisphere sky ambient modulated by interior crown AO.
    float up_fac = saturate(n.z * 0.5 + 0.5);
    float3 sky = lerp(L.sky_horizon * 0.45, lerp(L.sky_horizon, L.sky_zenith, up_fac), up_fac);
    float3 ambient = albedo * sky * (L.sky_strength * ao);

    float3 col = direct + ambient;

    // Exponential aerial perspective fog so distant mountain ridges melt into valley mist.
    if (L.fog_density > 1e-6 && dist > L.fog_start)
    {
        float fog_d = dist - L.fog_start;
        float fog_t = 1.0 - exp(-fog_d * L.fog_density);
        col = lerp(col, L.fog_colour, saturate(fog_t));
    }
    return col;
}
