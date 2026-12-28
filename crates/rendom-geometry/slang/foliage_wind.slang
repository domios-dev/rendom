// Hierarchical length-preserving foliage wind deformation on GPU.
// Evaluates exact Scene::wind (mean, advected gusts, curl turbulence, vortices, gust fronts,
// wakes, rock shelters) + multi-level Rodrigues branch rotations (trunk -> bough -> twig -> leaf)
// + stalk-anchored leaf flutter & pale-underside twist + storm tear + character brush-through.
// Matches `rendom_mesh::foliage::eval_wind_pose` and `rendom-motion/slang/wind.slang`.
import random;

static const float TAU = 6.28318530718;
static const uint NO_BRANCH = 0xffffu;
static const uint MAX_BRANCH_DEPTH = 4u;

struct GpuWindCorner
{
    uint branch_and_along; // low16: branch_id, high16: branch_along unorm16
    uint params_and_flags; // b0: stiff, b1: flutter, b2: phase, b3: level:2 | role:2 | is_leaf:1
    uint trunk_and_dx;     // low16: trunk_flex unorm16, high16: stalk_delta.x fp16
    uint dy_and_dz;        // low16: stalk_delta.y fp16, high16: stalk_delta.z fp16
};

struct GpuWindBranch
{
    float4 pivot_radius;   // [pivot.xyz, radius] in engine local metres
    float4 axis_length;    // [axis.xyz, length]
    float4 props;          // [stiffness, damping, phase, drag]
    uint4 hierarchy;       // [parent (i32 bits), level, role, _pad]
};

struct WindSource
{
    float4 positionRadius;
    float4 axisHeight;
    float4 speeds;
};

struct BrushObstacle
{
    float4 centerRadius;     // world [x, y, z, radius]
    float4 velocityStrength; // world [vx, vy, vz, strength]
};

// Matches WindSpan + SceneWind + actor transform packed by `rendom-render`.
struct FoliageWindState
{
    float4 mean_time;        // [mean_wind.xyz, time_seconds]
    float4 travel_speed;     // [travel.xyz, scalar_speed]
    float4 gust_params;      // [gust_strength, gust_size, irregularity, turbulence]
    float4 height_params;    // [ground, reference_height, height_exponent, asfloat(wind_seed)]
    uint4 counts;            // [source_count, obstacle_count, has_wind, _pad]
};

struct FoliageActorParams
{
    float3 middle;           // mesh.middle() in engine local metres
    uint count;              // corner count
    float3 size;             // size(mesh) in engine local metres
    uint first_rest;         // start in shared rest_places / rest_normals / wind_corners
    float3 world_origin;     // world-space root/placement center
    uint first_out;          // start in output mesh_corners / mesh_normals
    float4 world_turn;       // world orientation quaternion [x, y, z, w]
    float3 world_scale;      // piece.size / mesh.size
    uint first_branch;       // start in wind_branches
    float4 species;          // [stiffness, damping, flutter_hz, tear_speed]
    float3 root_pivot;       // local trunk root pivot
    uint branch_count;       // number of branches for this species
    uint seed;               // deterministic per-instance seed
    uint kind_brushes;       // 1 for grass/fern/shrub/moss that brush aside for characters
    float gust_boost;        // optional gust multiplier
    uint _pad;
};
[[vk::push_constant]] ConstantBuffer<FoliageActorParams> params;

ConstantBuffer<FoliageWindState> wind_state;
StructuredBuffer<float3> rest_places;
StructuredBuffer<float3> rest_normals;
StructuredBuffer<GpuWindCorner> wind_corners;
StructuredBuffer<GpuWindBranch> wind_branches;
StructuredBuffer<WindSource> wind_sources;
StructuredBuffer<BrushObstacle> brush_obstacles;
RWStructuredBuffer<float3> blas_corners;
RWStructuredBuffer<float3> mesh_corners;
RWStructuredBuffer<uint> mesh_normals;

float hashUnit(uint h)
{
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return float(h & 0x00ffffffu) / 16777216.0;
}

uint foldNormal(float3 n)
{
    float sum = max(abs(n.x) + abs(n.y) + abs(n.z), 1e-20);
    float3 v = n / sum;
    float2 flat = v.z >= 0.0 ? v.xy : (1.0 - abs(v.yx)) * select(v.xy >= 0.0, float2(1.0), float2(-1.0));
    int2 q = int2(round(flat * 32767.0));
    return (uint(q.x) & 0xffffu) | ((uint(q.y) & 0xffffu) << 16);
}

float3 quatRotate(float4 q, float3 v)
{
    float3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

float3 quatRotateBack(float4 q, float3 v)
{
    float4 inv = float4(-q.xyz, q.w);
    return quatRotate(inv, v);
}

float3 rotateAroundAxis(float3 v, float3 axis, float angle)
{
    if (abs(angle) < 1e-7) return v;
    float s = sin(angle);
    float c = cos(angle);
    return v * c + cross(axis, v) * s + axis * dot(axis, v) * (1.0 - c);
}

void bendAroundPivot(inout float3 p, inout float3 n, float3 pivot, float3 branch_axis, float3 wind_vec, float angle)
{
    if (abs(angle) < 1e-7) return;
    float ax_len2 = dot(branch_axis, branch_axis);
    float w_len2 = dot(wind_vec, wind_vec);
    if (ax_len2 < 1e-10 || w_len2 < 1e-10) return;
    float3 u_ax = branch_axis * rsqrt(ax_len2);
    float3 u_w = wind_vec * rsqrt(w_len2);
    float3 cross_ax = cross(u_ax, u_w);
    float3 up_bend = cross(float3(0.0, 0.0, 1.0), u_w);
    float alignment = dot(u_ax, u_w);
    // Windward boughs fold cleanly back downwind; cross/lee boughs sweep & stream.
    float3 raw_axis = alignment < 0.0
        ? (cross_ax * 0.45 + up_bend * 0.55)
        : (cross_ax * 0.78 + up_bend * 0.22);
    float len2 = dot(raw_axis, raw_axis);
    if (len2 < 1e-10) return;
    float3 bend_axis = raw_axis * rsqrt(len2);
    float aero = 0.58 + 0.42 * length(cross_ax);
    float eff_angle = angle * aero;
    p = pivot + rotateAroundAxis(p - pivot, bend_axis, eff_angle);
    n = normalize(rotateAroundAxis(n, bend_axis, eff_angle));
}

float2 arcStep(float len, float ang)
{
    if (abs(ang) < 1e-4)
        return float2(len * (1.0 - ang * ang / 6.0), len * (ang * 0.5));
    return float2(len * sin(ang) / ang, len * (1.0 - cos(ang)) / ang);
}

// Exact inextensible C1-arc cantilever bend: preserves branch arc length identically (0% stretching!).
void bendCantilever(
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
    if (abs(angle) < 1e-7 || br_len < 1e-4) return;
    float ax_len2 = dot(branch_axis, branch_axis);
    float w_len2 = dot(wind_vec, wind_vec);
    if (ax_len2 < 1e-10 || w_len2 < 1e-10) return;
    float3 u_ax = branch_axis * rsqrt(ax_len2);
    float3 u_w = wind_vec * rsqrt(w_len2);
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
        float2 st = arcStep(s, phi);
        c_pos = pivot + u_ax * st.x + b_dir * st.y;
    }
    else if (l0 > 1e-4)
    {
        float2 st0 = arcStep(l0, theta0);
        float3 c0 = pivot + u_ax * st0.x + b_dir * st0.y;
        float sn0 = sin(theta0);
        float cs0 = cos(theta0);
        float3 t0 = u_ax * cs0 + b_dir * sn0;
        float3 b0 = -u_ax * sn0 + b_dir * cs0;
        float s1 = s - l0;
        float a1 = theta1 * (s1 / l1);
        float2 st1 = arcStep(s1, a1);
        c_pos = c0 + t0 * st1.x + b0 * st1.y;
        phi = theta0 + a1;
    }
    else
    {
        phi = eff_angle * (s / br_len);
        float2 st = arcStep(s, phi);
        c_pos = pivot + u_ax * st.x + b_dir * st.y;
    }

    float3 anchor_rest = pivot + u_ax * s;
    float3 local_off = p - anchor_rest;
    p = c_pos + rotateAroundAxis(local_off, rot_axis, phi);
    n = normalize(rotateAroundAxis(n, rot_axis, phi));
}

// 4D smooth value noise matching `rendom-motion/slang/wind.slang`.
float3 windNoise4D(uint seed, float3 place, float time)
{
    float4 here = float4(place, time);
    int4 cell = int4(floor(here));
    float4 t = here - floor(here);
    float4 s = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    float3 sum = float3(0.0);
    for (uint c = 0u; c < 16u; ++c)
    {
        int4 side = int4(c & 1u, (c >> 1u) & 1u, (c >> 2u) & 1u, c >> 3u);
        int4 at = cell + side;
        float4 w = select(side == 1, s, 1.0 - s);
        uint h = randomOfSample(uint2(seed, 0u), uint(at.w), uint2(at.xy), uint(at.z), 0u);
        float3 v = float3(h & 1023u, (h >> 10u) & 1023u, (h >> 20u) & 1023u) / 511.5 - 1.0;
        sum += v * (w.x * w.y * w.z * w.w);
    }
    return sum;
}

float shelterFactor(float3 place, float2 way, WindSource s)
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

// Evaluates scene wind in world space at `world_place`, matching `rendom-motion/slang/wind.slang`.
float3 evalWorldWind(float3 world_place, out float3 mean_out)
{
    float3 base_mean = wind_state.mean_time.xyz;
    float time = wind_state.mean_time.w;
    float3 travel = wind_state.travel_speed.xyz;
    float scalar_speed = wind_state.travel_speed.w;
    float gust_strength = wind_state.gust_params.x;
    float gust_size = max(wind_state.gust_params.y, 0.05);
    float irregularity = wind_state.gust_params.z;
    float turbulence = wind_state.gust_params.w;
    float ground = wind_state.height_params.x;
    float ref_h = max(wind_state.height_params.y, 0.05);
    float h_exp = wind_state.height_params.z;
    uint seed = asuint(wind_state.height_params.w);

    float h_fac = min(pow(max((world_place.z - ground) / ref_h, 0.01), h_exp), 1.35);
    float3 mean = base_mean * h_fac;
    mean_out = mean;
    float3 velocity = mean;
    float3 advected = (world_place - travel) / gust_size;

    if (gust_strength != 0.0 && scalar_speed != 0.0)
    {
        float3 g = windNoise4D(seed, advected, time * irregularity * 0.2);
        velocity += mean * (g.x * gust_strength);
    }
    if (turbulence != 0.0 && scalar_speed != 0.0)
    {
        float3 turb = windNoise4D(seed ^ 0x7ea9d48bu, advected * 3.0, time * irregularity);
        velocity += turb * (scalar_speed * turbulence * 0.65);
    }

    float above = max(0.0, world_place.z - ground);
    uint src_count = wind_state.counts.x;
    uint i = 0u;
    for (; i < src_count; ++i)
    {
        WindSource src = wind_sources[i];
        if (src.speeds.w == 4.0) break;
        float radius = max(src.positionRadius.w, 0.05);
        float3 axis = src.axisHeight.xyz;
        float3 delta = world_place - src.positionRadius.xyz;
        if (src.speeds.w == 1.0)
        {
            // GustFront
            float across = dot(delta, axis) / radius;
            float high = above / max(src.axisHeight.w, 0.05);
            float ridge = max(1.0 - across * across, 0.0);
            float roof = max(1.0 - high, 0.0);
            float along = ridge * ridge * roof * (1.0 - 3.0 * high);
            float up = 2.4 * across * ridge * high * roof * roof;
            velocity += (axis * along + float3(0.0, 0.0, up)) * src.speeds.x;
        }
        else if (src.speeds.w == 0.0)
        {
            // Vortex
            float axial = dot(delta, axis);
            float3 radial = (delta - axis * axial) / radius;
            float rf = max(1.0 - dot(radial, radial), 0.0);
            float rise = 2.0 * axial / max(src.axisHeight.w, 0.05);
            float hf = max(1.0 - rise * rise, 0.0);
            float fade = rf * hf;
            float3 v = cross(axis, radial) * src.speeds.x - radial * src.speeds.y + axis * src.speeds.z;
            v.z *= min(above / radius, 1.0);
            velocity += v * (fade * fade);
        }
    }
    if (i < src_count && length(velocity.xy) > 1e-4)
    {
        float2 way = normalize(velocity.xy);
        for (; i < src_count; ++i)
        {
            float sf = shelterFactor(world_place, way, wind_sources[i]);
            velocity *= sf;
            mean_out *= sf;
        }
    }
    return velocity;
}

float3 localToWorld(float3 local_p)
{
    float3 scaled = (local_p - params.middle) * params.world_scale;
    return params.world_origin + quatRotate(params.world_turn, scaled);
}

[shader("compute")] [numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= params.count) return;
    uint src = params.first_rest + i;
    float3 p = rest_places[src];
    float3 n = rest_normals[src];

    bool has_wind = wind_state.counts.z != 0u;
    uint obs_count = wind_state.counts.y;
    if (has_wind || obs_count > 0u)
    {
        GpuWindCorner wc = wind_corners[src];
        uint branch_id = wc.branch_and_along & 0xffffu;
        float branch_along = float(wc.branch_and_along >> 16u) / 65535.0;
        float stiffness = float(wc.params_and_flags & 0xffu) / 255.0;
        float leaf_flutter = float((wc.params_and_flags >> 8u) & 0xffu) / 255.0;
        float corner_phase = float((wc.params_and_flags >> 16u) & 0xffu) / 255.0;
        uint flags = (wc.params_and_flags >> 24u) & 0xffu;
        uint role = (flags >> 2u) & 3u;
        bool is_leaf = ((flags >> 4u) & 1u) != 0u || leaf_flutter > 0.01;
        float trunk_flex = float(wc.trunk_and_dx & 0xffffu) / 65535.0;
        float3 stalk_delta = float3(
            f16tof32(wc.trunk_and_dx >> 16u),
            f16tof32(wc.dy_and_dz & 0xffffu),
            f16tof32(wc.dy_and_dz >> 16u)
        );
        float3 leaf_pivot = p - stalk_delta;

        float time = wind_state.mean_time.w;
        float species_stiff = clamp(params.species.x, 0.1, 4.0);
        float flutter_hz = clamp(params.species.z, 0.5, 25.0);
        float inst_phase = hashUnit(params.seed ^ 0x517cc1b7u);

        float3 wind_sample_pt = is_leaf ? leaf_pivot : p;
        float3 mean_world = float3(0.0);
        float3 wind_world = has_wind ? evalWorldWind(localToWorld(wind_sample_pt), mean_world) : float3(0.0);
        // Bring world wind into mesh local space.
        float3 wind_local = quatRotateBack(params.world_turn, wind_world);
        float3 mean_local = quatRotateBack(params.world_turn, mean_world);
        float wind_speed = length(wind_local);
        float mean_speed = length(mean_local);

        // 1. Level 3: Rigid twig/leaf card flutter around its stem foot (`leaf_pivot`).
        //    Card-constant twist angle guarantees 0% triangle edge/area stretching!
        if (has_wind && is_leaf && wind_speed > 1e-4)
        {
            float ph = (corner_phase + inst_phase) * TAU;
            float wave = sin(time * flutter_hz * TAU + ph)
                + 0.42 * sin(time * flutter_hz * 1.73 * TAU + ph * 1.9);
            float slen = length(stalk_delta);
            if (slen > 1e-5)
            {
                float amp = clamp(0.016 * min(wind_speed, 26.0) * rsqrt(species_stiff), 0.0, 0.24);
                float3 wdir = wind_local / wind_speed;
                float3 raxis = normalize(cross(float3(0.0, 0.0, 1.0), wdir));
                float twist = amp * wave;
                p = leaf_pivot + rotateAroundAxis(stalk_delta, raxis, twist);
                n = normalize(rotateAroundAxis(n, raxis, twist));
            }
        }

        // 2. Hierarchical branch chain (twig -> bough -> trunk):
        //    - Rigid leaf cards evaluate `along` at `leaf_pivot` (0% card stretching).
        //    - Ancestor hops evaluate `along` at `child_pivot` so boughs & crown leader stay welded to trunk!
        //    - Trunk (`br_level == 0`) uses stiff-foot cantilever `pow(along, 2.2)` (upper third bends).
        if (has_wind && branch_id < params.branch_count && branch_id != NO_BRANCH)
        {
            int cur = int(branch_id);
            float3 child_pivot = leaf_pivot;
            for (uint depth = 0u; depth < MAX_BRANCH_DEPTH; ++depth)
            {
                if (cur < 0 || uint(cur) >= params.branch_count) break;
                GpuWindBranch br = wind_branches[params.first_branch + uint(cur)];
                uint br_level = br.hierarchy.y;
                uint br_role = br.hierarchy.z;
                if (br_role != 2u)
                {
                    float3 br_mean_w;
                    float3 br_wind_w = evalWorldWind(localToWorld(br.pivot_radius.xyz), br_mean_w);
                    float3 br_wind = quatRotateBack(params.world_turn, br_wind_w);
                    float3 br_mean = quatRotateBack(params.world_turn, br_mean_w);
                    float bspeed = length(br_wind);

                    float base_hz = br_level == 0u ? 0.34 : (br_level == 1u ? 0.72 : (br_level == 2u ? 1.48 : 2.25));
                    float lag_s   = br_level == 0u ? 0.00 : (br_level == 1u ? 0.14 : (br_level == 2u ? 0.25 : 0.35));
                    float max_rad = br_level == 0u ? 0.42 : (br_level == 1u ? 0.58 : (br_level == 2u ? 0.72 : 0.80));
                    float lgain   = br_level == 0u ? 0.0155 : (br_level == 1u ? 0.025 : (br_level == 2u ? 0.036 : 0.044));

                    float t_lvl = time - lag_s;
                    float ph_rad = (br.props.z + inst_phase * 0.37 + float(cur) * 0.013) * TAU;
                    float3 wdir = bspeed > 1e-4 ? (br_wind / bspeed) : float3(1.0, 0.0, 0.0);
                    float wave_proj = dot(localToWorld(br.pivot_radius.xyz), wdir) * 0.18;
                    float gust_mod = 1.0 + 0.30 * sin(t_lvl * base_hz * TAU * 0.5 - wave_proj + ph_rad) + 0.14 * params.gust_boost;
                    float osc = sin(t_lvl * base_hz * TAU + ph_rad)
                        + 0.34 * sin(t_lvl * base_hz * 1.618 * TAU + ph_rad * 1.7);

                    float stiff_eff = clamp(max(br.props.x, 0.22) * species_stiff, 0.22, 4.0);
                    float drag = clamp(br.props.w, 0.20, 2.0);
                    float speed_eff = bspeed * drag;
                    float steady = lgain * (pow(max(bspeed, 0.0), 1.16) * drag) / stiff_eff;
                    float dyn = lgain * 0.42 * (pow(max(speed_eff, 0.0), 1.08) * gust_mod) * osc
                        / (stiff_eff * (0.65 + br.props.y));
                    float raw_angle = steady + dyn;
                    float lim = br_role == 1u ? min(max_rad * 1.65, 1.05) : max_rad;
                    float angle = lim * tanh(raw_angle / max(lim, 0.05));

                    // Damp extra independent bend on vertical crown leaders so they bend smoothly with the trunk.
                    if (br_level >= 1u && br.axis_length.z > 0.65)
                    {
                        float lt = smoothstep(0.65, 0.92, br.axis_length.z);
                        angle *= (1.0 - 0.85 * lt);
                    }

                    float3 side = cross(float3(0.0, 0.0, 1.0), wdir);
                    float side_sway = 0.22 * sin(t_lvl * base_hz * 0.77 * TAU + ph_rad + 1.1);
                    float3 eff_wind = br_wind + side * (bspeed * side_sway);

                    float br_len = max(br.axis_length.w, 1e-4);
                    float strain_cap = clamp(0.024 * max(br_len, 0.05) / max(br.pivot_radius.w, 0.015), 0.04, 1.2);
                    float angle_c = clamp(angle, -strain_cap, strain_cap);
                    float s_eval = br_len;
                    if (depth == 0u)
                    {
                        if (is_leaf)
                        {
                            s_eval = br_len > 0.05
                                ? clamp(dot(leaf_pivot - br.pivot_radius.xyz, br.axis_length.xyz), 0.0, br_len)
                                : saturate(branch_along) * br_len;
                        }
                        else
                        {
                            s_eval = br_len > 0.05
                                ? clamp(dot(p - br.pivot_radius.xyz, br.axis_length.xyz), 0.0, br_len)
                                : saturate(branch_along) * br_len;
                        }
                    }
                    else if (br_len > 0.05)
                    {
                        s_eval = clamp(dot(child_pivot - br.pivot_radius.xyz, br.axis_length.xyz), 0.0, br_len);
                    }
                    float stiff_foot = br_level == 0u ? 0.30 : 0.0;
                    bendCantilever(p, n, br.pivot_radius.xyz, br.axis_length.xyz, br_len, eff_wind, angle_c, s_eval, stiff_foot);
                }
                child_pivot = br.pivot_radius.xyz;
                cur = asint(br.hierarchy.x);
            }
        }
        else if (has_wind && role != 2u && wind_speed > 1e-4)
        {
            float ph_rad = (corner_phase + inst_phase) * TAU;
            float osc = sin(time * 0.7 * TAU + ph_rad);
            float stiff = max(max(stiffness, 0.08) * species_stiff, 0.08);
            float ba = clamp(0.032 * wind_speed * (0.6 + 0.4 * osc) / stiff, -0.65, 0.65)
                * pow(saturate(branch_along), 1.25);
            bendAroundPivot(p, n, leaf_pivot, float3(0.0, 0.0, 1.0), wind_local, ba);
            float ta = clamp(0.018 * mean_speed / species_stiff, -0.35, 0.35) * pow(saturate(trunk_flex), 1.35);
            bendAroundPivot(p, n, params.root_pivot, float3(0.0, 0.0, 1.0), mean_local, ta);
        }

        // 3. Character / actor brush-through displacement.
        if (obs_count > 0u && role != 2u)
        {
            float3 sample_local = params.kind_brushes != 0u
                ? float3(params.root_pivot.xy, params.root_pivot.z + min(p.z - params.root_pivot.z, 0.6))
                : p;
            float3 wp = localToWorld(sample_local);
            for (uint oi = 0u; oi < obs_count; ++oi)
            {
                BrushObstacle obs = brush_obstacles[oi];
                float rad = obs.centerRadius.w;
                float strength = max(obs.velocityStrength.w, 0.0);
                if (rad <= 1e-4 || strength <= 1e-4) continue;
                float3 diff = wp - obs.centerRadius.xyz;
                float2 horiz = diff.xy;
                float dist = length(horiz);
                float influence_r = rad * 1.85;
                if (dist < influence_r && abs(diff.z) < rad * 2.5)
                {
                    float t = saturate(1.0 - dist / influence_r);
                    float smooth = t * t * (3.0 - 2.0 * t);
                    float3 push_w = dist > 1e-4 ? float3(horiz / dist, 0.0) : float3(1.0, 0.0, 0.0);
                    float3 push_l = quatRotateBack(params.world_turn, push_w);
                    float3 bpivot = params.kind_brushes != 0u ? params.root_pivot : leaf_pivot;
                    float flex = params.kind_brushes != 0u ? max(trunk_flex, branch_along) : branch_along * (1.0 - 0.7 * stiffness);
                    float bangle = clamp(smooth * strength * flex * 1.15, 0.0, 1.25);
                    bendAroundPivot(p, n, bpivot, float3(0.0, 0.0, 1.0), push_l, bangle);
                }
            }
        }
    }

    float3 u = 2.0 * (p - params.middle) / params.size;
    blas_corners[i] = u;
    uint dst = params.first_out + i;
    mesh_corners[dst] = u;
    mesh_normals[dst] = foldNormal(n);
}
