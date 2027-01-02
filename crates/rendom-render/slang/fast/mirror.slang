// One reflected segment, evaluated after surface shading and before bloom.

#include "surroundings.slang"

#if MIRROR_PICK_TABLE
StructuredBuffer<float> roughness;
RWStructuredBuffer<float> mixture;

[shader("compute")] [numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    mixture[id.x] = pick(roughness[id.x]);
}
#else
#if FOLIAGE_COVERAGE
#include "foliage_coverage.slang"
ConstantBuffer<FoliageCam> foliage_cam;
Texture2D<float> foliage_depth;
#endif
StructuredBuffer<FastHit> hits;
StructuredBuffer<FastShown> shown;
StructuredBuffer<FastHit> edge_hits;
StructuredBuffer<FastShown> edge_shown;
StructuredBuffer<uint> edge_pixels;
StructuredBuffer<uint> msaa_meta;
StructuredBuffer<float> mirror_camera_air;
StructuredBuffer<float> mirror_edge_air;
RWTexture2D<float4> mean_image;
RWStructuredBuffer<float3> linear_out;

float3 mirrorSample(LookStage st, uint2 pixel, FastHit hit, FastShown packed, Ray ray, uint face)
{
    if (hit.distance < 0.0 || frame.bounces == 0u) return 0.0;
    Shown shown = fastUnpackShown(packed);
    Skin k = skin_of(shown);
    bool clear = (shown.is_lamp & CLEAR_SCREEN) != 0u;
    if (!clear && all(k.mirror <= 0.0)) return 0.0;
    Hit h = fastUnpackHitBasic(hit);
#if MESHES
    if (face != 0u && face != 0x80000000u)
    {
        float3 normal = unpack_normal(face);
        h.normal = dot(normal, ray.way) > 0.0 ? -normal : normal;
    }
#endif
    float3 way = reflect(ray.way, k.normal);
    // Relief may send a ray into the receiver at grazing incidence. Fold
    // toward the geometric reflection before the ray crosses that horizon.
    float above = dot(way, h.normal);
    if (above < 0.02)
    {
        float3 geometric = reflect(ray.way, h.normal);
        way = normalize(lerp(geometric, way, smoothstep(-0.2, 0.02, above)));
        way = normalize(way + h.normal * max(0.001 - dot(way, h.normal), 0.0));
    }
    float3 weight = mirrored(k.mirror, saturate(dot(k.normal, -ray.way)), k.roughness);
    float transmit = clear ? float((shown.is_lamp >> DIM_AT) & 0xffu) / 255.0 : 0.0;
    uint segments = transmit > 0.0 ? 2u : 1u;
    float3 result = 0.0;
    // Keep reflection and transmission at one call site for the shared hit
    // shader. A normal mirror submits only its reflected segment.
    [loop]
    for (uint segment = 0u; segment < segments; ++segment)
    {
        bool straight = segment == 1u;
        float3 amount = straight ? transmit * (1.0 - weight) : weight;
        if (all(amount <= 0.0) || (!straight && dot(way, h.normal) <= 0.0)) continue;
        float3 origin;
        if (straight)
        {
            float thickness = 0.0;
            if (h.row != NO_PIECE)
            {
                float3 size = restOf(h.row).full_size;
                thickness = min(size.x, min(size.y, size.z));
            }
            float exit = thickness / max(abs(dot(ray.way, h.normal)), 0.15) + max(0.004, 2e-5 * h.distance);
            origin = h.place + ray.way * exit;
        }
        else origin = off_surface(h, 0.0, way);
        result += amount * surroundings(st, h, pixel, origin, straight ? ray.way : way, straight ? 0.0 : k.roughness);
    }
    result *= fastSurfaceDim(shown);
    return all(isfinite(result)) ? max(result, 0.0) : 0.0;
}

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 pixel = id.xy;
    if (any(pixel >= frame.size)) return;
    running = true;
    uint at = index_of(pixel);
#if FOLIAGE_COVERAGE
    float leaf_depth = foliageViewDepth(foliage_depth.Load(int3(pixel, 0)), foliage_cam.z_near);
    FastHit primary = hits[at];
    if (leaf_depth < foliageSceneDepth(foliage_cam, primary.place, primary.distance)) return;
#endif
    uint meta = msaa_meta[at];
    LookStage st = stage[0];
    float3 sum = 0.0;
    uint count = max(1u, fastMsaaUniqueCount(meta));
    uint first_edge = fastMsaaEdgeBase(meta);
    uint3 edge_weights = uint3(fastMsaaWt1(meta), fastMsaaWt2(meta), fastMsaaWt3(meta));
    [loop]
    for (uint sample = 0; sample < count; ++sample)
    {
        FastHit hit;
        FastShown surface;
        Ray ray;
        float weight;
        float air;
        uint face = 0u;
        if (sample == 0u)
        {
            hit = hits[at];
            surface = shown[at];
            ray = fastPrimaryRay(pixel, meta);
            air = mirror_camera_air[at];
            weight = count > 1u ? float(fastMsaaWt0(meta)) : 1.0;
#if MESHES
            face = face_normals[at];
#endif
        }
        else
        {
            uint edge = first_edge + sample - 1u;
            uint2 edge_pixel;
            hit = edge_hits[edge];
            surface = edge_shown[edge];
            ray = fastEdgeRay(edge_pixels[edge], edge_pixel);
            air = mirror_edge_air[edge];
            weight = float(edge_weights[sample - 1u]);
#if MESHES
            face = edge_face_normals[edge];
#endif
        }
        sum += weight * (mirrorSample(st, pixel, hit, surface, ray, face) * air);
    }
    if (count > 1u) sum *= 0.25;
    bool debug = (sparams.edge_mode & 16u) != 0u;
    if (debug || any(sum > 0.0))
    {
        mean_image[pixel] = float4(debug ? sum : mean_image[pixel].rgb + sum, 1.0);
        if ((sparams.edge_mode & 1u) != 0u) linear_out[at] = debug ? sum : linear_out[at] + sum;
    }
}
#endif
