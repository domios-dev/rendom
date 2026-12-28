// Compact G-buffer and MSAA metadata helpers for Way::Fast.
// Cuts per-pixel 4K resolve/surface/shade bandwidth by >3.5x while preserving
// exact float3 hit positions (40 km scale + smooth-normal terminator lift),
// 16-bit octahedral normals (<1.5e-4 rad), fp16 albedo/glow/roughness/metal,
// and bit-exact analytic primary/edge camera rays (eliminating the 32 B/px Ray buffer).
#ifndef RENDOM_FAST_GBUF
#define RENDOM_FAST_GBUF

static const float2 FAST_MSAA4[4] = {
    float2(0.375, 0.125),
    float2(0.875, 0.375),
    float2(0.125, 0.625),
    float2(0.625, 0.875)
};

// Plane row tag: high bit distinguishes plane index from piece row (`NO_PIECE` when unpacked).
static const uint FAST_PLANE_BIT = 0x80000000u;

// 32 bytes (2 x uint4 coalesced transactions) vs 96 bytes for full `Hit` + 32 bytes for `Ray`.
struct FastHit
{
    float3 place;
    float distance;      // < 0.0 for sky (sky pixels only write `distance = -1.0`)
    uint normal_oct;     // 16-bit signed octahedral normal
    uint object;
    uint row;            // piece row, or (FAST_PLANE_BIT | plane_idx) for a plane, or NO_PIECE
    uint colour_packed;  // R11G11B10F unsigned float tint
};

// 24 bytes vs 56 bytes for full `Shown`.
struct FastShown
{
    uint2 colour_rough;      // fp16x4: (colour.rgb, roughness)
    uint2 glow_metal;        // fp16x4: (glow.rgb, metal)
    uint normal_oct;         // 16-bit signed octahedral normal
    uint mirror_chalk_lamp;  // bits 0..7: mirror unorm8; 8..15: chalk unorm8; 16..31: is_lamp
};

// --- 16-bit octahedral normal encoding (<1.5e-4 rad error, identical to meshes.rs fold()) ---
uint fastPackOct16(float3 n)
{
    float denom = abs(n.x) + abs(n.y) + abs(n.z);
    float2 p = denom > 0.0 ? n.xy / denom : float2(0.0);
    if (n.z < 0.0)
    {
        float2 s = select(p >= 0.0, float2(1.0), float2(-1.0));
        p = (1.0 - abs(p.yx)) * s;
    }
    int2 q = int2(round(clamp(p, -1.0, 1.0) * 32767.0));
    return (uint(q.x) & 0xffffu) | ((uint(q.y) & 0xffffu) << 16u);
}

float3 fastUnpackOct16(uint packed)
{
    float2 p = max(float2(int2(int(packed) << 16, int(packed)) >> 16) / 32767.0, -1.0);
    float3 n = float3(p, 1.0 - abs(p.x) - abs(p.y));
    float back = max(-n.z, 0.0);
    n.xy -= select(n.xy >= 0.0, float2(back), float2(-back));
    return normalize(n);
}

// --- R11G11B10F unsigned HDR RGB packing (32 bits) via IEEE fp16 ---
uint fastPackR11G11B10F(float3 c)
{
    float3 v = clamp(c, 0.0, 65024.0);
    uint r = (f32tof16(v.x) >> 4u) & 0x7ffu;
    uint g = (f32tof16(v.y) >> 4u) & 0x7ffu;
    uint b = (f32tof16(v.z) >> 5u) & 0x3ffu;
    return r | (g << 11u) | (b << 22u);
}

float3 fastUnpackR11G11B10F(uint p)
{
    uint r = (p & 0x7ffu) << 4u;
    uint g = ((p >> 11u) & 0x7ffu) << 4u;
    uint b = ((p >> 22u) & 0x3ffu) << 5u;
    return float3(f16tof32(r), f16tof32(g), f16tof32(b));
}

// --- fp16x4 helpers ---
uint2 fastPackHalf4(float4 v)
{
    float4 c = clamp(v, -65504.0, 65504.0);
    uint lo = (f32tof16(c.x) & 0xffffu) | ((f32tof16(c.y) & 0xffffu) << 16u);
    uint hi = (f32tof16(c.z) & 0xffffu) | ((f32tof16(c.w) & 0xffffu) << 16u);
    return uint2(lo, hi);
}

float4 fastUnpackHalf4(uint2 p)
{
    return float4(
        f16tof32(p.x & 0xffffu),
        f16tof32(p.x >> 16u),
        f16tof32(p.y & 0xffffu),
        f16tof32(p.y >> 16u)
    );
}

// --- Packed 4-byte msaa_meta (replaces 16-byte uint4 msaa_meta) ---
// Value 0u means single-sample pixel (unique_count == 1, offset = (0.5, 0.5), w0 = 4).
// Non-zero layout:
//   bits  0..21 : edge_base (up to 4,194,303 contiguous edges at base, base+1, base+2)
//   bits 22..23 : unique_count - 1 (1..3)
//   bits 24..25 : rep0 (MSAA4 sample index 0..3 for primary sample of this edge pixel)
//   bits 26..27 : wt1 (1..3)
//   bits 28..29 : wt2 (0..2)
//   bits 30..31 : wt3 (0..1); wt0 = 4 - wt1 - wt2 - wt3
uint fastPackMsaaMeta(uint edge_base, uint unique_count, uint rep0, uint wt1, uint wt2, uint wt3)
{
    if (unique_count <= 1u) return 0u;
    return (edge_base & 0x3fffffu)
        | (((unique_count - 1u) & 3u) << 22u)
        | ((rep0 & 3u) << 24u)
        | ((wt1 & 3u) << 26u)
        | ((wt2 & 3u) << 28u)
        | ((wt3 & 3u) << 30u);
}

uint fastMsaaUniqueCount(uint meta) { return meta == 0u ? 1u : (((meta >> 22u) & 3u) + 1u); }
uint fastMsaaEdgeBase(uint meta)    { return meta & 0x3fffffu; }
uint fastMsaaRep0(uint meta)        { return (meta >> 24u) & 3u; }
uint fastMsaaWt1(uint meta)         { return (meta >> 26u) & 3u; }
uint fastMsaaWt2(uint meta)         { return (meta >> 28u) & 3u; }
uint fastMsaaWt3(uint meta)         { return (meta >> 30u) & 3u; }
uint fastMsaaWt0(uint meta)         { return meta == 0u ? 4u : (4u - fastMsaaWt1(meta) - fastMsaaWt2(meta) - fastMsaaWt3(meta)); }

// Packed edge_pixels entry: bits 0..29 = pixel index (up to 1B px), bits 30..31 = MSAA4 sample index (0..3).
uint fastPackEdgePixel(uint pixel_index, uint rep_sample)
{
    return (pixel_index & 0x3fffffffu) | ((rep_sample & 3u) << 30u);
}
uint fastEdgePixelIndex(uint packed) { return packed & 0x3fffffffu; }
uint fastEdgeSampleIdx(uint packed)  { return packed >> 30u; }

// --- FastHit pack / unpack ---
FastHit fastPackHit(float3 place, float distance, float3 normal, uint object, uint row, float3 colour)
{
    FastHit fh;
    fh.place = place;
    fh.distance = distance;
    fh.normal_oct = fastPackOct16(normal);
    fh.object = object;
    fh.row = row;
    fh.colour_packed = fastPackR11G11B10F(colour);
    return fh;
}

Hit fastUnpackHitBasic(FastHit fh)
{
    Hit h = {};
    h.place = fh.place;
    h.distance = fh.distance;
    h.normal = fh.distance >= 0.0 ? fastUnpackOct16(fh.normal_oct) : float3(0.0, 0.0, 1.0);
    h.object = fh.object;
    h.row = (fh.row & FAST_PLANE_BIT) != 0u ? NO_PIECE : fh.row;
    h.colour = fastUnpackR11G11B10F(fh.colour_packed);
    h.turn = float4(0.0, 0.0, 0.0, 1.0);
    return h;
}

// --- FastShown pack / unpack ---
FastShown fastPackShown(Shown s)
{
    FastShown fs;
    fs.colour_rough = fastPackHalf4(float4(s.surface.colour, s.surface.roughness));
    fs.glow_metal = fastPackHalf4(float4(s.surface.glow, s.surface.metal));
    fs.normal_oct = fastPackOct16(s.surface.normal);
    uint mir = uint(round(saturate(s.surface.mirror) * 255.0)) & 0xffu;
    uint chk = uint(round(saturate(s.surface.chalk) * 255.0)) & 0xffu;
    fs.mirror_chalk_lamp = mir | (chk << 8u) | ((s.is_lamp & 0xffffu) << 16u);
    return fs;
}

Shown fastUnpackShown(FastShown fs)
{
    float4 cr = fastUnpackHalf4(fs.colour_rough);
    float4 gm = fastUnpackHalf4(fs.glow_metal);
    Shown s;
    s.surface.colour = cr.xyz;
    s.surface.roughness = cr.w;
    s.surface.normal = fastUnpackOct16(fs.normal_oct);
    s.surface.metal = gm.w;
    s.surface.glow = gm.xyz;
    s.surface.mirror = float(fs.mirror_chalk_lamp & 0xffu) / 255.0;
    s.surface.chalk = float((fs.mirror_chalk_lamp >> 8u) & 0xffu) / 255.0;
    s.is_lamp = fs.mirror_chalk_lamp >> 16u;
    return s;
}

#endif
