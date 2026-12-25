// Solid stone: slate, honey sandstone, the rock of the island. One function; the kind of stone is in the parameters.
#ifndef RENDOM_STONE
#define RENDOM_STONE
#include "rendom/shading/noise.slang"
#include "rendom/shading/params.slang"
#include "rendom/shading/surface.slang"

// Across the layers of this piece: nearly up in its own space, as a mason lays it.
float3 stone_bed(uint seed, Stone s)
{
    float a = TURN * piece_random(seed, 21), t = radians(s.layer_tilt) * piece_random(seed, 22);
    return float3(sin(t) * cos(a), sin(t) * sin(a), cos(t));
}

// How strongly this piece is split, 0 to 1: a few pieces much, the others little, and all less from far away. So one
// block near the lens is rich, and a wall of thousands is calm.
float stone_split(float pixel, uint seed, Stone s)
{
    float own = piece_random(seed, 23) < s.split_share ? 1.0 : s.calm * (0.7 + 0.6 * piece_random(seed, 24));
    return own * lerp(1.0, s.calm_far, smoothstep(0.1, 1.0, pixel / s.far));
}

// The large forms, in metres: facets and layers. A shape may carry them out in full, see `block_distance`.
Relief stone_forms(float3 point, float pixel, uint seed, Stone s, out float split)
{
    float3 bed = stone_bed(seed, s);
    Relief r = bent_facets(point, s.hew_size, s.hew_edge, s.split_gap * (1.0 - 0.8 * s.crack), bed, s.hew_flat, pixel, 101, split) * s.hew_depth;
    if (s.layer_depth > 0.0)
    {
        // thick layers, and thin ones inside them
        r = r + layers(point, bed, s.layer_size, s.layer_length, pixel, 131) * (0.5 * s.layer_depth);
        r = r + layers(point, bed, s.layer_size * 0.29, s.layer_length * 1.6, pixel, 137) * (0.17 * s.layer_depth);
    }
    float strong = stone_split(pixel, seed, s);
    split *= strong;
    return r * strong;
}

// The whole surface of the stone, in metres. `sets`: how many sets of bumps, each half as large as the one before.
Relief stone_relief(float3 point, float pixel, uint seed, Stone s, int sets, out float split)
{
    return stone_forms(point, pixel, seed, s, split)
        + bumps(point, s.grain_size, s.grain_rough, s.grain_ridge, sets, pixel, 151) * (0.5 * s.grain_depth)
        + pits(point, s.pit_size, s.pit_share, pixel, 181) * s.pit_depth;
}

// The most a stone can stand out from its plain shape, in metres.
float stone_reach(Stone s) { return s.hew_depth * 1.2 + s.layer_depth * 0.67 + s.grain_depth * 0.8; }

// Stone at one point.
// point: pattern point plus pattern offset of the piece, in metres (docs/ARCHITECTURE.md, section 5); never divided by
// the size of the piece. normal: of the plain shape, without relief, in the unturned space of the piece.
// up: the way up of the world, in the same space; only faces that look up are wet. edge: metres to the nearest edge of
// the piece, 1e9 without edges. pixel: `pixel_size` at this point. seed: of the piece.
Skin stone(float3 point, float3 normal, float3 up, float edge, float pixel, uint seed, Stone s)
{
    float split;
    Relief r = stone_relief(point, pixel, seed, s, 8, split);
    float low = clamp(r.height / max(1e-6, 0.7 * (s.hew_depth + 0.5 * s.layer_depth + 0.5 * s.grain_depth)), -1.0, 1.0);

    // water stands on faces that look up, first in the low places
    float wet = 0.0;
    if (s.wet > 0.0)
    {
        float pool = bumps(point, s.wet_size, 0.5, 0.0, 4, pixel, 211).height - 0.2 * low - (s.wet_patches - 1.0);
        wet = s.wet * smoothstep(s.wet_from, s.wet_to, dot(normal, up)) * smoothstep(-0.35, 0.35, pool);
    }

    float grain = speckles(point, s.speckle_size, pixel, 231) - 0.5;
    float cloud = bumps(point, s.mottle_size, s.mottle_rough, 0.0, 6, pixel, 241).height;
    float bed = layers(point + 0.31, stone_bed(seed, s), s.layer_size * 1.7, s.layer_length * 1.5, pixel, 251).height;
    float3 colour = lerp(s.colour_dark, s.colour_light, saturate(0.5 + 0.8 * s.mottle * cloud + 0.4 * s.layer_colour * bed));
    colour *= 1.0 + 1.6 * s.speckle * grain;
    colour *= 1.0 + s.cavity * min(low, 0.35);

    colour *= 1.0 - s.split_dark * split * (1.0 - 0.8 * s.crack);
    Crack crack = { 0.0, 0.0, float3(0.0) };
    if (s.crack > 0.0)
    {
        crack = cracks(point, normal, s.hew_size, s.crack_width, stone_bed(seed, s), s.hew_flat, pixel, 101);
        // few and thin on a calm stone
        float strong = s.crack * sqrt(stone_split(pixel, seed, s));
        float bare = strong * (1.0 - 0.6 * wet);         // water fills the broken edge
        crack.line *= strong;
        // fresh stone is paler than its skin
        colour *= 1.0 + 0.55 * bare * crack.lip;
        r.slope += crack.slope * bare;
    }

    // each piece has its own tone
    float warm = s.warm_spread * (2.0 * piece_random(seed, 12) - 1.0);
    colour *= (1.0 + s.tone_spread * (2.0 * piece_random(seed, 11) - 1.0)) * float3(1.0 + warm, 1.0, 1.0 - warm);

    // edges are rubbed pale, unevenly
    float rub = s.wear_size * (1.0 + 0.9 * cloud + 0.5 * low);
    colour *= 1.0 + s.wear * visible(s.wear_size * 2.0, pixel) * (1.0 - smoothstep(0.2 * rub, max(rub, 1e-5), edge));

    Skin o;
    o.colour = saturate(colour * (1.0 - s.wet_dark * wet)) * (1.0 - 0.97 * crack.line);
    float kept = 1.0 - s.wet_flat * wet;                    // of the relief, above the water in it
    float3 slope = r.slope * kept;
    o.normal = normalize(normal - (slope - normal * dot(normal, slope)));
    float dry = s.roughness - s.roughness_spread * (0.7 * low + 0.6 * cloud - 0.5 * grain);
    o.roughness = widen(clamp(lerp(dry, s.wet_roughness, wet), 0.03, 1.0), r.lost * kept * kept);
    o.mirror = float3(s.mirror * (1.0 - crack.line));
    o.chalk = s.chalk * (1.0 - wet);
    o.glow = float3(0.0);
    return o;
}
#endif
