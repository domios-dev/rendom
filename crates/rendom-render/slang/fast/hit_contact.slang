// 4x4 Bayer order: every 4x4 tile of quarter-res cells visits 16 evenly
// spaced azimuths and 16 elevation strata (64 cosine-weighted directions).
static const uint BOUNCE_BAYER[16] = {
     0u,  8u,  2u, 10u,
    12u,  4u, 14u,  6u,
     3u, 11u,  1u,  9u,
    15u,  7u, 13u,  5u
};

void bounceBasis(float3 n, out float3 a, out float3 b)
{
    float k = rcp(max(1.0 + n.z, 1e-5));
    a = float3(1.0 - n.x * n.x * k, -n.x * n.y * k, -n.x);
    b = float3(-n.x * n.y * k, 1.0 - n.y * n.y * k, -n.y);
    if (n.z < -0.99999) frame_of(n, a, b);
}

// Cosine-weighted hemisphere quadrature. Rotate the 4-ray cross across a
// periodic 4x4 screen tile so nearby cells cover the full hemisphere without
// world-space bands, ghost arcs, or frame-to-frame drift in motion.
float3 ambientProbe(LookStage st, Hit h, Skin skin, uint packed_face, uint2 cell, float3 view_dir)
{
    float3 tangent, bitangent;
    float3 normal = skin.normal;
    bounceBasis(normal, tangent, bitangent);
#if MIRROR_STAGE
    // Reflected receivers do not pass through the screen-space bounce filter.
    // Keep the sample frame fixed on the object instead of exposing the tile.
    uint bayer = BOUNCE_BAYER[h.seed & 15u];
#else
    uint bayer = BOUNCE_BAYER[((cell.y & 3u) << 2u) | (cell.x & 3u)];
#endif
    float3 sky = 0.0;
    bool is_lod = false;
#if MESHES
    is_lod = (packed_face == LOD_RECEIVER_FACE);
#endif
    const float reach = 30.0;
    const uint count = 4u;
#if USE_LIGHT_GRID
    LightGridSample lg_here = sampleLightGridSurface(h.place, normal, view_dir);
    if (lg_here.coverage > 0.001)
    {
        // Short-range contact gather (1.15 m) terminating into the 3D Light Grid:
        // preserves crisp contact shadows under benches/figures/corners while keeping walls cloud-free.
        const float contact_reach = 1.15;
        float3 contact_sum = float3(0.0);
        [unroll]
        for (uint i = 0u; i < count; i++)
        {
            uint ring_sub = ((bayer >> 2u) + i) & 3u;
            float r2 = (float(i) + (float(ring_sub) + 0.5) * 0.25) * 0.25;
            float phi = TURN * (float(i) * 0.25 + (float(bayer) + 0.5) / 16.0 + float(i) / 64.0);
            float r = sqrt(r2);
            float3 way = (r * cos(phi)) * tangent + (r * sin(phi)) * bitangent + sqrt(1.0 - r2) * normal;
            float local = 0.0;
#if MESHES
            local = localSelfSkip(h, way, is_lod);
#endif
#if TRACE_SURFACE_BOUNCE
            if (sparams.surface_bounce != 0u)
            {
                float3 from = off_surface(h, 0.0, way);
                RayDesc ray = {from, 0.0, way, contact_reach};
                WaterReflectionHit hit = reflect_scene_bounce(ray, SHADOW_MASK, h.row, local);
                if (hit.object == 0u)
                {
                    contact_sum += lg_here.irradiance;
                }
                else
                {
                    float3 returned = bounceReturn(st, h, from, way, hit, (bayer << 2u) | i);
                    // Add multi-bounce light from the grid at the nearby contact hit so creases don't turn black.
                    float3 hit_place = from + way * hit.distance;
                    float3 hit_n = dot(hit.normal, way) > 0.0 ? -hit.normal : hit.normal;
                    LightGridSample lg_hit = sampleLightGridSurface(hit_place, hit_n, -way);
                    if (lg_hit.coverage > 0.0)
                    {
                        uint obj = bounceObject(refl_named, hit.object);
                        float3 hit_albedo = float3(0.5);
                        if (obj < frame.objects)
                        {
                            uint4 samp = bounceTintRow(bounce_tints, 2u * obj);
                            if (samp.w != 0u)
                            {
                                hit_albedo = float3(samp.xyz) * rcp(BOUNCE_TINT_SCALE * float(samp.w));
                            }
                            else
                            {
                                Named nn = refl_named[obj];
                                if (nn.family == PLAIN) hit_albedo = hit.colour * refl_plain[nn.slot].colour * (1.0 - refl_plain[nn.slot].metal);
                                else if (nn.family == STONE) hit_albedo = hit.colour * 0.5 * (refl_stone[nn.slot].colour_dark + refl_stone[nn.slot].colour_light);
                                else if (nn.family == 1001u) hit_albedo = hit.colour * refl_mesh_look[nn.slot].tint;
                            }
                        }
                        returned += hit_albedo * lg_hit.irradiance * lg_hit.coverage;
                    }
                    float3 transport = skin.colour * returned;
                    float peak = max(transport.r, max(transport.g, transport.b));
                    returned *= min(1.0, st.sampling.dots / max(peak, 1e-6));
                    contact_sum += returned;
                }
            }
            else
#endif
            {
                float distance = skyBlockerDistance(h, way, contact_reach, local);
                float ao = saturate(distance / contact_reach);
                contact_sum += lg_here.irradiance * lerp(0.35, 1.0, ao);
            }
        }
        float3 grid_light = contact_sum * (1.0 / float(count));
        if (lg_here.coverage >= 0.999)
        {
            return grid_light;
        }
        // Soft border blend zone: compute live bounce too and crossfade cleanly across `fade`.
        [unroll]
        for (uint i = 0u; i < count; i++)
        {
            uint ring_sub = ((bayer >> 2u) + i) & 3u;
            float r2 = (float(i) + (float(ring_sub) + 0.5) * 0.25) * 0.25;
            float phi = TURN * (float(i) * 0.25 + (float(bayer) + 0.5) / 16.0 + float(i) / 64.0);
            float r = sqrt(r2);
            float3 way = (r * cos(phi)) * tangent + (r * sin(phi)) * bitangent + sqrt(1.0 - r2) * normal;
            float local = 0.0;
#if MESHES
            local = localSelfSkip(h, way, is_lod);
#endif
#if TRACE_SURFACE_BOUNCE
            if (sparams.surface_bounce != 0u)
            {
                float3 from = off_surface(h, 0.0, way);
                RayDesc ray = {from, 0.0, way, reach};
                WaterReflectionHit hit = reflect_scene_bounce(ray, SHADOW_MASK, h.row, local);
                if (hit.object == 0u)
                    sky += ambientSky(st, way);
                else
                {
                    float3 returned = bounceReturn(st, h, from, way, hit, (bayer << 2u) | i);
                    float3 transport = skin.colour * returned;
                    float peak = max(transport.r, max(transport.g, transport.b));
                    returned *= min(1.0, st.sampling.dots / max(peak, 1e-6));
                    sky += returned;
                }
            }
            else
#endif
            {
                float distance = skyBlockerDistance(h, way, reach, local);
                if (distance >= reach)
                    sky += ambientSky(st, way);
            }
        }
        return lerp(sky * (1.0 / float(count)), grid_light, lg_here.coverage);
    }
#endif
    [unroll]
    for (uint i = 0u; i < count; i++)
    {
        uint ring_sub = ((bayer >> 2u) + i) & 3u;
        float r2 = (float(i) + (float(ring_sub) + 0.5) * 0.25) * 0.25;
        float phi = TURN * (float(i) * 0.25 + (float(bayer) + 0.5) / 16.0 + float(i) / 64.0);
        float r = sqrt(r2);
        float3 way = (r * cos(phi)) * tangent + (r * sin(phi)) * bitangent + sqrt(1.0 - r2) * normal;
        float local = 0.0;
#if MESHES
        local = localSelfSkip(h, way, is_lod);
#endif
#if TRACE_SURFACE_BOUNCE
        if (sparams.surface_bounce != 0u)
        {
            float3 from = off_surface(h, 0.0, way);
            RayDesc ray = {from, 0.0, way, reach};
            WaterReflectionHit hit = reflect_scene_bounce(ray, SHADOW_MASK, h.row, local);
            if (hit.object == 0u)
            {
                sky += ambientSky(st, way);
            }
            else
            {
                float3 returned = bounceReturn(st, h, from, way, hit, (bayer << 2u) | i);
                float3 transport = skin.colour * returned;
                float peak = max(transport.r, max(transport.g, transport.b));
                returned *= min(1.0, st.sampling.dots / max(peak, 1e-6));
                sky += returned;
            }
        }
        else
#endif
        {
            float distance = skyBlockerDistance(h, way, reach, local);
            if (distance >= reach)
                sky += ambientSky(st, way);
        }
    }
    return sky * (1.0 / float(count));
}
