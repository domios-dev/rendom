#if SOFT_SHADOWS
// Both paths evaluate the same emitter slots. areaShadow chooses visibility
// for the actual receiver: the camera grid or world queries for reflected hits.
float2 receiverAreaLight(Hit h, uint2 pixel, Skin k, float3 view, Far key,
                         bool has_albedo, bool need_rim_light, uint packed_face, float grid_coverage)
{
    bool want_lamps = frame.lamps > 0u && (has_albedo || need_rim_light || FILM_LIGHT ||
        any(mirrored(k.mirror, saturate(dot(k.normal, view)), k.roughness) > 1e-5));
    float3 lamp_from = off_surface(h, 0.0, h.normal);
    float2 area_lit = float2(0.0);
    for (uint slot = 0u; slot < 2u; slot++)
    {
        uint who = slot == 0u ? sparams.soft_shadows.x : sparams.soft_shadows.y;
        if (who == NONE) continue;
        float3 af = float3(0.0);
        float3 aw = float3(0.0);
        float aend = 0.0;
        float aslope = 0.0;
        bool active = false;
        if (who == AREA_KEY)
        {
            Far l = key;
            if (l.strength > 0.0)
            {
                aw = way_of(l);
                bool facing = dot(h.normal, aw) > 0.0 && pool_of(l, h.place) > 0.0;
                if (facing && (has_albedo || l.draw > 0.0 || FILM_LIGHT))
                {
                    af = off_surface(h, 0.0, aw);
                    aend = FARTHEST;
                    aslope = tan(radians(0.5 * l.size));
                    active = true;
                }
            }
        }
        else if (want_lamps && frame.lamps <= 8u && who < frame.lamps)
        {
            float live_scale = 1.0;
#if USE_LIGHT_GRID
            if (lgIsLampBaked(who))
            {
#if AREA_SAMPLE_PASS
                grid_coverage = sampleLightGridSurface(h.place, k.normal, view).coverage;
#endif
                live_scale = 1.0 - grid_coverage;
            }
#endif
            Lamp l = lamps[who];
            if (live_scale > 1e-4 && any(l.power > 1e-5))
            {
                float3 to = l.place - lamp_from;
                float d2 = dot(to, to);
                float d = sqrt(max(d2, 1e-6));
                aw = to / d;
                float nl = dot(h.normal, aw);
                if (nl > 0.0)
                {
                    float3 col = (l.power * live_scale) / (PI * max(d2, l.radius * l.radius + 1e-4));
                    bool emit_ok = true;
                    if (any(l.across != 0.0))
                    {
                        float3 pn = normalize(cross(l.across, l.along));
                        float emit = l.thick < 0.0 ? max(dot(pn, -aw), 0.0) : abs(dot(pn, aw));
                        if (emit <= 0.0) emit_ok = false;
                        else col *= emit;
                    }
                    bool rim_nl = need_rim_light && nl > -0.85;
                    if (emit_ok && brightness(col) * (rim_nl ? 1.0 : max(nl, 0.0)) >= 1e-4)
                    {
                        af = lamp_from;
                        aend = d;
                        aslope = l.radius / d;
                        active = true;
                    }
                }
            }
        }
        if (active)
            area_lit[slot] = areaShadow(h, pixel, slot, af, aw, aend, aslope, packed_face);
    }
    return area_lit;
}
#endif
