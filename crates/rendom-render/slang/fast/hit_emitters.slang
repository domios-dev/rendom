    // Both receivers use the same emission and BRDF. Screen visibility is
    // available to the direct pass; a reflected receiver tests world geometry.
    bool has_albedo = any(k.colour > 1e-5) || any(k.mirror > 1e-5);
    Far far_lights[2] = { st.key, st.rim };
    if (st.rim.screen_width > 0.0 && st.rim.screen_marked >= 0.5) far_lights[1].strength = 0.0;
    uint packed_face = 0u;
#if MESHES && !MIRROR_STAGE
    packed_face = face_normals[at];
#endif

    // Edge light on box/stone edges.
    [unroll]
    for (uint i = 0; i < 2; i++)
        sum += edgeLight(far_lights[i], h, k, view, frame.pixel * h.distance);

#if USE_LIGHT_GRID
    LightGridSample lg_direct = sampleLightGridSurface(h.place, k.normal, view);
#endif
    bool want_lamps = frame.lamps > 0u && (has_albedo || need_rim_light || FILM_LIGHT ||
        any(mirrored(k.mirror, saturate(dot(k.normal, view)), k.roughness) > 1e-5));
    float3 lamp_from = off_surface(h, 0.0, h.normal);

#if SOFT_SHADOWS
    // Evaluate both soft-shadow emitter slots (key and/or small area lamps) at one shared
    // areaShadow call site so the driver only inlines the 12-tap cone loop once.
    float area_lit[2] = { 0.0, 0.0 };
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
            Far l = far_lights[0];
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
            if (lgIsLampBaked(who)) live_scale = 1.0 - lg_direct.coverage;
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
#endif

    // Key and rim use a center shadow ray. The key can also probe a mesh terminator.
    for (uint i = 0; i < 2; i++)
    {
        Far l = far_lights[i];
        if (l.strength <= 0.0) continue;
        float3 way = way_of(l);
        bool facing = dot(h.normal, way) > 0.0 && pool_of(l, h.place) > 0.0;
        bool rim_facing = need_rim_light && i == 0u && dot(h.normal, way) > -0.85 && pool_of(l, h.place) > 0.0;
        if (!facing && !rim_facing && !FILM_LIGHT) continue;
        if (!has_albedo && l.draw <= 0.0 && !rim_facing && !FILM_LIGHT) continue;

        float lit = 0.0;
#if SOFT_SHADOWS
        uint slot = i == 0u ? areaSlot(AREA_KEY) : NONE;
#endif
        uint trace_status = 0u;
        float3 trace_origin = float3(0.0);
        float3 ray_way = way;
        float local_skip = 0.0;
        float shadow_scale = 1.0;
        if (facing)
        {
#if SOFT_SHADOWS
            if (slot != NONE)
                lit = area_lit[slot];
            else
#endif
            {
                trace_origin = off_surface(h, 0.0, way);
#if MESHES && !MIRROR_STAGE
                if (i == 0u)
                    trace_status = meshSunPrepare(h, trace_origin, way, l.size, at, packed_face, ray_way, local_skip, shadow_scale);
                else
#endif
                    trace_status = 2u;
            }
        }
        else if (rim_facing)
        {
            trace_origin = off_surface(h, 0.0, h.normal);
            trace_status = 2u;
        }
        if (trace_status == 1u) lit = 1.0;
        else if (trace_status == 2u)
        {
#if MESHES && !MIRROR_STAGE
            lit = lodShadowFrom(h, trace_origin, ray_way, FARTHEST, local_skip, local_skip <= 0.0) * shadow_scale;
#else
            lit = traceShadow(trace_origin, ray_way, FARTHEST) * shadow_scale;
#endif
        }
#if !MIRROR_STAGE || REFLECTED_CLOUD_SHADOW
        if ((sparams.edge_mode & 8u) != 0u && i == 0u && lit > 0.0)
            lit *= airCloudShadow(h.place, way);
#endif
        float3 source = far_light(l, h.place);
        float3 col = source;
        float far_b = brightness(col);
        arrives += lit * saturate(dot(k.normal, way)) * far_b;
        if (i == 0u) rim_arrives += lit * far_b * lerp(0.55, 1.0, saturate(dot(h.normal, way)));
        if (!facing && !FILM_LIGHT) continue;
        float3 line = drawnLight(l, k, view, way, col, col);
        float3 all = leavesLight(h, s, k, view, lit, way, i, col);
#if !FILM_LIGHT
        float glint_roughness = (s.is_lamp & RUNS) != 0u ? min(k.roughness, 0.24) : k.roughness;
        float shows = mirrorShows(l, glint_roughness);
        // Final samples the authored light disc. Keep the centre estimate
        // for narrow lights and integrate specular when the disc spans the lobe.
        float disc = i == 0u && shows > 0.0
            ? smoothstep(0.25, 1.0, radians(l.size) / max(k.roughness * k.roughness, 1e-4))
            : 0.0;
        if (lit > 0.0 && (shows < 1.0 || disc > 0.0))
        {
            Skin only = k;
            only.colour = float3(0.0);
            float3 centre = surface_light(only, way, view) * col;
            all = max(all - centre * (1.0 - shows), 0.0);
            if (disc > 0.0)
            {
                float3 spread = 0.0;
                [unroll]
                for (uint j = 0u; j < 8u; j++)
                {
                    float angle = frac(float(j / 2u) * 0.381966 + 0.5 * float(j & 1u));
                    float3 tap = far_way(l, float2((float(j / 2u) + 0.5) * 0.25, angle));
                    float3 tap_colour = source;
                    drawnLight(l, k, view, tap, source, tap_colour);
                    spread += surface_light(only, tap, view) * tap_colour;
                }
                all = max(all + shows * disc * (spread * 0.125 - centre), 0.0);
            }
        }
#endif
#if MESHES && !FILM_LIGHT
        all *= lit;
#elif SOFT_SHADOWS && !FILM_LIGHT
        if (slot != NONE) all *= lit;
#endif
        sum += all + lit * line;
    }

    // Spot lights: deterministic evaluation with 1 RT shadow ray per facing active spot.
    if (frame.spots > 0u && (has_albedo || need_rim_light || FILM_LIGHT))
    {
        for (uint i = 0; i < frame.spots; i++)
        {
            Spot sp = spots[i];
            if (sp.strength <= 0.0) continue;
            float3 col = spot_light(sp, h.place);
            if (!any(col > 1e-5)) continue;
            float3 from = off_surface(h, 0.0, h.normal);
            float3 to = sp.place - from;
            float d = length(to);
            if (d < 1e-3) continue;
            float3 way = to / d;
            float nl = dot(h.normal, way);
            if (nl <= 0.0 && !(need_rim_light && nl > -0.85) && !FILM_LIGHT) continue;
            float lit = (nl > 0.0 || (need_rim_light && nl > -0.85)) ? traceShadow(from, way, max(d - sp.size, 1e-3)) : 0.0;
            float spot_b = brightness(col);
            arrives += lit * saturate(dot(k.normal, way)) * spot_b;
            rim_arrives += lit * spot_b * lerp(0.55, 1.0, saturate(nl));
            if (has_albedo || FILM_LIGHT)
                sum += leavesLight(h, s, k, view, lit, way, 2u + i, col);
        }
    }

    // Active small lamps and glowing panes.
    // At some angles a black surface still reflects a lamp with zero base mirror.
    if (want_lamps)
    {
        uint max_direct = min(frame.lamps, 32u);
        uint best_idx = NONE;
        float best_score = 0.0;
        float3 from = lamp_from;
        bool direct_mode = frame.lamps <= 32u || frame.clusters == 0u;
        bool small_set = frame.lamps <= 8u;
        uint c_count = min(frame.clusters, 64u);
        uint top_c[4] = { NONE, NONE, NONE, NONE };
        uint shadow_lamps[8];
        uint shadow_slot_map[8] = { NONE, NONE, NONE, NONE, NONE, NONE, NONE, NONE };
        uint shadow_count = 0u;

        // Collect all lamps needing lampShadow (<= 8 small lamps, 1 best direct lamp, or <= 4 cluster reps)
        // so one shared lampShadow loop serves every lamp mode.
        if (direct_mode)
        {
            if (small_set)
            {
                for (uint i = 0u; i < max_direct; i++)
                {
                    float live_scale = 1.0;
#if USE_LIGHT_GRID
                    if (lgIsLampBaked(i))
                    {
                        live_scale = 1.0 - lg_direct.coverage;
                        if (live_scale <= 1e-4) continue;
                    }
#endif
                    Lamp l = lamps[i];
                    if (!any(l.power > 1e-5)) continue;
                    float3 to = l.place - from;
                    float d2 = dot(to, to);
                    float d = sqrt(max(d2, 1e-6));
                    float3 way = to / d;
                    float nl = dot(h.normal, way);
                    bool rim_nl = need_rim_light && nl > -0.85;
                    if (nl <= 0.0 && !rim_nl) continue;
                    float3 col = (l.power * live_scale) / (PI * max(d2, l.radius * l.radius + 1e-4));
                    if (any(l.across != 0.0))
                    {
                        float3 pn = normalize(cross(l.across, l.along));
                        float emit = l.thick < 0.0 ? max(dot(pn, -way), 0.0) : abs(dot(pn, way));
                        if (emit <= 0.0) continue;
                        col *= emit;
                    }
                    if (brightness(col) * (rim_nl ? 1.0 : max(nl, 0.0)) < 1e-4) continue;
#if SOFT_SHADOWS
                    if (areaSlot(i) != NONE && nl > 0.0) continue;
#endif
                    shadow_slot_map[i] = shadow_count;
                    shadow_lamps[shadow_count++] = i;
                }
            }
            else
            {
                for (uint i = 0u; i < max_direct; i++)
                {
                    Lamp l = lamps[i];
                    if (!any(l.power > 1e-5)) continue;
                    float3 to = l.place - from;
                    float d2 = dot(to, to);
                    float d = sqrt(max(d2, 1e-6));
                    float3 way = to / d;
                    float nl = dot(h.normal, way);
                    if (nl <= 0.0 && !(need_rim_light && nl > -0.85)) continue;
                    float emit = 1.0;
                    if (any(l.across != 0.0))
                    {
                        float3 pn = normalize(cross(l.across, l.along));
                        emit = l.thick < 0.0 ? max(dot(pn, -way), 0.0) : abs(dot(pn, way));
                        if (emit <= 0.0) continue;
                    }
                    float sc = brightness(l.power) * emit * max(nl, 0.1) / max(d2, l.radius * l.radius + 1e-4);
                    if (sc > best_score) { best_score = sc; best_idx = i; }
                }
                if (best_idx != NONE)
                {
                    shadow_lamps[0] = best_idx;
                    shadow_count = 1u;
                }
            }
        }
        else
        {
            float top_sc[4] = { 0.0, 0.0, 0.0, 0.0 };
            for (uint c = 0u; c < c_count; c++)
            {
                Cluster cl = clusters[c];
                if (cl.bright <= 1e-5 || cl.count == 0u) continue;
                float3 to_c = cl.middle - from;
                float d2 = dot(to_c, to_c);
                float d = sqrt(max(d2, 1e-6));
                float nl_c = dot(h.normal, to_c / d);
                // Allow clusters whose bounding sphere overlaps the receiver's upper hemisphere.
                if (nl_c + cl.reach / max(d, 1e-4) <= 0.0 && !need_rim_light) continue;
                float sc = cl.bright * max(nl_c + 0.5 * cl.reach / max(d, 1e-4), 0.05) / max(d2, cl.reach * cl.reach + 0.04);
                if (sc > top_sc[3])
                {
                    uint ins = 3u;
                    while (ins > 0u && sc > top_sc[ins - 1u])
                    {
                        top_sc[ins] = top_sc[ins - 1u];
                        top_c[ins] = top_c[ins - 1u];
                        ins--;
                    }
                    top_sc[ins] = sc;
                    top_c[ins] = c;
                }
            }
            for (uint s_i = 0u; s_i < 4u; s_i++)
            {
                if (top_c[s_i] == NONE) break;
                Cluster cl = clusters[top_c[s_i]];
                uint rep = cl.first + (cl.count / 2u);
                Lamp rl = lamps[rep];
                float3 to = rl.place - from;
                float d = sqrt(max(dot(to, to), 1e-6));
                if (dot(h.normal, to / d) > -0.1)
                {
                    shadow_slot_map[s_i] = shadow_count;
                    shadow_lamps[shadow_count++] = rep;
                }
            }
        }

        float shadow_lit[8] = { 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
        for (uint si = 0u; si < shadow_count; si++)
        {
            Lamp sl = lamps[shadow_lamps[si]];
            float3 sto = sl.place - from;
            float sd = sqrt(max(dot(sto, sto), 1e-6));
            shadow_lit[si] = lampShadow(from, sto, sto / sd, sd, sl);
        }

        if (direct_mode)
        {
            for (uint i = 0u; i < max_direct; i++)
            {
                float live_scale = 1.0;
#if USE_LIGHT_GRID
                if (lgIsLampBaked(i))
                {
                    live_scale = 1.0 - lg_direct.coverage;
                    if (live_scale <= 1e-4) continue;
                }
#endif
                Lamp l = lamps[i];
                if (!any(l.power > 1e-5)) continue;
                float3 to = l.place - from;
                float d2 = dot(to, to);
                float d = sqrt(max(d2, 1e-6));
                float3 way = to / d;
                float nl = dot(h.normal, way);
                bool rim_nl = need_rim_light && nl > -0.85;
                if (nl <= 0.0 && !rim_nl && (!small_set || !FILM_LIGHT)) continue;
                float3 col = (l.power * live_scale) / (PI * max(d2, l.radius * l.radius + 1e-4));
                if (any(l.across != 0.0))
                {
                    float3 pn = normalize(cross(l.across, l.along));
                    float emit = l.thick < 0.0 ? max(dot(pn, -way), 0.0) : abs(dot(pn, way));
                    if (emit <= 0.0) continue;
                    col *= emit;
                }
                float lamp_b = brightness(col);
                if (small_set && lamp_b * (rim_nl ? 1.0 : max(nl, 0.0)) < 1e-4) continue;
#if SOFT_SHADOWS
                uint slot = small_set ? areaSlot(i) : NONE;
#endif
                float lit = small_set ? 0.0 : 1.0;
                if (small_set)
                {
                    if (nl > 0.0 || rim_nl)
                    {
#if SOFT_SHADOWS
                        if (slot != NONE && nl > 0.0) lit = area_lit[slot];
                        else
#endif
                            lit = shadow_lit[shadow_slot_map[i]];
                    }
                }
                else if (i == best_idx)
                {
                    lit = shadow_lit[0];
                }
                arrives += lit * saturate(dot(k.normal, way)) * lamp_b;
                rim_arrives += lit * lamp_b * lerp(0.55, 1.0, saturate(nl));
                if (has_albedo || FILM_LIGHT)
                {
                    float3 all = leavesLight(h, s, k, view, lit, way, l.index, col);
#if SOFT_SHADOWS && !FILM_LIGHT
                    if (slot != NONE && nl > 0.0) all *= lit;
#endif
                    sum += max(all, 0.0);
                }
            }
        }
        else
        {
            // Cluster-driven shading for dense arrays & multi-cell screens (96+ cells):
            // cover 100% of clusters with strided cell samples and shadow-test the top 4 clusters.
            for (uint c = 0u; c < c_count; c++)
            {
                Cluster cl = clusters[c];
                if (cl.bright <= 1e-5 || cl.count == 0u) continue;
                float3 to_c = cl.middle - from;
                float dc = sqrt(max(dot(to_c, to_c), 1e-6));
                if (dot(h.normal, to_c / dc) + cl.reach / max(dc, 1e-4) <= 0.0 && !need_rim_light) continue;
                float lit_c = 1.0;
                for (uint s_i = 0u; s_i < 4u; s_i++)
                {
                    if (top_c[s_i] == c)
                    {
                        uint sm = shadow_slot_map[s_i];
                        lit_c = sm != NONE ? shadow_lit[sm] : 1.0;
                        break;
                    }
                }
                uint step = max(1u, (cl.count + 3u) / 4u);
                uint sampled = (cl.count + step - 1u) / step;
                float weight = float(cl.count) / float(sampled);
                for (uint j = 0u; j < cl.count; j += step)
                {
                    Lamp l = lamps[cl.first + j];
                    if (!any(l.power > 1e-5)) continue;
                    float3 to = l.place - from;
                    float d2 = dot(to, to);
                    float d = sqrt(max(d2, 1e-6));
                    float3 way = to / d;
                    float nl = dot(h.normal, way);
                    if (nl <= 0.0 && !(need_rim_light && nl > -0.85)) continue;
                    float3 col = (l.power * weight) / (PI * max(d2, l.radius * l.radius + 1e-4));
                    if (any(l.across != 0.0))
                    {
                        float3 pn = normalize(cross(l.across, l.along));
                        float emit = l.thick < 0.0 ? max(dot(pn, -way), 0.0) : abs(dot(pn, way));
                        if (emit <= 0.0) continue;
                        col *= emit;
                    }
                    float lamp_b = brightness(col);
                    arrives += lit_c * saturate(dot(k.normal, way)) * lamp_b;
                    rim_arrives += lit_c * lamp_b * lerp(0.55, 1.0, saturate(nl));
                    if (has_albedo || FILM_LIGHT)
                    {
                        // Widen GGX lobe to match represented area cell radius on smooth mirrors/floors.
                        Skin area_k = k;
                        float cell_r = l.radius * sqrt(weight);
                        area_k.roughness = saturate(max(k.roughness, atan(cell_r / max(d, 0.05)) * 0.65));
                        sum += max(leavesLight(h, s, area_k, view, lit_c, way, l.index, col), 0.0);
                    }
                }
            }
        }
    }
