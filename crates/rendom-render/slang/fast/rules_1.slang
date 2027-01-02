// The Fast environment contributions used by existing films.
#if RULES1_APPLY
#if REFLECTED_LAYER_FOG
    if (frame.bounces != 0u && st.fog.dense > 0.0 && st.fog.cold == 0.0 &&
        (s.is_lamp & FAST_WATER) == 0u && any(k.mirror > 1e-5))
        sum += reflectedLayerFog(st, h, k, view);
#endif

#if WATER_REFLECTION
    if ((s.is_lamp & FAST_WATER) != 0u && frame.bounces != 0u)
        sum += water_reflection(st, ray, h, k);
#endif
#if CLEAR_SCREEN_TRACE
    if (clear_screen && frame.bounces != 0u)
    {
        float transmit = float((s.is_lamp >> DIM_AT) & 0xffu) / 255.0;
        float fres = mirrored(k.mirror, saturate(dot(k.normal, view)), k.roughness).x;
        // Subtle Fresnel environment sheen on the clear glass surface (direct sun/spot/lamp specular is already in `sum`).
        float3 rway = reflect(ray.way, k.normal);
        float3 rsky = sky_light(st.sky, rway) + moon_glow(st.moon, rway) + st.sky.fill;
        sum += fres * min(rsky, float3(st.sampling.dots));
        // Straight-through transmission past the glass slab into the room / fog behind (hardware FORCE_OPAQUE ray query).
        if (transmit > 1e-4)
        {
            float exit_dist = 0.002;
            if (h.row != NO_PIECE)
            {
                float3 sz = restOf(h.row).full_size;
                float thick = min(sz.x, min(sz.y, sz.z));
                exit_dist = thick / max(abs(dot(ray.way, h.normal)), 0.15) + max(0.004, 2e-5 * h.distance);
            }
            float3 bstart = h.place + ray.way * exit_dist;
            RayDesc bdesc = { bstart, 0.0, ray.way, FARTHEST };
            WaterReflectionHit bhit = reflect_scene(bdesc, MIRROR_MASK);
            float3 behind_col;
            float behind_dist;
            if (bhit.object == 0u)
            {
                behind_col = sky_light(st.sky, ray.way) + moon_glow(st.moon, ray.way) + moon_disc(st.moon, ray.way);
                behind_dist = -1.0;
            }
            else
            {
                behind_dist = bhit.distance;
                float3 bplace = bstart + ray.way * bhit.distance;
                float bfoot = frame.pixel * (h.distance + bhit.distance);
                float3 bcolour, bglow;
                float bdetail;
                reflected_material(bhit, bplace, bfoot, bcolour, bglow, bdetail);
                float3 bn = dot(ray.way, bhit.normal) > 0.0 ? -bhit.normal : bhit.normal;
                float3 babs = abs(bplace);
                float bgap = max(0.001 + 2e-6 * max(babs.x, max(babs.y, babs.z)), 0.1 * bfoot);
                float3 borig = bplace + bgap * bn;
                float3 blight = float3(0.0);
                // Ambient sky visibility (keeps closed rooms behind glass dark while outdoor fog/land stays lit).
                float3 sky_fill = ambientSky(st, bn);
                bool casters = sparams.has_landed != 0u || sparams.has_flying != 0u || sparams.planes != 0u;
                if (casters)
                {
                    float3 sdir = normalize(bn + float3(0.0, 0.0, 0.35));
                    float sopen = traceShadow(borig, sdir, 30.0);
                    sky_fill = (0.5 * sky_fill + 0.125 * st.sky.fill) * sopen;
                }
                blight += sky_fill;
                // Shadowed key light.
                if (st.key.strength > 0.0)
                {
                    float3 kway = way_of(st.key);
                    float knl = dot(bn, kway);
                    if (knl > 0.0 && pool_of(st.key, bplace) > 0.0)
                    {
                        float klit = traceShadow(borig, kway, FARTHEST);
                        blight += far_light(st.key, bplace) * (klit * knl);
                    }
                }
                // Shadowed spot lights (up to 4).
                for (uint si = 0u; si < min(frame.spots, 4u); si++)
                {
                    Spot sp = spots[si];
                    if (sp.strength <= 0.0) continue;
                    float3 scol = spot_light(sp, bplace);
                    if (!any(scol > 1e-5)) continue;
                    float3 sto = sp.place - borig;
                    float sd = length(sto);
                    if (sd < 1e-3) continue;
                    float3 sway = sto / sd;
                    float snl = dot(bn, sway);
                    if (snl <= 0.0) continue;
                    float slit = traceShadow(borig, sway, max(sd - sp.size, 1e-3));
                    blight += scol * (slit * snl);
                }
                // Screen & room lamps lighting the figure/room behind the clear glass (compact 1-rep-per-cluster).
                if (frame.lamps > 0u)
                {
                    if (frame.lamps <= 8u || frame.clusters == 0u)
                    {
                        uint cnt = min(frame.lamps, 8u);
                        for (uint li = 0u; li < cnt; li++)
                        {
                            Lamp l = lamps[li];
                            if (!any(l.power > 1e-5)) continue;
                            float3 lto = l.place - borig;
                            float ld2 = dot(lto, lto);
                            float ld = sqrt(max(ld2, 1e-6));
                            float3 lway = lto / ld;
                            float lnl = dot(bn, lway);
                            if (lnl <= 0.0) continue;
                            float3 lcol = l.power / (PI * max(ld2, l.radius * l.radius + 1e-4));
                            if (any(l.across != 0.0))
                            {
                                float3 pn = normalize(cross(l.across, l.along));
                                float emit = l.thick < 0.0 ? max(dot(pn, -lway), 0.0) : abs(dot(pn, lway));
                                if (emit <= 0.0) continue;
                                lcol *= emit;
                            }
                            blight += lcol * lnl;
                        }
                    }
                    else
                    {
                        uint c_count = min(frame.clusters, 16u);
                        for (uint c = 0u; c < c_count; c++)
                        {
                            Cluster cl = clusters[c];
                            if (cl.bright <= 1e-5 || cl.count == 0u) continue;
                            float3 to_c = cl.middle - borig;
                            float d2 = dot(to_c, to_c);
                            float dc = sqrt(max(d2, 1e-6));
                            float3 lway = to_c / dc;
                            float lnl = dot(bn, lway);
                            if (lnl <= 0.0) continue;
                            Lamp l = lamps[cl.first + (cl.count >> 1u)];
                            float3 lcol = (l.power * float(cl.count)) / (PI * max(d2, cl.reach * cl.reach + 0.04));
                            if (any(l.across != 0.0))
                            {
                                float3 pn = normalize(cross(l.across, l.along));
                                float emit = l.thick < 0.0 ? max(dot(pn, -lway), 0.0) : abs(dot(pn, lway));
                                if (emit <= 0.0) continue;
                                lcol *= emit;
                            }
                            blight += lcol * lnl;
                        }
                    }
                }
                behind_col = bcolour * blight + bglow * bdetail;
            }
            // Analytical fog behind the clear window (fast closed form, no duplicate 96-brief halo loop).
            if (sparams.foggy != 0u && (!hasFroxelAir() || froxel_params.global_fog == 0u))
            {
                float span = behind_dist >= 0.0 ? min(behind_dist, st.fog.far) : st.fog.far;
                float depth = fog_even(st.fog, bstart.z, ray.way.z, span);
                float body = saturate(1.0 - st.fog.haze * span / max(depth, 1e-8));
                float3 air = fog_shows(st, bstart + 0.5 * span * ray.way, ray.way, body);
                behind_col = lerp(air, behind_col, exp(-depth));
            }
            if (hasFroxelAir())
                applyFroxelAirBehind(st, ray, h.distance, behind_dist, pixel, behind_col);
            sum += behind_col * (transmit * (1.0 - fres));
        }
    }
#endif
#elif RULES1_FOG
#if REFLECTED_LAYER_FOG
// A broad reflection high above a fog layer sees its lit top, even
// on an upward camera ray that has no fog in front of the surface.
float3 reflectedLayerFog(LookStage st, Hit h, Skin k, float3 view)
{
    Fog f = st.fog;
    float height = (h.place.z - f.floor) / f.height;
    float broad = fromHere(k.roughness) * smoothstep(4.0, 8.0, height);
    if (broad <= 0.0) return float3(0.0);

    // Represent the lower hemisphere at 30 degrees below the horizon.
    // Integrate the exponential layer and the constant part below its floor.
    const float fall = 0.5;
    float end = height - fall * f.far / f.height;
    float under = max(-end, 0.0);
    float layer = exp(-max(end, 0.0)) - exp(-height) + under;
    float depth = f.dense * f.height * layer / fall;
    float haze = f.haze * f.far;
    float body = depth / max(depth + haze, 1e-8);
    float3 way = normalize(float3(k.normal.xy, -fall));
    float3 light = fogShows(st, h.place, way, body);
    float3 reflectance = mirrored(k.mirror, saturate(dot(k.normal, view)), k.roughness);
    float lower = 0.5 * (1.0 - k.normal.z);
    return reflectance * light * (broad * lower * (1.0 - exp(-depth)));
}
#endif
#else
#if WATER_REFLECTION || CLEAR_SCREEN_TRACE
void reflected_material(WaterReflectionHit hit, float3 place, float footprint,
                        out float3 colour, out float3 glow, out float detail)
{
    colour = hit.colour;
    glow = float3(0.0);
    detail = 1.0;
    uint low = 0u, high = frame.objects;
    while (low < high)
    {
        uint middle = (low + high) / 2u;
        Named n = refl_named[middle];
        if (hit.object < n.object) high = middle;
        else if (hit.object > n.object) low = middle + 1u;
        else
        {
            if (n.family == PLAIN)
            {
                Plain p = refl_plain[n.slot];
                colour *= p.colour;
                glow = p.glow;
            }
            else if (n.family == STONE)
            {
                Stone stone = refl_stone[n.slot];
                colour *= 0.5 * (stone.colour_dark + stone.colour_light);
            }
            else if (n.family == METAL) colour *= refl_metal[n.slot].colour;
            else if (n.family == PANE)
            {
                Pane p = refl_pane[n.slot];
                colour *= 0.01;
                glow = hit.colour * glowing(p.warmth) * pane_light(hit.seed, p);
                detail = saturate(p.flame_size / max(footprint, 1e-6));
            }
            else if (n.family == 1001u) colour *= refl_mesh_look[n.slot].tint;
            else if (n.family >= 5u)
            {
                float3 tint, emission;
                if (reflected_film(place, hit.object, tint, emission))
                {
                    colour = tint;
                    glow = emission;
                }
            }
            break;
        }
    }
}

float3 reflected_surface(LookStage st, WaterReflectionHit hit, float3 place, float3 direction, float footprint)
{
    float3 colour, glow;
    float detail;
    reflected_material(hit, place, footprint, colour, glow, detail);
    float3 n = dot(direction, hit.normal) > 0.0 ? -hit.normal : hit.normal;
    float3 light = sky_light(st.sky, n) + st.sky.fill + moon_glow(st.moon, n);
    light += far_light(st.key, place) * saturate(dot(n, way_of(st.key))) / PI;
    bool screen_only_rim = st.rim.screen_width > 0.0 && st.rim.screen_marked >= 0.5;
    float facing_rim = screen_only_rim ? 0.0 : saturate(dot(n, way_of(st.rim)));
    float3 rim = screen_only_rim ? float3(0.0) : far_light(st.rim, place);
    light += rim * facing_rim / PI;
    float side = 1.0 - saturate(dot(n, -direction));
    float drawn = st.rim.draw * smoothstep(1.0 - st.rim.draw_wide, 1.0, side) * saturate(3.0 * facing_rim);
    // A one-ray reflection cannot integrate the stylized edge light over a
    // pixel. Fade it over the reflected footprint to avoid isolated sparks.
    float narrow_rim = drawn / (1.0 + footprint / max(st.rim.edge_wide, 0.04));
    return colour * light + glow * detail + (0.25 + colour) * rim * narrow_rim;
}

float3 water_reflection(LookStage st, Ray camera, Hit water_hit, Skin water_skin)
{
    float3 way = reflect(camera.way, water_skin.normal);
    if (dot(water_hit.normal, way) <= 0.0) return float3(0.0);
    float3 from = off_surface(water_hit, 0.0, way);
    RayDesc ray = {from, 0.0, way, FARTHEST};
    WaterReflectionHit hit = reflect_scene(ray, MIRROR_MASK);
    float sky_share = smoothstep(0.06, 0.43, water_skin.roughness);
    float3 sky = sky_light(st.sky, way) + moon_glow(st.moon, way) + (1.0 - sky_share) * moon_disc(st.moon, way);
    float footprint = frame.pixel * (water_hit.distance + hit.distance)
        + water_skin.roughness * water_skin.roughness * hit.distance;
    float3 light = hit.object == 0u ? sky : lerp(reflected_surface(st, hit, from + hit.distance * way, way, footprint), sky, sky_share);
    if (sparams.foggy != 0u)
    {
        float span = min(hit.distance, st.fog.far);
        float depth = fog_even(st.fog, from.z, way.z, span);
        float body = saturate(1.0 - st.fog.haze * span / max(depth, 1e-8));
        float3 air = fog_shows(st, from + 0.5 * span * way, way, body);
        light = lerp(air, light, exp(-depth));
    }
    float fresnel = pow(1.0 - saturate(dot(-camera.way, water_skin.normal)), 5.0);
    float3 sample = light * lerp(water_skin.mirror, float3(1.0), fresnel);
    return sample * min(1.0, st.sampling.dots / max(max(sample.r, max(sample.g, sample.b)), 1e-6));
}
#endif

#endif
