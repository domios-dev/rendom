// World-space cone samples used by both the coverage grid fallback and a reflected receiver.
    // Evaluate either the full-res exact cone (thin/narrow penumbra) or the short-range
    // contact penumbra in one shared 12-tap loop to keep driver inlining compact.
    float3 a, b;
    areaBasis(way, a, b);
    // Interleaved gradient spin breaks up fixed-tap banding along straight penumbras
    // while staying deterministic and static in screen space.
    float spin = do_exact ? frac(52.9829189 * frac(dot(float2(pixel), float2(0.06711056, 0.00583715)))) : 0.0;
    float acc = 0.0;
    const uint taps = 12u;
    for (uint i = 0u; i < taps; ++i)
    {
        float2 disc = on_disc(float2((float(i) + 0.5) / float(taps), frac(float(i) * 0.618034 + spin)));
        float3 ray = way + slope * (disc.x * a + disc.y * b);
        float length_scale = length(ray);
        float3 dir = do_exact ? (ray / length_scale) : normalize(ray);
        float far = do_exact ? min(end * length_scale, FARTHEST) : contact;
#if MESHES && !MIRROR_STAGE
        float local_t = localSelfSkip(h, dir, packed_face == LOD_RECEIVER_FACE);
        float blocker = lodBlocker(h, from, dir, far, local_t, !do_exact, do_exact && local_t <= 0.0);
#else
        float blocker = do_exact
            ? (traceShadow(from, dir, far) < 0.5 ? 0.0 : far)
            : closestBlocker(from, dir, far);
#endif
        if (do_exact)
            acc += blocker >= far ? 1.0 : 0.0;
        else if (blocker < contact)
            acc += 1.0 - smoothstep(0.05, 0.15, blocker);
    }
