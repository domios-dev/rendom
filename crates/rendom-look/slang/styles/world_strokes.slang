// Baked multi-step surface and equirectangular sky-dome paint layer (HAS_PAINT_LAYER)
// hooked cleanly into style shaders. Zero cost and zero bindings when absent.

#if HAS_PAINT_LAYER

struct PaintLayerInfo
{
    uint2 sky_size;
    uint2 surf_size;
    float4 bounds_xy; // xy = min_x, min_y; zw = inv_span_x, inv_span_y
    float step_depth_m;
    float strength;
    uint has_fine;
    uint _pad;
};

ConstantBuffer<PaintLayerInfo> paint_layer_info;
StructuredBuffer<uint> paint_sky_px;
StructuredBuffer<uint> paint_surf_coarse_px;
StructuredBuffer<uint> paint_surf_fine_px;

float4 unpack_rgba8(uint packed)
{
    return float4(
        float(packed & 0xffu),
        float((packed >> 8u) & 0xffu),
        float((packed >> 16u) & 0xffu),
        float((packed >> 24u) & 0xffu)
    ) / 255.0;
}

float4 sample_packed_bilinear(StructuredBuffer<uint> buf, uint2 sz, float2 uv, bool wrap_x)
{
    float fx = wrap_x ? frac(uv.x) * float(sz.x) - 0.5 : clamp(uv.x, 0.0, 1.0) * float(sz.x - 1u);
    float fy = clamp(uv.y, 0.0, 1.0) * float(sz.y - 1u);
    int x0 = int(floor(fx));
    int y0 = int(floor(fy));
    float tx = fx - float(x0);
    float ty = fy - float(y0);
    int x1 = x0 + 1;
    int y1 = min(y0 + 1, int(sz.y) - 1);
    if (wrap_x)
    {
        x0 = ((x0 % int(sz.x)) + int(sz.x)) % int(sz.x);
        x1 = ((x1 % int(sz.x)) + int(sz.x)) % int(sz.x);
    }
    else
    {
        x0 = clamp(x0, 0, int(sz.x) - 1);
        x1 = clamp(x1, 0, int(sz.x) - 1);
    }
    y0 = clamp(y0, 0, int(sz.y) - 1);
    float4 c00 = unpack_rgba8(buf[uint(y0) * sz.x + uint(x0)]);
    float4 c10 = unpack_rgba8(buf[uint(y0) * sz.x + uint(x1)]);
    float4 c01 = unpack_rgba8(buf[uint(y1) * sz.x + uint(x0)]);
    float4 c11 = unpack_rgba8(buf[uint(y1) * sz.x + uint(x1)]);
    return lerp(lerp(c00, c10, tx), lerp(c01, c11, tx), ty);
}

float3 apply_sky_strokes(int2 p, float3 dir, float3 base_col)
{
    if (paint_layer_info.sky_size.x == 0u) return base_col;
    float az = atan2(dir.x, dir.y);          // [-pi, pi]
    float el = asin(clamp(dir.z, -1.0, 1.0)); // [-pi/2, pi/2]
    float u = az * (0.5 / 3.14159265) + 0.5;
    float v = 1.0 - saturate((el + 0.08) / 1.15);
    float4 s = sample_packed_bilinear(paint_sky_px, paint_layer_info.sky_size, float2(u, v), true);
    return lerp(base_col, s.rgb, saturate(s.a * paint_layer_info.strength));
}

float3 apply_world_strokes(int2 p, Part part, float3 base_col, float lit_amt)
{
    if (paint_layer_info.surf_size.x == 0u) return base_col;
    // Leave small dark foreground figures (e.g. indigo-cloaked traveller) razor-sharp and untouched.
    if (part.albedo.r < 0.12 && part.albedo.b >= part.albedo.r) return base_col;

    float2 uv = (part.home.xy - paint_layer_info.bounds_xy.xy) * paint_layer_info.bounds_xy.zw;
    if (any(uv < 0.0) || any(uv > 1.0)) return base_col;

    // Discrete depth-step selection between coarse (mid/far) and fine (near) baked brushwork
    // so perceived stroke size stays in discrete steps rather than stretching continuously.
    float4 picked;
    if (paint_layer_info.has_fine != 0u)
    {
        float coarse_w = smoothstep(
            paint_layer_info.step_depth_m * 0.90,
            paint_layer_info.step_depth_m * 1.10,
            part.depth
        );
        if (coarse_w <= 0.001)
            picked = sample_packed_bilinear(paint_surf_fine_px, paint_layer_info.surf_size, uv, false);
        else if (coarse_w >= 0.999)
            picked = sample_packed_bilinear(paint_surf_coarse_px, paint_layer_info.surf_size, uv, false);
        else
        {
            float4 fine = sample_packed_bilinear(paint_surf_fine_px, paint_layer_info.surf_size, uv, false);
            float4 coarse = sample_packed_bilinear(paint_surf_coarse_px, paint_layer_info.surf_size, uv, false);
            picked = lerp(fine, coarse, coarse_w);
        }
    }
    else
    {
        picked = sample_packed_bilinear(paint_surf_coarse_px, paint_layer_info.surf_size, uv, false);
    }

    // Signed painterly pigment & value modulation centered at 0.5 so real 3D lighting, cast shadows,
    // knife-edge crests, and aerial haze stay crisp while every surface carries creamy baked brushwork.
    float3 raw_d = (picked.rgb - 0.5) * 2.0; // [-1, +1]
    float3 delta = sign(raw_d) * pow(abs(raw_d), 1.15);
    float a = saturate(picked.a * paint_layer_info.strength);
    float lit_t = smoothstep(0.18, 0.65, lit_amt);
    // Keep steep shadow slipfaces velvety and calm (avoid top-down XY projection stripes on steep walls).
    float slope_calm = lerp(smoothstep(0.72, 0.94, part.normal.z), 1.0, lit_t);
    // Luminous creamy gouache amplitude on sunlit planes, whisper-subtle on dark shadows.
    float3 amp = lerp(float3(0.045, 0.032, 0.040), float3(0.115, 0.092, 0.064), lit_t);
    // Gently bias sunlit strokes warm/luminous so sand never turns muddy burgundy while keeping clear brushwork.
    float3 signed_delta = lit_t > 0.35
        ? float3(max(delta.r, delta.r * 0.62), max(delta.g, delta.g * 0.68), delta.b * 0.65)
        : delta;
    float far_fade = 1.0 - smoothstep(180.0, 460.0, part.depth) * 0.55;
    float3 mod_col = base_col + signed_delta * amp * a * slope_calm * far_fade;
    return saturate(mod_col);
}

#else

float3 apply_sky_strokes(int2 p, float3 dir, float3 base_col) { return base_col; }
float3 apply_world_strokes(int2 p, Part part, float3 base_col, float lit_amt) { return base_col; }

#endif
