RWStructuredBuffer<float2> receiver_area;

groupshared uint receiver_count;
groupshared uint receivers[64];

void shadeReceiverArea(uint at)
{
    uint2 pixel;
#if EDGE_PASS
    Ray ray = fastEdgeRay(edge_pixels[at], pixel);
#else
    pixel = uint2(at % frame.size.x, at / frame.size.x);
    Ray ray = fastPrimaryRay(pixel, msaa_meta[at]);
#endif
    running = true;
    Hit h = fastUnpackHitBasic(hits[at]);
    Shown s = fastUnpackShown(shown[at]);
    Skin k = skin_of(s);
    LookStage st = stage[0];
    bool has_albedo = any(k.colour > 1e-5) || any(k.mirror > 1e-5);
    bool need_rim_light = st.rim.screen_width > 0.0 && st.rim.strength > 0.0 && st.rim.screen_light > 0.0
        && (st.rim.screen_marked < 0.5 || (s.is_lamp & RIM_MARKED) != 0u);
    uint packed_face = 0u;
#if MESHES
    packed_face = face_normals[at];
#endif
    receiver_area[at] = receiverAreaLight(h, pixel, k, -ray.way, st.key, has_albedo, need_rim_light, packed_face, 0.0);
}

[shader("compute")]
#if EDGE_PASS
[numthreads(64, 1, 1)]
#else
[numthreads(8, 8, 1)]
#endif
void main(uint3 id : SV_DispatchThreadID, uint lane : SV_GroupIndex)
{
    uint2 pixel = id.xy;
    uint at;
    bool valid;
#if EDGE_PASS
    at = id.x;
    valid = at < min(edge_counter[0], sparams.max_edges);
    if (valid) fastEdgeRay(edge_pixels[at], pixel);
#else
    at = pixel.y * frame.size.x + pixel.x;
    valid = all(pixel < frame.size);
#endif
    bool visible = false;
    if (valid) visible = hits[at].distance >= 0.0 && !foliageCoversReceiver(pixel, at);
    // Pack uncovered receivers so fewer lanes are idle during ray traversal.
    if (lane == 0u) receiver_count = 0u;
    GroupMemoryBarrierWithGroupSync();
    if (visible)
    {
        uint index;
        InterlockedAdd(receiver_count, 1u, index);
        receivers[index] = at;
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane < receiver_count) shadeReceiverArea(receivers[lane]);
}
