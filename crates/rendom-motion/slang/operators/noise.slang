// src/noise.rs
import motion;

NoiseOut noise(NoiseIn my)
{
    float3 at = my.rest_place / my.swirl;
    float3 whole = floor(at);
    int beats = periods(my.tick, my.period);
    float beat = float(my.tick - beats * my.period) / float(my.period);
    float3 push = noiseVector(asuint(my.which), int4(int3(whole), beats), float4(at - whole, beat));
    return { my.place + my.amount * push };
}
