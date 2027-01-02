// The same fields as `Params` in boxes.rs.
struct Params
{
    uint width;
    uint height;
    uint boxes;
    uint sample;       // number of the time sample
    uint samples;
    float time;        // seconds, of this sample
    uint64_t shape;    // the unit box reference
};
[[vk::push_constant]] ConstantBuffer<Params> params;

uint side() { return max(1, (uint)ceil(sqrt((float)params.boxes / 4.0))); }

// 0 to 1, the same for the same numbers everywhere
float random(uint a, uint b)
{
    uint h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA6Bu;
    h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
    return (h >> 8) * (1.0 / 16777216.0);
}
