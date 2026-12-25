// A ray and what it has met. The same fields in the same order as in src/hit.rs, where each one is
// described. tests/layout.rs compares the two files.
module hit;

public static const uint NO_PIECE = 0xffffffffu;

public struct Ray
{
    public float3 from;
    public float farthest;
    public float3 way;
    public float travelled;
};

public struct Hit
{
    public float3 place;
    public float distance;
    public float3 normal;
    public uint object;
    public float3 pattern_point;
    public uint piece;
    public float3 pattern_offset;
    public uint seed;
    public float3 colour;
    public uint row;
    public float4 turn;
};

// Did the ray that went this way leave the solid at this hit? false: it came in.
public bool leaves(Hit hit, float3 way) { return dot(hit.normal, way) > 0.0; }
