// A piece and a point in memory. The same fields in the same order as in src/piece.rs, where
// each one is described. tests/layout.rs compares the two files.
module piece;

public struct PieceRest
{
    public float3 rest_place;
    public uint id;
    public float4 rest_turn;
    public float3 full_size;
    public uint object;
    public float3 anchor_place;
    public uint seed;
    public float4 anchor_turn;
    public float3 pattern_offset;
    public uint group;
    public float3 colour;
    public int birth;
};

public struct PieceNow
{
    public float3 place;
    public uint row;
    public float4 turn;
    public float3 size;
    public uint at_rest;
};

public struct PointRest
{
    public float3 rest_place;
    public uint id;
    public float3 colour;
    public float radius;
    public uint object;
    public uint seed;
    public uint group;
    public int birth;
};

public struct PointNow
{
    public float3 place;
    public float radius;
};

public float3 rotate(float4 turn, float3 v)
{
    float3 t = 2.0 * cross(turn.xyz, v);
    return v + turn.w * t + cross(turn.xyz, t);
}

public float3 rotateBack(float4 turn, float3 v)
{
    return rotate(float4(-turn.xyz, turn.w), v);
}

// The middle of the box at this moment, in the world. A piece grows out of its anchor.
public float3 pieceMiddle(PieceRest rest, PieceNow now)
{
    return now.place + rotate(now.turn, rest.anchor_place * (1.0 - now.size / rest.full_size));
}

// Metres from the anchor along the pattern's axes. The size at this moment plays no part.
public float3 patternPoint(PieceRest rest, PieceNow now, float3 world)
{
    float3 own = rotateBack(now.turn, world - now.place);
    return rotateBack(rest.anchor_turn, own - rest.anchor_place);
}
