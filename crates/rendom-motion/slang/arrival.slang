// The arrival of a piece. The same as src/arrival.rs, where each value is described.
module arrival;
import piece;

public struct Arrival
{
    public int land;
    public int flight;
    public float power;
};

public struct ArrivalStart
{
    public float3 start_place;
    public float3 spin;
    public float lift;
    public int arrive;
};

float4 turnAround(float3 axis, float radians)
{
    return float4(axis * sin(radians * 0.5), cos(radians * 0.5));
}

float4 turnAfter(float4 a, float4 b)
{
    return float4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

public PieceNow arrival(PieceRest rest, uint row, ArrivalStart start, Arrival with, int tick)
{
    // The sum of three ticks does not fit into 32 bits.
    int64_t left = int64_t(with.land) + start.arrive - tick;
    PieceNow now = { rest.rest_place, row, rest.rest_turn, rest.full_size, 1 };
    if (left > 0)
    {
        // The outer min stays: on the card x / x may be a little above 1, and pow gives NaN below 0.
        float gone = 1.0 - min(float(int(min(left, int64_t(with.flight)))) / float(with.flight), 1.0);
        float way = pow(gone, with.power);
        float3 spin = start.spin * (1.0 - way);
        float4 zy = turnAfter(turnAround(float3(0, 0, 1), spin.z), turnAround(float3(0, 1, 0), spin.y));
        now.place = start.start_place + (rest.rest_place - start.start_place) * way;
        now.place.z += start.lift * sin(3.14159265 * way);
        now.turn = turnAfter(rest.rest_turn, turnAfter(zy, turnAround(float3(1, 0, 0), spin.x)));
        now.at_rest = 0;
    }
    if (tick < rest.birth)
    {
        now.size = float3(0.0);
        now.at_rest = 0;
    }
    return now;
}
