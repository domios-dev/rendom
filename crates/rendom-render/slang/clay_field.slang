// The distance function of a film for clay: one march for each ray, and what it meets nearer than the hit that is there
// takes its place.
//
// `fieldAt` stands in this file ONCE, and so the film's function is in the program once. The driver of the card needs
// seconds for each further place where it stands, and somebody waits for the picture. So one loop does everything: it goes
// along the ray, looks closer at the end, and asks four places for the normal; `doing` says what the next answer is for.
import film;
import hit;
import film_field;

struct Params
{
    uint2 size;
    int tick;
    uint frame;
    float3 low;          // the box the field lies in
    uint steps;
    float3 high;
    uint unused;
};
[[vk::push_constant]] ConstantBuffer<Params> params;
StructuredBuffer<Ray> rays;
RWStructuredBuffer<Hit> hits;

static const uint MARCH = 0, CLOSER = 1, SLOPE = 2, DONE = 6;

float3 corner(uint i) { return float3((i & 1) != 0 ? 1.0 : -1.0, (i & 2) != 0 ? 1.0 : -1.0, i == 0 || i == 3 ? 1.0 : -1.0); }

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= params.size)) return;
    uint at = id.y * params.size.x + id.x;
    Ray ray = rays[at];
    float3 way = select(abs(ray.way) < 1e-9, float3(1e-9), ray.way);
    float3 a = (params.low - ray.from) / way, b = (params.high - ray.from) / way, near = min(a, b), far = max(a, b);
    float t = max(0.0, max(near.x, max(near.y, near.z))), end = min(far.x, min(far.y, far.z));
    if (hits[at].distance >= 0.0) end = min(end, hits[at].distance);
    if (t >= end) return;

    FilmMoment moment = { params.tick, params.frame };
    float before = t, last = 1.0, reach = 0.0;
    float3 slope = float3(0.0);
    FieldPoint met = {};
    uint doing = MARCH, closer = 0;
    for (uint i = 0; i < params.steps && doing != DONE; i++)
    {
        float3 place = ray.from + ray.way * t;
        if (doing >= SLOPE) place += corner(doing - SLOPE) * reach;
        FieldPoint point = fieldAt(place, moment);
        float d = point.distance, fine = max(1e-3, 2e-4 * t);
        if (doing == MARCH)
        {
            met = point;
            if (d < fine && (!FIELD_MASK || point.object != 0u))
            {
                // a step that went far into the thing is halved; one that ends on its skin is good
                if (d < -fine && t > before && closer < 12) { closer++; doing = CLOSER; t = 0.5 * (before + t); }
                else { doing = SLOPE; reach = max(1e-3, 3e-4 * t); }
            }
            else
            {
                before = t;
                t += max(d, fine);
                if (t >= end) return;
            }
        }
        else if (doing == CLOSER)
        {
            met = point;
            if (abs(d) < fine || closer >= 12) { doing = SLOPE; reach = max(1e-3, 3e-4 * t); }
            else
            {
                closer++;
                // `last` is the far end while it is being looked for
                if (d > 0.0) { float half_step = 0.5 * (t - before); before = t; t += half_step; }
                else t = 0.5 * (before + t);
            }
        }
        else
        {
            slope += corner(doing - SLOPE) * d;
            doing++;
        }
    }
    // out of steps close to a surface: a rough hit is better than a hole
#if FIELD_MASK
    if (met.object == 0u) return;
#endif
    if (doing == MARCH || doing == CLOSER) slope = -ray.way;
    float long = length(slope);
    Hit hit = { ray.from + ray.way * t, t, long > 0.0 ? slope / long : -ray.way, met.object, met.pattern_point, NO_PIECE, float3(0.0), met.object, float3(1.0), NO_PIECE, float4(0, 0, 0, 1) };
    hits[at] = hit;
}
