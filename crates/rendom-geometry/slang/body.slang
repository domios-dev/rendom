// How a ray meets one body in the box of a piece, when a distance says how far it is. Words and named shapes are such
// bodies. Included by world.slang, and only when a film has some.

interface IBody
{
    float3 halfSize();                  // of the box that holds it
    float distance(float3 p);           // metres from the middle of the box; below 0 inside
    float3 normal(float3 p, float pixel);
    float trust();                      // the share of the distance a ray may go: 1 if it is never more than the truth
};

struct Walked
{
    bool asked;          // the ray came into the box
    bool hit;
    bool ran_out;
    bool leaves;         // it started in the body and comes out here
    float t;
    float3 normal;
};

static const uint BODY_STEPS = 160;

// `known`: the ray goes on from a hit on this very body, `inside` it or out of it. `pixel`: its size a metre away.
Walked walkTo<B : IBody>(B body, float3 from, float3 way, float most, float travelled, float pixel, bool known, bool inside)
{
    Walked m = { false, false, false, false, 0.0, float3(0.0) };
    float3 half_size = body.halfSize();
    float3 safe = select(abs(way) < 1e-9, float3(1e-9), way);
    float3 a = (-half_size - from) / safe, b = (half_size - from) / safe;
    float3 near = min(a, b), far = max(a, b);
    float enter = max(near.x, max(near.y, near.z)), leave = min(far.x, min(far.y, far.z));
    float t = max(enter, 0.0), end = min(leave, most);
    if (t >= end) return m;
    m.asked = true;
    float d = body.distance(from + way * t);
    // the front may be the box itself; whoever goes on from there has met it
    if (!known && enter > 0.0 && d <= 1e-5)
    {
        m.hit = true;
        m.t = t;
        // what sticks out of its box is cut off, and the cut is flat
        float3 face = -sign(way) * float3(near == float3(enter));
        m.normal = d < -1e-3 ? normalize(face) : body.normal(from + way * t, pixel * (travelled + t));
        return m;
    }
    m.leaves = known ? inside : d < 0.0;
    float side = m.leaves ? -1.0 : 1.0, before = t, last = max(side * d, 0.0);
    // Whoever starts on the skin has to pass it before it counts. A hit is a change of the sign, so none is seen where
    // nothing was passed. A ray that skims along a face has a long way in small steps, so they grow.
    for (uint i = 0; !m.hit && t < end; i++)
    {
        if (i == BODY_STEPS) { m.ran_out = true; break; }
        before = t;
        last = max(side * d, 0.0);
        float fine = max(3e-5, 0.1 * pixel * (travelled + t)) * max(1.0, 0.01 * float(i * i));
        t = min(t + max(body.trust() * last, fine), end);
        d = body.distance(from + way * t);
        if (side * d >= 0.0) continue;
        for (uint k = 0; k < 12; k++)
        {
            float middle = 0.5 * (before + t), there = body.distance(from + way * middle);
            if (side * there < 0.0) { t = middle; d = there; } else { before = middle; last = side * there; }
        }
        t = before + (t - before) * last / max(last - side * d, 1e-12);
        m.hit = true;
    }
    // the way out may be the box itself
    if (m.leaves && !m.hit && !m.ran_out && end == leave) { m.hit = true; t = leave; }
    m.t = t;
    if (m.hit) m.normal = body.normal(from + way * t, pixel * (travelled + t));
    return m;
}
