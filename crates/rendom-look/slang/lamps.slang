// Turns the panes and the small lights of the scene into one list of lamps, with their brightness at this moment.
#include "look.slang"
#ifndef SCREENS
#define SCREENS 0
#endif
#if SCREENS && !CLUSTERS
import piece;
#include "screen.slang"
static const uint OF_SCREEN = 0x80000000u;
#endif

#if CLUSTERS
// The brightness of each cluster, once that of its lamps is known.
StructuredBuffer<Cluster> cluster_places;
StructuredBuffer<Brief> briefs;
RWStructuredBuffer<Cluster> clusters;

[shader("compute")] [numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= frame.clusters) return;
    Cluster c = cluster_places[id.x];
    for (uint i = 0; i < c.count; i++) c.bright += briefs[c.first + i].bright;
    clusters[id.x] = c;
}
#else
struct LampAt
{
    float3 place;   uint seed;
    float4 turn;
    float3 size;    uint pane;        // slot of its look among the panes; NONE: a ball
    float3 colour;  uint index;
    float radius;   float cast; float soft_radius; uint carrier;
};
StructuredBuffer<LampAt> places;
StructuredBuffer<Pane> panes;
RWStructuredBuffer<Lamp> lamps;
RWStructuredBuffer<Brief> briefs;

[shader("compute")] [numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= frame.lamps) return;
    LampAt l = places[id.x];
    Lamp o = { l.place, l.index, float3(0.0), l.radius, float3(0.0), l.soft_radius, l.colour * PI, PI * max(l.radius * l.radius, 1e-8) };
#if SCREENS
    if (l.pane != NONE && (l.pane & OF_SCREEN) != 0)
    {
        // A cell of a screen: size.x wide and size.z high, `colour` is its middle on the face, to the right and down.
        // Its light is the mean of what the eye sees there.
        ScreenAt s = screens[l.pane & ~OF_SCREEN];
        float2 cell = l.size.xz, part = cell / 6.0;
        float3 sum = float3(0.0);
        for (uint i = 0; i < 36; i++)
        {
            float2 at = l.colour.xy + (float2(i % 6, i / 6) + 0.5) * part - 0.5 * cell;
            sum += screen_glow(s, at, float2(part.x, 0.0), float2(0.0, part.y));
        }
        // the face looks along `across` x `along`
        o.across = rotate(l.turn, float3(0.5 * cell.x, 0.0, 0.0));
        o.along = rotate(l.turn, s.lies != 0 ? float3(0.0, 0.5 * cell.y, 0.0) : float3(0.0, 0.0, 0.5 * cell.y));
        o.radius = length(o.across + o.along);
        o.area = cell.x * cell.y;
        o.power = sum / 36.0 * (s.cast * l.cast * o.area);
        o.thick = s.clear > 0.0 ? (s.lies != 0 ? 0.0 : 0.5 * s.size.y) : ONE_SIDE;
    }
    else
#endif
    if (l.pane != NONE)
    {
        Pane p = panes[l.pane];
        // the thinnest side is the thickness
        uint thin = l.size.x <= l.size.y && l.size.x <= l.size.z ? 0 : l.size.y <= l.size.z ? 1 : 2;
        float3 a = float3(0.0), b = float3(0.0);
        a[(thin + 1) % 3] = 0.5 * l.size[(thin + 1) % 3];
        b[(thin + 2) % 3] = 0.5 * l.size[(thin + 2) % 3];
        // the mean of the glow over the pane, from a few places on it
        float3 sum = float3(0.0), n = float3(0.0);
        n[thin] = 1.0;
        for (uint i = 0; i < 24; i++)
        {
            float3 q = a * ((float(i % 4) + 0.5) / 2.0 - 1.0) + b * ((float(i / 4) + 0.5) / 3.0 - 1.0);
            sum += pane(q, q, n, 0.05, l.seed, p).glow;
        }
        o.across = rotate(l.turn, a);
        o.along = rotate(l.turn, b);
        o.radius = length(a + b);
        o.thick = 0.5 * l.size[thin];
        o.area = 4.0 * length(a) * length(b);
        o.power = sum / 24.0 * (l.colour * l.cast * o.area);
    }
    lamps[id.x] = o;
    float3 normal = l.pane != NONE ? normalize(cross(o.across, o.along)) : float3(0.0);
    briefs[id.x] = { o.place, o.radius, normal, brightness(o.power) };
}
#endif
