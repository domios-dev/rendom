// Clay: one flat colour for each object, one light over the left shoulder of the camera, the open sky, and lines where one
// thing ends and another begins. Nothing here asks a second ray, and nothing depends on the film.
import hit;

struct Colour
{
    uint object;
    float3 colour;
    float shines;        // 1: light of its own, no shade on it
};

struct Params
{
    float3 light;        // the way to it
    uint colours;
    float3 forward;
    uint sample;
    uint2 size;
    uint samples;
    float pixel;         // height of a pixel one metre away
};
[[vk::push_constant]] ConstantBuffer<Params> params;
StructuredBuffer<Ray> rays;
StructuredBuffer<Hit> hits;
StructuredBuffer<Colour> colours; // by number of the object
StructuredBuffer<uint> dots;      // the light of the points, see clay_points.slang
RWStructuredBuffer<float3> sum;
RWStructuredBuffer<float3> picture;

Colour colour_of(uint object)
{
    uint low = 0, high = params.colours;
    while (low < high)
    {
        uint middle = (low + high) / 2;
        if (colours[middle].object < object) low = middle + 1; else high = middle;
    }
    if (low < params.colours && colours[low].object == object) return colours[low];
    // an object that only the film's distance function knows
    uint mix = object * 2654435769u;
    float tone = 0.42 + 0.22 * float(mix >> 24) / 255.0;
    return { object, float3(tone, tone, tone), 0.0 };
}

// How much of a line lies between this hit and the one beside it: 1 another object, less for a corner or a joint.
float line_to(Hit hit, Ray ray, int2 at)
{
    if (any(at < 0) || any(at >= int2(params.size))) return 0.0;
    Hit other = hits[uint(at.y) * params.size.x + uint(at.x)];
    if (other.distance < 0.0) return 0.0; // the sky is another colour anyway
    // the line belongs to the nearer one, or it would be twice as wide
    if (other.distance < hit.distance) return 0.0;
    float step = params.pixel * hit.distance, slope = max(abs(dot(hit.normal, ray.way)), 0.05);
    bool behind = dot(hit.place - other.place, hit.normal) > 6.0 * step / slope && dot(other.place - hit.place, other.place - hit.place) > 144.0 * step * step;
    if (other.object != hit.object) return 1.0;
    if (behind) return 0.8;
    if (dot(hit.normal, other.normal) < 0.8) return 0.45;
    return other.piece != hit.piece ? 0.3 : 0.0;
}

float3 shown(float3 c) { return select(c <= 0.0031308, 12.92 * c, 1.055 * pow(max(c, 1e-6), 1.0 / 2.4) - 0.055); }

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= params.size)) return;
    uint at = id.y * params.size.x + id.x;
    Hit hit = hits[at];
    Ray ray = rays[at];
    float3 seen;
    if (hit.distance < 0.0) seen = lerp(float3(0.30, 0.34, 0.38), float3(0.12, 0.15, 0.19), saturate(0.5 + ray.way.z));
    else
    {
        Colour own = colour_of(hit.object);
        // a dark thing would hide its form, so clay is never darker than this, and its hue stays
        float3 colour = own.colour * hit.colour;
        float bright = dot(colour, float3(0.2126, 0.7152, 0.0722));
        colour = bright > 1e-5 ? colour * (0.16 + 0.55 * sqrt(saturate(bright))) / bright : float3(0.16);
        float3 normal = dot(hit.normal, ray.way) > 0.0 ? -hit.normal : hit.normal;
        float key = saturate(0.6 * dot(normal, params.light) + 0.4);
        float shade = own.shines > 0.0 ? 1.2 : 0.95 * key * key + 0.22 + 0.16 * normal.z;
        float edge = 0.0;
        int2 here = int2(id.xy);
        edge = max(edge, line_to(hit, ray, here + int2(1, 0)));
        edge = max(edge, line_to(hit, ray, here - int2(1, 0)));
        edge = max(edge, line_to(hit, ray, here + int2(0, 1)));
        edge = max(edge, line_to(hit, ray, here - int2(0, 1)));
        seen = min(colour, 1.0) * shade * (1.0 - 0.7 * edge);
    }
    float3 all = sum[at] + seen / float(params.samples);
    if (params.sample + 1 == params.samples)
    {
        all += float3(dots[3 * at], dots[3 * at + 1], dots[3 * at + 2]) / 1024.0;
        picture[at] = shown(saturate(all));
    }
    sum[at] = all;
}
