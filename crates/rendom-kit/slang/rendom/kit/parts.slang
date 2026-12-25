// What the shapes are made of. src/plain.rs has the same functions.
//
// Every function here, and every shape, changes by at most one metre for each metre of way. Therefore none says more than
// the distance to its surface, outside and inside. The smaller, the larger and the soft larger of such functions keep the
// rule, and so does a place that is mirrored or turned; one that is stretched does not.
#ifndef RENDOM_KIT_PARTS
#define RENDOM_KIT_PARTS
import random;

// The larger one, with the edge between both rounded over a width of about `soft` metres. Nothing is added to the body.
float softMax(float a, float b, float soft)
{
    if (soft <= 0.0) return max(a, b);
    float h = saturate(0.5 + 0.5 * (a - b) / soft);
    return lerp(b, a, h) + soft * h * (1.0 - h);
}

float boxAt(float3 place, float3 half_size)
{
    float3 d = abs(place) - half_size;
    return length(max(d, 0.0)) + min(max(d.x, max(d.y, d.z)), 0.0);
}

// Between two heights.
float slabAt(float z, float low, float high) { return max(low - z, z - high); }

// The side of a round body that is `low_r` wide at height `low` and `high_r` at `high`, and goes on beyond both.
float coneAt(float r, float z, float low, float low_r, float high, float high_r)
{
    float slope = (high_r - low_r) / (high - low);
    return (r - low_r - slope * (z - low)) / sqrt(1.0 + slope * slope);
}

// A place in the sector of `count` around the axis it lies in: y points outward through the middle of the sector, and
// one half mirrors the other.
float2 sectorOf(float2 p, float count)
{
    float wide = 6.2831853 / count;
    float angle = atan2(p.x, p.y);
    angle -= wide * round(angle / wide);
    return length(p) * float2(abs(sin(angle)), cos(angle));
}

// The curve of an arch: `half_width` wide up to height 0, closed at `rise` above it, round or pointed. For a rise of at
// least the half width. x is the way from the middle, at least 0.
float archAt(float x, float z, float half_width, float rise)
{
    float back = max((rise * rise - half_width * half_width) / (2.0 * half_width), 0.0);
    return length(float2(x + back, max(z, 0.0))) - half_width - back;
}

float chanceOf(uint seed, uint which) { return randomUnit(randomOfElement(seed, which)); }
#endif
