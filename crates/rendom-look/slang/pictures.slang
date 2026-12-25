// Pictures out of files, wherever they lie: a screen, a poster, paint. `texels` holds those of this frame, each with its
// smaller versions behind it, four bytes a dot in sRGB; src/pictures.rs of `rendom-render` puts them there.
#ifndef RENDOM_PICTURES
#define RENDOM_PICTURES
StructuredBuffer<uint> texels;

struct PictureAt
{
    uint first;         // its first dot
    uint levels;        // how many versions, each half as large; 0: there is no picture
    uint2 size;
};

float3 picture_dot(PictureAt p, uint first, uint2 size, int2 at)
{
    uint2 q = uint2(clamp(at, int2(0), int2(size) - 1));
    uint c = texels[first + q.y * size.x + q.x];
    float3 s = float3(uint3(c, c >> 8, c >> 16) & 255) / 255.0;
    return select(s <= 0.04045, s / 12.92, pow((s + 0.055) / 1.055, 2.4));
}

// Between the four nearest dots of one version. at: 0 to 1, from the top left.
float3 picture_level(PictureAt p, uint level, float2 at)
{
    uint first = p.first;
    for (uint i = 0; i < level; i++) { uint2 s = max(p.size >> i, 1u); first += s.x * s.y; }
    uint2 size = max(p.size >> level, 1u);
    float2 q = at * float2(size) - 0.5, low = floor(q), f = q - low;
    int2 o = int2(low);
    float3 top = lerp(picture_dot(p, first, size, o), picture_dot(p, first, size, o + int2(1, 0)), f.x);
    float3 foot = lerp(picture_dot(p, first, size, o + int2(0, 1)), picture_dot(p, first, size, o + int2(1, 1)), f.x);
    return lerp(top, foot, f.y);
}

static const float MOST_DOTS = 16.0;

// The light of the picture at one place, over a patch as long and as wide as `along` and `across` (0 to 1 as `at`): what
// a pixel covers. Seen from the side the patch is long, so several places in a row are asked in a finer version.
float3 picture_read(PictureAt p, float2 at, float2 along, float2 across)
{
    float a = length(along * float2(p.size)), b = length(across * float2(p.size));
    float2 way = a > b ? along : across;
    float wide = max(a, b), thin = max(max(min(a, b), wide / MOST_DOTS), 1e-6);
    // the samples of a pixel lie all over it and smooth as well, so half a step finer stays calm and is sharper
    float level = clamp(log2(thin) - 0.5, 0.0, float(p.levels - 1));
    uint low = uint(level), high = min(low + 1, p.levels - 1);
    int count = int(clamp(ceil(wide / max(thin, 1.0)), 1.0, MOST_DOTS));
    float3 sum = float3(0.0);
    for (int i = 0; i < count; i++)
    {
        float2 q = at + way * ((float(i) + 0.5) / float(count) - 0.5);
        float3 c = picture_level(p, low, q);
        if (high > low && level > float(low)) c = lerp(c, picture_level(p, high, q), level - float(low));
        sum += c;
    }
    return sum / float(count);
}
#endif
