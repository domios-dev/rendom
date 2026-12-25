// Patterns that fill space, in metres. Every function gives a height, its slope and the unevenness that was left out
// because it is finer than a pixel. Only whole numbers are mixed, so a pattern is the same in every run.
#ifndef RENDOM_NOISE
#define RENDOM_NOISE

static const float TURN = 6.28318530718;

// A height in space.
struct Relief
{
    float height;    // metres, or a plain number for colours
    float3 slope;    // change of the height for each metre along x, y and z
    float lost;      // mean square slope, in one direction, of what is finer than a pixel
};

Relief relief(float height, float3 slope = float3(0.0), float lost = 0.0) { Relief r = { height, slope, lost }; return r; }
Relief operator+(Relief a, Relief b) { return relief(a.height + b.height, a.slope + b.slope, a.lost + b.lost); }
Relief operator*(Relief a, float k) { return relief(a.height * k, a.slope * k, a.lost * k * k); }

// The last step of MurmurHash3 (Austin Appleby, public domain): every bit of the input changes the whole output.
uint mix_bits(uint h)
{
    h ^= h >> 16; h *= 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; h ^= h >> 16;
    return h;
}

uint hash(uint a, uint b) { return mix_bits(a * 0x9E3779B1u ^ mix_bits(b + 0x7F4A7C15u)); }
uint hash(int3 c, uint salt) { return hash(uint(c.x) * 0x8DA6B343u ^ uint(c.y) * 0xD8163841u ^ uint(c.z) * 0xCB1AB31Fu, salt); }

// 0 to 1, without 1.
float unit(uint h) { return float(h >> 8) * (1.0 / 16777216.0); }
float3 unit3(uint h) { return float3(h & 2047, (h >> 11) & 2047, mix_bits(h) & 2047) * (1.0 / 2048.0); }

// A number from 0 to 1 that belongs to one piece; `which` picks one of many.
float piece_random(uint seed, uint which) { return unit(hash(seed, which)); }

// How much of a pattern of this size is still drawn: all from four pixels on, nothing below two.
float visible(float size, float pixel) { return saturate(size / (2.0 * max(pixel, 1e-9)) - 1.0); }

float3 gradient_at(int3 c, uint salt)
{
    // an even spread over the sphere
    uint h = hash(c, salt);
    float z = float(h & 0xFFFF) * (2.0 / 65535.0) - 1.0, a = float(h >> 16) * (TURN / 65536.0);
    float s = sqrt(max(0.0, 1.0 - z * z));
    return float3(s * cos(a), s * sin(a), z);
}

// Smooth noise, about -0.7 to 0.7, mean 0, one bump for each unit of length.
Relief smooth_noise(float3 p, uint salt)
{
    float3 cell = floor(p), f = p - cell;
    int3 c = int3(cell);
    float3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0), du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    Relief sum = relief(0.0);
    for (uint i = 0; i < 8; i++)
    {
        float3 corner = float3(i & 1, (i >> 1) & 1, i >> 2);
        float3 g = gradient_at(c + int3(corner), salt);
        float v = dot(g, f - corner);
        float3 w = lerp(1.0 - u, u, corner), dw = lerp(-du, du, corner);
        sum.height += w.x * w.y * w.z * v;
        sum.slope += w.x * w.y * w.z * g + v * float3(dw.x * w.y * w.z, w.x * dw.y * w.z, w.x * w.y * dw.z);
    }
    return sum;
}

// Turns space between two sets of bumps, so that their grids never line up. It keeps lengths.
static const float3x3 TWIST = float3x3(0.36, 0.48, -0.80, -0.80, 0.60, 0.00, 0.48, 0.64, 0.60);

// Bumps on bumps, each set half as large as the one before; heights about -1 to 1.
// `rough`: height of each set against the one before. `ridge`: 0 soft, 1 sharp creases.
Relief bumps(float3 p, float size, float rough, float ridge, int sets, float pixel, uint salt)
{
    Relief sum = relief(0.0);
    float3x3 turn = float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1);
    float3 q = p / size;
    float scale = 1.0 / size, high = 1.0;
    for (int i = 0; i < sets; i++)
    {
        float seen = visible(1.0 / scale, pixel);
        if (seen > 0.0)
        {
            Relief n = smooth_noise(q, salt + uint(i));
            // a crease: the noise folded at zero and moved back to mean 0; its corner is rounded, to a pixel at least
            float blunt = pixel * scale, fold = sqrt(n.height * n.height + max(0.0012, 0.5 * blunt * blunt));
            Relief r = relief(0.44 - 2.0 * fold, n.slope * (-2.0 * n.height / fold));
            n.height = lerp(n.height * 1.4, r.height, ridge);
            n.slope = lerp(n.slope * 1.4, r.slope, ridge);
            sum.height += high * seen * n.height;
            sum.slope += high * seen * scale * mul(n.slope, turn);
        }
        sum.lost += (1.0 - seen * seen) * 1.1 * high * high * scale * scale;
        // the last set stands for all finer ones: they fade out together, and nobody sees where the list ends
        q = mul(TWIST, q) * 2.03 + 17.17;
        turn = mul(TWIST, turn);
        scale *= 2.03;
        high *= rough;
    }
    return sum;
}

// Flat facets at chance angles, as a chisel or a break leaves them; heights about -1 to 1.
// `edge`: how sharp two facets meet. `gap`: depth of the split where one facet stands over the next; two facets of the
// same height have none. `split`: 0 on a facet, 1 in the middle of a deep split.
Relief facets(float3 p, float size, float edge, float gap, float pixel, uint salt, out float split)
{
    split = 0.0;
    float seen = visible(size, pixel);
    if (seen <= 0.0) return relief(0.0, float3(0.0), 0.8 / (size * size));
    // the crease between two facets is much finer than a facet: it is never drawn sharper than a pixel
    float sharp = min(edge, size / max(pixel, 1e-9));
    float3 q = p / size, cell = floor(q);
    float total = 0.0, high = 0.0, square = 0.0;
    float3 pull = float3(0.0), d_high = float3(0.0), d_square = float3(0.0);
    for (int i = 0; i < 27; i++)
    {
        int3 c = int3(cell) + int3(i % 3, (i / 3) % 3, i / 9) - 1;
        // a facet that cannot come near enough to count is not looked at
        float3 off = max(abs(q - float3(c) - 0.5) - 0.35, 0.0);
        if (dot(off, off) * sharp > 9.0) continue;
        uint h = hash(c, salt);
        float3 d = q - (float3(c) + 0.15 + 0.7 * unit3(h));
        float w = exp(-sharp * dot(d, d));
        float3 tilt = (unit3(mix_bits(h + 1u)) - 0.5) * 2.2, dw = -2.0 * sharp * w * d;
        float v = dot(tilt, d) + 1.1 * (unit(mix_bits(h + 2u)) - 0.5);
        total += w; high += w * v; square += w * v * v;
        pull += dw; d_high += dw * v + w * tilt; d_square += dw * v * v + 2.0 * w * v * tilt;
    }
    // how far the facets that meet here differ: the spread of their heights, 0 where one rules alone
    float v = high / total, step = max(0.0, square / total - v * v);
    float3 dv = (d_high - v * pull) / total;
    float3 d_step = (d_square - (square / total) * pull) / total - 2.0 * v * dv;
    float deep = step / (step + 0.09);
    // blunted creases are wider: the split pales by as much, so the wall keeps its brightness
    split = deep * seen * (sharp / edge);
    Relief r = relief(v - gap * deep, (dv - gap * d_step * (0.09 / ((step + 0.09) * (step + 0.09)))) / size) * seen;
    r.lost = (1.0 - seen * seen) * 0.8 / (size * size);
    return r;
}

// Facets bent out of their even grid, or they would look like a honeycomb. `flat`: how much flatter they lie across
// `up`; 1 is even. Each step is undone for the slope: it is carried back from the bent point to the point itself.
Relief bent_facets(float3 p, float size, float edge, float gap, float3 up, float flat, float pixel, uint salt, out float split)
{
    static const float3 A = float3(0.62, -0.35, 0.70), B = float3(-0.55, -0.80, 0.24);
    float bend = 0.55 * size, wide = 1.3 * size, narrow = 0.8 * size;
    Relief a = smooth_noise(p / wide, salt + 10), b = smooth_noise(p / narrow + 7.7, salt + 11);
    float3 q = p + bend * (A * a.height + B * b.height);
    Relief r = facets(q + up * (dot(q, up) * (flat - 1.0)), size, edge, gap, pixel, salt, split);
    r.slope += up * (dot(r.slope, up) * (flat - 1.0));
    r.slope += bend * (a.slope * (dot(A, r.slope) / wide) + b.slope * (dot(B, r.slope) / narrow));
    return r;
}

// Thin cracks along the borders of the same facets: `size`, `up`, `flat` and `salt` as in `bent_facets`.
struct Crack
{
    float line;      // 1 in the crack; it pales instead of getting thinner than a pixel
    float lip;       // 1 where its edge has broken off
    float3 slope;    // of that broken edge: down to the crack, and rough
};

// `normal`: of the face that is seen; widths are measured along it. `width`: of an open crack, in metres.
Crack cracks(float3 p, float3 normal, float size, float width, float3 up, float flat, float pixel, uint salt)
{
    static const float3 A = float3(0.62, -0.35, 0.70), B = float3(-0.55, -0.80, 0.24);
    static const float OPEN = 0.45;                     // share of the borders that are cracks at all
    Crack none = { 0.0, 0.0, float3(0.0) };
    float seen = visible(size * 0.5, pixel);
    if (seen <= 0.0) return none;
    float bend = 0.55 * size, wide = 1.3 * size, narrow = 0.8 * size;
    Relief a = smooth_noise(p / wide, salt + 10), b = smooth_noise(p / narrow + 7.7, salt + 11);
    // stone breaks in small straight pieces, not in one long bow
    Relief jag = bumps(p, 0.16 * size, 0.62, 0.0, 4, pixel, salt + 20);
    float3 r = p + bend * (A * a.height + B * b.height) + normalize(A + 2.0 * B) * (0.035 * size * jag.height);
    float3 q = (r + up * (dot(r, up) * (flat - 1.0))) / size, cell = floor(q);
    float3 near[27];
    uint names[27];
    int own = 0;
    float best = 1e9;
    for (int i = 0; i < 27; i++)
    {
        int3 c = int3(cell) + int3(i % 3, (i / 3) % 3, i / 9) - 1;
        names[i] = hash(c, salt);
        near[i] = float3(c) + 0.15 + 0.7 * unit3(names[i]) - q;
        float d = dot(near[i], near[i]);
        if (d < best) { best = d; own = i; }
    }
    // the nearest border that is open
    float far = 1e9;
    float3 across = float3(0.0);
    uint pair = 0;
    bool own_first = false;
    for (int i = 0; i < 27; i++)
    {
        if (i == own) continue;
        uint both = mix_bits(names[i] ^ names[own]);    // the same from both sides
        if (unit(both) > OPEN) continue;
        float3 to = near[i] - near[own];
        float long = length(to), d = dot(0.5 * (near[i] + near[own]), to) / long;
        if (d < far) { far = d; across = to / long; pair = both; own_first = names[own] < names[i]; }
    }
    if (far > 0.5) return none;
    // back from the bent space: how fast that distance grows for each metre
    float3 g = across + up * (dot(across, up) * (flat - 1.0));
    g += bend * (a.slope * (dot(A, g) / wide) + b.slope * (dot(B, g) / narrow));
    g /= size;
    float3 on = g - normal * dot(g, normal);
    float steep = length(on);
    // a border that runs nearly along the face would be a wide stain
    seen *= smoothstep(0.25, 0.5, steep / length(g));
    if (seen <= 0.0) return none;
    float metres = far / steep;
    // it opens and closes along its way, and ends in a point
    float open = smooth_noise(p / (1.1 * size) + 3.3, salt + 24).height * 1.5 + 0.55 + 0.4 * unit(mix_bits(pair + 1u));
    float w = 0.5 * width * saturate(open) * (1.0 + 0.5 * jag.height);
    if (w <= 0.0) return none;
    float drawn = max(w, 0.6 * pixel);
    Crack o;
    o.line = seen * (w / drawn) * (1.0 - smoothstep(0.6 * drawn, 1.4 * drawn, metres));
    // one side has lost its edge, in splinters; the other nearly kept it
    Relief large = smooth_noise(p / (7.0 * width) + 1.7, salt + 25), small = smooth_noise(p / (2.7 * width), salt + 26);
    float chips = large.height + 0.6 * small.height;
    float broken = w * (own_first ? 1.5 + 9.0 * max(chips + 0.15, 0.0) : 0.6 + 2.0 * max(chips, 0.0)), fine = max(broken, 0.8 * pixel);
    o.lip = seen * (broken / fine) * (1.0 - smoothstep(0.75, 1.0, (metres - w) / fine)) * (1.0 - o.line);
    float3 rough = 0.28 * large.slope + 0.12 * small.slope;
    o.slope = (rough - normal * dot(rough, normal) - on * (0.7 / steep)) * o.lip;
    return o;
}

// Layers with nearly flat treads and quick steps between them; heights about -1 to 1. `up`: across the layers.
Relief layers(float3 p, float3 up, float size, float length, float pixel, uint salt)
{
    float seen = visible(size, pixel);
    if (seen <= 0.0) return relief(0.0, float3(0.0), 0.5 / (size * size));
    // long along the layer, short across it: a fixed shape in metres that belongs to the stone
    float t = dot(p, up);
    float3 along = p - up * t;
    Relief n = smooth_noise((along / length + up * t) / size, salt);
    float3 slope = (n.slope - up * dot(n.slope, up)) / length + up * dot(n.slope, up);
    // a step takes a tenth of a layer, but two pixels at least
    float soft = max(0.12, 2.0 * pixel / size), k = soft + abs(n.height);
    Relief r = relief(n.height / k, slope * (soft / (k * k * size))) * seen;
    r.lost = (1.0 - seen * seen) * 0.5 / (size * size);
    return r;
}

// Small round holes; 0 between them, -1 at the bottom.
Relief pits(float3 p, float size, float share, float pixel, uint salt)
{
    float seen = visible(size * 0.7, pixel);
    if (seen <= 0.0 || share <= 0.0) return relief(0.0, float3(0.0), share / (size * size));
    float3 q = p / size, cell = floor(q);
    Relief sum = relief(0.0);
    for (int i = 0; i < 27; i++)
    {
        int3 c = int3(cell) + int3(i % 3, (i / 3) % 3, i / 9) - 1;
        float3 off = max(abs(q - float3(c) - 0.5) - 0.5, 0.0);
        if (dot(off, off) > 0.64) continue;
        uint h = hash(c, salt);
        if (unit(mix_bits(h + 3u)) >= share) continue;
        float3 d = q - (float3(c) + unit3(h));
        float reach = lerp(0.25, 0.8, unit(mix_bits(h + 4u)));
        float x = 1.0 - dot(d, d) / (reach * reach);
        if (x <= 0.0) continue;
        // a wide hole is deep, a narrow one shallow
        sum.height -= reach * x * x;
        sum.slope += d * (4.0 * x / (reach * size));
    }
    return sum * seen + relief(0.0, float3(0.0), (1.0 - seen * seen) * share / (size * size));
}

// One number between 0 and 1 for each grain of the stone; the mean is 0.5, also when the grains are too small to see.
float speckles(float3 p, float size, float pixel, uint salt)
{
    float seen = visible(size, pixel);
    if (seen <= 0.0) return 0.5;
    float3 q = p / size, cell = floor(q);
    float near = 9.0, value = 0.5;
    for (int i = 0; i < 27; i++)
    {
        int3 c = int3(cell) + int3(i % 3, (i / 3) % 3, i / 9) - 1;
        float3 off = max(abs(q - float3(c) - 0.5) - 0.5, 0.0);
        if (dot(off, off) > near) continue;
        uint h = hash(c, salt);
        float3 d = q - (float3(c) + unit3(h));
        float far = dot(d, d);
        if (far < near) { near = far; value = unit(mix_bits(h + 5u)); }
    }
    return lerp(0.5, value, seen);
}
#endif
