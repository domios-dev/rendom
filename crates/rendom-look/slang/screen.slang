// A screen: a picture that shines out of the front of a thing.
#ifndef RENDOM_SCREEN
#define RENDOM_SCREEN
#include "pictures.slang"

// `ScreenAt` in src/screen.rs.
struct ScreenAt
{
    float3 place;       // the middle of the box the picture lies on, while the thing rests
    uint first;
    float4 turn;
    float3 size;
    uint levels;
    uint2 picture;
    uint whole;         // 1: bars beside it, 0: it fills the face
    uint lies;          // 1: it lies on the top of a plane
    float3 frame;
    float bright;
    float gloss;
    // the tone curve of the finish without its exposure
    float contrast;
    float k;
    float white;
    float saturation;
    float fade;
    float cast;         // light on what is around it; 0: none of its cells is a lamp
    float offset_x;     // scroll shift across the face, in whole screens
    float offset_y;     // scroll shift down the face, in whole screens
    float clear;        // 0 opaque screen, 1 clear glass showing the room behind where dark
    float2 _pad_s;
};
StructuredBuffer<ScreenAt> screens;

// One colour of the scene that the tone curve makes to `y`, if the brightest one is `most` and becomes `top`.
float screen_one(ScreenAt s, float y, float top, float most)
{
    float low = 0.0, high = most, x = most * saturate(y / top), slope = top / most;
    for (int i = 0; i < 8; i++)
    {
        float t = pow(max(x, 1e-9), s.contrast), under = t / s.white + s.k;
        float off = 0.5 * (x * slope + t / under) - y;
        if (off > 0.0) high = x; else low = x;
        float next = x - off / (0.5 * (slope + s.contrast * t * s.k / (max(x, 1e-9) * under * under)));
        x = next > low && next < high ? next : 0.5 * (low + high);
    }
    return x;
}

// The light of the scene that the finish shows as `want`: the tone curve of post.slang backwards. White does not exist
// after a tone curve, so what is nearly white is pressed together a little below it.
float3 screen_light(ScreenAt s, float3 want)
{
    float top = max(want.r, max(want.g, want.b));
    if (top <= 1e-7) return float3(0.0);
    float knee = 0.745 * s.white, room = 0.17 * s.white, over = top - knee;
    float y = over > 0.0 ? knee + over / (1.0 + over * (1.0 / room - 1.0 / max(1.0 - knee, 0.01))) : top;
    want *= y / top;
    float most = pow(s.k * y / (1.0 - y / s.white), 1.0 / s.contrast);
    // bright colours pale there, so they start with more colour here
    float pale = 0.75 * s.fade * smoothstep(0.35, 1.0, y / s.white);
    want = max((want - pale * y) / (1.0 - pale), 0.0);
    float3 x = float3(screen_one(s, want.r, y, most), screen_one(s, want.g, y, most), screen_one(s, want.b, y, most));
    x = select(want >= y * 0.99999, float3(most), x);
    float grey = dot(x, float3(0.2126, 0.7152, 0.0722));
    return max(grey + (x - grey) / max(s.saturation, 0.1), 0.0);
}

// Where a place on the face lies in the picture, and what a step of one metre there is; `at` in metres from the middle,
// to the right and down. false: beside the picture.
bool screen_find(ScreenAt s, inout float2 at, out float2 step)
{
    float2 face = s.lies != 0 ? s.size.xy : s.size.xz, shape = float2(s.picture), by = face / shape;
    // metres that the whole picture is wide and high
    step = 1.0 / (shape * (s.whole != 0 ? min(by.x, by.y) : max(by.x, by.y)));
    at = at * step + 0.5 + float2(s.offset_x, s.offset_y);
    return s.levels != 0 && all(at >= 0.0) && all(at <= 1.0);
}

// Its light there, over a patch of these metres.
float3 screen_glow(ScreenAt s, float2 at, float2 along, float2 across)
{
    float2 step;
    if (!screen_find(s, at, step)) return float3(0.0);
    PictureAt picture = { s.first, s.levels, s.picture };
    return s.bright * screen_light(s, picture_read(picture, at, along * step, across * step));
}

// place, normal: while the thing rests. view: to the eye, in the same space. pixel: its size there on a face seen straight.
Surface screen(ScreenAt s, float3 place, float3 normal, float3 view, float pixel)
{
    Surface o = plainSurface(s.frame, 0.45, normal);
    float3 p = rotateBack(s.turn, place - s.place), n = rotateBack(s.turn, normal), v = rotateBack(s.turn, view);
    // what the crack of a broken screen shows also looks forward, but it lies deeper
    bool front = s.lies != 0 ? n.z > 0.7 : n.y < -0.7 && p.y < -0.5 * s.size.y + max(0.02 * s.size.y, 0.002);
    if (s.clear <= 0.0)
    {
        if (!front) return o;
        o.colour = float3(0.004);
        o.roughness = lerp(0.5, 0.04, sqrt(s.gloss));
        o.mirror = 0.04 * s.gloss;
        o.chalk = 0.0;
        float2 at = s.lies != 0 ? float2(p.x, -p.y) : float2(p.x, -p.z);
        // what a pixel covers here: as wide as it is, and longer the more it is seen from the side
        float2 aside = s.lies != 0 ? float2(v.x, -v.y) : float2(v.x, -v.z);
        float facing = max(abs(s.lies != 0 ? v.z : v.y), 0.01), far = length(aside);
        aside = far > 1e-4 ? aside / far : float2(1.0, 0.0);
        o.glow = screen_glow(s, at, aside * pixel / facing, float2(-aside.y, aside.x) * pixel);
        return o;
    }

    float2 face_sz = s.lies != 0 ? s.size.xy : s.size.xz;
    float2 at = s.lies != 0 ? float2(p.x, -p.y) : float2(p.x, -p.z);
    bool back = s.lies != 0 ? n.z < -0.7 : n.y > 0.7 && p.y > 0.5 * s.size.y - max(0.02 * s.size.y, 0.002);
    if (!front && !back)
    {
        // Cut glass edge: catches external specular light and glows with trapped picture light.
        o.colour = lerp(s.frame, float3(0.08, 0.14, 0.16), s.clear);
        o.roughness = lerp(0.45, 0.06, s.clear);
        o.mirror = lerp(0.04, 0.18, s.clear);
        o.chalk = 0.0;
        float2 border_at = clamp(at, -0.495 * face_sz, 0.495 * face_sz);
        float2 blur_w = max(0.06 * face_sz, float2(pixel));
        float3 edge_pic = screen_glow(s, border_at, float2(blur_w.x, 0.0), float2(0.0, blur_w.y));
        float grazing = pow(1.0 - saturate(abs(dot(n, v))), 2.0);
        o.glow = s.clear * (float3(0.72, 0.88, 0.96) * (0.45 + 0.55 * grazing) * max(s.bright, 0.35) + 0.85 * edge_pic);
        return o;
    }

    o.colour = float3(0.004);
    o.roughness = lerp(lerp(0.5, 0.04, sqrt(s.gloss)), 0.04, s.clear);
    o.mirror = lerp(0.04 * s.gloss, max(0.04 * s.gloss, 0.055), s.clear);
    o.chalk = 0.0;
    float2 aside = s.lies != 0 ? float2(v.x, -v.y) : float2(v.x, -v.z);
    float facing = max(abs(s.lies != 0 ? v.z : v.y), 0.01), far = length(aside);
    aside = far > 1e-4 ? aside / far : float2(1.0, 0.0);
    float3 pic_glow = screen_glow(s, at, aside * pixel / facing, float2(-aside.y, aside.x) * pixel);
    if (back) pic_glow *= 0.8;

    // Beveled glass perimeter catches light around the outer edge of the pane.
    float2 edge_d = max(0.5 * face_sz - abs(at), 0.0);
    float min_edge = min(edge_d.x, edge_d.y);
    float rim_w = max(min(face_sz.x, face_sz.y) * 0.012, 2.0 * pixel);
    float edge_rim = 1.0 - smoothstep(0.0, rim_w, min_edge);
    float grazing = pow(1.0 - saturate(facing), 3.0);
    float3 edge_tint = float3(0.72, 0.89, 0.98) * (0.35 + 0.65 * grazing) * max(s.bright, 0.35) + 0.55 * pic_glow;
    o.glow = pic_glow + s.clear * edge_rim * edge_tint;
    o.mirror = lerp(o.mirror, 0.24, s.clear * edge_rim);
    return o;
}
#endif
