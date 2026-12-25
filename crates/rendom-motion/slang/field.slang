// Distance fields that operators ask. The same as src/field.rs; only this side knows the film's own field, and only when
// `FIELD` is 1 (rendom_geometry::with_field). Included and not imported, because it reads the constants of the pass.
#ifndef RENDOM_MOTION_FIELD
#define RENDOM_MOTION_FIELD
#if FIELD
import film;
import film_field;
#endif

static const uint SHAPE_BALL = 0, SHAPE_BOX = 1, SHAPE_FLOOR = 2, SHAPE_FILM = 3;
static const uint NEARER = 12;
static const float CLOSE = 2e-5;

struct Shape
{
    uint kind;
    float3 middle;
    float3 size;
};

float length3(float3 a) { return sqrt(a.x * a.x + a.y * a.y + a.z * a.z); }

// xyz: the way out, of length 1. w: metres to the surface, below 0 inside.
float4 fieldOut(Shape shape, float3 place, int tick)
{
    float3 from = place - shape.middle, size = abs(shape.size);
    switch (shape.kind)
    {
    case SHAPE_BALL:
    {
        float far = length3(from);
        float3 way = far > 1e-6 ? from * (1.0 / far) : float3(0, 0, 1);
        return float4(way, far - 0.5 * size.x);
    }
    case SHAPE_BOX:
    {
        float3 side = select(from < 0.0, float3(-1.0), float3(1.0));
        float3 over = abs(from) - 0.5 * size, way = max(over, 0.0);
        float far = length3(way);
        if (far > 0.0) return float4(side * (way * (1.0 / far)), far);
        uint axis = over.x >= over.y && over.x >= over.z ? 0 : (over.y >= over.z ? 1 : 2);
        float3 out_of = float3(0.0);
        out_of[axis] = side[axis];
        return float4(out_of, over[axis]);
    }
    case SHAPE_FLOOR: return float4(0, 0, 1, place.z - shape.middle.z);
    }
#if FIELD
    FilmMoment now = { tick, moment.frame };
    float3 wide = abs(place);
    // How far apart the questions are hangs on how large the thing is: nearer, and the last bits of the distances turn the
    // way; farther, and what is round looks flat. A hundredth of a radius is best for both.
    float e = max(4e-3 * max(size.x, max(size.y, size.z)), 2e-5 * max(wide.x, max(wide.y, wide.z)));
    e = max(e, 1e-4);
    float3 slope = float3(0.0);
    // In opposite pairs: four corners of a tetrahedron would be cheaper, but where a surface is round they lean to one side
    // by `e` / radius, and over a slide that makes millimetres.
    for (uint axis = 0; axis < 3; axis++)
    {
        float3 to = float3(0.0);
        to[axis] = e;
        slope[axis] = fieldAt(place + to, now).distance - fieldAt(place - to, now).distance;
    }
    float steep = length3(slope);
    return float4(steep > 0.0 ? slope / steep : float3(0, 0, 1), fieldAt(place, now).distance);
#else
    return float4(0, 0, 1, 1e9);
#endif
}

// Metres to the surface alone, below 0 inside.
float fieldFar(Shape shape, float3 place, int tick)
{
#if FIELD
    FilmMoment now = { tick, moment.frame };
    if (shape.kind == SHAPE_FILM) return fieldAt(place, now).distance;
#endif
    return fieldOut(shape, place, tick).w;
}

// The nearest place that is `room` away from the surface.
float3 fieldOnto(Shape shape, float3 place, float room, int tick)
{
    for (uint i = 0; i < NEARER; i++)
    {
        float4 f = fieldOut(shape, place, tick);
        if (abs(f.w - room) <= CLOSE) break;
        place += f.xyz * (room - f.w);
    }
    return place;
}

// The same for a place that is nearer than `room`; every other stays, bit for bit.
float3 fieldClear(Shape shape, float3 place, float room, int tick)
{
#if FIELD
    // most places are far away, and then the way out, seven times as dear, is not needed
    if (shape.kind == SHAPE_FILM && fieldFar(shape, place, tick) - room >= -CLOSE) return place;
#endif
    for (uint i = 0; i < NEARER; i++)
    {
        float4 f = fieldOut(shape, place, tick);
        if (f.w - room >= -CLOSE) break;
        place += f.xyz * (room - f.w);
    }
    return place;
}

// A place that many steps are added to, with what the last one lost: see `Sum` and `led` in src/field.rs.
struct Sum
{
    float3 place;
    float3 lost;

    [mutating] void plus(float3 way)
    {
        precise float3 more = way + lost;
        precise float3 next = place + more;
        precise float3 came = next - place;
        precise float3 left = more - came;
        place = next;
        lost = left;
    }
};

// Goes `way` and out of the surface if that is too near; true if it was.
bool fieldLed(Shape shape, inout Sum sum, float3 way, float room, int tick)
{
    sum.plus(way);
    if (fieldFar(shape, sum.place, tick) - room >= 0.0) return false;
    for (uint i = 0; i < NEARER; i++)
    {
        float4 f = fieldOut(shape, sum.place, tick);
        // the first push is always given in full: whether a place is good to `CLOSE` hangs on the last bit
        if (i > 0 && f.w - room >= -CLOSE) break;
        sum.plus(f.xyz * (room - f.w));
    }
    return true;
}
#endif
