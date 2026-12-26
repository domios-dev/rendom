// The data layers of a frame, from the hits of its sample 0: depth, normal, motion, ids.
import film;
import hit;
import piece;
import ranges;
#if FIELD
import film_field;
#endif

// The picture plane one metre in front of the camera, taken from `Camera::direction`.
struct Eye
{
    float3 pos;
    float unused;
    float3 forward;
    float unused2;
    float3 corner;       // the way to the top left corner of the picture
    float unused3;
    float3 across;       // along these the picture counts from 0 to 1
    float unused4;
    float3 down;
    float unused5;
};

struct LayerParams
{
    Eye now;
    Eye next;
    uint2 size;
    int tick;
    uint frame;
    int next_tick;
    uint landed_ranges;  // rows at rest at this moment
    uint same_eye;       // the camera stands still
    uint standing_ranges;   // rows that rest until the next frame begins
};
ConstantBuffer<LayerParams> params;
StructuredBuffer<Ray> rays;
StructuredBuffer<Hit> hits;
StructuredBuffer<PieceNow> now;
StructuredBuffer<PieceNow> next;
StructuredBuffer<RowRange> landed;
StructuredBuffer<RowRange> standing;
#include "rest.slang"
RWStructuredBuffer<float> depth;
RWStructuredBuffer<float3> normals;
RWStructuredBuffer<float2> motion;
RWStructuredBuffer<uint2> ids;

// In pixels, x right, y down. False: beside or behind the camera.
bool onScreen(Eye eye, float3 way, out float2 at)
{
    float ahead = dot(way, eye.forward);
    float3 plane = way / ahead - eye.corner;
    at = float2(dot(plane, eye.across), dot(plane, eye.down)) * float2(params.size);
    return ahead > 0.0;
}

bool holds(StructuredBuffer<RowRange> ranges, uint count, uint row)
{
    if (count == 0) return false;
    RowRange range = ranges[findRange(ranges, count, row, true)];
    return row >= range.first_row && row - range.first_row < range.rows;
}

// Where the spot of a hit is when the next frame begins.
float3 placeNext(Hit hit)
{
    if (hit.row != NO_PIECE)
    {
        uint row = pieceRow(hit.row);
        if (holds(standing, params.standing_ranges, row)) return hit.place;
        PieceNow b = next[row], a;
        if (holds(landed, params.landed_ranges, row))
        {
            PieceRest r = rest[row];
            a = { r.rest_place, row, r.rest_turn, r.full_size, 1 };
        }
        else a = now[row];
        if (a.at_rest != 0 && b.at_rest != 0) return hit.place;   // bit for bit the same place
#if COPY_BITS
        if (isInCopy(hit.row))
        {
            // a copy leans, and it may have grown
            float2 lean = copy_rest[row].lean;
            float3 own = rotateBack(a.turn, leanBy(-lean, hit.place - a.place)) * (b.size / a.size);
            return b.place + leanBy(lean, rotate(b.turn, own));
        }
#endif
        return b.place + rotate(b.turn, rotateBack(a.turn, hit.place - a.place));
    }
#if FIELD
    // A field is a formula: the same spot is where the same pattern point is found again.
    // Newton's method; if it does not find the spot, only the camera's motion counts.
    FilmMoment then = { params.next_tick, params.frame + 1 };
    float3 place = hit.place, size3 = abs(place);
    float noise = 5e-6 + 5e-7 * max(size3.x, max(size3.y, size3.z));
    const float e = 0.01;
    // The function stands here once and is asked in turn: 0 is it the same thing now, 1 the place, 2 to 4 beside it,
    // 5 the last look. See `march`.
    float3 miss = float3(0.0), middle = float3(0.0), beside[3] = { float3(0.0), float3(0.0), float3(0.0) };
    uint asks = 0, i = 0;
    [loop] while (true)
    {
        float3 off = float3(asks == 2 ? e : 0.0, asks == 3 ? e : 0.0, asks == 4 ? e : 0.0);
        FilmMoment moment = then;
        if (asks == 0) { moment.tick = params.tick; moment.frame = params.frame; }
        FieldPoint found = fieldAt(asks >= 2 && asks <= 4 ? place + off : place, moment);
        if (asks == 0)
        {
            if (found.object != hit.object) return hit.place;
            asks = 1;
        }
        else if (asks == 1)
        {
            middle = found.pattern_point;
            miss = hit.pattern_point - middle;
            if (i == 0 && length(miss) < noise) return hit.place;   // it stands still
            asks = 2;
        }
        else if (asks <= 4)
        {
            beside[asks - 2] = (found.pattern_point - middle) / e;
            asks++;
            if (asks < 5) continue;
            float3 x = beside[0], y = beside[1], z = beside[2];
            float size = dot(x, cross(y, z));
            if (abs(size) < 1e-3) return hit.place;
            place += float3(dot(miss, cross(y, z)), dot(x, cross(miss, z)), dot(x, cross(y, miss))) / size;
            i++;
            if (i < 4) asks = 1;
        }
        else
        {
            if (found.object == hit.object && distance(found.pattern_point, hit.pattern_point) < 0.002) return place;
            return hit.place;
        }
    }
#endif
    return hit.place;
}

[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= params.size)) return;
    uint at = id.y * params.size.x + id.x;
    Hit hit = hits[at];
    bool there = hit.distance >= 0.0;
    float3 from = there ? hit.place - params.now.pos : rays[at].way;
    float3 to = there ? placeNext(hit) - params.next.pos : rays[at].way;
    float2 a, b;
    bool seen = onScreen(params.now, from, a);
    seen = onScreen(params.next, to, b) && seen;
    // what stands still has no motion at all, not even that of rounding
    if (params.same_eye != 0 && all(from == to)) b = a;
    motion[at] = seen ? b - a : float2(0.0);
    depth[at] = there ? dot(from, params.now.forward) : 0.0;
    normals[at] = there ? hit.normal : float3(0.0);
    ids[at] = there ? uint2(hit.object, hit.piece == NO_PIECE ? 0 : hit.piece) : uint2(0);
}
