// What a last pass over the finished picture may read. The film's file writes `import finished;` and
//
//   float3 film_picture(uint2 pixel, FilmMoment moment);                     film.picture
//
// which gives the colour of the pixel as the numbers of a PNG, 0 to 1. Every function here takes any pixel, also one
// beside its own; outside the picture the nearest one answers. Nothing here traces.
module finished;
import film;
import hit;
import piece;
#include "records.slang"

public struct PictureFrame
{
    public uint2 size;
    public float samples;
    public float pixel;        // size of a pixel one metre away, in a picture of 1920 rows
    public float4 right;       // of the camera; middle and up are the other two axes of the picture
    public float4 middle;
    public float4 up;
    public FilmMoment moment;
    public float time;         // seconds
    public uint4 spared;       // objects without a line, `film.picture_spared`; 0: none
    public float unit;         // pixels of this picture for one of a picture of 1920 rows
    public float4 sun;         // xyz: unit key light direction, w: 1 if scene has a key light else 0
    public float focus;        // steady per-shot depth scale in metres (initial camera target distance)
    public float3 _pad;
};
public ConstantBuffer<PictureFrame> picture;

StructuredBuffer<float3> finished_colour;
StructuredBuffer<float3> finished_linear;
StructuredBuffer<float> finished_share;
StructuredBuffer<Air2> fog_sum;
StructuredBuffer<Cell> cells;
StructuredBuffer<Border> borders;
#include "rest.slang"

public uint pictureIndex(int2 p)
{
    p = clamp(p, int2(0), int2(picture.size) - 1);
    return uint(p.y) * picture.size.x + uint(p.x);
}

public float3 pictureColour(int2 p) { return finished_colour[pictureIndex(p)]; }   // finished, 0 to 1 as in a PNG
public float3 pictureLight(int2 p) { return finished_linear[pictureIndex(p)]; }    // before tone curve and grain
public float pictureShare(int2 p) { return finished_share[pictureIndex(p)]; }      // 1 fully lit, 0 deep shadow or sky
public float pictureClear(int2 p) { return fog_sum[pictureIndex(p)].clear / picture.samples; }  // 1 no fog before it
public float pictureFog(int2 p) { return fog_sum[pictureIndex(p)].light / picture.samples; }    // light of the fog

// One of the things seen in a pixel. At an edge there are several: style each one, and add them up by `cover`.
public struct Part
{
    public float cover;        // its share of the pixel; 0: there is none
    public uint object;        // OBJECT_<NAME>; 0 for the sky
    public uint piece;         // NO_PIECE for sky, planes and fields
    public uint seed;
    public uint row;
    public bool spared;        // the scene wants it bare: no line and no colour
    public float away;         // 1: its piece is not at its place in the building, but on its way or fallen
    public float3 home;        // its place in the finished building in metres. It flies with the piece. Sky: the way there
    public float3 normal;      // where it is now, in the world; 0 for the sky
    public float depth;        // metres from the camera; 1 for the sky
    public float share;        // 1 fully lit, 0 deep shadow
    public float3 light;       // linear, with fog
    public float3 albedo;      // linear surface albedo before lighting and fog; 0 for sky
    public bool water;         // true when the object uses material.water
    public bool mirror;        // true when the surface is mirror-smooth
    public bool emissive;      // true when the surface itself emits light (`surface.glow`)
};
public bool pictureSpared(uint object) { return object != 0 && any(picture.spared == object); }
public static const uint PICTURE_PARTS = PARTS;
public Part picturePart(int2 p, uint which)
{
    uint first = PARTS * pictureIndex(p);
    float all = 0.0;
    for (uint i = 0; i < PARTS; i++) all += cells[first + i].count;
    Cell c = cells[first + which];
    Part o;
    if (c.count <= 0.0) return { 0, 0, NO_PIECE, 0, NO_PIECE, false, 0, float3(0), float3(0), 1, 0, float3(0), float3(0), false, false, false };
    float one = 1.0 / c.count;
    float long = length(c.normal);
    o = { c.count / all, c.object, c.row == NO_PIECE ? NO_PIECE : restOf(c.row).id, c.seed, c.row, pictureSpared(c.object), c.away * one, c.home * one, long > 0.0 ? c.normal / long : float3(0.0),
          c.depth * one, c.share * one, c.light * one, c.albedo * one, (c.flags & 1u) != 0u, (c.flags & 2u) != 0u, (c.flags & 4u) != 0u };
    return o;
}

// The place in the pattern of the piece, with the offset of its own that the materials use.
public float3 picturePattern(Part part)
{
    if (part.row == NO_PIECE) return part.home;
    PieceRest r = restOf(part.row);
    float3 own = rotateBack(r.rest_turn, part.home - r.rest_place);
    return rotateBack(r.anchor_turn, own - r.anchor_place) + r.pattern_offset;
}

// The first thing met in a pixel, without the rest of it; and whether it is the sky, a plane or a field.
public uint pictureObject(int2 p) { return cells[PARTS * pictureIndex(p)].object; }
public bool pictureFlat(int2 p) { return cells[PARTS * pictureIndex(p)].row == NO_PIECE; }

public float pictureAway(int2 p) { Cell c = cells[PARTS * pictureIndex(p)]; return c.count > 0.0 ? c.away / c.count : 0.0; }

public struct Edges
{
    public float outline;      // pixels from the nearest outline, as of a picture of 1920 rows
    public float joint;        // the same from the border of two pieces that lie in one face
    public float crease;       // the same from a corner of a thing
    public float crowd;        // how many outlines run here for each pixel, 0 to 1: 0.1 is one line alone
    public float grid;         // the same for joints and corners
    public float jump;         // log2(1 + metres) from the near to the far side of the outline
    public float depth;        // metres to the near side
    public float3 home;        // the near side's place in the finished building
};
public static const float NO_EDGE = 1000.0;

float from_line(float2 found, float width)
{
    // One crossing for each pixel along a line, smoothed by a bell, falls off as exp(-d2 / 2w2) on both sides. Turned
    // round, it gives the distance to a fraction of a pixel. A weaker line seems further away: it ends in a point.
    float g = length(found);
    if (g < 0.02) return NO_EDGE;
    return width * sqrt(2.0 * max(0.0, -log(g)));
}
// Lines that lie closer than a pen could draw them are no lines but a tone: they fade out together.
float from_fine_line(float2 found, float width) { return from_line(found * (1.0 - smoothstep(1.15, 1.7, length(found))), width); }

// The lines near a pixel, up to about 4 pixels of a picture of 1920 rows away.
public Edges pictureEdges(int2 p)
{
    float width = max(1.6 * picture.unit, 0.8);
    int reach = int(ceil(2.6 * width));
    float2 outline = float2(0.0), joint = float2(0.0), crease = float2(0.0);
    float jump = 0.0, depth = 0.0, sum = 0.0, crowd = 0.0, grid = 0.0, all = 0.0;
    float3 home = float3(0.0);
    for (int y = -reach; y <= reach; y++)
        for (int x = -reach; x <= reach; x++)
        {
            int2 q = p + int2(x, y);
            if (any(q < 0) || any(q >= int2(picture.size))) continue;
            uint at = pictureIndex(q);
            all += 1.0;
            if (borders[at].weight <= 0.0) continue;
            Border b = borders[at];
            // the border lies half a pixel to the right, or below
            float kx = exp(-0.5 * ((x + 0.5) * (x + 0.5) + y * y) / (width * width));
            float ky = exp(-0.5 * (x * x + (y + 0.5) * (y + 0.5)) / (width * width));
            float2 k = float2(kx, ky);
            outline += k * b.outline;
            joint += k * b.joint;
            crease += k * b.crease;
            crowd += length(b.outline); grid += length(b.joint + b.crease);
            float w = 0.5 * (kx + ky);
            jump += w * b.jump; depth += w * b.depth; home += w * b.home; sum += w * b.weight;
        }
    float even = 1.0 / (2.50663 * width * picture.samples);
    if (sum <= 0.0) return { NO_EDGE, NO_EDGE, NO_EDGE, 0, 0, 0, 1, float3(0) };
    float back = 1.0 / picture.unit, near = 1.0 / (max(all, 1.0) * picture.samples);
    return { back * from_line(outline * even, width), back * from_fine_line(joint * even, width),
             back * from_fine_line(crease * even, width), crowd * near, grid * near, jump / sum, depth / sum, home / sum };
}

// The way from the camera through a pixel, length 1.
public float3 pictureWay(float2 p)
{
    float2 at = (p + 0.5) / float2(picture.size);
    return normalize(picture.middle.xyz + picture.right.xyz * (2.0 * at.x - 1.0) + picture.up.xyz * (1.0 - 2.0 * at.y));
}
