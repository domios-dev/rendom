// What a film's shader functions give and get. Each function has a file of its own, which the
// scene names, and each file becomes part of one pass, so that a change compiles only that pass.
// Signatures:
//
//   FieldPoint film_distance(float3 place, FilmMoment moment);               film.distance
//   Surface    film_surface(Hit hit, float pixel, FilmMoment moment);        looks.<name>.surface
//   float3     film_light(Hit hit, Surface surface, float3 view, float lit,
//                         Light light, FilmMoment moment);                   film.light, once per light
//   Air        film_air(float3 place, FilmMoment moment);                    film.air
//   float3     film_picture(uint2 pixel, FilmMoment moment);                 film.picture, after all others;
//                                                                            what it may read: finished.slang
//
// Only film_distance takes part in tracing. The others read a finished hit and never trace.
// `view` is the unit vector from the hit to the camera, `lit` the answer of the shadow ray.
//
// Names of the film: `import names;` gives OBJECT_BALL, the id of the object `ball`, and places in a
// small buffer of numbers, read with filmValue(VALUE_WINDOW_LIGHT) for a track at this moment, and in
// film_surface with filmValue3(LOOK_COLOUR) for a value of the look at hand. Names are in capitals; a
// member of a part or repeat, `west_tower/roof`, is OBJECT_WEST_TOWER_part_ROOF.
module film;

// The moment of the time sample. Functions depend on it and on their arguments only.
public struct FilmMoment
{
    public int tick;
    public uint frame;
};

// The answer of a distance field at a place.
public struct FieldPoint
{
    public float distance;        // metres to the surface, never more than the truth; below 0 inside
    public uint object;           // the object this part belongs to
    public float3 pattern_point;  // the place in the field's own space at rest, in metres:
                                  // undo here exactly the moves and turns that `distance` makes
};

// What the light needs to know of a surface. The surface passes write it, the light pass reads
// it; it never leaves the card. `pixel` of film_surface is the size of one pixel
// at the hit in metres; relief finer than that has to fade out.
public struct Surface
{
    public float3 colour;     // linear, Rec.709 primaries
    public float roughness;   // 0 mirror, 1 matte
    public float3 normal;     // in the world, relief included
    public float metal;       // 0 or 1, between only at borders
    public float3 glow;       // light it gives off by itself
    public float mirror;      // share it mirrors seen from straight above, if it is no metal
    public float chalk;       // 0 smooth and even, 1 dusty: brighter from the side
};

// A surface of colour, roughness and normal; the rest as for most dry things. Change what differs.
public Surface plainSurface(float3 colour, float roughness, float3 normal)
{
    float dusty = saturate(2.0 * roughness - 0.8);
    return { colour, roughness, normal, 0.0, float3(0.0), 0.04, 0.6 * dusty * dusty * (3.0 - 2.0 * dusty) };
}

// One light as it arrives at a hit. A white matte surface that faces a light of colour 1 shows
// exactly 1; a function that needs the light itself multiplies by pi.
public struct Light
{
    public float3 way;        // length 1, from the hit to the light
    public uint index;        // which light: the lights of the scene in the order of their names
    public float3 colour;     // linear, after falloff, without shadow
};

// What fills the space at a place.
public struct Air
{
    public float density;     // share of light lost for each metre
    public float3 glow;       // light it gives off for each metre
};
