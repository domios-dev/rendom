// What a film's shader functions give and get. Each function has a file of its own, which the
// scene names, and each file becomes part of one pass, so that a change compiles only that pass.
// Signatures:
//
//   FieldPoint film_distance(float3 place, FilmMoment moment);               film.distance
//   Surface    film_surface(Hit hit, float pixel, FilmMoment moment);        looks.<name>.surface
//   float3     film_light(Hit hit, Surface surface, float3 view, float lit,
//                         uint light, FilmMoment moment);                    film.light
//   Air        film_air(float3 place, FilmMoment moment);                    film.air
//
// Only film_distance takes part in tracing. The others read a finished hit and never trace.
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
};

// What fills the space at a place.
public struct Air
{
    public float density;     // share of light lost for each metre
    public float3 glow;       // light it gives off for each metre
};
