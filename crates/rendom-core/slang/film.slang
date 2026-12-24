// What a film shader gives and gets. A film's file imports this module and writes the functions
// that its scene lists under "film". Signatures:
//
//   FieldPoint film_distance(float3 place, FilmMoment moment);
//   Surface    film_surface(Hit hit, float pixel, FilmMoment moment);
//   float3     film_light(Hit hit, Surface surface, float3 view, FilmMoment moment);
//   Air        film_air(float3 place, FilmMoment moment);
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

// What the light needs to know of a surface. `pixel` of film_surface is the size of one pixel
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
