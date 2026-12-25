// Named shapes: a distance function by its number, with values and a seed of its own for each object.
// Included by world.slang, and only when a film has some. src/forms.rs writes the module `form_kinds`, which knows the kinds.
import form_kinds;
import form_numbers;

struct FormRest
{
    uint kind;
    uint first;          // of its values in `form_values`
    uint first_layer;    // in `form_layers`
};

StructuredBuffer<FormRest> form_rest;
StructuredBuffer<float> form_values;      // at this moment
StructuredBuffer<NumbersRest> form_layers;
StructuredBuffer<float4> form_cells;

bool isForm(uint shape) { return shape >> 30 == 3; }

struct Form : IBody
{
    FormRest rest;
    float3 size;
    uint seed;

    float3 halfSize() { return 0.5 * size; }
    float distance(float3 p) { return formDistance(rest.kind, p, size, seed, form_values, rest.first, form_layers, rest.first_layer, form_cells); }
    float trust() { return 1.0; }
    float3 normal(float3 p, float pixel)
    {
        float3 far = max(abs(p), 0.5 * size);
        float e = max(max(2e-4, 0.5 * pixel), 3e-5 * max(far.x, max(far.y, far.z)));
        float3 slope = float3(0.0);
        for (uint i = 0; i < 4; i++)     // the corners of a tetrahedron
        {
            float3 to = float3((i & 1) != 0 ? 1.0 : -1.0, (i & 2) != 0 ? 1.0 : -1.0, i == 0 || i == 3 ? 1.0 : -1.0);
            slope += to * distance(p + to * e);
        }
        float length2 = dot(slope, slope);
        return length2 > 0.0 ? slope / sqrt(length2) : float3(0, 0, 1);
    }
};

Form formOf(uint shape, float3 size, uint seed)
{
    Form f;
    f.rest = form_rest[shape & 0x3fffffffu];
    f.size = size;
    f.seed = seed;
    return f;
}
