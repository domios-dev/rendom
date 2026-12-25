// The record behind the row of a hit. A pass that reads hits asks here and never `rest[hit.row]`: the row may belong to a
// body that is stored once and stands in many places.
// A text to include, not a module: `rest` is a buffer of the pass.
//
// COPY_BITS above 0: the film has copies of models. A row then may be a leading 1, the number of the copy, and in the last
// COPY_BITS bits the number of the body in its model. Everybody can take it apart, and nobody has to search.
#ifndef RENDOM_REST
#define RENDOM_REST
#ifndef COPY_BITS
#define COPY_BITS 0
#endif
import piece;
#if COPY_BITS
import random;
#endif
StructuredBuffer<PieceRest> rest;       // pieces and copies, and behind them the bodies of the models

#if COPY_BITS
// The same fields as in src/copies.rs of rendom-geometry.
struct CopyRest
{
    uint first;          // row of its model's first body in `rest`; NO_COPY: this row is a piece
    uint model;
    float scale;
    float2 lean;         // metres sideways for each metre of height
    uint number;         // of this copy, counted among copies only
    uint row_of;         // of another one: the row of the copy whose number this entry's place is
};
StructuredBuffer<CopyRest> copy_rest;   // one for each row of pieces and copies
static const uint NO_COPY = 0xffffffffu;

bool isInCopy(uint row) { return row >> 31 != 0; }
uint rowInCopy(uint copy, uint body) { return 0x80000000u | copy_rest[copy].number << COPY_BITS | body; }

// The row that moves: the copy a body stands in, or the piece itself.
uint pieceRow(uint row) { return isInCopy(row) ? copy_rest[(row & 0x7fffffffu) >> COPY_BITS].row_of : row; }

// The row under which what is stored once for each body is found: its shape, its values.
uint storedRow(uint row) { return isInCopy(row) ? copy_rest[pieceRow(row)].first + (row & (1u << COPY_BITS) - 1) : row; }

float3 leanBy(float2 lean, float3 p) { return float3(p.xy + lean * p.z, p.z); }

// A body of a model, `scale` times as large, in the space of its copy. The pattern stays in metres.
PieceRest scaledBody(PieceRest body, float scale)
{
    body.rest_place *= scale;
    body.full_size *= scale;
    body.anchor_place *= scale;
    return body;
}

float4 turnOf(float4 a, float4 b)       // first `b`, then `a`
{
    return float4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

// `src/piece.rs` has the same: PieceRest::in_copy. A lean shifts a body and does not turn it.
PieceRest restOf(uint row)
{
    PieceRest r = rest[storedRow(row)];
    if (!isInCopy(row)) return r;
    PieceRest c = rest[pieceRow(row)];
    CopyRest k = copy_rest[pieceRow(row)];
    r = scaledBody(r, k.scale);
    r.rest_place = c.rest_place + leanBy(k.lean, rotate(c.rest_turn, r.rest_place));
    r.rest_turn = turnOf(c.rest_turn, r.rest_turn);
    r.pattern_offset += c.pattern_offset;
    r.colour *= c.colour;
    r.id = randomOfElement(c.id, r.id);
    r.seed = randomOfElement(c.seed, r.seed);
    r.group |= c.group;
    r.birth = c.birth;
    return r;
}
#else
PieceRest restOf(uint row) { return rest[row]; }
uint pieceRow(uint row) { return row; }
uint storedRow(uint row) { return row; }
#endif
#endif
