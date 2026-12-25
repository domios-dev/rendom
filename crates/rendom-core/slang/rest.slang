// The record behind the row of a hit. A pass that reads hits asks here and never `rest[hit.row]`, so that a row may
// one day belong to a body that is stored once and stands in many places.
// A text to include, not a module: `rest` is a buffer of the pass.
#ifndef RENDOM_REST
#define RENDOM_REST
import piece;
StructuredBuffer<PieceRest> rest;

PieceRest restOf(uint row) { return rest[row]; }

// The row under which what is stored once for each body is found: its shape, its values.
uint storedRow(uint row) { return row; }
#endif
