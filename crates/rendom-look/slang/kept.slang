// What is remembered of a pixel.
#ifndef RENDOM_KEPT
#define RENDOM_KEPT
#include "look.slang"
StructuredBuffer<Remembered> memory;
StructuredBuffer<uint> bare;            // 0: something that light does not notice stands before it

// Nothing, where another thing is seen now: then the pixel is calculated whole, and its memory stays as it is.
Remembered remembered(uint at)
{
    Remembered r = memory[at];
    if (frame.covers != 0 && bare[at] == 0) r.far = NOT_KEPT;
    return r;
}
#endif
