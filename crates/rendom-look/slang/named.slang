// The look of an object.
#ifndef RENDOM_NAMED
#define RENDOM_NAMED
#include "look.slang"
#ifndef RENDOM_FAST_ARGS
StructuredBuffer<Named> named;
#endif

bool find(uint object, out Named n)
{
    uint low = 0, high = frame.objects;
    while (low < high)
    {
        uint middle = (low + high) / 2;
        if (named[middle].object < object) low = middle + 1; else high = middle;
    }
    n = named[min(low, frame.objects - 1)];
    return n.object == object;
}
#endif
