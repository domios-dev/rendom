// A pixel of the water, see keep.slang.
#ifndef RENDOM_MIRRORED
#define RENDOM_MIRRORED
struct Mirrored { float far; uint pixel; uint2 carry; };
static const uint NO_PIXEL = 0xffffffffu;
#endif
