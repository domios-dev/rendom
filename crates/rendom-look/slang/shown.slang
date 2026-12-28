#ifndef RENDOM_SHOWN
#define RENDOM_SHOWN
import film;

// A surface between the passes.
struct Shown
{
    Surface surface;
    uint is_lamp;     // bit 0: its glow is also one of the lamps; bit 1: it runs with the time
};
#endif
