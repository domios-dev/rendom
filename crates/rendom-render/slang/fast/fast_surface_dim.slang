#ifndef RENDOM_FAST_SURFACE_DIM
#define RENDOM_FAST_SURFACE_DIM
float fastSurfaceDim(Shown s)
{
    return (s.is_lamp & CLEAR_SCREEN) != 0u ? 1.0 : (1.0 - float(s.is_lamp >> DIM_AT) / 255.0);
}
#endif
