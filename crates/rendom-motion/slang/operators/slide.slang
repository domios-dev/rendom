// src/motions.rs
import motion;

SlideOut slide(SlideIn my)
{
    float gone = saturate(float(int64_t(my.tick) - int64_t(my.at)) / float(my.duration));
    return { my.place + my.offset * (1.0 - gone) };
}
