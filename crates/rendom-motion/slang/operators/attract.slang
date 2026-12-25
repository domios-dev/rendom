// src/attract.rs
import motion;
import random;
#include "../field.slang"

float3 onLine(float3 place, float3 middle, float3 size)
{
    float square = size.x * size.x + size.y * size.y + size.z * size.z;
    if (square <= 0.0) return middle;
    float3 from = place - middle;
    float share = (from.x * size.x + from.y * size.y + from.z * size.z) / square;
    return middle + size * clamp(share, -0.5, 0.5);
}

AttractOut attract(AttractIn my)
{
    float late = randomUnit(randomOfElement(my.seed, 11)) * float(my.spread);
    int64_t since = int64_t(my.tick) - my.at - int(late);
    if (since <= 0) return { my.place };
    float3 target;
    uint to = uint(my.to);
    if (to == 0) target = my.middle;
    else if (to == 1) target = onLine(my.place, my.middle, my.size);
    else if (to == 2) target = my.attract_place;
    else
    {
        Shape shape = { to - 3, my.middle, my.size };
        target = fieldOnto(shape, my.place, my.reach + my.gap, my.tick);
    }
    float away = saturate((length3(target - my.place) / my.far - 0.5) * 2.0);
    float feels = 1.0 - away * away * (3.0 - 2.0 * away);
    float gone = min(float(int(min(since, int64_t(my.takes)))) / float(my.takes), 1.0);
    float share = my.pull * feels * pow(gone, my.power);
    return { share >= 1.0 ? target : straight(my.place, target, share) };
}
