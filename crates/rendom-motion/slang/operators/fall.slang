// src/motions.rs, `fall`
import motion;

FallOut fall(FallIn my)
{
    FallOut to = { my.place, my.turn };
    int64_t since = int64_t(my.tick) - my.at - my.fall_after;
    if (since <= 0) return to;
    float q = float(since) / TICKS_PER_SECOND;

    // when the middle comes down to half the smallest edge over the floor
    float ground = my.floor + 0.5 * min(my.full_size.x, min(my.full_size.y, my.full_size.z));
    float high = my.place.z - ground;
    float speed = my.fall_speed.z;
    float square = speed * speed + 2.0 * my.gravity * high;
    float touch = 0.0;
    if (square > 0.0 && (high > 0.0 || speed > 0.0))
    {
        float root = sqrt(square);
        touch = speed > 0.0 ? (speed + root) / my.gravity : 2.0 * high / (root - speed);
    }
    bool down = q >= touch;
    q = min(q, touch);

    // air slows the way to the side: the integral of exp(-drag * q)
    float x = my.drag * q;
    float side = x < 0.1 ? q * (1.0 - x / 2.0 * (1.0 - x / 3.0 * (1.0 - x / 4.0 * (1.0 - x / 5.0))))
                         : (1.0 - exp(-x)) / my.drag;
    to.place.xy += my.fall_speed.xy * side;
    if (touch > 0.0) to.place.z = down ? ground : my.place.z + (speed - 0.5 * my.gravity * q) * q;
    float rate = length(my.tumble);
    if (rate > 0.0) to.turn = turnAfter(my.turn, turnAround(my.tumble / rate, rate * q));
    return to;
}
