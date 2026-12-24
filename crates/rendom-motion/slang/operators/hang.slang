// src/motions.rs, `hang`
import motion;
import random;

HangOut hang(HangIn my)
{
    HangOut to = { my.place };
    int since = my.tick - my.at;
    if (since > 0)
    {
        float up = my.rise > 0 ? min(float(since) / float(my.rise), 1.0) : 1.0;
        float beat = float(since % my.period) / float(my.period);
        float3 phase = float3(randomUnit(randomOfElement(my.seed, 8)),
                              randomUnit(randomOfElement(my.seed, 9)),
                              randomUnit(randomOfElement(my.seed, 10)));
        float3 sway = my.sway * sin(2.0 * PI * (beat + phase));
        to.place += (my.hang_offset + sway) * (up * up * (3.0 - 2.0 * up));
    }
    return to;
}
