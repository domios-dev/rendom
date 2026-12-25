// The film's own operator: a stone is hot from the moment it breaks and cools, small parts sooner than large ones.
CoolOut cool(CoolIn my)
{
    float since = float(int64_t(my.tick) - my.at - my.break_after) / 48000.0;
    float large = max(my.full_size.x, max(my.full_size.y, my.full_size.z));
    float half_time = my.half * large / 0.3;
    return { since < 0.0 || my.part == 0 ? 0.0 : exp2(-since / half_time) };
}
