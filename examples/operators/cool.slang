// The film's own operator: a stone is hot from the moment it breaks and cools. Crumbs come from where the blow struck: they
// are the hottest and cool first; what broke off large and far away is hardly warm.
CoolOut cool(CoolIn my)
{
    float since = float(int64_t(my.tick) - my.at - my.break_after) / 48000.0;
    float large = max(my.full_size.x, max(my.full_size.y, my.full_size.z));
    float hot = saturate(1.15 - 1.3 * large);
    return { since < 0.0 || my.part == 0 ? 0.0 : hot * exp2(-since * 0.3 / (my.half * large)) };
}
