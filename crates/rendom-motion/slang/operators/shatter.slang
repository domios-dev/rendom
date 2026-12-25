// src/shatter.rs
ShatterOut shatter(ShatterIn my)
{
    bool struck = int64_t(my.tick) >= int64_t(my.at) + my.break_after;
    return { struck == (my.part != 0) ? my.size : float3(0.0) };
}
