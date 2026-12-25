// The film's own operator: a gust leans the banners by their own `weight` and warms them.
// The declaration in motion.scene.json makes the types GustIn and GustOut.
import motion;

GustOut gust(GustIn my)
{
    GustOut to = { my.place, my.warmth };
    int since = my.tick - my.at;
    if (since <= 0) return to;
    float blow = sin(PI * min(float(since) / float(my.lasts), 1.0)) / my.weight;
    to.place += my.push * blow;
    to.warmth += blow;
    return to;
}
