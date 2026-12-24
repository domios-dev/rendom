// src/motions.rs, `grow`
import motion;

GrowOut grow(GrowIn my)
{
    GrowOut to = { my.size };
    int64_t left = int64_t(my.land) + my.arrive - my.tick;
    // The place stays: the piece grows out of its anchor (pieceMiddle in piece.slang).
    if (left > 0) to.size[uint(my.axis)] *= wayGone(left, my.flight, my.power);
    return to;
}
