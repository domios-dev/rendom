// Every random number of a film. The same functions as in src/random.rs, with the same source
// note: MurmurHash3 finalizer, aappleby/smhasher, src/MurmurHash3.cpp,
// commit 92cf3702fcfaadc84eb7bef59825a23e0cd84f56, public domain.
module random;

public static const uint RANDOM_PIXEL = 0;   // two numbers: place inside the pixel
public static const uint RANDOM_LENS = 2;    // two numbers: place on the lens
public static const uint RANDOM_LOOK = 4;    // from here on the look crate shares them out

uint mixWord(uint h, uint word)
{
    h = (h + 0x9e3779b9u) ^ word;
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    return h ^ (h >> 16);
}

// filmSeed: low word, high word.
public uint randomOfSample(uint2 filmSeed, uint frame, uint2 pixel, uint sample, uint dimension)
{
    uint h = mixWord(mixWord(0, filmSeed.x), filmSeed.y);
    h = mixWord(mixWord(mixWord(h, frame), pixel.x), pixel.y);
    return mixWord(mixWord(h, sample), dimension);
}

// The same in every frame, pixel and sample.
public uint randomOfElement(uint seed, uint dimension)
{
    return mixWord(mixWord(0, seed), dimension);
}

// From 0 up to, not including, 1.
public float randomUnit(uint random)
{
    return float(random >> 8) / 16777216.0;
}
