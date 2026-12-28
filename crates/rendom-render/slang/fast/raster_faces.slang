static const uint BOX_CORNERS[36] = {
    0, 2, 6, 0, 6, 4,
    1, 5, 7, 1, 7, 3,
    0, 4, 5, 0, 5, 1,
    2, 3, 7, 2, 7, 6,
    0, 1, 3, 0, 3, 2,
    4, 6, 7, 4, 7, 5
};

static const float2 QUAD_UV[6] = {
    float2(-0.5, -0.5), float2( 0.5, -0.5), float2( 0.5,  0.5),
    float2(-0.5, -0.5), float2( 0.5,  0.5), float2(-0.5,  0.5)
};
