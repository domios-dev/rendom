static const uint FOLIAGE_COVERAGE_FLAG = 16u;

struct FoliageCam
{
    float3 eye;
    float z_near;
    float3 right;
    float inv_half_x;
    float3 forward;
    float inv_half_y;
    float3 up;
    float shift_x;
    float shift_y;
    float pixel_per_m; // Camera::pixel_size(1.0, height)
    uint width;
    uint height;
    float4 planes[6];  // 6 world-space inward frustum planes (n.xyz, d: dot(n, p) + d >= -r)
};

// Compare in view-axis metres, using the same primary hit for every sample of a pixel.
float foliageSceneDepth(FoliageCam cam, float3 place, float distance)
{
    return distance >= 0.0 ? dot(place - cam.eye, cam.forward) : 1e30;
}

float foliageViewDepth(float reversed_z, float near)
{
    return reversed_z > 1e-7 ? (near / reversed_z) : 1e30;
}
