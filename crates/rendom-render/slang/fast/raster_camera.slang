struct RasterCam
{
    float3 eye;     float z_near;
    float3 right;   float inv_half_x;
    float3 forward; float inv_half_y;
    float3 up;      float shift_x;
    float shift_y;  uint _pad0; uint _pad1; uint _pad2;
};
ConstantBuffer<RasterCam> cam;
