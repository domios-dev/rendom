// Aliases, not #defines: with #defines Slang reports some mistakes at the #define line.
typealias vec2 = float2;
typealias vec3 = float3;
typealias vec4 = float4;
typealias uvec2 = uint2;
typealias ivec3 = int3;
#define mix lerp
#include "params.inc"
[[vk::push_constant]] ConstantBuffer<Params> P;
