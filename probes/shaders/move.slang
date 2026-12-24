#include "dialect_slang.inc"
#include "scene.inc"
[[vk::binding(0, 0)]] RWStructuredBuffer<Box> boxes;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> geom;     // instances, vertices or aabbs

void put(uint at, vec3 v) { geom[at] = asuint(v.x); geom[at + 1] = asuint(v.y); geom[at + 2] = asuint(v.z); }

[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  uint k = id.x, i = k + P.x0;                             // x0: first piece
  if (i >= P.boxes) return;
  Box b = pose(i, P.time);
  boxes[i] = b;
  vec3 x = qrot(b.q, vec3(b.half_.x, 0, 0)), y = qrot(b.q, vec3(0, b.half_.y, 0)), z = qrot(b.q, vec3(0, 0, b.half_.z)), c = b.pos.xyz;
#if defined(BOX_INST)
  uint at = k * 16;
  for (uint r = 0; r < 3; r++) {
    geom[at + r * 4] = asuint(x[r]); geom[at + r * 4 + 1] = asuint(y[r]); geom[at + r * 4 + 2] = asuint(z[r]); geom[at + r * 4 + 3] = asuint(c[r]);
  }
  geom[at + 12] = i | 0xFF000000u;
  geom[at + 13] = 0x04000000u;                           // force opaque
  geom[at + 14] = P.blasLo; geom[at + 15] = P.blasHi;
#elif defined(BOX_MESH)
  for (uint v = 0; v < 8; v++)
    put(k * 24 + v * 3, c + x * ((v & 1) != 0 ? 1.0 : -1.0) + y * ((v & 2) != 0 ? 1.0 : -1.0) + z * ((v & 4) != 0 ? 1.0 : -1.0));
#else
  vec3 e = abs(x) + abs(y) + abs(z);
  put(k * 6, c - e); put(k * 6 + 3, c + e);
#endif
}
