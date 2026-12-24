#include "dialect_slang.inc"
#include "scene.inc"
[[vk::binding(0, 0)]] RaytracingAccelerationStructure scene;
[[vk::binding(1, 0)]] StructuredBuffer<Box> boxes;
[[vk::binding(2, 0)]] RWStructuredBuffer<vec4> accum;
Box box(uint i) { return boxes[i]; }
void addPixel(uint i, vec4 v) { accum[i] += v; }                 // cleared at the start of a frame
#define ROCK_INSTANCE 0xFFFFFFu
#ifdef CROWD                                              // question 9
#define LANDED_INSTANCE 0xFFFFFEu
#define DUST_INSTANCE 0xFFFFFDu
#define DUST_BIT 0x80000000u
[[vk::binding(3, 0)]] RWStructuredBuffer<float> dustLight;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> depth;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> fixedSum;   // three whole numbers per pixel: a sum that no order can change
[[vk::binding(6, 0)]] RWStructuredBuffer<float> dustBoxes;
[[vk::binding(7, 0)]] RaytracingAccelerationStructure landed;
#include "dust.inc"
#endif

#if defined(BOX_AABB)
// Exact turned box against the ray, for procedural pieces.
bool boxAt(uint i, vec3 o, vec3 d, float t0, float t1, out float t) {
  Box b = boxes[i]; vec4 q = qconj(b.q);
  vec3 lo = qrot(q, o - b.pos.xyz), ld = qrot(q, d);
  float a = -1e9, z = 1e9;
  bool hit = slab(lo, 1.0 / ld, -b.half_.xyz, b.half_.xyz, a, z);
  t = a;
  return hit && a > t0 && a < t1;
}
#endif

#ifdef PIPELINE
struct Hit { float t; uint id; };
bool boxesHit(vec3 o, vec3 d, float t0, inout float t, out uint id) {
  RayDesc r = { o, t0, d, t };
  Hit h = { -1.0, 0 };
#ifdef REORDER
  HitObject ho = HitObject::TraceRay(scene, RAY_FLAG_FORCE_OPAQUE, 255, 0, 0, 0, r, h);
  ReorderThread(ho);
  HitObject::Invoke(scene, ho, h);
#else
  TraceRay(scene, RAY_FLAG_FORCE_OPAQUE, 255, 0, 0, 0, r, h);
#endif
  id = h.id;
  if (h.t < 0.0) return false;
  t = h.t;
  return true;
}
bool anyHit(vec3 o, vec3 d, float t0, float t1) {
  RayDesc r = { o, t0, d, t1 };
  Hit h = { 1.0, 0 };
  TraceRay(scene, RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_CLOSEST_HIT_SHADER, 255, 0, 0, 0, r, h);
  return h.t > 0.0;                                       // the miss shader writes -1
}
[shader("closesthit")] void hitMain(inout Hit h, BuiltInTriangleIntersectionAttributes a) {
  h.t = RayTCurrent();
#ifdef BOX_INST
  h.id = InstanceID();
#else
  h.id = PrimitiveIndex() / 12;
#endif
}
[shader("miss")] void missMain(inout Hit h) { h.t = -1.0; }
#else

#if defined(BOX_AABB) || defined(FIELD_AS) || defined(DUST_AS)
#define PROCEDURAL 1
#endif
#ifdef WGSL
// Slang cannot write ray queries to WGSL (error E36107). src/wg.rs replaces the body of this function in the text.
[noinline] vec4 rayQueryWgsl(vec3 o, float t0, vec3 d, float t, uint flags) { return accum[flags] * vec4(o, t0) + vec4(d, t); }
bool query(vec3 o, vec3 d, float t0, inout float t, out uint id, uint flags) {
  vec4 r = rayQueryWgsl(o, t0, d, t, flags);
  id = uint(r.y);
  if (r.z == 0.0) return false;
  t = r.x;
  return true;
}
#else
bool query(vec3 o, vec3 d, float t0, inout float t, out uint id, uint flags, uint mask = 255) {
  RayDesc r = { o, t0, d, t };
  id = 0;
#ifdef PROCEDURAL
  RayQuery<RAY_FLAG_NONE> q;
#else
  RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
#endif
  q.TraceRayInline(scene, flags, mask, r);
#ifdef PROCEDURAL
  while (q.Proceed()) {
    if (q.CandidateType() != CANDIDATE_PROCEDURAL_PRIMITIVE) continue;
#ifdef FIELD_AS
    if (q.CandidateInstanceID() == ROCK_INSTANCE) {
      float m = march(o, d, t0, q.CommittedStatus() == COMMITTED_NOTHING ? t : q.CommittedRayT());
      if (m > 0.0) q.CommitProceduralPrimitiveHit(m);
      continue;
    }
#endif
#ifdef DUST_AS
    if (q.CandidateInstanceID() == DUST_INSTANCE) {
      float dt = dustHit(q.CandidatePrimitiveIndex(), o, d);
      if (dt > t0 && dt < (q.CommittedStatus() == COMMITTED_NOTHING ? t : q.CommittedRayT())) q.CommitProceduralPrimitiveHit(dt);
      continue;
    }
#endif
#ifdef BOX_AABB
    float bt;
    if (boxAt(q.CandidatePrimitiveIndex(), o, d, t0, q.CommittedStatus() == COMMITTED_NOTHING ? t : q.CommittedRayT(), bt)) q.CommitProceduralPrimitiveHit(bt);
#endif
  }
#else
  q.Proceed();
#endif
  if (q.CommittedStatus() == COMMITTED_NOTHING) return false;
  t = q.CommittedRayT();
#ifdef BOX_INST
  id = q.CommittedInstanceID();
#ifdef CROWD
  if (id == LANDED_INSTANCE) id = q.CommittedPrimitiveIndex() / 12;
#ifdef DUST_AS
  if (id == DUST_INSTANCE) id = q.CommittedPrimitiveIndex() | DUST_BIT;
#endif
#endif
#else
  id = q.CommittedInstanceID() == ROCK_INSTANCE ? ROCK_INSTANCE : q.CommittedPrimitiveIndex()
#ifdef BOX_MESH
    / 12
#endif
  ;
#endif
  return true;
}
#endif
#ifdef LANDED_TWO
// The pieces that have landed live in a second top level structure: one more query per ray.
bool still_(vec3 o, vec3 d, float t0, inout float t, out uint id, uint flags) {
  RayDesc r = { o, t0, d, t };
  RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
  id = 0;
  q.TraceRayInline(landed, flags, 255, r); q.Proceed();
  if (q.CommittedStatus() == COMMITTED_NOTHING) return false;
  t = q.CommittedRayT(); id = q.CommittedInstanceID();
  return true;
}
bool boxesHit(vec3 o, vec3 d, float t0, inout float t, out uint id) {
  uint a, b; bool x = still_(o, d, t0, t, a, RAY_FLAG_NONE), y = query(o, d, t0, t, b, RAY_FLAG_NONE);
  id = y ? b : a;
  return x || y;
}
bool anyHit(vec3 o, vec3 d, float t0, float t1) {
  uint id;
  return still_(o, d, t0, t1, id, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH) || query(o, d, t0, t1, id, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 1);
}
#elif defined(CROWD)
bool boxesHit(vec3 o, vec3 d, float t0, inout float t, out uint id) { return query(o, d, t0, t, id, RAY_FLAG_NONE); }
bool anyHit(vec3 o, vec3 d, float t0, float t1) { uint id; return query(o, d, t0, t1, id, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 1); }
#else
bool boxesHit(vec3 o, vec3 d, float t0, inout float t, out uint id) { return query(o, d, t0, t, id, RAY_FLAG_NONE); }
bool anyHit(vec3 o, vec3 d, float t0, float t1) { uint id; return query(o, d, t0, t1, id, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH); }
#endif
#endif

#include "trace.inc"
#ifdef DUST_PASS
#include "dust_passes.inc"
#endif

#ifdef PIPELINE
[shader("raygeneration")] void main() {
  uvec2 at = DispatchRaysIndex().xy + uvec2(P.x0, P.y0);
  pixel(at);
}
#elif defined(DUST_PASS)
[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { dustPass(id.x + id.y * 4194240u); }
#else
[shader("compute")] [numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  uvec2 at = id.xy + uvec2(P.x0, P.y0);
  if (at.x < P.x1 && at.y < P.y1) pixel(at);
}
#endif
