// The common test scene, in a dialect both Slang and GLSL accept (see dialect_*.inc).
// Boxes: castle stones that fly in and stop dead. Field: raymarched rock. Water: plane y = 0.

struct Box { vec4 pos; vec4 q; vec4 half_; };            // pos.w: shade, xyz of half_: half size

uint pcg(uint v) {
  uint s = v * 747796405u + 2891336453u;
  uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
float rnd(inout uint s) { s = pcg(s); return float(s >> 8u) * (1.0 / 16777216.0); }
vec3 qrot(vec4 q, vec3 v) { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
vec4 qconj(vec4 q) { return vec4(-q.xyz, q.w); }
vec4 qmul(vec4 a, vec4 b) {
  return vec4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

// Where stone i is at film time t. 3000 stones make one tower: 100 courses of 30.
Box pose(uint i, float t) {
  uint tower = i / 3000u, k = i % 3000u, course = k / 30u;
  uint s = pcg(i * 7u + 11u);
  float ta = float(tower) * 2.39996, tr = 1.75 * sqrt(float(tower) * 1.35);
  float R = 1.5 - 0.35 * float(tower % 3u) * 0.5;
  float a = (float(k % 30u) + 0.5 * float(course & 1u)) * 0.2094395;
  vec3 home = vec3(tr * cos(ta) + R * cos(a), 1.6 + 0.16 * float(course) - 0.09 * tr, 0.8 * tr * sin(ta) + R * sin(a));
  vec4 turn = vec4(0.0, sin(-0.5 * a), 0.0, cos(-0.5 * a));
  float arrive = 4.0 * float(course) * 0.01 + 0.7 * rnd(s);
  float u = clamp((t - arrive + 1.2) / 1.2, 0.0, 1.0);
  float left_ = 1.0 - u * u;                              // speeds up, stops dead
  float da = 6.2831853 * rnd(s), h = rnd(s), far_ = 5.0 + 9.0 * rnd(s);
  vec3 away = vec3(far_ * cos(da), 7.0 * h - 1.0 + 0.4 * sin(t * 1.7 + 6.0 * h), 0.9 * far_ * sin(da));
  vec3 axis = normalize(vec3(rnd(s) - 0.5, rnd(s) - 0.5, rnd(s) - 0.5) + 0.001);
  float spin = left_ * (3.0 + 5.0 * rnd(s)) + (left_ > 0.0 ? 0.6 * t : 0.0) * left_;
  Box b;
  b.pos = vec4(home + away * left_, rnd(s));
  b.q = qmul(vec4(axis * sin(0.5 * spin), cos(0.5 * spin)), turn);
  b.half_ = vec4(0.13 + 0.05 * rnd(s), 0.066 + 0.012 * rnd(s), 0.13 + 0.03 * rnd(s), 0.0);
  return b;
}

// ---------------------------------------------------------------- the raymarched rock
#define ROCK_LO vec3(-15.0, -8.0, -12.5)
#define ROCK_HI vec3(15.0, 5.2, 12.5)

float lattice(ivec3 p) {
  uint h = pcg(uint(p.x) + pcg(uint(p.y) + pcg(uint(p.z))));
  return float(h >> 8u) * (1.0 / 16777216.0);
}
float vnoise(vec3 p) {
  vec3 f0 = floor(p); ivec3 i = ivec3(f0); vec3 f = p - f0;
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(lattice(i), lattice(i + ivec3(1, 0, 0)), f.x),
                 mix(lattice(i + ivec3(0, 1, 0)), lattice(i + ivec3(1, 1, 0)), f.x), f.y),
             mix(mix(lattice(i + ivec3(0, 0, 1)), lattice(i + ivec3(1, 0, 1)), f.x),
                 mix(lattice(i + ivec3(0, 1, 1)), lattice(i + ivec3(1, 1, 1)), f.x), f.y), f.z);
}
float rock(vec3 p) {
  vec3 r = vec3(12.0, 4.0, 9.5), q = p - vec3(0.0, -1.2, 0.0);
  float k0 = length(q / r), k1 = length(q / (r * r));
  float d = k0 * (k0 - 1.0) / max(k1, 1e-4);
  if (d > 2.6) return d - 1.9;                            // far away: no noise
  float n = 0.0, a = 1.0; vec3 x = p * 0.42;
  for (int o = 0; o < 5; o++) {
    n += a * (1.0 - abs(2.0 * vnoise(x) - 1.0));
    a *= 0.5; x = x * 2.03 + vec3(17.1, 3.7, 9.2);
  }
  return (d - 1.0 * (n - 0.75)) * 0.55;
}
vec3 rockNormal(vec3 p, float e) {
  vec2 k = vec2(1.0, -1.0);
  return normalize(k.xyy * rock(p + k.xyy * e) + k.yyx * rock(p + k.yyx * e)
                 + k.yxy * rock(p + k.yxy * e) + k.xxx * rock(p + k.xxx * e));
}
bool slab(vec3 o, vec3 inv, vec3 lo, vec3 hi, inout float t0, inout float t1) {
  vec3 a = (lo - o) * inv, b = (hi - o) * inv, n = min(a, b), f = max(a, b);
  t0 = max(t0, max(n.x, max(n.y, n.z))); t1 = min(t1, min(f.x, min(f.y, f.z)));
  return t0 < t1;
}
// Distance to the rock along the ray, or -1. Only looks inside t0..t1.
float march(vec3 o, vec3 d, float t0, float t1) {
  if (!slab(o, 1.0 / d, ROCK_LO, ROCK_HI, t0, t1)) return -1.0;
  float t = t0;
  for (int i = 0; i < 160; i++) {
    float s = rock(o + d * t);
    if (s < 0.0006 * t + 0.0002) return t;
    t += s;
    if (t > t1) return -1.0;
  }
  return -1.0;
}

// ---------------------------------------------------------------- light
#define SUN vec3(0.5570860, 0.5570860, 0.6158806)
#define FOG vec3(0.018, 0.024, 0.036)
vec3 sky(vec3 d) { return FOG + vec3(0.03, 0.045, 0.08) * pow(clamp(1.0 - abs(d.y), 0.0, 1.0), 3.0); }
