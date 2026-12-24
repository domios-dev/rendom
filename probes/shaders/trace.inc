// The camera pass. Needs from the language side:
//   P (parameters), box(i), addPixel(i, v)
//   bool boxesHit(o, d, t0, inout t, out id)  nearest solid piece before t
//   bool anyHit(o, d, t0, t1)                 is a piece in the way
//   with FIELD_AS both also know the rock: id == ROCK_ID
#define ROCK_ID 0xFFFFFFu
#define NONE 0xFFFFFEu
#define WATER 0xFFFFFDu

uint nearest(vec3 o, vec3 d, float t0, inout float t) {
  uint id = NONE;
  uint found;
  if (boxesHit(o, d, t0, t, found)) id = found;
#ifndef FIELD_AS
  float r = march(o, d, t0, t);
  if (r > 0.0) { t = r; id = ROCK_ID; }
#endif
  return id;
}
bool shadowed(vec3 o, vec3 d) {
  if (anyHit(o, d, 0.01, 60.0)) return true;
#ifndef FIELD_AS
  return march(o, d, 0.03, 60.0) > 0.0;
#else
  return false;
#endif
}
void surface(uint id, vec3 p, float t, out vec3 n, out vec3 albedo) {
#ifdef DUST_AS
  if ((id & DUST_BIT) != 0u && id != NONE) { n = vec3(0.0, 1.0, 0.0); albedo = vec3(0.0, 0.0, 0.0); return; }
#endif
  if (id == ROCK_ID) {
    n = rockNormal(p, 0.002 + 0.0006 * t);
    albedo = mix(vec3(0.10, 0.095, 0.09), vec3(0.22, 0.20, 0.18), vnoise(p * 3.0)) * (0.55 + 0.45 * clamp(n.y, 0.0, 1.0));
  } else {
    Box b = box(id);
    vec3 l = qrot(qconj(b.q), p - b.pos.xyz) / b.half_.xyz, a = abs(l);
    vec3 m = a.x > a.y && a.x > a.z ? vec3(sign(l.x), 0.0, 0.0) : a.y > a.z ? vec3(0.0, sign(l.y), 0.0) : vec3(0.0, 0.0, sign(l.z));
    n = qrot(b.q, m);
    albedo = mix(vec3(0.30, 0.25, 0.20), vec3(0.62, 0.55, 0.46), b.pos.w);
  }
}
vec3 lit(vec3 n, vec3 albedo, float sun) {
  return albedo * (vec3(0.055, 0.075, 0.12) * (0.6 + 0.4 * n.y) + vec3(2.6, 2.0, 1.35) * max(dot(n, SUN), 0.0) * sun);
}
vec3 fog(vec3 c, float t) { return mix(FOG, c, exp(-0.008 * t)); }

void pixel(uvec2 at) {
  uint s = pcg(at.x + pcg(at.y + pcg(P.sample_ + pcg(P.seed))));
  vec2 uv = (vec2(at) + vec2(rnd(s), rnd(s))) / vec2(P.w, P.h) * 2.0 - 1.0;
  vec3 o = vec3(9.0 + 0.8 * P.time, 8.5, 40.0), fwd = normalize(vec3(0.0, 6.2, 0.0) - o);
  vec3 right = normalize(cross(fwd, vec3(0.0, 1.0, 0.0))), up = cross(right, fwd);
  vec3 d = normalize(fwd + 0.40 * (uv.x * right * float(P.w) / float(P.h) - uv.y * up));

  float t = 200.0;
  uint id = nearest(o, d, 0.01, t);
  float tw = -o.y / d.y;
  if (tw > 0.0 && tw < t) { t = tw; id = WATER; }
  vec3 c;
  if (id == NONE) c = sky(d);
  else {
    vec3 p = o + d * t;
    if (id == WATER) {
      vec3 n = normalize(vec3(0.05 * (vnoise(vec3(p.xz * vec2(0.7, 2.2), P.time)) - 0.5), 1.0, 0.05 * (vnoise(vec3(p.zx * vec2(2.3, 0.8), P.time + 9.0)) - 0.5)));
      float sun = shadowed(p, SUN) ? 0.0 : 1.0;
      vec3 r = reflect(d, n);
      float tr = 120.0;
      uint hit = nearest(p, r, 0.02, tr);
      vec3 rc = sky(r);
      if (hit != NONE) {
        vec3 rn, ra; vec3 rp = p + r * tr;
        surface(hit, rp, t + tr, rn, ra);
        rc = fog(lit(rn, ra, 0.6), tr);
#ifdef DUST_AS
        if ((hit & DUST_BIT) != 0u) rc = fog(dustColor(hit & ~DUST_BIT), tr);
#endif
      }
      float fr = 0.03 + 0.97 * pow(1.0 - max(dot(-d, n), 0.0), 5.0);
      c = vec3(0.002, 0.004, 0.006) + 0.03 * vec3(0.10, 0.12, 0.13) * sun + rc * max(fr, 0.25);
    } else {
      vec3 n, albedo;
      surface(id, p, t, n, albedo);
      float sun = shadowed(p + n * 0.006, SUN) ? 0.0 : 1.0;
      c = lit(n, albedo, sun);
#ifdef DUST_AS
      if ((id & DUST_BIT) != 0u) c = dustColor(id & ~DUST_BIT);
#endif
    }
    c = fog(c, t);
  }
#ifdef DEPTH
  depth[at.y * P.w + at.x] = id == NONE ? 1e9 : t;
#endif
  addPixel(at.y * P.w + at.x, vec4(c, id == ROCK_ID ? 1.0 : id == WATER ? 2.0 : id == NONE ? 0.0 : 3.0));
}
