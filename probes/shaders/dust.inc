// Two million grains, a pure function of film time.
vec4 dustAt(uint i, float t) {                            // w: radius, mostly smaller than a pixel
  uint s = pcg(i * 3u + 77777u);
  float a = rnd(s), b = rnd(s), c = rnd(s), e = rnd(s), f = rnd(s);
  vec3 p = vec3(26.0 * fract(a + 0.031 * t * (0.5 + f)) - 13.0, 0.1 + 18.5 * b, 25.0 * c - 12.0);
  p += 0.35 * vec3(sin(1.3 * t + 6.28 * e), sin(1.7 * t + 6.28 * f), sin(1.1 * t + 6.28 * a));
  return vec4(p.x, max(p.y, 0.02), p.z, 0.003 + 0.006 * e * e);
}
vec3 dustColor(uint i) { return vec3(0.05, 0.07, 0.11) + vec3(2.6, 2.0, 1.35) * 0.6 * dustLight[i]; }
float dustHit(uint i, vec3 o, vec3 d) {
  vec4 g = dustAt(i, P.time); vec3 m = o - g.xyz;
  float b = dot(m, d); vec3 q = m - b * d;                // the closest point, not the root: exact enough far away
  return dot(q, q) < g.w * g.w ? -b : -1.0;
}
