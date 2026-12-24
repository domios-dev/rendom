void dustPass(uint i) {
#if DUST_PASS == 1                                        // one shadow ray per grain and frame
  if (i >= P.boxes) return;
  dustLight[i] = shadowed(dustAt(i, P.time).xyz, SUN) ? 0.0 : 1.0;
#elif DUST_PASS == 2                                      // splat against the depth of this time sample
  if (i >= P.boxes) return;
  vec4 g = dustAt(i, P.time);
  vec3 o = vec3(9.0 + 0.8 * P.time, 8.5, 40.0), fwd = normalize(vec3(0.0, 6.2, 0.0) - o);
  vec3 right = normalize(cross(fwd, vec3(0.0, 1.0, 0.0))), up = cross(right, fwd), r = g.xyz - o;
  float z = dot(r, fwd), dist = length(r);
  if (z < 0.1) return;
  vec2 at = vec2(dot(r, right) * float(P.h) / float(P.w), -dot(r, up)) / (0.40 * z);
  at = (at * 0.5 + 0.5) * vec2(P.w, P.h) - 0.5;
  float px = 0.80 * z / float(P.h);
  vec3 c = dustColor(i) * exp(-0.008 * dist) * (3.14159265 * g.w * g.w / (px * px));
  int3 q = int3(int(floor(at.x)), int(floor(at.y)), 0);
  vec2 f = at - floor(at);
  for (int k = 0; k < 4; k++) {                           // shared out to four pixels: no flicker when a grain crosses an edge
    int x = q.x + (k & 1), y = q.y + (k >> 1);
    if (x < 0 || y < 0 || x >= int(P.w) || y >= int(P.h)) continue;
    uint pix = uint(y) * P.w + uint(x);
    if (depth[pix] < dist) continue;
    float w = ((k & 1) != 0 ? f.x : 1.0 - f.x) * ((k >> 1) != 0 ? f.y : 1.0 - f.y);
    uint3 v = uint3(c * w * 65536.0 + 0.5);
    InterlockedAdd(fixedSum[pix * 3], v.x); InterlockedAdd(fixedSum[pix * 3 + 1], v.y); InterlockedAdd(fixedSum[pix * 3 + 2], v.z);
  }
#elif DUST_PASS == 3                                      // add the splats to the picture
  if (i >= P.w * P.h) return;
  accum[i].xyz += vec3(fixedSum[i * 3], fixedSum[i * 3 + 1], fixedSum[i * 3 + 2]) / 65536.0;
#else                                                     // boxes around the grains for the ray structure
  if (i >= P.boxes) return;
  vec4 g = dustAt(i, P.time);
  dustBoxes[i * 6] = g.x - g.w; dustBoxes[i * 6 + 1] = g.y - g.w; dustBoxes[i * 6 + 2] = g.z - g.w;
  dustBoxes[i * 6 + 3] = g.x + g.w; dustBoxes[i * 6 + 4] = g.y + g.w; dustBoxes[i * 6 + 5] = g.z + g.w;
#endif
}
