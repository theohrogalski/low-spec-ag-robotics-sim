// Foliage clusters. Two modes sharing the same instance data (centre, radius,
// density, seed) and the same leafy shading:
//   default   instanced low-poly icosphere, vertex-noise wobble, wind sway +
//             leaf flutter (near LOD band)
//   IMPOSTOR  2-triangle camera-facing sphere impostor with per-pixel lumpy
//             silhouette, perturbed normals and exact sphere depth
//             (gl_FragDepth) so clusters intersect correctly (mid/far bands;
//             ~100x fewer vertices — vertex work is single-threaded in llvmpipe)
// Semi-transparent canopy look = dithered cutout of leaf gaps near the rim.
#ifdef VERTEX_SHADER
#ifdef IMPOSTOR
in vec2 in_corner;
#else
in vec3 in_pos;          // unit sphere vertex
#endif
in vec4 in_sphere;       // centre xyz, radius
in vec2 in_info;         // density 0..1, seed
out vec3 v_wp;
out vec3 v_n;
out vec3 v_col;
out float v_ao;
out vec3 v_c;            // impostor: corner xy, radius
out vec3 v_center;
out float v_seed;
void main() {
    float seed = in_info.y;
    float r = in_sphere.w;
    vec3 c = in_sphere.xyz;
    c += wind_offset(c, c.z - u_ground_z);
    float hs = hash12(vec2(seed, 3.1));
    vec3 dark = srgb2lin(vec3(0.13, 0.27, 0.08));
    vec3 lite = srgb2lin(vec3(0.30, 0.47, 0.13));
    vec3 yel  = srgb2lin(vec3(0.45, 0.52, 0.16));
    v_col = mix(mix(dark, lite, hs), yel, smoothstep(0.85, 1.0, hs) * 0.5);
    v_col *= 1.1 - 0.3 * in_info.x;
    v_seed = seed;
    v_center = c;
#ifdef IMPOSTOR
    vec3 tocam = normalize(u_cam_pos - c);
    float rr = r * 1.12;
    vec3 wp = c + (u_cam_right * in_corner.x + u_cam_up * in_corner.y) * rr;
#ifdef IMPOSTOR_FLAT
    // far band: no gl_FragDepth (keeps llvmpipe's early depth test); the card sits
    // half a radius in front of the centre so clusters still overlap plausibly
    wp += tocam * r * 0.5;
#endif
    v_c = vec3(in_corner * 1.12, r);
    v_wp = wp;
    v_n = tocam;
    v_ao = 1.0;
#else
    vec3 n0 = in_pos;
    float w = snoise3(n0 * 2.6 + seed * 13.7);
    vec3 local = n0 * (0.86 + 0.34 * w);
    local.z *= 0.88;
    vec3 wp = c + local * r;
    wp += n0 * (sin(u_time * 5.3 + seed * 31.0 + dot(wp, vec3(2.1, 1.7, 2.9))) * 0.02 * r);
    v_wp = wp;
    v_n = normalize(n0 + (vec3(w, 1.0 - w, 0.5) - 0.5) * 0.5);
    v_ao = 0.45 + 0.55 * clamp(n0.z * 0.5 + 0.55, 0.0, 1.0);
    v_c = vec3(0.0);
#endif
    gl_Position = u_viewproj * vec4(wp, 1.0);
}
#endif
#ifdef FRAGMENT_SHADER
in vec3 v_wp;
in vec3 v_n;
in vec3 v_col;
in float v_ao;
in vec3 v_c;
in vec3 v_center;
in float v_seed;
#ifndef DEPTH_PASS
out vec4 f_color;
#endif
void main() {
    vec3 n, wp;
    float ao = v_ao;
#ifdef IMPOSTOR
    vec2 c = v_c.xy;
    float d2 = dot(c, c);
    // lumpy silhouette: radius threshold varies around the rim
    float ang = atan(c.y, c.x);
    float lump = 0.84 + 0.16 * vnoise2(vec2(ang * 2.2 + v_seed, v_seed * 0.37));
    if (d2 > lump * lump) discard;
    float dn = sqrt(d2) / lump;
    float nz = sqrt(max(1.0 - dn * dn, 0.0));
    vec3 tocam = normalize(u_cam_pos - v_center);
    n = normalize(u_cam_right * c.x / lump + u_cam_up * c.y / lump + tocam * nz);
    wp = v_center + n * v_c.z * lump;
#ifndef IMPOSTOR_FLAT
    vec4 clip = u_viewproj * vec4(wp, 1.0);
    gl_FragDepth = clip.z / clip.w * 0.5 + 0.5;
#endif
    ao = 0.45 + 0.55 * clamp(n.z * 0.5 + 0.55, 0.0, 1.0);
#else
    n = normalize(v_n);
    wp = v_wp;
#endif
#ifdef DEPTH_PASS
    if (vnoise3(wp * 6.0) < 0.2) discard;
#else
    vec3 v = normalize(u_cam_pos - wp);
    float facing = abs(dot(n, v));
#ifdef LEAF_DETAIL
    float leaf = vnoise3(wp * 7.0) * 0.6 + vnoise3(wp * 19.0) * 0.4;
    // individual leaves: ~3 cm white-noise speckle (noise texture alpha); mipmapping fades it
    // to 0.5 with distance, so it only adds detail where leaves are resolvable
    vec2 lp = (wp.xy + wp.z * vec2(0.71, 1.37)) * 0.13;
    float sp = texture(u_noise, lp).a;
    float sp2 = texture(u_noise, lp * 2.7 + 0.31).a;
#else
    float leaf = vnoise3(wp * 8.0);
    float sp = 0.5, sp2 = 0.5;
#endif
    // leaf gaps: dithered cutout near grazing angles (semi-transparent rim) + small holes
    float edge = 1.0 - smoothstep(0.0, 0.55, facing);
    if (leaf + 0.25 * ign(gl_FragCoord.xy) + (sp - 0.5) * 0.5 < edge * 0.95) discard;
    n = normalize(n + vec3(leaf - 0.45, sp - 0.5, sp2 - 0.5) * 0.9);
    vec3 alb = v_col * (0.5 + 0.6 * leaf + 0.45 * (sp * 0.6 + sp2 * 0.4));
    // darker deep inside the cluster / under the canopy
    ao *= 0.6 + 0.4 * smoothstep(0.15, 0.7, leaf);
    float sh = shadow_at(wp, n);
    vec3 col = shade(alb, n, v, sh, ao, 0.05, 16.0, 0.45);
    float back = max(dot(-v, u_sun_dir), 0.0);
    back = back * back * back;
    col += alb * u_sun_col * back * 0.8 * vec3(1.0, 1.15, 0.55) * (0.4 + 0.6 * sh);
    f_color = vec4(finalize(col, wp), 1.0);
#endif
}
#endif
