// Fruit: instanced camera-facing sphere impostors (2 triangles each) with
// per-pixel sphere normals. Colour from ripeness (green->yellow->red), state
// aware: held = glowing highlight, damaged = brown, dropped = dirty.
#ifdef VERTEX_SHADER
uniform float u_px_size;   // world size of one pixel at distance 1
in vec2 in_corner;
in vec4 in_pr;     // pos, radius
in vec4 in_info;   // ripeness, state, bruise, seed
out vec2 v_c;
out vec3 v_center;
out vec4 v_info;
out float v_r;
void main() {
    float state = in_info.y;
    float r = in_pr.w * ((state > 0.5 && state < 2.5) ? 1.35 : 1.0);
    vec3 c = in_pr.xyz;
    if (state < 0.5) c += wind_offset(c, c.z - u_ground_z);
    vec3 tocam = normalize(u_cam_pos - c);
    r = max(r, length(u_cam_pos - c) * u_px_size * 1.1);   // never smaller than ~1 px
    vec3 wp = c + (u_cam_right * in_corner.x + u_cam_up * in_corner.y) * r * 1.08 + tocam * r * 0.7;
    v_c = in_corner * 1.08;
    v_center = c;
    v_info = in_info;
    v_r = r;
    gl_Position = u_viewproj * vec4(wp, 1.0);
}
#endif
#ifdef FRAGMENT_SHADER
in vec2 v_c;
in vec3 v_center;
in vec4 v_info;
in float v_r;
#ifdef DEPTH_PASS
void main() { if (dot(v_c, v_c) > 1.0) discard; }
#else
out vec4 f_color;
void main() {
    float d2 = dot(v_c, v_c);
    if (d2 > 1.0) discard;
    vec3 tocam = normalize(u_cam_pos - v_center);
    vec3 n = normalize(u_cam_right * v_c.x + u_cam_up * v_c.y + tocam * sqrt(1.0 - d2));
    vec3 wp = v_center + n * v_r;
    float rip = v_info.x;
    float state = v_info.y;
    float seed = v_info.w;
    vec3 g = srgb2lin(vec3(0.42, 0.62, 0.12));
    vec3 y = srgb2lin(vec3(0.93, 0.76, 0.18));
    vec3 r = srgb2lin(vec3(0.78, 0.07, 0.05));
    vec3 alb = rip < 0.5 ? mix(g, y, rip * 2.0) : mix(y, r, (rip - 0.5) * 2.0);
    // streaky blush typical of apples
    float streak = vnoise2(vec2(atan(n.y, n.x) * 6.0 + seed * 10.0, n.z * 3.0));
    alb = mix(alb, alb * vec3(0.75, 0.55, 0.5), streak * 0.35 * rip);
    // bruise spots
    float br = v_info.z;
    vec3 brown = srgb2lin(vec3(0.33, 0.20, 0.09));
    float spots = smoothstep(0.6, 0.75, vnoise2(n.xy * 4.0 + seed * 3.0)) * clamp(br * 2.0, 0.0, 1.0);
    alb = mix(alb, brown, spots);
    if (state > 4.5) alb = mix(alb, brown, 0.8);            // DAMAGED
    else if (state > 3.5) alb *= 0.7;                        // DROPPED (dirty)
    vec3 v = tocam;
    float sh = shadow_at(wp, n);
    vec3 col = shade(alb, n, v, sh, 0.65 + 0.35 * n.z, 0.55, 48.0, 0.1);
    if (state > 0.5 && state < 2.5) {                        // held: highlight
        float rim = pow(1.0 - max(dot(n, v), 0.0), 2.0);
        col += vec3(1.0, 0.75, 0.25) * (0.6 + 2.5 * rim) * (0.8 + 0.2 * sin(u_time * 8.0));
    }
    f_color = vec4(finalize(col, wp), 1.0);
}
#endif
#endif
