// Branches & trunks: instanced capsules (cylinder + hemispherical caps)
// oriented in the vertex shader; procedural bark fissures; wind sway.
#ifdef VERTEX_SHADER
in vec3 in_off;      // unit offset (radial or cap hemisphere)
in float in_t;       // 0 at p0, 1 at p1
in float in_u;       // around-angle / 2pi
in vec4 in_p0r;      // p0, radius
in vec4 in_p1s;      // p1, seed
out vec3 v_wp;
out vec3 v_n;
out vec2 v_uv;
out float v_r;
void main() {
    vec3 a = in_p1s.xyz - in_p0r.xyz;
    float L = max(length(a), 1e-5);
    vec3 z = a / L;
    vec3 ref = abs(z.z) < 0.95 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    vec3 x = normalize(cross(ref, z));
    vec3 y = cross(z, x);
    float r = in_p0r.w * (1.0 - 0.12 * in_t);
    vec3 base = mix(in_p0r.xyz, in_p1s.xyz, in_t);
    base += wind_offset(base, base.z - u_ground_z);
    vec3 dir = x * in_off.x + y * in_off.y + z * in_off.z;
    v_wp = base + dir * r;
    v_n = normalize(dir);
    v_uv = vec2(in_u + in_p1s.w, (in_t * L + in_off.z * r) / max(r * 6.2832, 0.02));
    v_r = in_p0r.w;
    gl_Position = u_viewproj * vec4(v_wp, 1.0);
}
#endif
#ifdef FRAGMENT_SHADER
in vec3 v_wp;
in vec3 v_n;
in vec2 v_uv;
in float v_r;
#ifdef DEPTH_PASS
void main() {}
#else
out vec4 f_color;
void main() {
    vec3 n = normalize(v_n);
    vec3 v = normalize(u_cam_pos - v_wp);
    float f = vnoise2(vec2(v_uv.x * 10.0, v_uv.y * 1.2));
    float f2 = vnoise2(vec2(v_uv.x * 31.0, v_uv.y * 4.0));
    vec3 bark = srgb2lin(vec3(0.36, 0.27, 0.20));
    vec3 grey = srgb2lin(vec3(0.42, 0.40, 0.36));
    vec3 young = srgb2lin(vec3(0.45, 0.38, 0.22));
    vec3 alb = mix(bark, grey, f2 * 0.6);
    alb = mix(alb, young, (1.0 - smoothstep(0.012, 0.04, v_r)));
    alb *= 0.55 + 0.6 * smoothstep(0.25, 0.65, f);
    float ao = 0.6 + 0.4 * clamp((v_wp.z - u_ground_z) * 0.8, 0.0, 1.0);
    float sh = shadow_at(v_wp, n);
    vec3 col = shade(alb, n, v, sh, ao, 0.04, 12.0, 0.15);
    f_color = vec4(finalize(col, v_wp), 1.0);
}
#endif
#endif
