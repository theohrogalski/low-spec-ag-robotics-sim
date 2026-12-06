// Robot / infrastructure primitives (box, cylinder, sphere) from URDF
// visuals: per-instance model matrix, colour and material.
#ifdef VERTEX_SHADER
in vec3 in_pos;
in vec3 in_normal;
in vec4 in_m0;
in vec4 in_m1;
in vec4 in_m2;
in vec4 in_m3;
in vec4 in_color;
in vec4 in_mat;    // spec, shininess, emissive, alpha-unused
out vec3 v_wp;
out vec3 v_n;
out vec4 v_color;
out vec4 v_mat;
out vec3 v_lp;
void main() {
    mat4 M = mat4(in_m0, in_m1, in_m2, in_m3);
    vec4 wp = M * vec4(in_pos, 1.0);
    v_wp = wp.xyz;
    mat3 R = mat3(M);
    vec3 s2 = vec3(dot(R[0], R[0]), dot(R[1], R[1]), dot(R[2], R[2]));
    v_n = normalize(R * (in_normal / max(s2, vec3(1e-8))));
    v_color = in_color;
    v_mat = in_mat;
    v_lp = in_pos;
    gl_Position = u_viewproj * wp;
}
#endif
#ifdef FRAGMENT_SHADER
in vec3 v_wp;
in vec3 v_n;
in vec4 v_color;
in vec4 v_mat;
in vec3 v_lp;
#ifdef DEPTH_PASS
void main() {}
#else
out vec4 f_color;
void main() {
    vec3 n = normalize(v_n);
    if (!gl_FrontFacing) n = -n;
    vec3 v = normalize(u_cam_pos - v_wp);
    vec3 alb = srgb2lin(v_color.rgb);
    // subtle edge darkening on boxes for a "product render" look
    vec3 a = abs(v_lp) * 2.0;
    float e = max(max(min(a.x, a.y), min(a.y, a.z)), min(a.x, a.z));
    alb *= mix(1.0, 0.82, smoothstep(0.86, 0.995, e) * step(v_mat.w, 0.5));
    float sh = shadow_at(v_wp, n);
    float ao = 0.75 + 0.25 * n.z;
    vec3 col = shade(alb, n, v, sh, ao, v_mat.x, v_mat.y, 0.1);
    col += alb * v_mat.z * 3.0;
    float fres = pow(1.0 - max(dot(n, v), 0.0), 5.0);
    col += fres * 0.15 * hemi(reflect(-v, n)) * (v_mat.x + 0.2);
    f_color = vec4(finalize(col, v_wp), v_color.a);
}
#endif
#endif
