// Ground decals: soft drop-shadow blobs (multiplicative) and pulsing
// selection halos (additive). Instanced quads on the ground plane.
#ifdef VERTEX_SHADER
in vec2 in_corner;
in vec4 in_blob;    // x, y, radius_x, radius_y
in vec4 in_style;   // strength, yaw, z, kind (0 shadow, 1 halo ring)
out vec2 v_c;
out vec4 v_style;
void main() {
    float cy = cos(in_style.y), sy = sin(in_style.y);
    vec2 l = in_corner * in_blob.zw;
    vec2 p = in_blob.xy + vec2(cy * l.x - sy * l.y, sy * l.x + cy * l.y);
    v_c = in_corner;
    v_style = in_style;
    gl_Position = u_viewproj * vec4(p, in_style.z + 0.015, 1.0);
}
#endif
#ifdef FRAGMENT_SHADER
uniform vec3 u_halo_color;
in vec2 v_c;
in vec4 v_style;
out vec4 f_color;
void main() {
    float d = length(v_c);
    if (v_style.w < 0.5) {
        float a = (1.0 - smoothstep(0.15, 1.0, d)) * v_style.x;
        f_color = vec4(vec3(1.0 - a), 1.0);
    } else {
        float pulse = 0.5 + 0.5 * sin(u_time * 4.0);
        float ring = (1.0 - smoothstep(0.0, 0.08, abs(d - 0.82 - 0.06 * pulse)));
        float fill = (1.0 - smoothstep(0.0, 0.85, d)) * 0.18;
        float a = (ring + fill) * v_style.x;
        f_color = vec4(u_halo_color * a, 1.0);
    }
}
#endif
