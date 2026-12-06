// Screen-space thick anti-aliased line segments (instanced quads); optional
// animated dashes ("marching ants") for task lines.
#ifdef VERTEX_SHADER
uniform vec2 u_viewport;
uniform float u_near;
in vec2 in_corner;   // x: 0/1 along, y: -1/1 across
in vec4 in_p0w;      // p0, width px
in vec4 in_p1d;      // p1, dash (0 solid, >0 dash period px)
in vec4 in_color;
out vec4 v_color;
out float v_across;
out float v_along;
out float v_dash;
out float v_halfw;
void main() {
    vec4 c0 = u_viewproj * vec4(in_p0w.xyz, 1.0);
    vec4 c1 = u_viewproj * vec4(in_p1d.xyz, 1.0);
    // clip against the near plane
    if (c0.w < u_near && c1.w < u_near) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
    if (c0.w < u_near) c0 = mix(c0, c1, (u_near - c0.w) / (c1.w - c0.w));
    if (c1.w < u_near) c1 = mix(c1, c0, (u_near - c1.w) / (c0.w - c1.w));
    vec2 s0 = c0.xy / c0.w * 0.5 * u_viewport;
    vec2 s1 = c1.xy / c1.w * 0.5 * u_viewport;
    vec2 d = s1 - s0;
    float len = max(length(d), 1e-4);
    vec2 nrm = vec2(-d.y, d.x) / len;
    vec4 c = mix(c0, c1, in_corner.x);
    float w = in_p0w.w * 0.5 + 1.0;
    c.xy += nrm * in_corner.y * w / (0.5 * u_viewport) * c.w;
    v_color = in_color;
    v_across = in_corner.y * w;
    v_along = in_corner.x * len;
    v_dash = in_p1d.w;
    v_halfw = w;
    gl_Position = c;
}
#endif
#ifdef FRAGMENT_SHADER
in vec4 v_color;
in float v_across;
in float v_along;
in float v_dash;
in float v_halfw;
out vec4 f_color;
void main() {
    float a = v_color.a * (1.0 - smoothstep(v_halfw - 1.0, v_halfw, abs(v_across)));
    if (v_dash > 0.0) {
        float ph = fract((v_along - u_time * 24.0) / v_dash);
        a *= 1.0 - smoothstep(0.5, 0.6, ph);
    }
    if (a < 0.01) discard;
    f_color = vec4(v_color.rgb, a);
}
#endif
