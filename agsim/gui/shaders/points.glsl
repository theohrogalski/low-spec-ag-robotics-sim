// Screen-space markers: disc (LiDAR points), ring (belief markers), diamond
// (task targets). Size in pixels, anti-aliased SDF.
#ifdef VERTEX_SHADER
uniform vec2 u_viewport;
in vec2 in_corner;
in vec4 in_ps;     // pos, size px
in vec4 in_color;
in float in_shape;
out vec2 v_c;
out vec4 v_color;
out float v_shape;
out float v_px;
void main() {
    vec4 c = u_viewproj * vec4(in_ps.xyz, 1.0);
    float s = in_ps.w * 0.5 + 1.0;
    c.xy += in_corner * s / (0.5 * u_viewport) * c.w;
    v_c = in_corner * s;
    v_px = in_ps.w * 0.5;
    v_color = in_color;
    v_shape = in_shape;
    gl_Position = c;
}
#endif
#ifdef FRAGMENT_SHADER
in vec2 v_c;
in vec4 v_color;
in float v_shape;
in float v_px;
out vec4 f_color;
void main() {
    float d;
    if (v_shape < 0.5) d = length(v_c) - v_px;                         // disc
    else if (v_shape < 1.5) d = abs(length(v_c) - v_px * 0.75) - v_px * 0.25;   // ring
    else d = (abs(v_c.x) + abs(v_c.y)) * 0.7071 - v_px * 0.75;          // diamond
    float a = v_color.a * (1.0 - smoothstep(-0.5, 0.75, d));
    if (a < 0.01) discard;
    f_color = vec4(v_color.rgb, a);
}
#endif
