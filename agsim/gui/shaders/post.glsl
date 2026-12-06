// Final pass: upscale internal render target to the window, optional FXAA
// (simplified FXAA 3.11 console-style), gentle vignette, and composite of the
// cached dashboard texture (premultiplied alpha, 1:1 texels) — the UI is
// re-rasterised only when it changes, saving its large blended panel fill.
#ifdef VERTEX_SHADER
in vec2 in_pos;
out vec2 v_uv;
void main() { v_uv = in_pos * 0.5 + 0.5; gl_Position = vec4(in_pos, 0.0, 1.0); }
#endif
#ifdef FRAGMENT_SHADER
uniform sampler2D u_tex;
uniform sampler2D u_ui;
uniform float u_has_ui;
uniform float u_vignette;
in vec2 v_uv;
out vec4 f_color;
float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }
void main() {
    vec2 ts = 1.0 / vec2(textureSize(u_tex, 0));
    vec3 col = texture(u_tex, v_uv).rgb;
#ifdef FXAA
    vec3 nw = texture(u_tex, v_uv + vec2(-1.0, -1.0) * ts).rgb;
    vec3 ne = texture(u_tex, v_uv + vec2( 1.0, -1.0) * ts).rgb;
    vec3 sw = texture(u_tex, v_uv + vec2(-1.0,  1.0) * ts).rgb;
    vec3 se = texture(u_tex, v_uv + vec2( 1.0,  1.0) * ts).rgb;
    float lNW = luma(nw), lNE = luma(ne), lSW = luma(sw), lSE = luma(se), lM = luma(col);
    float lmin = min(lM, min(min(lNW, lNE), min(lSW, lSE)));
    float lmax = max(lM, max(max(lNW, lNE), max(lSW, lSE)));
    if (lmax - lmin > max(0.04, lmax * 0.12)) {
        vec2 dir = vec2(-((lNW + lNE) - (lSW + lSE)), ((lNW + lSW) - (lNE + lSE)));
        float red = max((lNW + lNE + lSW + lSE) * 0.03125, 1.0 / 128.0);
        float rcp = 1.0 / (min(abs(dir.x), abs(dir.y)) + red);
        dir = clamp(dir * rcp, vec2(-8.0), vec2(8.0)) * ts;
        vec3 a = 0.5 * (texture(u_tex, v_uv + dir * (1.0 / 3.0 - 0.5)).rgb +
                        texture(u_tex, v_uv + dir * (2.0 / 3.0 - 0.5)).rgb);
        vec3 b = a * 0.5 + 0.25 * (texture(u_tex, v_uv - dir * 0.5).rgb +
                                   texture(u_tex, v_uv + dir * 0.5).rgb);
        float lb = luma(b);
        col = (lb < lmin || lb > lmax) ? a : b;
    }
#endif
    vec2 q = v_uv - 0.5;
    col *= 1.0 - u_vignette * dot(q, q) * 1.6;
    if (u_has_ui > 0.5) {
        vec4 ui = texelFetch(u_ui, ivec2(gl_FragCoord.xy), 0);
        col = ui.rgb + col * (1.0 - ui.a);
    }
    f_color = vec4(col, 1.0);
}
#endif
