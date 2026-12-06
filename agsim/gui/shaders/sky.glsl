// Sky: gradient + sun disk + glow (+ optional procedural clouds). Drawn after
// opaque geometry at depth 1.0 with LEQUAL so only uncovered pixels are shaded.
#ifdef VERTEX_SHADER
in vec2 in_pos;
out vec2 v_ndc;
void main() { v_ndc = in_pos; gl_Position = vec4(in_pos, 1.0, 1.0); }
#endif
#ifdef FRAGMENT_SHADER
uniform mat4 u_inv_viewproj;
in vec2 v_ndc;
out vec4 f_color;
void main() {
    vec4 p = u_inv_viewproj * vec4(v_ndc, 1.0, 1.0);
    vec3 dir = normalize(p.xyz / p.w - u_cam_pos);
    float h = dir.z;
    float t = pow(clamp(h, 0.0, 1.0), 0.45);
    vec3 col = mix(u_sky_horizon, u_sky_zenith, t);
    float sd = max(dot(dir, u_sun_dir), 0.0);
    col += u_sun_col * (pow(sd, 8.0) * 0.18 + pow(sd, 64.0) * 0.35);
    col += u_sun_col * 6.0 * smoothstep(0.9993, 0.9997, sd);
#ifdef CLOUDS
    if (h > 0.0) {
        vec2 uv = dir.xy / (h + 0.08) * 1.2 + u_time * vec2(0.004, 0.0015);
        float c = vnoise2(uv * 1.5) * 0.55 + vnoise2(uv * 3.7) * 0.3 + vnoise2(uv * 8.3) * 0.15;
        c = smoothstep(0.48, 0.85, c) * smoothstep(0.0, 0.25, h);
        vec3 cc = mix(vec3(0.85, 0.88, 0.95), u_sun_col * 0.75 + 0.35, pow(sd, 4.0) * 0.6) * 1.25;
        col = mix(col, cc, c * 0.8);
    }
#endif
    // below the horizon fade to fog colour (matches distant ground)
    col = mix(col, fog_color(dir), (1.0 - smoothstep(-0.04, 0.02, h)));
    f_color = vec4(tonemap(col), 1.0);
}
#endif
