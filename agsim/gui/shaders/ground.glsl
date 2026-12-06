// Ground: procedural grass / soil, herbicide strips under tree rows, mown
// drive lanes with wheel tracks, wild meadow outside the orchard block.
// BAKE:   renders the static albedo (rows/lanes/fbm; no fine detail, no light)
//         orthographically into a texture once per static scene.
// BAKED:  runtime shader = 1 texture fetch (+ mipmaps) + fine detail noise,
//         instead of per-pixel loops over 24 lanes + 24 rows (3x cheaper on llvmpipe).
#ifdef VERTEX_SHADER
in vec2 in_pos;
out vec3 v_wp;
#ifdef BAKE
uniform vec4 u_bake_rect;        // xmin ymin xmax ymax
#endif
void main() {
    v_wp = vec3(in_pos, u_ground_z);
#ifdef BAKE
    vec2 uv = (in_pos - u_bake_rect.xy) / (u_bake_rect.zw - u_bake_rect.xy);
    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
#else
    gl_Position = u_viewproj * vec4(v_wp, 1.0);
#endif
}
#endif
#ifdef FRAGMENT_SHADER
#ifndef DEPTH_PASS
#define MAX_SEG 24
uniform vec4 u_lanes[MAX_SEG];   // p0.xy p1.xy
uniform float u_lane_w[MAX_SEG];
uniform int u_n_lanes;
uniform vec4 u_rows[MAX_SEG];
uniform int u_n_rows;
uniform float u_row_w;
uniform vec4 u_field;            // xmin ymin xmax ymax
uniform sampler2D u_ground_tex;
uniform vec4 u_bake_rect;
in vec3 v_wp;
out vec4 f_color;

// returns (distance to segment, along-coordinate)
vec2 seg(vec2 p, vec4 s) {
    vec2 a = s.xy, b = s.zw, ab = b - a;
    float l2 = max(dot(ab, ab), 1e-6);
    float t = clamp(dot(p - a, ab) / l2, 0.0, 1.0);
    return vec2(length(p - (a + ab * t)), t * sqrt(l2));
}
float fbm(vec2 p) {
    float v = vnoise2(p) * 0.6;
#if OCTAVES > 1 || defined(BAKE)
    v += vnoise2(p * 2.7 + 13.1) * 0.27;
#endif
#if OCTAVES > 2 || defined(BAKE)
    v += vnoise2(p * 7.3 + 41.7) * 0.13;
#else
    v += 0.06;
#endif
    return v;
}
vec3 meadow_albedo(vec2 p, float n) {
    vec3 meadow = srgb2lin(vec3(0.56, 0.58, 0.30));
    vec3 grass_a = srgb2lin(vec3(0.33, 0.47, 0.17));
    vec3 grass_b = srgb2lin(vec3(0.47, 0.55, 0.22));
    vec3 col = mix(grass_a, grass_b, n);
    return mix(col, meadow * (0.85 + 0.3 * n), 0.75);
}
// static albedo; fine = high-frequency noise (0.5 = neutral)
vec3 ground_albedo(vec2 p, float fine) {
    float n = fbm(p * 0.35);
    vec3 grass_a = srgb2lin(vec3(0.33, 0.47, 0.17));
    vec3 grass_b = srgb2lin(vec3(0.47, 0.55, 0.22));
    vec3 meadow  = srgb2lin(vec3(0.56, 0.58, 0.30));
    vec3 soil    = srgb2lin(vec3(0.40, 0.30, 0.21));
    vec3 soil_d  = srgb2lin(vec3(0.29, 0.21, 0.15));
    vec3 col = mix(grass_a, grass_b, n);
    col *= 0.85 + 0.3 * fine;
    // outside orchard block: drier meadow
    vec2 dout = max(max(u_field.xy - p, p - u_field.zw), 0.0);
    float outside = smoothstep(0.0, 6.0, length(dout) + (n - 0.5) * 3.0);
    col = mix(col, meadow * (0.85 + 0.3 * n), outside * 0.75);
    // tree-row herbicide strips (soil / mulch)
    float dmin = 1e9;
    for (int i = 0; i < u_n_rows; ++i) dmin = min(dmin, seg(p, u_rows[i]).x);
    float edge = u_row_w * 0.5 + (n - 0.5) * 0.35;
    float m = 1.0 - smoothstep(edge - 0.15, edge + 0.1, dmin);
    if (m > 0.0) {
        vec3 s = mix(soil_d, soil, fract(n * 3.7)) * (0.8 + 0.4 * fine);
        col = mix(col, s, m * 0.9);
    }
    // drive lanes: mown stripes + two compacted wheel tracks
    for (int i = 0; i < u_n_lanes; ++i) {
        vec2 ds = seg(p, u_lanes[i]);
        float hw = u_lane_w[i] * 0.5;
        if (ds.x < hw) {
            float stripe = step(0.5, fract(ds.y / 6.0));
            col *= mix(1.0, 0.9 + 0.12 * stripe, 0.8);
            float tr = abs(ds.x - hw * 0.42);
            float track = 1.0 - smoothstep(0.08, 0.22, tr + (fine - 0.5) * 0.08);
            col = mix(col, soil * 0.95, track * 0.55);
        }
    }
    return col;
}
void main() {
    vec2 p = v_wp.xy;
#ifdef BAKE
    f_color = vec4(sqrt(ground_albedo(p, 0.5)), 1.0);     // gamma-2 storage (less banding)
#else
    float dist = length(v_wp - u_cam_pos);
    float fine = vnoise2(p * 9.0);
    float fine_fade = 1.0 - smoothstep(6.0, 30.0, dist);
    float fm = mix(0.5, fine, fine_fade);
#ifdef BAKED
    vec2 uv = (p - u_bake_rect.xy) / (u_bake_rect.zw - u_bake_rect.xy);
    vec3 col;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) {
        col = meadow_albedo(p, fbm(p * 0.35));
    } else {
        col = texture(u_ground_tex, uv).rgb;
        col *= col;
    }
    col *= 0.85 + 0.3 * fm;                                 // fine detail, close to the camera
#else
    vec3 col = ground_albedo(p, fm);
#endif
    vec3 nrm = vec3(0.0, 0.0, 1.0);
    vec3 v = normalize(u_cam_pos - v_wp);
    float sh = shadow_at(v_wp, nrm);
    vec3 lit = shade(col, nrm, v, sh, 1.0, 0.0, 1.0, 0.0);
    f_color = vec4(finalize(lit, v_wp), 1.0);
#endif
}
#else
void main() {}
#endif
#endif
