// ---- AgSim common shader chunk: uniforms, noise, wind, lighting, fog, tonemap.
// Colours are linear-light; tonemap() applies ACES (Narkowicz fit) + gamma 2.2.
uniform mat4  u_viewproj;
uniform vec3  u_cam_pos;
uniform vec3  u_cam_right;
uniform vec3  u_cam_up;
uniform float u_time;
uniform vec3  u_sun_dir;      // unit vector TOWARDS the sun
uniform vec3  u_sun_col;
uniform vec3  u_sky_zenith;
uniform vec3  u_sky_horizon;
uniform vec3  u_ground_bounce;
uniform float u_fog_density;
uniform vec3  u_wind;         // xy = wind direction * strength (m/s), z unused
uniform float u_exposure;
uniform float u_ground_z;

#ifdef SHADOWS
uniform mat4 u_shadow_mat;
uniform sampler2DShadow u_shadow_tex;
#endif

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}
float hash13(vec3 p3) {
    p3 = fract(p3 * 0.1031);
    p3 += dot(p3, p3.zyx + 31.32);
    return fract((p3.x + p3.y) * p3.z);
}
#ifdef ALU_NOISE
float vnoise2(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash12(i), b = hash12(i + vec2(1, 0));
    float c = hash12(i + vec2(0, 1)), d = hash12(i + vec2(1, 1));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}
float vnoise3(vec3 p) {
    return vnoise2(p.xy + p.z * vec2(1.71, 0.93));
}
#else
// Value noise from a pre-baked tileable 16x16-cell texture (mipmapped):
// one bilinear fetch instead of 4-8 hashes — much cheaper on llvmpipe and
// automatically anti-aliased at distance.
uniform sampler2D u_noise;
float vnoise2(vec2 p) { return texture(u_noise, p * 0.0625).r; }
float vnoise3(vec3 p) { return texture(u_noise, (p.xy + p.z * vec2(1.71, 0.93)) * 0.0625).g; }
#endif
// cheap smooth pseudo-noise built from sines (vertex shaders)
float snoise3(vec3 p) {
    return 0.5 + 0.25 * (sin(p.x * 1.7 + sin(p.y * 2.3)) * sin(p.y * 1.9 + sin(p.z * 2.9))
                        + sin(p.z * 2.1 + sin(p.x * 1.3)) * 0.8);
}
float ign(vec2 fc) {  // interleaved gradient noise for dithering
    return fract(52.9829189 * fract(dot(fc, vec2(0.06711056, 0.00583715))));
}

vec3 srgb2lin(vec3 c) { return pow(c, vec3(2.2)); }

// Wind sway: grows quadratically with height above ground (cantilever bending).
vec3 wind_offset(vec3 wp, float h) {
    float ph = dot(wp.xy, vec2(0.21, 0.13));
    float s = sin(u_time * 1.6 + ph * 5.0) * 0.65 + sin(u_time * 2.9 + ph * 9.0) * 0.25;
    float gust = 0.6 + 0.4 * sin(u_time * 0.31 + ph * 1.7);
    h = max(h, 0.0);
    return vec3(u_wind.xy * (s * gust) * (h * h * 0.0035), 0.0);
}

float shadow_at(vec3 wp, vec3 n) {
#ifdef SHADOWS
    vec4 sp = u_shadow_mat * vec4(wp + n * 0.04, 1.0);
    vec3 p = sp.xyz / sp.w * 0.5 + 0.5;
    if (p.x < 0.0 || p.y < 0.0 || p.x > 1.0 || p.y > 1.0 || p.z > 1.0) return 1.0;
    vec2 ts = 1.0 / vec2(textureSize(u_shadow_tex, 0));
    float s = 0.0;
    s += texture(u_shadow_tex, vec3(p.xy + vec2(-0.7, -0.4) * ts, p.z - 0.0015));
    s += texture(u_shadow_tex, vec3(p.xy + vec2( 0.4, -0.7) * ts, p.z - 0.0015));
    s += texture(u_shadow_tex, vec3(p.xy + vec2(-0.4,  0.7) * ts, p.z - 0.0015));
    s += texture(u_shadow_tex, vec3(p.xy + vec2( 0.7,  0.4) * ts, p.z - 0.0015));
    return s * 0.25;
#else
    return 1.0;
#endif
}

vec3 hemi(vec3 n) {
    return mix(u_ground_bounce, u_sky_zenith, n.z * 0.5 + 0.5);
}

// Hemisphere ambient + sun Lambert (with wrap) + Blinn spec + cheap rim light.
vec3 shade(vec3 albedo, vec3 n, vec3 v, float sh, float ao, float spec, float shin, float wrap) {
    float ndl = max((dot(n, u_sun_dir) + wrap) / (1.0 + wrap), 0.0);
    vec3 col = albedo * (hemi(n) * ao + u_sun_col * ndl * sh);
    if (spec > 0.0) {
        vec3 h = normalize(u_sun_dir + v);
        col += u_sun_col * spec * pow(max(dot(n, h), 0.0), shin) * sh;
    }
    float rim = 1.0 - max(dot(n, v), 0.0);
    col += (rim * rim * rim) * 0.35 * u_sky_horizon * ao;
    return col;
}

vec3 fog_color(vec3 vdir) {
    float s = max(dot(vdir, u_sun_dir), 0.0);
    s *= s; s = s * s * s;                             // ^6
    return mix(u_sky_horizon, u_sun_col * 0.55 + u_sky_horizon * 0.5, s * 0.6);
}
vec3 apply_fog(vec3 col, vec3 wp) {
    vec3 d = wp - u_cam_pos;
    float dist = length(d);
    float x = dist * u_fog_density;
    float f = 1.0 - exp(-x * sqrt(x));                 // exp(-x^1.5) without pow()
    return mix(col, fog_color(d / max(dist, 1e-4)), clamp(f, 0.0, 1.0));
}
vec3 tonemap(vec3 c) {
    c *= u_exposure;
    c = (c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14);
    // gamma 1/2.2 ~= sqrt(c) * (1 + 0.0455 ln c) near mid-grey; sqrt alone is ~3x cheaper
    // than pow() on llvmpipe and the exposure is tuned for it
    return sqrt(clamp(c, 0.0, 1.0));
}
vec3 finalize(vec3 col, vec3 wp) { return tonemap(apply_fog(col, wp)); }
