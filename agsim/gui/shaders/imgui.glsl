// Dear ImGui draw lists (premultiplied-free standard alpha blending).
#ifdef VERTEX_SHADER
uniform mat4 u_proj;
in vec2 in_pos;
in vec2 in_uv;
in vec4 in_col;
out vec2 v_uv;
out vec4 v_col;
void main() { v_uv = in_uv; v_col = in_col; gl_Position = u_proj * vec4(in_pos, 0.0, 1.0); }
#endif
#ifdef FRAGMENT_SHADER
uniform sampler2D u_tex;
in vec2 v_uv;
in vec4 v_col;
out vec4 f_color;
void main() { f_color = v_col * texture(u_tex, v_uv); }
#endif
