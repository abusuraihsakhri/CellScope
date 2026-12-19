struct Uniforms {
    camera: vec4<f32>,     // world center xy, NDC scale xy (or k, -k in grid path)
    paint: vec4<f32>,      // diameter in px, opacity, min, inverse range
    options: vec4<f32>,    // category count or 0, focus or -1, brush active, isolate
    background: vec4<f32>,
    mode: vec4<f32>,       // light, high contrast expr, pass, logarithmic
    viewport: vec4<f32>,   // width, height, 0, 0
};

struct Rotation {
    origin: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    front: vec4<f32>,
};

struct Screen {
    dimensions: vec4<u32>, // width, height, count, unused
    origin: vec2<i32>,
    view_size: vec2<i32>,
    shift: vec2<f32>,
    base: vec2<f32>,
};

struct Varying {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) diameter: f32,
    @location(2) color: vec4<f32>,
};

@group(0) @binding(0) var<storage, read> xy_buf: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> val_buf: array<f32>;
@group(0) @binding(2) var<storage, read> mask_buf: array<u32>; // packed 4 bytes per u32
@group(0) @binding(3) var<uniform> u: Uniforms;
@group(0) @binding(4) var<storage, read> palette: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> z_buf: array<f32>;
@group(0) @binding(6) var<uniform> rot: Rotation;

fn mask_at(i: u32) -> bool {
    let word = mask_buf[i >> 2u];
    let shift = (i & 3u) * 8u;
    return ((word >> shift) & 0xffu) != 0u;
}

fn quad_corner(v: u32) -> vec2<f32> {
    switch (v) {
        case 0u: { return vec2<f32>(-1.0, -1.0); }
        case 1u: { return vec2<f32>( 1.0, -1.0); }
        case 2u: { return vec2<f32>(-1.0,  1.0); }
        case 3u: { return vec2<f32>(-1.0,  1.0); }
        case 4u: { return vec2<f32>( 1.0, -1.0); }
        default: { return vec2<f32>( 1.0,  1.0); }
    }
}

fn is_finite_f32(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

fn is_finite_v2(v: vec2<f32>) -> bool {
    return is_finite_f32(v.x) && is_finite_f32(v.y);
}

fn shade_vertex(
    corner_idx: u32,
    i: u32,
    volume: bool,
) -> Varying {
    var o: Varying;
    let c = quad_corner(corner_idx);
    o.uv = c;
    o.diameter = u.paint.x;

    var projected = xy_buf[i];
    var depth = 0.0;
    if (volume) {
        let p = vec3<f32>(projected.x, projected.y, z_buf[i]) - rot.origin.xyz;
        projected = vec2<f32>(dot(p, rot.right.xyz), dot(p, rot.up.xyz));
        depth = clamp(0.5 - 0.48 * dot(p, rot.front.xyz) * rot.origin.w, 0.001, 0.999);
        if (u.mode.z > 0.0) {
            depth = depth * 0.5 + select(0.0, 0.5, u.mode.z == 1.0);
        }
    }

    let pos = (projected - u.camera.xy) * u.camera.zw;
    if (!is_finite_v2(pos) || abs(pos.x) > 1.05 || abs(pos.y) > 1.05) {
        o.position = vec4<f32>(2.0, 2.0, 0.0, 1.0);
        o.color = vec4<f32>(0.0);
        return o;
    }

    let x = val_buf[i];
    let is_group = u.options.x > 0.0;
    let brush = u.options.z != 0.0;
    let in_mask = select(true, mask_at(i), brush);
    var matches = (u.options.y < 0.0 || x == u.options.y) && in_mask;
    var color = vec3<f32>(0.43, 0.46, 0.52);
    var alpha = u.paint.y;

    if (!is_finite_f32(x)) {
        color = vec3<f32>(0.43, 0.46, 0.52);
    } else if (is_group) {
        let idx = u32(clamp(x, 0.0, max(0.0, u.options.x - 1.0)));
        color = palette[idx].xyz;
    } else {
        var t = clamp((x - u.paint.z) * u.paint.w, 0.0, 1.0);
        if (u.mode.w > 0.0) {
            t = log2(1.0 + 15.0 * t) * 0.25;
        }
        let q = t * 5.0;
        let lo = min(u32(q), 4u);
        color = mix(palette[lo].xyz, palette[lo + 1u].xyz, q - f32(lo));
        if (u.mode.y > 0.0) {
            matches = t > 0.00001;
        }
    }

    if (u.mode.z >= 1.0) {
        if (matches != (u.mode.z == 2.0)) {
            o.position = vec4<f32>(2.0, 2.0, 0.0, 1.0);
            o.color = vec4<f32>(0.0);
            return o;
        } else if (!matches) {
            color = mix(u.background.rgb, vec3<f32>(0.48, 0.53, 0.60), select(0.40, 0.34, u.mode.x == 1.0));
            alpha *= 0.46;
        } else {
            alpha = min(1.0, alpha * 1.25);
        }
    }

    if (volume) {
        color *= (1.12 - 0.3 * depth);
    }

    // Screen-aligned quad offset in NDC (add subtle AA padding).
    let radius_px = max(0.5, u.paint.x * 0.5 + 0.5);
    let offset_ndc = c * radius_px * (2.0 / u.viewport.xy);
    o.position = vec4<f32>(pos + offset_ndc, depth, 1.0);
    o.color = vec4<f32>(color, alpha);
    return o;
}

@vertex
fn cell_vertex_2d(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> Varying {
    return shade_vertex(v, i, false);
}

@vertex
fn cell_vertex_3d(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> Varying {
    return shade_vertex(v, i, true);
}

@fragment
fn cell_fragment(in: Varying) -> @location(0) vec4<f32> {
    let r2 = dot(in.uv, in.uv);
    let edge = clamp((1.0 - r2) * max(1.0, in.diameter * 0.28) + 0.15, 0.0, 1.0);
    if (edge <= 0.001) { discard; }
    let a = in.color.a * edge;
    return vec4<f32>(in.color.rgb * a, a); // premultiplied alpha
}

@fragment
fn spatial_fragment(in: Varying) -> @location(0) vec4<f32> {
    let r2 = dot(in.uv, in.uv);
    if (r2 > 1.0) { discard; }
    let edge = clamp((1.0 - r2) * max(1.0, in.diameter * 0.28) + 0.20, 0.0, 1.0);
    let a = in.color.a * edge;
    let lit = in.color.rgb * (1.04 - 0.13 * r2);
    return vec4<f32>(lit * a, a);
}

// Compute-grid fast path for >= 750,000 points.
@group(0) @binding(0) var<storage, read> g_xy: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> g_val: array<f32>;
@group(0) @binding(2) var<storage, read> g_mask: array<u32>;
@group(0) @binding(3) var<uniform> g_u: Uniforms;
@group(0) @binding(4) var<storage, read_write> g_pixels: array<atomic<u32>>;
@group(0) @binding(5) var<uniform> g_screen: Screen;
@group(0) @binding(6) var<storage, read> g_orig: array<u32>;

fn g_mask_at(i: u32) -> bool {
    let word = g_mask[i >> 2u];
    let shift = (i & 3u) * 8u;
    return ((word >> shift) & 0xffu) != 0u;
}

@compute @workgroup_size(256)
fn place_cells(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    if (tid >= g_screen.dimensions.z) { return; }
    // Morton-sorted xy gives coalesced L2 writes into g_pixels; i preserves original cell ID.
    let point = floor((g_xy[tid] - g_u.camera.xy) * g_u.camera.zw + g_screen.shift) - g_screen.base;
    if (point.x < 0.0 || point.y < 0.0 || point.x >= f32(g_screen.dimensions.x) || point.y >= f32(g_screen.dimensions.y)) {
        return;
    }
    let i = g_orig[tid];
    let p = vec2<u32>(point);
    var prominent = g_u.options.z == 0.0 || g_mask_at(i);
    if (g_u.options.y >= 0.0) {
        prominent = prominent && (g_val[i] == g_u.options.y);
    }
    if (g_u.mode.y > 0.0) {
        prominent = g_val[i] > 0.0;
    }
    if (g_u.options.w > 0.0 && !prominent) { return; }
    let code = select(0u, 0x80000000u, prominent) | (i + 1u);
    atomicMax(&g_pixels[p.y * g_screen.dimensions.x + p.x], code);
}

// Shade pass uses separate bind group (read-only pixels + palette).
@group(0) @binding(0) var<storage, read> s_pixels: array<u32>;
@group(0) @binding(1) var<storage, read> s_val: array<f32>;
@group(0) @binding(2) var<uniform> s_screen: Screen;
@group(0) @binding(3) var<uniform> s_u: Uniforms;
@group(0) @binding(4) var<storage, read> s_palette: array<vec4<f32>>;

@vertex
fn cover_vertex(@builtin(vertex_index) v: u32) -> @builtin(position) vec4<f32> {
    let x = select(-1.0, 3.0, v == 1u);
    let y = select(-1.0, 3.0, v == 2u);
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn shade_cells(@builtin(position) screen_pos: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(screen_pos.xy) + s_screen.origin;
    let w = i32(s_screen.dimensions.x);
    var key = s_pixels[p.y * w + p.x];
    var weight = select(0.0, 1.0, key != 0u);
    if (s_u.paint.x > 1.2 && key == 0u) {
        let radius = s_u.paint.x * 0.5;
        let r = min(3, i32(radius + 0.4));
        for (var j: i32 = -r; j <= r; j = j + 1) {
            for (var i: i32 = -r; i <= r; i = i + 1) {
                let q = p + vec2<i32>(i, j);
                if (q.x < s_screen.origin.x || q.y < s_screen.origin.y
                    || q.x >= s_screen.origin.x + s_screen.view_size.x
                    || q.y >= s_screen.origin.y + s_screen.view_size.y) {
                    continue;
                }
                let a = clamp(radius + 0.4 - sqrt(f32(i * i + j * j)), 0.0, 1.0);
                if (a <= weight) { continue; }
                let cand = s_pixels[q.y * w + q.x];
                if (cand != 0u) {
                    weight = a;
                    key = cand;
                }
            }
        }
    }
    if (key == 0u) {
        return vec4<f32>(s_u.background.rgb, 1.0);
    }
    let x = s_val[(key & 0x7fffffffu) - 1u];
    let bg = s_u.background.rgb;
    var color = vec3<f32>(0.43, 0.46, 0.52);
    var alpha = s_u.paint.y * weight;
    if ((key & 0x80000000u) == 0u) {
        color = mix(bg, vec3<f32>(0.48, 0.53, 0.60), select(0.40, 0.34, s_u.mode.x == 1.0));
        alpha *= 0.66;
    } else if (!is_finite_f32(x)) {
        color = vec3<f32>(0.43, 0.46, 0.52);
    } else if (s_u.options.x > 0.0) {
        let idx = u32(clamp(x, 0.0, max(0.0, s_u.options.x - 1.0)));
        color = s_palette[idx].xyz;
    } else {
        var t = clamp((x - s_u.paint.z) * s_u.paint.w, 0.0, 1.0);
        if (s_u.mode.w > 0.0) {
            t = log2(1.0 + 15.0 * t) * 0.25;
        }
        let q = t * 5.0;
        let lo = min(u32(q), 4u);
        color = mix(s_palette[lo].xyz, s_palette[lo + 1u].xyz, q - f32(lo));
    }
    return vec4<f32>(mix(bg, color, alpha), 1.0);
}
