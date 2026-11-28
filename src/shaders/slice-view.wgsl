struct Params {
  axis: u32,
  slice: u32,
  resolution: u32,
  mode: u32,       // 0 reference, 1 fitted, 2 error
  range: f32,      // distance mapped to full color saturation
  lineWidth: f32,  // half-width of the zero-crossing line (world units)
  errRange: f32,   // abs error mapped to full ramp
  _pad2: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var field: texture_3d<f32>;
@group(0) @binding(2) var<storage, read> fitted: array<f32>;

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
}

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VSOut {
  // Fullscreen triangle
  let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  var out: VSOut;
  out.pos = vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
  out.uv = vec2<f32>(p.x, 1.0 - p.y);
  return out;
}

fn load(ab: vec2<i32>, s: i32, res: i32) -> f32 {
  let a = clamp(ab.x, 0, res - 1);
  let b = clamp(ab.y, 0, res - 1);
  var coord: vec3<i32>;
  if (params.axis == 0u) {
    coord = vec3<i32>(s, a, b);
  } else if (params.axis == 1u) {
    coord = vec3<i32>(a, s, b);
  } else {
    coord = vec3<i32>(a, b, s);
  }
  let refv = textureLoad(field, coord, 0).r;
  if (params.mode == 0u) { return refv; }
  let r = u32(res);
  let fit = fitted[(u32(coord.z) * r + u32(coord.y)) * r + u32(coord.x)];
  if (params.mode == 1u) { return fit; }
  return abs(fit - refv);
}

@fragment
fn fs(in: VSOut) -> @location(0) vec4<f32> {
  let res = i32(params.resolution);
  let s = i32(params.slice);
  // Bilinear sample within the slice plane (voxel centers at integer + 0.5)
  let p = vec2<f32>(in.uv.x, 1.0 - in.uv.y) * f32(res) - vec2<f32>(0.5);
  let p0 = vec2<i32>(floor(p));
  let f = p - floor(p);
  let d00 = load(p0, s, res);
  let d10 = load(p0 + vec2<i32>(1, 0), s, res);
  let d01 = load(p0 + vec2<i32>(0, 1), s, res);
  let d11 = load(p0 + vec2<i32>(1, 1), s, res);
  let d = mix(mix(d00, d10, f.x), mix(d01, d11, f.x), f.y);

  if (params.mode == 2u) {
    // black -> purple -> orange -> yellow
    let e = clamp(d / params.errRange, 0.0, 1.0);
    let c0 = vec3<f32>(0.02, 0.02, 0.08);
    let c1 = vec3<f32>(0.55, 0.1, 0.5);
    let c2 = vec3<f32>(0.95, 0.5, 0.1);
    let c3 = vec3<f32>(1.0, 0.95, 0.4);
    var ec = mix(c0, c1, clamp(e * 3.0, 0.0, 1.0));
    ec = mix(ec, c2, clamp(e * 3.0 - 1.0, 0.0, 1.0));
    ec = mix(ec, c3, clamp(e * 3.0 - 2.0, 0.0, 1.0));
    return vec4<f32>(ec, 1.0);
  }

  let t = clamp(abs(d) / params.range, 0.0, 1.0);
  var color: vec3<f32>;
  if (d < 0.0) {
    color = mix(vec3<f32>(0.85, 0.92, 1.0), vec3<f32>(0.05, 0.2, 0.8), t);
  } else {
    color = mix(vec3<f32>(1.0, 0.92, 0.85), vec3<f32>(0.8, 0.1, 0.05), t);
  }
  // Iso-contour bands for readability
  let band = abs(fract(d / (params.range * 0.2)) - 0.5);
  color = color * (0.9 + 0.1 * smoothstep(0.0, 0.1, band));
  // Zero crossing line
  if (abs(d) < params.lineWidth) {
    color = vec3<f32>(1.0);
  } else if (abs(d) < params.lineWidth * 2.0) {
    color = vec3<f32>(0.0);
  }
  return vec4<f32>(color, 1.0);
}
