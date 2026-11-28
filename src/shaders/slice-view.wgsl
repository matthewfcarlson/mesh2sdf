struct Params {
  axis: u32,
  slice: u32,
  resolution: u32,
  _pad: u32,
  range: f32,      // distance mapped to full color saturation
  lineWidth: f32,  // half-width of the zero-crossing line (world units)
  _pad2: vec2<f32>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var field: texture_3d<f32>;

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

@fragment
fn fs(in: VSOut) -> @location(0) vec4<f32> {
  let res = i32(params.resolution);
  let a = clamp(i32(in.uv.x * f32(res)), 0, res - 1);
  let b = clamp(i32((1.0 - in.uv.y) * f32(res)), 0, res - 1);
  let s = i32(params.slice);
  var coord: vec3<i32>;
  if (params.axis == 0u) {
    coord = vec3<i32>(s, a, b);
  } else if (params.axis == 1u) {
    coord = vec3<i32>(a, s, b);
  } else {
    coord = vec3<i32>(a, b, s);
  }
  let d = textureLoad(field, coord, 0).r;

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
