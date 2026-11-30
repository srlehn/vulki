enable wgpu_int16;

@group(0) @binding(0) var<storage, read_write> values: array<i16>;

@compute @workgroup_size(1)
fn main() {
    values[0] = values[0] + i16(1);
}
