struct Values {
    data: array<f32, 128>,
}

@group(0) @binding(0) var<storage, read_write> values: Values;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < 128u {
        values.data[id.x] = values.data[id.x] * 2.0;
    }
}
