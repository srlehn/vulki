struct Values {
    data: array<f32, 64>,
}

@group(0) @binding(0) var<storage, read> input: Values;
@group(0) @binding(1) var<storage, read_write> output: Values;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < 64u {
        output.data[id.x] = input.data[id.x] * 2.0;
    }
}
