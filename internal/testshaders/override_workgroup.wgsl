override S: u32 = 8u;

@group(0) @binding(0) var<storage, read_write> values: array<u32>;

@compute @workgroup_size(S)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    values[id.x] = S;
}
