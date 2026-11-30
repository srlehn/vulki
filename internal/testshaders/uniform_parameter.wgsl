struct Parameters {
    factor: u32,
    bias: u32,
    padding: vec2<u32>,
}

struct Values {
    data: array<u32, 4>,
}

@group(0) @binding(0) var<uniform> parameters: Parameters;
@group(0) @binding(1) var<storage, read_write> values: Values;

@compute @workgroup_size(4)
fn main(@builtin(local_invocation_index) local: u32) {
    values.data[local] = local * parameters.factor + parameters.bias;
}
