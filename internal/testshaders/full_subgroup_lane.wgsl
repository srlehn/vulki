enable subgroups;

struct Values {
    data: array<u32, 64>,
}

@group(0) @binding(0) var<storage, read_write> values: Values;

@compute @workgroup_size(64)
fn main(
    @builtin(local_invocation_index) local: u32,
    @builtin(subgroup_size) size: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    values.data[local] = (local / size) * 1000u + lane;
}
