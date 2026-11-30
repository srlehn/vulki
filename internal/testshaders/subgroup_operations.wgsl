enable subgroups;

@group(0) @binding(0) var<storage, read_write> values: array<u32>;

@compute @workgroup_size(64)
fn main(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(subgroup_size) size: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let ballot = subgroupBallot(values[id.x] != 0u);
    subgroupBarrier();
    values[id.x] = subgroupAdd(values[id.x]) + ballot.x + size + lane;
}
