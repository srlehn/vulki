struct Sequence {
    count: u32,
    next: u32,
}

@group(0) @binding(0) var<storage, read_write> sequence: Sequence;
// Dispatch argument triples, each padded to 16 bytes.
@group(0) @binding(1) var<storage, read_write> arguments: array<vec4<u32>>;

@compute @workgroup_size(1)
fn main() {
    let index = sequence.next;
    sequence.next = index + 1u;
    arguments[index] = vec4<u32>(sequence.count, 1u, 1u, 0u);
}
