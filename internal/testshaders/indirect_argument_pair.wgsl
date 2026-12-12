struct Control {
    data: array<u32, 4>,
}

// Two dispatch argument triples, each padded to 16 bytes.
struct ArgumentPair {
    data: array<u32, 8>,
}

@group(0) @binding(0) var<storage, read> control: Control;
@group(0) @binding(1) var<storage, read_write> arguments: ArgumentPair;

@compute @workgroup_size(1)
fn main() {
    for (var index = 0u; index < 2u; index++) {
        arguments.data[4u * index] = control.data[index];
        arguments.data[4u * index + 1u] = 1u;
        arguments.data[4u * index + 2u] = 1u;
    }
}
