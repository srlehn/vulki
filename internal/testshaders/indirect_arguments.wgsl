struct Control {
    data: array<u32, 4>,
}

struct DispatchArguments {
    x: u32,
    y: u32,
    z: u32,
}

@group(0) @binding(0) var<storage, read> control: Control;
@group(0) @binding(1) var<storage, read_write> arguments: DispatchArguments;

@compute @workgroup_size(1)
fn main() {
    arguments.x = (control.data[0] + 63u) / 64u;
    arguments.y = 1u;
    arguments.z = 1u;
}
