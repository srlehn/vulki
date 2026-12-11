override ENABLED: bool = false;
@id(42) override UNUSED: u32 = 0u;

@group(0) @binding(0) var<storage, read_write> output: u32;

@compute @workgroup_size(1)
fn main() {
    output = select(0u, 1u, ENABLED);
}
