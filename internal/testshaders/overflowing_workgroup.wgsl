// The workgroup dimensions multiply to exactly 2^64 invocations, which wraps
// to zero in 64-bit arithmetic. No device can run it; it only exercises host
// checks of the workgroup size.
@group(0) @binding(0) var<storage, read_write> invocations: atomic<u32>;

@compute @workgroup_size(4194304, 2097152, 2097152)
fn main() {
    atomicAdd(&invocations, 1u);
}
