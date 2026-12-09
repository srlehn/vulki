// The workgroup of 2048 invocations exceeds the invocation limit of common
// devices, so a kernel from this source must be refused before any Vulkan
// object is created.
@group(0) @binding(0) var<storage, read_write> invocations: atomic<u32>;

@compute @workgroup_size(2048)
fn main() {
    atomicAdd(&invocations, 1u);
}
