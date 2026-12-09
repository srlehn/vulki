// Each entry point counts the invocations of its workgroup at binding 0. The
// entry point name gives the workgroup size, so a test can pick the one that
// matches a device's bound for a pinned subgroup size.
@group(0) @binding(0) var<storage, read_write> invocations: atomic<u32>;

@compute @workgroup_size(16, 8)
fn size16x8() {
    atomicAdd(&invocations, 1u);
}

@compute @workgroup_size(64)
fn size64() {
    atomicAdd(&invocations, 1u);
}

@compute @workgroup_size(128)
fn size128() {
    atomicAdd(&invocations, 1u);
}

@compute @workgroup_size(256)
fn size256() {
    atomicAdd(&invocations, 1u);
}

@compute @workgroup_size(512)
fn size512() {
    atomicAdd(&invocations, 1u);
}

@compute @workgroup_size(1024)
fn size1024() {
    atomicAdd(&invocations, 1u);
}
