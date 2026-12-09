// N has no default, so every compilation must supply it. BIAS has one, so a
// compilation can supply constants and still leave N without a value.
override N: u32;
override BIAS: u32 = 0u;

@group(0) @binding(0) var<storage, read_write> results: array<u32, 2>;
@group(0) @binding(1) var<storage, read> probe: array<u32, 1>;

var<workgroup> slots: array<u32, N>;

@compute @workgroup_size(1)
fn main() {
    for (var i = 0u; i < N; i++) {
        slots[i] = i;
    }
    results[0] = N + BIAS;
    // WGSL's arrayLength takes only runtime-sized arrays. The host sets
    // probe[0] past the end, the bounds check replaces it with the last
    // index, and the index stored there plus one is the array's length.
    results[1] = slots[probe[0]] + 1u;
}
