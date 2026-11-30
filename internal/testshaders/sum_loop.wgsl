@group(0) @binding(0) var<storage, read_write> values: array<u32>;

@compute @workgroup_size(1)
fn main() {
    var sum = 0u;
    for (var index = 0u; index < arrayLength(&values); index++) {
        sum += values[index];
    }
    values[0] = sum;
}
