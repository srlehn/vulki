// Eight overrides with defaults, one of them set through its id, combined so
// that each value changes the result.
override a: u32 = 1u;
override b: u32 = 2u;
override c: u32 = 3u;
override d: u32 = 4u;
override e: u32 = 5u;
override f: u32 = 6u;
override g: u32 = 7u;
@id(7) override h: u32 = 8u;

@group(0) @binding(0) var<storage, read_write> result: array<u32, 8>;

@compute @workgroup_size(1)
fn main() {
    result[0] = a;
    result[1] = b;
    result[2] = c;
    result[3] = d;
    result[4] = e;
    result[5] = f;
    result[6] = g;
    result[7] = h;
}
