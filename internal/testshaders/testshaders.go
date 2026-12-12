// Package testshaders holds the WGSL sources that vulki's tests and examples
// compile, one file per shader, so editors can highlight and check them.
package testshaders

import "embed"

// Files holds every shader of the package, named by file, so a test can
// cover all of them.
//
//go:embed *.wgsl
var Files embed.FS

// DoubleKernel writes binding 0 doubled into binding 1, both 64 f32 values,
// in one workgroup of 64 invocations.
//
//go:embed double_kernel.wgsl
var DoubleKernel string

// DoubleU32 doubles the u32 at each global invocation of a runtime-sized
// array at binding 0, one invocation per workgroup.
//
//go:embed double_u32.wgsl
var DoubleU32 string

// EmptyCompute is a compute entry point without bindings or statements.
//
//go:embed empty_compute.wgsl
var EmptyCompute string

// Float64Storage doubles an f64 in a storage buffer, which needs a device
// feature vulki does not enable.
//
//go:embed float64_storage.wgsl
var Float64Storage string

// FullSubgroupLane stores subgroup index times 1000 plus lane for each of 64
// local invocations at binding 0.
//
//go:embed full_subgroup_lane.wgsl
var FullSubgroupLane string

// InPlaceDouble doubles 64 f32 values at binding 0 in one workgroup of 64
// invocations.
//
//go:embed in_place_double.wgsl
var InPlaceDouble string

// IndirectArgumentPair writes two dispatch argument triples to binding 1, at
// byte offsets 0 and 16, whose x counts are the first two u32 of binding 0.
//
//go:embed indirect_argument_pair.wgsl
var IndirectArgumentPair string

// IndirectArguments writes dispatch arguments to binding 1 that cover the
// element count in the first u32 of binding 0 with workgroups of 64.
//
//go:embed indirect_arguments.wgsl
var IndirectArguments string

// IndirectArgumentSequence writes the dispatch argument triple that binding 0
// is at to binding 1, where triples are 16 bytes apart, and advances binding 0
// to the next one. Binding 0 holds the x count to write and the index of the
// triple, both u32.
//
//go:embed indirect_argument_sequence.wgsl
var IndirectArgumentSequence string

// IndirectDouble doubles up to 128 f32 values at binding 0 with workgroups of
// 64 invocations.
//
//go:embed indirect_double.wgsl
var IndirectDouble string

// Int16Storage increments an i16 in a storage buffer, which needs device
// features vulki does not enable.
//
//go:embed int16_storage.wgsl
var Int16Storage string

// OutOfBoundsIndex stores 7 at the runtime-sized binding 1 under the index
// held in the first u32 of binding 0, which tests set past the end.
//
//go:embed out_of_bounds_index.wgsl
var OutOfBoundsIndex string

// OverrideArray sizes a workgroup array with the override N, which has no
// default, and stores N plus the override BIAS, whose default is 0, and the
// array's observed length in the two u32 values of binding 0, when the first
// u32 of binding 1 is past the end.
//
//go:embed override_array.wgsl
var OverrideArray string

// OverrideSet declares the overrides a to g and h with @id(7), whose
// defaults are 1 to 8, and stores their values in the eight u32 values of
// binding 0.
//
//go:embed override_set.wgsl
var OverrideSet string

// OverrideWorkgroup sizes its workgroup with an override whose default is 8
// and stores that value at each global invocation of binding 0.
//
//go:embed override_workgroup.wgsl
var OverrideWorkgroup string

// OverrideZeroWorkgroup is OverrideWorkgroup with a default of 0, a
// workgroup size that substituting the default rejects.
//
//go:embed override_zero_workgroup.wgsl
var OverrideZeroWorkgroup string

// OversizedWorkgroup counts the invocations of its 2048-invocation workgroup
// in the atomic u32 at binding 0.
//
//go:embed oversized_workgroup.wgsl
var OversizedWorkgroup string

// PinnedWorkgroups has one entry point per workgroup size, named after it:
// size16x8, size64, size128, size256, size512, and size1024. Each counts the
// invocations of its workgroup in the atomic u32 at binding 0.
//
//go:embed pinned_workgroups.wgsl
var PinnedWorkgroups string

// SubgroupOperations uses the subgroup features consumer kernels rely on: the
// size and invocation builtins, a ballot, an arithmetic reduction, and a
// barrier.
//
//go:embed subgroup_operations.wgsl
var SubgroupOperations string

// SubgroupSizeReport stores the subgroup size for each of 64 local
// invocations at binding 0.
//
//go:embed subgroup_size_report.wgsl
var SubgroupSizeReport string

// SumLoop stores the sum of the runtime-sized array at binding 0 in its first
// element, using a loop and no all() call.
//
//go:embed sum_loop.wgsl
var SumLoop string

// UniformParameter stores local index times factor plus bias from the
// uniform block at binding 0 into four u32 values at binding 1.
//
//go:embed uniform_parameter.wgsl
var UniformParameter string

// OverrideValidation declares a used boolean and an unused numeric override.
//
//go:embed override_validation.wgsl
var OverrideValidation string

// OverflowingWorkgroup has a workgroup of exactly 2^64 invocations, which a
// 64-bit product wraps to zero. Like PinnedWorkgroups it counts invocations
// at binding 0.
//
//go:embed overflowing_workgroup.wgsl
var OverflowingWorkgroup string
