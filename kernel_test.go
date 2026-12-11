package vulki

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"reflect"
	"strings"
	"testing"
	"unsafe"

	"github.com/srlehn/vulki/internal/testshaders"
	"github.com/srlehn/vulki/shader"
	"github.com/srlehn/vulki/vk"
)

// Compiled kernels replace an out-of-bounds buffer index with the last valid
// one, so a write past the bound range lands in its last element instead of
// in memory the buffer does not own.
func TestKernelRestrictsOutOfBoundsIndicesDirectVulkan(t *testing.T) {
	device, err := Open()
	if err != nil {
		t.Skipf("direct Vulkan device unavailable: %v", err)
	}
	defer device.Close()

	kernel, err := device.NewKernel(KernelOptions{
		WGSL: testshaders.OutOfBoundsIndex,
		Bindings: []BindingLayout{
			{Binding: 0, Access: BufferReadOnly},
			{Binding: 1, Access: BufferReadWrite},
		},
	})
	if err != nil {
		t.Fatalf("NewKernel: %v", err)
	}
	defer kernel.Close()
	indices, err := device.NewBuffer(4)
	if err != nil {
		t.Fatalf("indices buffer: %v", err)
	}
	defer indices.Close()
	values, err := device.NewBuffer(4 * 4)
	if err != nil {
		t.Fatalf("values buffer: %v", err)
	}
	defer values.Close()
	if err := indices.Upload(binary.LittleEndian.AppendUint32(nil, 10)); err != nil {
		t.Fatalf("indices Upload: %v", err)
	}
	if err := values.Upload(make([]byte, 4*4)); err != nil {
		t.Fatalf("values Upload: %v", err)
	}
	bindings, err := kernel.NewBindings(BindBuffer(0, indices), BindBuffer(1, values))
	if err != nil {
		t.Fatalf("NewBindings: %v", err)
	}
	defer bindings.Close()
	if err := device.DispatchAndWait(kernel, bindings, Workgroups{X: 1, Y: 1, Z: 1}); err != nil {
		t.Fatalf("DispatchAndWait: %v", err)
	}

	result := make([]byte, 4*4)
	if err := values.Download(result); err != nil {
		t.Fatalf("values Download: %v", err)
	}
	for index, want := range []uint32{0, 0, 0, 7} {
		if got := binary.LittleEndian.Uint32(result[4*index:]); got != want {
			t.Fatalf("values[%d] = %d, want %d", index, got, want)
		}
	}
}

func TestKernelReusesTwoBindingSetsDirectVulkan(t *testing.T) {
	device, err := Open()
	if err != nil {
		t.Skipf("direct Vulkan device unavailable: %v", err)
	}
	defer device.Close()

	kernel, err := device.NewKernel(KernelOptions{
		WGSL: testshaders.DoubleKernel,
		Bindings: []BindingLayout{
			{Binding: 0, Access: BufferReadOnly},
			{Binding: 1, Access: BufferReadWrite},
		},
	})
	if err != nil {
		t.Fatalf("NewKernel: %v", err)
	}
	defer kernel.Close()

	for run := 1; run <= 2; run++ {
		input, err := device.NewBuffer(64 * 4)
		if err != nil {
			t.Fatalf("run %d input buffer: %v", run, err)
		}
		defer input.Close()
		output, err := device.NewBuffer(64 * 4)
		if err != nil {
			t.Fatalf("run %d output buffer: %v", run, err)
		}
		defer output.Close()

		values := make([]float32, 64)
		for index := range values {
			values[index] = float32(run*100 + index)
		}
		if err := input.Upload(encodeFloat32s(values)); err != nil {
			t.Fatalf("run %d Upload: %v", run, err)
		}
		bindings, err := kernel.NewBindings(
			BindBuffer(0, input),
			BindBuffer(1, output),
		)
		if err != nil {
			t.Fatalf("run %d NewBindings: %v", run, err)
		}
		if err := input.Close(); err == nil {
			t.Fatalf("run %d input closed while bound", run)
		}
		if err := kernel.Close(); err == nil {
			t.Fatalf("run %d kernel closed while bound", run)
		}
		if err := device.DispatchAndWait(kernel, bindings, Workgroups{X: 1, Y: 1, Z: 1}); err != nil {
			t.Fatalf("run %d DispatchAndWait: %v", run, err)
		}

		resultBytes := make([]byte, 64*4)
		if err := output.Download(resultBytes); err != nil {
			t.Fatalf("run %d Download: %v", run, err)
		}
		results := decodeFloat32s(resultBytes)
		for index, result := range results {
			if want := values[index] * 2; result != want {
				t.Fatalf("run %d result[%d] = %v, want %v", run, index, result, want)
			}
		}
		if err := bindings.Close(); err != nil {
			t.Fatalf("run %d bindings Close: %v", run, err)
		}
		if err := input.Close(); err != nil {
			t.Fatalf("run %d input Close: %v", run, err)
		}
		if err := output.Close(); err != nil {
			t.Fatalf("run %d output Close: %v", run, err)
		}
	}
}

func TestKernelUniformBindingDirectVulkan(t *testing.T) {
	device, err := Open()
	if err != nil {
		t.Skipf("direct Vulkan device unavailable: %v", err)
	}
	defer device.Close()

	kernel, err := device.NewKernel(KernelOptions{
		WGSL: testshaders.UniformParameter,
		Bindings: []BindingLayout{
			{Binding: 0, Access: BufferUniform},
			{Binding: 1, Access: BufferReadWrite},
		},
	})
	if err != nil {
		t.Fatalf("NewKernel: %v", err)
	}
	defer kernel.Close()

	parameters, err := device.NewBuffer(16)
	if err != nil {
		t.Fatalf("parameter NewBuffer: %v", err)
	}
	defer parameters.Close()
	values, err := device.NewBuffer(16)
	if err != nil {
		t.Fatalf("values NewBuffer: %v", err)
	}
	defer values.Close()
	bindings, err := kernel.NewBindings(BindBuffer(0, parameters), BindBuffer(1, values))
	if err != nil {
		t.Fatalf("NewBindings: %v", err)
	}
	defer bindings.Close()

	recorder, err := device.NewRecorder()
	if err != nil {
		t.Fatalf("NewRecorder: %v", err)
	}
	defer recorder.Close()
	if err := recorder.FillRegions(FillRegion{Buffer: parameters, Size: 16, Value: 3}); err != nil {
		t.Fatalf("FillRegions: %v", err)
	}
	groups := Workgroups{X: 1, Y: 1, Z: 1}
	if err := recorder.Dispatch(kernel, bindings, groups); err != nil {
		t.Fatalf("Dispatch: %v", err)
	}
	if err := submitAndWait(recorder); err != nil {
		t.Fatalf("submit recorded fill and dispatch: %v", err)
	}
	checkValues := func(want []uint32) {
		t.Helper()
		result, err := values.Bytes()
		if err != nil {
			t.Fatalf("Bytes: %v", err)
		}
		for index, expected := range want {
			if got := binary.LittleEndian.Uint32(result[index*4:]); got != expected {
				t.Fatalf("result %d = %d, want %d", index, got, expected)
			}
		}
	}
	checkValues([]uint32{3, 6, 9, 12})

	uploader, err := device.NewRecorder()
	if err != nil {
		t.Fatalf("NewRecorder: %v", err)
	}
	defer uploader.Close()
	encoded := make([]byte, 16)
	binary.LittleEndian.PutUint32(encoded[0:], 3)
	binary.LittleEndian.PutUint32(encoded[4:], 7)
	if err := uploader.Upload(parameters, 0, encoded); err != nil {
		t.Fatalf("parameter Upload: %v", err)
	}
	if err := submitAndWait(uploader); err != nil {
		t.Fatalf("submit recorded upload: %v", err)
	}
	if err := device.DispatchAndWait(kernel, bindings, groups); err != nil {
		t.Fatalf("DispatchAndWait: %v", err)
	}
	checkValues([]uint32{7, 10, 13, 16})
}

func TestKernelFullSubgroupsDirectVulkan(t *testing.T) {
	device, err := Open()
	if err != nil {
		t.Skipf("direct Vulkan device unavailable: %v", err)
	}
	defer device.Close()

	const invocations = 64
	limits := device.Info().Limits
	if limits.SubgroupSize == 0 || invocations%limits.SubgroupSize != 0 {
		t.Skipf("subgroup size %d does not divide the %d-invocation workgroup",
			limits.SubgroupSize, invocations)
	}
	kernel, err := device.NewKernel(KernelOptions{
		WGSL:                 testshaders.FullSubgroupLane,
		Bindings:             []BindingLayout{{Binding: 0, Access: BufferReadWrite}},
		RequireFullSubgroups: true,
	})
	// Only a device that cannot guarantee full subgroups is a reason to skip,
	// and Limits must have said so before the kernel was built. Any other
	// failure is a defect in the shader, the feature chain, or pipeline
	// creation and must fail the test.
	if errors.Is(err, ErrFullSubgroupsUnsupported) {
		if limits.FullSubgroupsSupported {
			t.Fatal("Limits reported full subgroup support but NewKernel refused it")
		}
		t.Skipf("device %q cannot guarantee full subgroups", device.Info().AdapterName)
	}
	if err != nil {
		t.Fatalf("NewKernel: %v", err)
	}
	if !limits.FullSubgroupsSupported {
		t.Fatal("Limits reported no full subgroup support but NewKernel succeeded")
	}
	defer kernel.Close()

	buffer, err := device.NewBuffer(invocations * 4)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	defer buffer.Close()
	bindings, err := kernel.NewBindings(BindBuffer(0, buffer))
	if err != nil {
		t.Fatalf("NewBindings: %v", err)
	}
	defer bindings.Close()
	if err := device.DispatchAndWait(kernel, bindings, Workgroups{X: 1, Y: 1, Z: 1}); err != nil {
		t.Fatalf("DispatchAndWait: %v", err)
	}

	results, err := buffer.Bytes()
	if err != nil {
		t.Fatalf("Bytes: %v", err)
	}
	// Full subgroups make both the derived subgroup index and the lane
	// identifier follow from the local invocation index.
	for index := range uint32(invocations) {
		want := index/limits.SubgroupSize*1000 + index%limits.SubgroupSize
		if got := binary.LittleEndian.Uint32(results[index*4:]); got != want {
			t.Fatalf("invocation %d reported %d, want %d at subgroup size %d",
				index, got, want, limits.SubgroupSize)
		}
	}
}

func TestKernelRequiredSubgroupSizeDirectVulkan(t *testing.T) {
	device, err := Open()
	if err != nil {
		t.Skipf("direct Vulkan device unavailable: %v", err)
	}
	defer device.Close()

	const invocations = 64
	limits := device.Info().Limits
	// The device reports the range it accepts, so pin its minimum. A workgroup
	// must divide into whole subgroups, which the minimum always satisfies here.
	size := limits.MinSubgroupSize
	if size == 0 || invocations%size != 0 {
		t.Skipf("subgroup size %d does not divide the %d-invocation workgroup", size, invocations)
	}
	kernel, err := device.NewKernel(KernelOptions{
		WGSL:                 testshaders.SubgroupSizeReport,
		Bindings:             []BindingLayout{{Binding: 0, Access: BufferReadWrite}},
		RequiredSubgroupSize: size,
	})
	if errors.Is(err, ErrRequiredSubgroupSizeUnsupported) {
		if limits.RequiredSubgroupSizeSupported {
			t.Fatal("Limits reported required subgroup size support but NewKernel refused it")
		}
		t.Skipf("device %q cannot pin a compute subgroup size", device.Info().AdapterName)
	}
	if err != nil {
		t.Fatalf("NewKernel: %v", err)
	}
	defer kernel.Close()
	if !limits.RequiredSubgroupSizeSupported {
		t.Fatal("Limits reported no required subgroup size support but NewKernel succeeded")
	}

	buffer, err := device.NewBuffer(invocations * 4)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	defer buffer.Close()
	bindings, err := kernel.NewBindings(BindBuffer(0, buffer))
	if err != nil {
		t.Fatalf("NewBindings: %v", err)
	}
	defer bindings.Close()
	if err := device.DispatchAndWait(kernel, bindings, Workgroups{X: 1, Y: 1, Z: 1}); err != nil {
		t.Fatalf("DispatchAndWait: %v", err)
	}
	results, err := buffer.Bytes()
	if err != nil {
		t.Fatalf("Bytes: %v", err)
	}
	for index := range uint32(invocations) {
		if got := binary.LittleEndian.Uint32(results[index*4:]); got != size {
			t.Fatalf("invocation %d observed subgroup size %d, want the pinned %d", index, got, size)
		}
	}
}

func TestNewKernelValidatesRequiredSubgroupSize(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	var cleanup []string
	operations := fakeKernelOperations("", &cleanup)
	var chained *vk.PipelineShaderStageRequiredSubgroupSizeCreateInfo
	pipelineCalls := 0
	operations.createComputePipelines = func(
		_ *vk.DeviceFuncs, _ vk.Device, _ vk.PipelineCache, infos []vk.ComputePipelineCreateInfo,
	) ([]vk.Pipeline, error) {
		pipelineCalls++
		chained = nil
		if next := infos[0].Stage.PNext; next != nil {
			chained = (*vk.PipelineShaderStageRequiredSubgroupSizeCreateInfo)(next)
		}
		return []vk.Pipeline{4}, nil
	}
	device.state.kernelOps = operations
	device.info.Limits.MinSubgroupSize = 8
	device.info.Limits.MaxSubgroupSize = 32
	options := KernelOptions{
		WGSL:                 testshaders.DoubleKernel,
		Bindings:             []BindingLayout{{Binding: 0, Access: BufferReadOnly}},
		RequiredSubgroupSize: 16,
	}

	if _, err := device.NewKernel(options); !errors.Is(err, ErrRequiredSubgroupSizeUnsupported) {
		t.Fatalf("unsupported device error = %v, want ErrRequiredSubgroupSizeUnsupported", err)
	}
	if pipelineCalls != 0 {
		t.Fatalf("unsupported request created %d pipelines", pipelineCalls)
	}

	device.state.subgroupSizeControl = true
	device.state.subgroupSizeStages = vk.ShaderStageComputeBit
	invalid := []struct {
		name string
		size uint32
	}{
		{name: "not a power of two", size: 12},
		{name: "below the minimum", size: 4},
		{name: "above the maximum", size: 64},
	}
	for _, test := range invalid {
		t.Run(test.name, func(t *testing.T) {
			rejected := options
			rejected.RequiredSubgroupSize = test.size
			kernel, err := device.NewKernel(rejected)
			if err == nil {
				_ = kernel.Close()
				t.Fatal("invalid required subgroup size succeeded")
			}
			if errors.Is(err, ErrRequiredSubgroupSizeUnsupported) {
				t.Fatalf("validation error = %v, want a plain validation failure", err)
			}
		})
	}
	if pipelineCalls != 0 {
		t.Fatalf("invalid sizes created %d pipelines", pipelineCalls)
	}

	kernel, err := device.NewKernel(options)
	if err != nil {
		t.Fatalf("NewKernel: %v", err)
	}
	defer kernel.Close()
	if chained == nil {
		t.Fatal("pipeline creation received no required subgroup size structure")
	}
	if chained.SType != vk.StructureTypePipelineShaderStageRequiredSubgroupSizeCreateInfo {
		t.Fatalf("chained sType = %d", chained.SType)
	}
	if chained.RequiredSubgroupSize != 16 {
		t.Fatalf("chained size = %d, want 16", chained.RequiredSubgroupSize)
	}

	options.RequiredSubgroupSize = 0
	plain, err := device.NewKernel(options)
	if err != nil {
		t.Fatalf("unpinned NewKernel: %v", err)
	}
	defer plain.Close()
	if chained != nil {
		t.Fatalf("unpinned kernel chained %+v, want no structure", *chained)
	}
}

// A pinned subgroup size bounds the workgroup at the required size times
// maxComputeWorkgroupSubgroups invocations. NewKernel refuses a larger
// workgroup before it creates any Vulkan object and names every number of the
// bound in its error.
func TestNewKernelRefusesPinnedWorkgroupOverBound(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	var cleanup []string
	operations := fakeKernelOperations("", &cleanup)
	shaderModules := 0
	createShaderModule := operations.createShaderModule
	operations.createShaderModule = func(
		functions *vk.DeviceFuncs, handle vk.Device, info *vk.ShaderModuleCreateInfo,
	) (vk.ShaderModule, error) {
		shaderModules++
		return createShaderModule(functions, handle, info)
	}
	device.state.kernelOps = operations
	device.state.subgroupSizeControl = true
	device.state.subgroupSizeStages = vk.ShaderStageComputeBit
	device.info.Limits.MinSubgroupSize = 32
	device.info.Limits.MaxSubgroupSize = 32
	device.info.Limits.MaxComputeWorkgroupSubgroups = 4
	pinned := func(wgsl, entryPoint string, size uint32) KernelOptions {
		return KernelOptions{
			WGSL:                 wgsl,
			EntryPoint:           entryPoint,
			Bindings:             []BindingLayout{{Binding: 0, Access: BufferReadWrite}},
			RequiredSubgroupSize: size,
		}
	}

	_, err := device.NewKernel(pinned(testshaders.PinnedWorkgroups, "size256", 32))
	if err == nil {
		t.Fatal("workgroup of 256 invocations passed a bound of 128")
	}
	if errors.Is(err, ErrRequiredSubgroupSizeUnsupported) {
		t.Fatalf("bound error = %v, want a plain validation failure", err)
	}
	want := "vulki: workgroup size 256x1x1 has 256 invocations, more than the 128 allowed" +
		" by required subgroup size 32 times maxComputeWorkgroupSubgroups 4"
	if err.Error() != want {
		t.Fatalf("bound error = %q, want %q", err, want)
	}
	// A 64-bit product of these dimensions wraps to zero.
	if _, err := device.NewKernel(pinned(testshaders.OverflowingWorkgroup, "main", 32)); err == nil ||
		!strings.Contains(err.Error(), "exceeds the 128 invocations allowed") {
		t.Fatalf("overflowing workgroup error = %v, want invocation bound failure", err)
	}
	if shaderModules != 0 {
		t.Fatalf("refused kernel created %d shader modules", shaderModules)
	}

	for _, entryPoint := range []string{"size128", "size16x8", "size64"} {
		kernel, err := device.NewKernel(pinned(testshaders.PinnedWorkgroups, entryPoint, 32))
		if err != nil {
			t.Fatalf("%s within the bound: %v", entryPoint, err)
		}
		if err := kernel.Close(); err != nil {
			t.Fatalf("%s Close: %v", entryPoint, err)
		}
	}

	// The override's default of 8 sets the workgroup size, so the check must
	// read the size after substitution rather than from the WGSL text.
	device.info.Limits.MinSubgroupSize = 4
	device.info.Limits.MaxSubgroupSize = 4
	device.info.Limits.MaxComputeWorkgroupSubgroups = 1
	_, err = device.NewKernel(pinned(testshaders.OverrideWorkgroup, "", 4))
	if err == nil || !strings.Contains(err.Error(), "workgroup size 8x1x1 has 8 invocations, more than the 4") {
		t.Fatalf("override-sized workgroup error = %v, want the bound of 4 exceeded by 8", err)
	}
	// An Overrides value sizes the workgroup the same way: 4 fits, 5 does not.
	fitting := pinned(testshaders.OverrideWorkgroup, "", 4)
	fitting.Overrides = map[string]float64{"S": 4}
	kernel, err := device.NewKernel(fitting)
	if err != nil {
		t.Fatalf("override-valued workgroup at the bound: %v", err)
	}
	if err := kernel.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	oversized := pinned(testshaders.OverrideWorkgroup, "", 4)
	oversized.Overrides = map[string]float64{"S": 5}
	if _, err := device.NewKernel(oversized); err == nil ||
		!strings.Contains(err.Error(), "workgroup size 5x1x1 has 5 invocations, more than the 4") {
		t.Fatalf("override-valued workgroup error = %v, want the bound of 4 exceeded by 5", err)
	}

	// A device that reports no bound leaves the check to the driver, and an
	// unpinned kernel is not bounded by it.
	device.info.Limits.MinSubgroupSize = 32
	device.info.Limits.MaxSubgroupSize = 32
	device.info.Limits.MaxComputeWorkgroupSubgroups = 0
	unknown, err := device.NewKernel(pinned(testshaders.PinnedWorkgroups, "size256", 32))
	if err != nil {
		t.Fatalf("NewKernel without a reported bound: %v", err)
	}
	if err := unknown.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	device.info.Limits.MaxComputeWorkgroupSubgroups = 4
	unpinned, err := device.NewKernel(pinned(testshaders.PinnedWorkgroups, "size256", 0))
	if err != nil {
		t.Fatalf("unpinned NewKernel: %v", err)
	}
	if err := unpinned.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
}

// Full subgroups require the workgroup's X size to be a multiple of the pinned
// subgroup size, or of Limits.SubgroupSize when none is pinned
// (VUID-VkPipelineShaderStageCreateInfo-pNext-02757 and -flags-02759). The
// 16x8 workgroup holds 128 invocations, a multiple of 32, but its X size is
// not. NewKernel refuses it before it creates any Vulkan object.
func TestNewKernelRefusesFullSubgroupsWithMisalignedX(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	var cleanup []string
	operations := fakeKernelOperations("", &cleanup)
	shaderModules := 0
	createShaderModule := operations.createShaderModule
	operations.createShaderModule = func(
		functions *vk.DeviceFuncs, handle vk.Device, info *vk.ShaderModuleCreateInfo,
	) (vk.ShaderModule, error) {
		shaderModules++
		return createShaderModule(functions, handle, info)
	}
	device.state.kernelOps = operations
	device.state.fullSubgroups = true
	device.state.subgroupSizeControl = true
	device.state.subgroupSizeStages = vk.ShaderStageComputeBit
	device.info.Limits.SubgroupSize = 32
	device.info.Limits.MinSubgroupSize = 16
	device.info.Limits.MaxSubgroupSize = 32
	device.info.Limits.MaxComputeWorkgroupSubgroups = 8
	full := func(entryPoint string, size uint32) KernelOptions {
		return KernelOptions{
			WGSL:                 testshaders.PinnedWorkgroups,
			EntryPoint:           entryPoint,
			Bindings:             []BindingLayout{{Binding: 0, Access: BufferReadWrite}},
			RequireFullSubgroups: true,
			RequiredSubgroupSize: size,
		}
	}

	for _, size := range []uint32{32, 0} {
		_, err := device.NewKernel(full("size16x8", size))
		want := "vulki: workgroup X dimension 16 must be a multiple of subgroup size 32 for full subgroups"
		if err == nil || err.Error() != want {
			t.Fatalf("pinned size %d: misaligned error = %v, want %q", size, err, want)
		}
	}
	if shaderModules != 0 {
		t.Fatalf("refused kernels created %d shader modules", shaderModules)
	}

	for _, test := range []struct {
		entryPoint string
		size       uint32
	}{{"size16x8", 16}, {"size64", 32}, {"size64", 0}} {
		kernel, err := device.NewKernel(full(test.entryPoint, test.size))
		if err != nil {
			t.Fatalf("%s pinned to %d: %v", test.entryPoint, test.size, err)
		}
		if err := kernel.Close(); err != nil {
			t.Fatalf("Close: %v", err)
		}
	}
}

// The bound holds on real devices: a workgroup exactly at the pinned size
// times maxComputeWorkgroupSubgroups creates and runs every invocation, and a
// larger one is refused before it reaches the driver.
func TestKernelPinnedWorkgroupBoundDirectVulkan(t *testing.T) {
	device, err := Open()
	if err != nil {
		t.Skipf("direct Vulkan device unavailable: %v", err)
	}
	defer device.Close()

	limits := device.Info().Limits
	if !limits.RequiredSubgroupSizeSupported {
		t.Skipf("device %q cannot pin a compute subgroup size", device.Info().AdapterName)
	}
	size := limits.MinSubgroupSize
	bound := uint64(size) * uint64(limits.MaxComputeWorkgroupSubgroups)
	if bound == 0 {
		t.Fatal("device supports a pinned subgroup size but reports no workgroup bound")
	}
	entryPoints := map[uint64]string{64: "size64", 128: "size128", 256: "size256", 512: "size512", 1024: "size1024"}
	atBound, ok := entryPoints[bound]
	if !ok || bound > uint64(limits.MaxComputeWorkGroupInvocations) {
		t.Skipf("bound %d invocations at subgroup size %d has no test entry point within the device limit %d",
			bound, size, limits.MaxComputeWorkGroupInvocations)
	}
	options := KernelOptions{
		WGSL:                 testshaders.PinnedWorkgroups,
		EntryPoint:           atBound,
		Bindings:             []BindingLayout{{Binding: 0, Access: BufferReadWrite}},
		RequiredSubgroupSize: size,
	}
	kernel, err := device.NewKernel(options)
	if err != nil {
		t.Fatalf("NewKernel at the bound of %d invocations: %v", bound, err)
	}
	defer kernel.Close()
	counter, err := device.NewBuffer(4)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	defer counter.Close()
	if err := counter.Upload(make([]byte, 4)); err != nil {
		t.Fatalf("Upload: %v", err)
	}
	bindings, err := kernel.NewBindings(BindBuffer(0, counter))
	if err != nil {
		t.Fatalf("NewBindings: %v", err)
	}
	defer bindings.Close()
	if err := device.DispatchAndWait(kernel, bindings, Workgroups{X: 1, Y: 1, Z: 1}); err != nil {
		t.Fatalf("DispatchAndWait: %v", err)
	}
	result, err := counter.Bytes()
	if err != nil {
		t.Fatalf("Bytes: %v", err)
	}
	if got := binary.LittleEndian.Uint32(result); uint64(got) != bound {
		t.Fatalf("workgroup at the bound ran %d invocations, want %d", got, bound)
	}

	// Twice the bound, from the same module when it has such an entry point.
	above := KernelOptions{
		WGSL:                 testshaders.OversizedWorkgroup,
		EntryPoint:           "main",
		Bindings:             options.Bindings,
		RequiredSubgroupSize: size,
	}
	if entryPoint, ok := entryPoints[2*bound]; ok {
		above.WGSL, above.EntryPoint = testshaders.PinnedWorkgroups, entryPoint
	}
	refused, err := device.NewKernel(above)
	if err == nil {
		_ = refused.Close()
		t.Fatalf("NewKernel above the bound of %d invocations succeeded", bound)
	}
	if !strings.Contains(err.Error(), fmt.Sprintf("more than the %d allowed by required subgroup size %d", bound, size)) {
		t.Fatalf("above-bound error = %v", err)
	}
	t.Logf("adapter %q: pinned subgroup size %d, bound %d invocations; %s ran, %q refused: %v",
		device.Info().AdapterName, size, bound, atBound, above.EntryPoint, err)
}

// overrideArrayResult dispatches a kernel built from testshaders.OverrideArray
// and returns N plus BIAS and the observed workgroup array length.
func overrideArrayResult(t *testing.T, device *Device, kernel *Kernel) (uint32, uint32) {
	t.Helper()
	results, err := device.NewBuffer(8)
	if err != nil {
		t.Fatalf("results NewBuffer: %v", err)
	}
	defer results.Close()
	probe, err := device.NewBuffer(4)
	if err != nil {
		t.Fatalf("probe NewBuffer: %v", err)
	}
	defer probe.Close()
	if err := results.Upload(make([]byte, 8)); err != nil {
		t.Fatalf("results Upload: %v", err)
	}
	if err := probe.Upload(binary.LittleEndian.AppendUint32(nil, math.MaxUint32)); err != nil {
		t.Fatalf("probe Upload: %v", err)
	}
	bindings, err := kernel.NewBindings(BindBuffer(0, results), BindBuffer(1, probe))
	if err != nil {
		t.Fatalf("NewBindings: %v", err)
	}
	defer bindings.Close()
	if err := device.DispatchAndWait(kernel, bindings, Workgroups{X: 1, Y: 1, Z: 1}); err != nil {
		t.Fatalf("DispatchAndWait: %v", err)
	}
	raw, err := results.Bytes()
	if err != nil {
		t.Fatalf("Bytes: %v", err)
	}
	return binary.LittleEndian.Uint32(raw), binary.LittleEndian.Uint32(raw[4:])
}

var overrideArrayBindings = []BindingLayout{
	{Binding: 0, Access: BufferReadWrite},
	{Binding: 1, Access: BufferReadOnly},
}

// An override without a default sizes a workgroup array, and the kernel
// observes both the value and the array length it was created with. Two
// kernels from one source with different values coexist.
func TestKernelOverridesDirectVulkan(t *testing.T) {
	device, err := Open()
	if err != nil {
		t.Skipf("direct Vulkan device unavailable: %v", err)
	}
	defer device.Close()

	first, err := device.NewKernel(KernelOptions{
		WGSL:      testshaders.OverrideArray,
		Bindings:  overrideArrayBindings,
		Overrides: map[string]float64{"N": 37},
	})
	if err != nil {
		t.Fatalf("NewKernel N=37: %v", err)
	}
	defer first.Close()
	second, err := device.NewKernel(KernelOptions{
		WGSL:      testshaders.OverrideArray,
		Bindings:  overrideArrayBindings,
		Overrides: map[string]float64{"N": 64, "BIAS": 1000},
	})
	if err != nil {
		t.Fatalf("NewKernel N=64: %v", err)
	}
	defer second.Close()

	if value, length := overrideArrayResult(t, device, first); value != 37 || length != 37 {
		t.Fatalf("N=37 kernel read N %d and array length %d, want 37 twice", value, length)
	}
	if value, length := overrideArrayResult(t, device, second); value != 1064 || length != 64 {
		t.Fatalf("N=64 BIAS=1000 kernel read N+BIAS %d and array length %d, want 1064 and 64", value, length)
	}
	// The first kernel keeps its own values after the second was created.
	if value, length := overrideArrayResult(t, device, first); value != 37 || length != 37 {
		t.Fatalf("N=37 kernel read N %d and array length %d after the second, want 37 twice", value, length)
	}
}

func TestKernelOverrideWorkgroupSizeDirectVulkan(t *testing.T) {
	device, err := Open()
	if err != nil {
		t.Skipf("direct Vulkan device unavailable: %v", err)
	}
	defer device.Close()

	kernel, err := device.NewKernel(KernelOptions{
		WGSL:      testshaders.OverrideWorkgroup,
		Bindings:  []BindingLayout{{Binding: 0, Access: BufferReadWrite}},
		Overrides: map[string]float64{"S": 16},
	})
	if err != nil {
		t.Fatalf("NewKernel: %v", err)
	}
	defer kernel.Close()
	values, err := device.NewBuffer(32 * 4)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	defer values.Close()
	if err := values.Upload(make([]byte, 32*4)); err != nil {
		t.Fatalf("Upload: %v", err)
	}
	bindings, err := kernel.NewBindings(BindBuffer(0, values))
	if err != nil {
		t.Fatalf("NewBindings: %v", err)
	}
	defer bindings.Close()
	if err := device.DispatchAndWait(kernel, bindings, Workgroups{X: 1, Y: 1, Z: 1}); err != nil {
		t.Fatalf("DispatchAndWait: %v", err)
	}
	raw, err := values.Bytes()
	if err != nil {
		t.Fatalf("Bytes: %v", err)
	}
	// One workgroup of 16 invocations writes S to the first 16 elements.
	for index := range uint32(32) {
		want := uint32(0)
		if index < 16 {
			want = 16
		}
		if got := binary.LittleEndian.Uint32(raw[4*index:]); got != want {
			t.Fatalf("values[%d] = %d, want %d", index, got, want)
		}
	}
}

// Override failures surface from NewKernel with the shader errors and the
// key, before any Vulkan object is created.
func TestNewKernelReportsOverrideErrors(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	var cleanup []string
	operations := fakeKernelOperations("", &cleanup)
	shaderModules := 0
	createShaderModule := operations.createShaderModule
	operations.createShaderModule = func(
		functions *vk.DeviceFuncs, handle vk.Device, info *vk.ShaderModuleCreateInfo,
	) (vk.ShaderModule, error) {
		shaderModules++
		return createShaderModule(functions, handle, info)
	}
	device.state.kernelOps = operations

	tests := []struct {
		name      string
		overrides map[string]float64
		key       string
		want      error
	}{
		{name: "missing value", key: "N", want: shader.ErrOverrideMissingValue},
		{name: "missing value beside another key", overrides: map[string]float64{"BIAS": 1}, key: "N", want: shader.ErrOverrideMissingValue},
		{name: "unknown key", overrides: map[string]float64{"N": 37, "LENGTH": 1}, key: "LENGTH", want: shader.ErrOverrideNotFound},
		{name: "out of range", overrides: map[string]float64{"N": -1}, key: "N", want: shader.ErrOverrideValueOutOfRange},
		{name: "not finite", overrides: map[string]float64{"N": math.Inf(-1)}, key: "N", want: shader.ErrOverrideValueNotFinite},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			_, err := device.NewKernel(KernelOptions{
				WGSL:      testshaders.OverrideArray,
				Bindings:  overrideArrayBindings,
				Overrides: test.overrides,
			})
			if !errors.Is(err, test.want) {
				t.Fatalf("NewKernel error = %v, want %v", err, test.want)
			}
			var compileErr *shader.CompileError
			if !errors.As(err, &compileErr) || compileErr.Key != test.key {
				t.Fatalf("NewKernel error = %v, want a shader.CompileError for key %q", err, test.key)
			}
			if !strings.Contains(err.Error(), test.key) {
				t.Fatalf("NewKernel error %q does not name %q", err, test.key)
			}
		})
	}
	if shaderModules != 0 {
		t.Fatalf("failed kernels created %d shader modules", shaderModules)
	}

	kernel, err := device.NewKernel(KernelOptions{
		WGSL:      testshaders.OverrideArray,
		Bindings:  overrideArrayBindings,
		Overrides: map[string]float64{"N": 37},
	})
	if err != nil {
		t.Fatalf("NewKernel with N: %v", err)
	}
	if err := kernel.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
}

func TestKernelBindingValidationRejectsWrongOwner(t *testing.T) {
	first, _, _ := fakeBufferDevice("")
	second, _, _ := fakeBufferDevice("")
	kernel := &Kernel{
		device:  first,
		layouts: map[uint32]BufferAccess{0: BufferReadOnly},
	}
	buffer := &Buffer{device: second, size: 4, buffer: 1}
	if _, err := kernel.NewBindings(BindBuffer(0, buffer)); err == nil {
		t.Fatal("binding a buffer from another device succeeded")
	}
}

func TestKernelOptionsRejectInvalidLayoutsBeforeCompilation(t *testing.T) {
	var device Device
	if _, err := device.NewKernel(KernelOptions{}); err == nil {
		t.Fatal("empty kernel succeeded")
	}
	if _, err := device.NewKernel(KernelOptions{
		WGSL: "invalid but must not be compiled",
		Bindings: []BindingLayout{
			{Binding: 2, Access: BufferReadOnly},
			{Binding: 2, Access: BufferReadWrite},
		},
	}); err == nil {
		t.Fatal("duplicate kernel layout succeeded")
	}
	if _, err := device.NewKernel(KernelOptions{
		WGSL:     "invalid but must not be compiled",
		Bindings: []BindingLayout{{Binding: 0, Access: BufferAccess(99)}},
	}); err == nil {
		t.Fatal("invalid buffer access succeeded")
	}
}

func TestNewKernelCleansPartialResources(t *testing.T) {
	tests := []struct {
		failure string
		want    []string
	}{
		{failure: "shader"},
		{failure: "descriptor", want: []string{"shader:1"}},
		{failure: "layout", want: []string{"descriptor:2", "shader:1"}},
		{failure: "pipeline", want: []string{"layout:3", "descriptor:2", "shader:1"}},
	}

	for _, test := range tests {
		t.Run(test.failure, func(t *testing.T) {
			device, _, _ := fakeBufferDevice("")
			var cleanup []string
			device.state.kernelOps = fakeKernelOperations(test.failure, &cleanup)
			kernel, err := device.NewKernel(KernelOptions{
				WGSL:     testshaders.DoubleKernel,
				Bindings: []BindingLayout{{Binding: 0, Access: BufferReadOnly}},
			})
			if err == nil {
				if kernel != nil {
					_ = kernel.Close()
				}
				t.Fatal("NewKernel succeeded")
			}
			if kernel != nil {
				t.Fatalf("kernel = %#v, want nil", kernel)
			}
			if !reflect.DeepEqual(cleanup, test.want) {
				t.Fatalf("cleanup = %v, want %v", cleanup, test.want)
			}
		})
	}
}

func TestNewKernelRequiresFullSubgroupSupport(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	var cleanup []string
	operations := fakeKernelOperations("", &cleanup)
	var recordedFlags vk.PipelineShaderStageCreateFlags
	pipelineCalls := 0
	operations.createComputePipelines = func(
		_ *vk.DeviceFuncs, _ vk.Device, _ vk.PipelineCache, infos []vk.ComputePipelineCreateInfo,
	) ([]vk.Pipeline, error) {
		pipelineCalls++
		recordedFlags = infos[0].Stage.Flags
		return []vk.Pipeline{4}, nil
	}
	device.state.kernelOps = operations
	options := KernelOptions{
		WGSL:                 testshaders.DoubleKernel,
		Bindings:             []BindingLayout{{Binding: 0, Access: BufferReadOnly}},
		RequireFullSubgroups: true,
	}

	if _, err := device.NewKernel(options); !errors.Is(err, ErrFullSubgroupsUnsupported) {
		t.Fatalf("unsupported full-subgroup kernel error = %v, want ErrFullSubgroupsUnsupported", err)
	}
	if pipelineCalls != 0 || len(cleanup) != 0 {
		t.Fatalf("unsupported request created resources: pipelines=%d cleanup=%v", pipelineCalls, cleanup)
	}

	device.state.fullSubgroups = true
	kernel, err := device.NewKernel(options)
	if err != nil {
		t.Fatalf("NewKernel: %v", err)
	}
	defer kernel.Close()
	if recordedFlags&vk.PipelineShaderStageCreateRequireFullSubgroupsBit == 0 {
		t.Fatalf("stage flags = %#x, want the full-subgroups bit", recordedFlags)
	}

	options.RequireFullSubgroups = false
	plain, err := device.NewKernel(options)
	if err != nil {
		t.Fatalf("plain NewKernel: %v", err)
	}
	defer plain.Close()
	if recordedFlags != 0 {
		t.Fatalf("stage flags without the option = %#x, want 0", recordedFlags)
	}
}

func TestNewBindingsCleansPoolAndReferences(t *testing.T) {
	for _, failure := range []string{"pool", "sets"} {
		t.Run(failure, func(t *testing.T) {
			device, _, _ := fakeBufferDevice("")
			var cleanup []string
			device.state.kernelOps = fakeKernelOperations(failure, &cleanup)
			kernel := &Kernel{
				device:           device,
				descriptorLayout: 2,
				layouts:          map[uint32]BufferAccess{0: BufferReadOnly},
			}
			buffer, err := device.NewBuffer(4)
			if err != nil {
				t.Fatalf("NewBuffer: %v", err)
			}

			bindings, err := kernel.NewBindings(BindBuffer(0, buffer))
			if err == nil {
				if bindings != nil {
					_ = bindings.Close()
				}
				t.Fatal("NewBindings succeeded")
			}
			if bindings != nil {
				t.Fatalf("bindings = %#v, want nil", bindings)
			}
			if kernel.bindingSets != 0 || buffer.references != 0 {
				t.Fatalf("references after failure: kernel=%d buffer=%d", kernel.bindingSets, buffer.references)
			}
			if failure == "sets" {
				want := []string{"pool:5"}
				if !reflect.DeepEqual(cleanup, want) {
					t.Fatalf("cleanup = %v, want %v", cleanup, want)
				}
			}
			if err := buffer.Close(); err != nil {
				t.Fatalf("buffer Close after failed bindings: %v", err)
			}
		})
	}
}

func TestNewBindingsTracksSubmissionAccess(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	var cleanup []string
	device.state.kernelOps = fakeKernelOperations("", &cleanup)
	kernel := &Kernel{
		device:           device,
		descriptorLayout: 2,
		layouts: map[uint32]BufferAccess{
			0: BufferReadOnly,
			1: BufferReadWrite,
		},
	}
	readBuffer, err := device.NewBuffer(4)
	if err != nil {
		t.Fatalf("new read buffer: %v", err)
	}
	writeBuffer, err := device.NewBuffer(4)
	if err != nil {
		t.Fatalf("new write buffer: %v", err)
	}
	bindings, err := kernel.NewBindings(
		BindBuffer(1, writeBuffer),
		BindBuffer(0, readBuffer),
	)
	if err != nil {
		t.Fatalf("NewBindings: %v", err)
	}
	want := map[*Buffer]submissionAccess{
		readBuffer:  submissionRead,
		writeBuffer: submissionWrite,
	}
	if len(bindings.resources) != len(want) {
		t.Fatalf("submission resources = %v, want %d entries", bindings.resources, len(want))
	}
	for _, resource := range bindings.resources {
		if access, ok := want[resource.buffer]; !ok || resource.access != access {
			t.Fatalf("submission resource = %#v, want accesses %v", resource, want)
		}
	}
	if err := bindings.Close(); err != nil {
		t.Fatalf("bindings Close: %v", err)
	}
	if err := readBuffer.Close(); err != nil {
		t.Fatalf("read buffer Close: %v", err)
	}
	if err := writeBuffer.Close(); err != nil {
		t.Fatalf("write buffer Close: %v", err)
	}
}

func TestUniformBindingsUseUniformDescriptorsAndReadHazards(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	device.info.Limits.MaxUniformBufferSize = 64
	var cleanup []string
	operations := fakeKernelOperations("", &cleanup)
	var layouts []vk.DescriptorSetLayoutBinding
	operations.createDescriptorLayout = func(
		_ *vk.DeviceFuncs, _ vk.Device, info *vk.DescriptorSetLayoutCreateInfo,
	) (vk.DescriptorSetLayout, error) {
		layouts = append(layouts, unsafe.Slice(info.PBindings, int(info.BindingCount))...)
		return 2, nil
	}
	var poolSizes []vk.DescriptorPoolSize
	operations.createDescriptorPool = func(
		_ *vk.DeviceFuncs, _ vk.Device, info *vk.DescriptorPoolCreateInfo,
	) (vk.DescriptorPool, error) {
		poolSizes = append(poolSizes, unsafe.Slice(info.PPoolSizes, int(info.PoolSizeCount))...)
		return 5, nil
	}
	var writes []vk.WriteDescriptorSet
	operations.writeDescriptorSets = func(_ *vk.DeviceFuncs, _ vk.Device, recorded []vk.WriteDescriptorSet) {
		writes = append(writes, recorded...)
	}
	device.state.kernelOps = operations

	kernel, err := device.NewKernel(KernelOptions{
		WGSL: testshaders.UniformParameter,
		Bindings: []BindingLayout{
			{Binding: 0, Access: BufferUniform},
			{Binding: 1, Access: BufferReadWrite},
		},
	})
	if err != nil {
		t.Fatalf("NewKernel: %v", err)
	}
	defer kernel.Close()
	parameters, err := device.NewBuffer(16)
	if err != nil {
		t.Fatalf("parameter NewBuffer: %v", err)
	}
	defer parameters.Close()
	values, err := device.NewBuffer(16)
	if err != nil {
		t.Fatalf("values NewBuffer: %v", err)
	}
	defer values.Close()
	bindings, err := kernel.NewBindings(BindBuffer(1, values), BindBuffer(0, parameters))
	if err != nil {
		t.Fatalf("NewBindings: %v", err)
	}
	defer bindings.Close()

	layoutTypes := make(map[uint32]vk.DescriptorType, len(layouts))
	for _, layout := range layouts {
		layoutTypes[layout.Binding] = layout.DescriptorType
	}
	if layoutTypes[0] != vk.DescriptorTypeUniformBuffer || layoutTypes[1] != vk.DescriptorTypeStorageBuffer {
		t.Fatalf("layout descriptor types = %v", layoutTypes)
	}
	writeTypes := make(map[uint32]vk.DescriptorType, len(writes))
	for _, write := range writes {
		writeTypes[write.DstBinding] = write.DescriptorType
	}
	if writeTypes[0] != vk.DescriptorTypeUniformBuffer || writeTypes[1] != vk.DescriptorTypeStorageBuffer {
		t.Fatalf("write descriptor types = %v", writeTypes)
	}
	poolCounts := make(map[vk.DescriptorType]uint32, len(poolSizes))
	for _, size := range poolSizes {
		poolCounts[size.Type] = size.DescriptorCount
	}
	if poolCounts[vk.DescriptorTypeUniformBuffer] != 1 || poolCounts[vk.DescriptorTypeStorageBuffer] != 1 {
		t.Fatalf("descriptor pool counts = %v", poolCounts)
	}
	wantAccess := map[*Buffer]submissionAccess{parameters: submissionRead, values: submissionWrite}
	for _, resource := range bindings.resources {
		if resource.access != wantAccess[resource.buffer] {
			t.Fatalf("resource access = %d, want %d", resource.access, wantAccess[resource.buffer])
		}
	}

	var masks []vk.BufferMemoryBarrier
	device.state.ops.bufferBarriers = func(
		_ *vk.DeviceFuncs, _ vk.CommandBuffer, _, destination vk.PipelineStageFlags, barriers []vk.BufferMemoryBarrier,
	) {
		if destination == vk.PipelineStageComputeShaderBit {
			masks = append(masks, barriers...)
		}
	}
	device.state.kernelOps.bindPipeline = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineBindPoint, vk.Pipeline) {}
	device.state.kernelOps.bindDescriptorSets = func(
		*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineBindPoint, vk.PipelineLayout, uint32, []vk.DescriptorSet,
	) {
	}
	device.state.kernelOps.dispatch = func(*vk.DeviceFuncs, vk.CommandBuffer, uint32, uint32, uint32) {}

	if err := device.DispatchAndWait(kernel, bindings, Workgroups{X: 1, Y: 1, Z: 1}); err != nil {
		t.Fatalf("DispatchAndWait: %v", err)
	}
	for _, barrier := range masks {
		if barrier.Buffer == parameters.buffer &&
			barrier.SrcAccessMask&(vk.AccessShaderWriteBit|vk.AccessTransferWriteBit) ==
				(vk.AccessShaderWriteBit|vk.AccessTransferWriteBit) &&
			barrier.DstAccessMask&vk.AccessUniformReadBit != 0 {
			return
		}
	}
	t.Fatalf("blocking dispatch barriers omit uniform visibility: %v", masks)
}

func TestUniformBindingRejectsBufferAboveLimit(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	device.info.Limits.MaxUniformBufferSize = 8
	var cleanup []string
	device.state.kernelOps = fakeKernelOperations("", &cleanup)
	kernel := &Kernel{
		device:           device,
		descriptorLayout: 2,
		layouts:          map[uint32]BufferAccess{0: BufferUniform},
	}
	buffer, err := device.NewBuffer(16)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	defer buffer.Close()
	bindings, err := kernel.NewBindings(BindBuffer(0, buffer))
	if bindings != nil {
		_ = bindings.Close()
		t.Fatalf("NewBindings returned bindings for an oversized uniform buffer")
	}
	want := "vulki: binding 0 uniform buffer size 16 exceeds limit 8"
	if err == nil || err.Error() != want {
		t.Fatalf("NewBindings error = %v, want %q", err, want)
	}
	if kernel.bindingSets != 0 || buffer.references != 0 {
		t.Fatalf("references after rejection: kernel=%d buffer=%d", kernel.bindingSets, buffer.references)
	}
}

func TestDispatchRejectsInvalidResourcesAndWorkgroups(t *testing.T) {
	first, _, _ := fakeBufferDevice("")
	second, _, _ := fakeBufferDevice("")
	kernel := &Kernel{device: first}
	bindings := &BindingSet{device: first, kernel: kernel}
	if err := second.DispatchAndWait(kernel, bindings, Workgroups{X: 1, Y: 1, Z: 1}); err == nil {
		t.Fatal("wrong-device dispatch succeeded")
	}
	if err := first.DispatchAndWait(kernel, bindings, Workgroups{}); err == nil {
		t.Fatal("zero-workgroup dispatch succeeded")
	}
	first.info.Limits.MaxComputeWorkGroupCount = [3]uint32{1, 1, 1}
	if err := first.DispatchAndWait(kernel, bindings, Workgroups{X: 2, Y: 1, Z: 1}); err == nil {
		t.Fatal("oversized dispatch succeeded")
	}
}

func TestDispatchWaitFailureRetainsBindingsUntilDeviceClose(t *testing.T) {
	waitErr := errors.New("injected dispatch wait failure")
	device, _, _ := fakeBufferDevice("")
	buffer := &Buffer{device: device, references: 1}
	kernel := &Kernel{device: device, pipeline: 3, pipelineLayout: 4, bindingSets: 1}
	bindings := &BindingSet{
		device:    device,
		kernel:    kernel,
		set:       5,
		buffers:   []*Buffer{buffer},
		handles:   []vk.Buffer{6},
		resources: submissionResources{{buffer: buffer, access: submissionRead}},
	}
	var err error
	bindings.childID, err = device.addChild(bindings)
	if err != nil {
		t.Fatalf("add binding set: %v", err)
	}
	device.state.ops.createCommandPool = func(*vk.DeviceFuncs, vk.Device, *vk.CommandPoolCreateInfo) (vk.CommandPool, error) {
		return 20, nil
	}
	device.state.ops.allocateCommandBuffers = func(*vk.DeviceFuncs, vk.Device, *vk.CommandBufferAllocateInfo) ([]vk.CommandBuffer, error) {
		return []vk.CommandBuffer{21}, nil
	}
	device.state.ops.beginCommandBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, *vk.CommandBufferBeginInfo) error { return nil }
	device.state.ops.bufferBarriers = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineStageFlags, vk.PipelineStageFlags, []vk.BufferMemoryBarrier) {
	}
	device.state.ops.endCommandBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer) error { return nil }
	device.state.kernelOps.bindPipeline = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineBindPoint, vk.Pipeline) {}
	device.state.kernelOps.bindDescriptorSets = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineBindPoint, vk.PipelineLayout, uint32, []vk.DescriptorSet) {
	}
	device.state.kernelOps.dispatch = func(*vk.DeviceFuncs, vk.CommandBuffer, uint32, uint32, uint32) {}
	device.state.ops.createFence = func(*vk.DeviceFuncs, vk.Device, *vk.FenceCreateInfo) (vk.Fence, error) {
		return 22, nil
	}
	destroyedPools := 0
	destroyedFences := 0
	device.state.ops.destroyCommandPool = func(*vk.DeviceFuncs, vk.Device, vk.CommandPool) { destroyedPools++ }
	device.state.ops.destroyFence = func(*vk.DeviceFuncs, vk.Device, vk.Fence) { destroyedFences++ }
	device.state.ops.queueSubmit = func(*vk.DeviceFuncs, vk.Queue, []vk.SubmitInfo, vk.Fence) error { return nil }
	device.state.ops.waitForFences = func(*vk.DeviceFuncs, vk.Device, []vk.Fence, bool, uint64) error {
		return waitErr
	}
	device.state.deviceFns = &vk.DeviceFuncs{}
	device.state.hooks.deviceWaitIdle = func(*vk.DeviceFuncs, vk.Device) error { return nil }
	device.state.hooks.destroyDevice = func(*vk.DeviceFuncs, vk.Device) {}

	if err := device.DispatchAndWait(kernel, bindings, Workgroups{X: 1, Y: 1, Z: 1}); !errors.Is(err, waitErr) {
		t.Fatalf("DispatchAndWait error = %v, want wait failure", err)
	}
	if destroyedPools != 0 || destroyedFences != 0 {
		t.Fatalf("dispatch resources destroyed early: pools=%d fences=%d", destroyedPools, destroyedFences)
	}
	if err := bindings.Close(); err == nil {
		t.Fatal("binding set closed while dispatch completion was unknown")
	}
	if err := device.Close(); err != nil {
		t.Fatalf("Device.Close: %v", err)
	}
	if destroyedPools != 1 || destroyedFences != 1 {
		t.Fatalf("dispatch cleanup counts: pools=%d fences=%d, want 1 each", destroyedPools, destroyedFences)
	}
	if bindings.recorders != 0 || buffer.references != 0 || kernel.bindingSets != 0 {
		t.Fatalf("references after close: recorders=%d buffer=%d kernel=%d",
			bindings.recorders, buffer.references, kernel.bindingSets)
	}
}

func encodeFloat32s(values []float32) []byte {
	encoded := make([]byte, len(values)*4)
	for index, value := range values {
		binary.LittleEndian.PutUint32(encoded[index*4:], math.Float32bits(value))
	}
	return encoded
}

func decodeFloat32s(encoded []byte) []float32 {
	values := make([]float32, len(encoded)/4)
	for index := range values {
		values[index] = math.Float32frombits(binary.LittleEndian.Uint32(encoded[index*4:]))
	}
	return values
}

func fakeKernelOperations(failure string, cleanup *[]string) kernelOps {
	fail := func(name string) error {
		return errors.New("injected " + name + " failure")
	}
	return kernelOps{
		createShaderModule: func(*vk.DeviceFuncs, vk.Device, *vk.ShaderModuleCreateInfo) (vk.ShaderModule, error) {
			if failure == "shader" {
				return 0, fail("shader")
			}
			return 1, nil
		},
		destroyShaderModule: func(_ *vk.DeviceFuncs, _ vk.Device, handle vk.ShaderModule) {
			*cleanup = append(*cleanup, fmt.Sprintf("shader:%d", handle))
		},
		createDescriptorLayout: func(*vk.DeviceFuncs, vk.Device, *vk.DescriptorSetLayoutCreateInfo) (vk.DescriptorSetLayout, error) {
			if failure == "descriptor" {
				return 0, fail("descriptor")
			}
			return 2, nil
		},
		destroyDescriptorLayout: func(_ *vk.DeviceFuncs, _ vk.Device, handle vk.DescriptorSetLayout) {
			*cleanup = append(*cleanup, fmt.Sprintf("descriptor:%d", handle))
		},
		createPipelineLayout: func(*vk.DeviceFuncs, vk.Device, *vk.PipelineLayoutCreateInfo) (vk.PipelineLayout, error) {
			if failure == "layout" {
				return 0, fail("layout")
			}
			return 3, nil
		},
		destroyPipelineLayout: func(_ *vk.DeviceFuncs, _ vk.Device, handle vk.PipelineLayout) {
			*cleanup = append(*cleanup, fmt.Sprintf("layout:%d", handle))
		},
		createComputePipelines: func(*vk.DeviceFuncs, vk.Device, vk.PipelineCache, []vk.ComputePipelineCreateInfo) ([]vk.Pipeline, error) {
			if failure == "pipeline" {
				return nil, fail("pipeline")
			}
			return []vk.Pipeline{4}, nil
		},
		destroyPipeline: func(_ *vk.DeviceFuncs, _ vk.Device, handle vk.Pipeline) {
			*cleanup = append(*cleanup, fmt.Sprintf("pipeline:%d", handle))
		},
		createDescriptorPool: func(*vk.DeviceFuncs, vk.Device, *vk.DescriptorPoolCreateInfo) (vk.DescriptorPool, error) {
			if failure == "pool" {
				return 0, fail("pool")
			}
			return 5, nil
		},
		destroyDescriptorPool: func(_ *vk.DeviceFuncs, _ vk.Device, handle vk.DescriptorPool) {
			*cleanup = append(*cleanup, fmt.Sprintf("pool:%d", handle))
		},
		allocateDescriptorSets: func(*vk.DeviceFuncs, vk.Device, *vk.DescriptorSetAllocateInfo) ([]vk.DescriptorSet, error) {
			if failure == "sets" {
				return nil, fail("sets")
			}
			return []vk.DescriptorSet{6}, nil
		},
		writeDescriptorSets: func(*vk.DeviceFuncs, vk.Device, []vk.WriteDescriptorSet) {},
	}
}
