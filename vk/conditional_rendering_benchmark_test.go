package vk

import (
	"bytes"
	"errors"
	"math"
	"runtime"
	"slices"
	"testing"
	"unsafe"

	"github.com/ebitengine/purego"

	"github.com/srlehn/vulki/internal/testshaders"
	"github.com/srlehn/vulki/shader"
)

// The part of VK_EXT_conditional_rendering that the benchmark below needs,
// with the values and layouts of vulkan_core.h. The package itself does not
// bind the extension.
const (
	conditionalFeaturesStructure StructureType      = 1000081001
	conditionalBeginStructure    StructureType      = 1000081002
	conditionalBufferUsage       BufferUsageFlags   = 0x00000200
	conditionalRenderingStage    PipelineStageFlags = 0x00040000
	conditionalRenderingReadBit  AccessFlags        = 0x00100000
)

type conditionalRenderingFeatures struct {
	SType                         StructureType
	PNext                         unsafe.Pointer
	ConditionalRendering          uint32
	InheritedConditionalRendering uint32
}

type conditionalRenderingBeginInfo struct {
	SType  StructureType
	PNext  unsafe.Pointer
	Buffer Buffer
	Offset uint64
	Flags  uint32
}

// conditionalArm is one way to record a chain of switched-off stages.
type conditionalArm struct {
	metric string
	stages int
	// scoped wraps the stages in one conditional rendering block.
	scoped bool
	// computeBarrier and argumentBarrier select what the single pipeline
	// barrier before every stage contains.
	computeBarrier, argumentBarrier bool
}

// BenchmarkConditionalRendering measures whether skipping switched-off
// dispatches with VK_EXT_conditional_rendering would save device time. It
// calls Vulkan directly, so it needs no support for the extension in this
// module. Every stage is an indirect dispatch with zero workgroups, in two
// alternating pipelines. The arms are:
//
//   - chain: before every stage one barrier that orders the stages and makes
//     the dispatch arguments visible, as when each stage has its arguments
//     written anew.
//   - chain-scoped: the same inside a conditional block whose predicate is
//     false.
//   - ordered and ordered-scoped: both without the argument part of the
//     barrier, as when one command wrote the arguments of all stages.
//   - unordered-scoped: the block without any barrier between the stages.
//   - empty: the timestamps alone, reported in total.
//
// Reusable replays one command buffer, OneShot records each anew with the
// one-time-submit usage. The arms take turns within every iteration, because
// device timings depend on what ran before. Each arm reports its median device
// time per stage. Run it on a hardware adapter, which -v names:
//
//	go test ./vk -v -run xxx -bench BenchmarkConditionalRendering -benchtime 201x -count 3
func BenchmarkConditionalRendering(b *testing.B) {
	bench := openConditionalBench(b)
	const stages = 64
	arms := []conditionalArm{
		{metric: "chain-ns/stage", stages: stages, computeBarrier: true, argumentBarrier: true},
		{metric: "chain-scoped-ns/stage", stages: stages, scoped: true, computeBarrier: true, argumentBarrier: true},
		{metric: "ordered-ns/stage", stages: stages, computeBarrier: true},
		{metric: "ordered-scoped-ns/stage", stages: stages, scoped: true, computeBarrier: true},
		{metric: "unordered-scoped-ns/stage", stages: stages, scoped: true},
		{metric: "empty-ns"},
	}
	for _, kind := range []struct {
		name  string
		usage CommandBufferUsageFlags
	}{{name: "OneShot", usage: CommandBufferUsageOneTimeSubmitBit}, {name: "Reusable"}} {
		b.Run(kind.name, func(b *testing.B) {
			commands := make([]CommandBuffer, len(arms))
			for index, arm := range arms {
				commands[index] = bench.newCommandBuffer(b)
				// The same commands must run when the arguments and the
				// predicate say so, and a false predicate must skip them, or
				// the zero-workgroup timings would prove nothing.
				bench.record(b, commands[index], kind.usage, arm, 1, 1)
				if _, groups := bench.run(b, commands[index]); groups != arm.stages {
					b.Fatalf("%s: %d workgroups ran with a true predicate, want %d", arm.metric, groups, arm.stages)
				}
				if arm.scoped {
					bench.record(b, commands[index], kind.usage, arm, 0, 1)
					if _, groups := bench.run(b, commands[index]); groups != 0 {
						b.Fatalf("%s: %d workgroups ran with a false predicate, want none", arm.metric, groups)
					}
				}
				bench.record(b, commands[index], kind.usage, arm, 0, 0)
				bench.run(b, commands[index])
			}
			durations := make([][]float64, len(arms))
			for b.Loop() {
				for index, arm := range arms {
					if kind.usage == CommandBufferUsageOneTimeSubmitBit {
						bench.record(b, commands[index], kind.usage, arm, 0, 0)
					}
					duration, groups := bench.run(b, commands[index])
					if groups != 0 {
						b.Fatalf("%s: %d workgroups ran, want none", arm.metric, groups)
					}
					durations[index] = append(durations[index], duration)
				}
			}
			for index, arm := range arms {
				slices.Sort(durations[index])
				median := durations[index][len(durations[index])/2]
				b.ReportMetric(median/float64(max(arm.stages, 1)), arm.metric)
			}
		})
	}
}

// conditionalBench owns the Vulkan objects of the benchmark. Every object is
// destroyed through b.Cleanup, so a failure at any step leaks nothing.
type conditionalBench struct {
	extensionNames  []*byte
	functions       *DeviceFuncs
	device          Device
	family          uint32
	queue           Queue
	memory          PhysicalDeviceMemoryProperties
	period          float64
	timestampMask   uint64
	begin, end      uintptr
	beginInfo       conditionalRenderingBeginInfo
	counters        [2]Buffer
	arguments       Buffer
	predicate       Buffer
	readback        Buffer
	readbackPointer unsafe.Pointer
	pipelines       [2]Pipeline
	layout          PipelineLayout
	sets            [2]DescriptorSet
	pool            CommandPool
	fence           Fence
	queries         QueryPool
}

// openConditionalBench creates a device with conditional rendering enabled on
// the first adapter that offers it, or skips the benchmark.
func openConditionalBench(b *testing.B) *conditionalBench {
	b.Helper()
	check := func(err error) {
		if err != nil {
			b.Helper()
			b.Fatal(err)
		}
	}
	loader, err := Open()
	if err != nil {
		b.Skipf("Vulkan unavailable: %v", err)
	}
	b.Cleanup(loader.Close)
	global, err := LoadGlobalFuncs(loader)
	check(err)
	application := ApplicationInfo{SType: StructureTypeApplicationInfo, APIVersion: MakeAPIVersion(1, 1, 0)}
	instance, err := global.CreateInstance(&InstanceCreateInfo{
		SType: StructureTypeInstanceCreateInfo, PApplicationInfo: &application,
	})
	if err != nil {
		b.Skipf("Vulkan instance unavailable: %v", err)
	}
	// Both loaders return a partial table with their error once the destroy
	// function is resolved, so register the cleanup before checking the error.
	instanceFunctions, err := LoadInstanceFuncs(loader, instance)
	b.Cleanup(func() { instanceFunctions.DestroyInstance(instance) })
	check(err)
	adapters, err := instanceFunctions.EnumeratePhysicalDevices(instance)
	check(err)

	// The device create info carries the address of the extension names as an
	// integer, so they must not live on a stack that can move.
	extension := []byte("VK_EXT_conditional_rendering\x00")
	bench := &conditionalBench{extensionNames: []*byte{&extension[0]}}
	priority := float32(1)
	for _, adapter := range adapters {
		properties := instanceFunctions.GetPhysicalDeviceProperties(adapter)
		families := instanceFunctions.GetPhysicalDeviceQueueFamilyProperties(adapter)
		family := slices.IndexFunc(families, func(family QueueFamilyProperties) bool {
			return family.QueueFlags&QueueComputeBit != 0 && family.TimestampValidBits != 0
		})
		if family < 0 {
			continue
		}
		queueInfo := DeviceQueueCreateInfo{
			SType: StructureTypeDeviceQueueCreateInfo, QueueFamilyIndex: uint32(family),
			QueueCount: 1, PQueuePriorities: &priority,
		}
		features := conditionalRenderingFeatures{SType: conditionalFeaturesStructure, ConditionalRendering: 1}
		device, err := instanceFunctions.CreateDevice(adapter, &DeviceCreateInfo{
			SType: StructureTypeDeviceCreateInfo, PNext: unsafe.Pointer(&features),
			QueueCreateInfoCount: 1, PQueueCreateInfos: &queueInfo,
			EnabledExtensionCount: 1, PPEnabledExtensionNames: uintptr(unsafe.Pointer(&bench.extensionNames[0])),
		})
		runtime.KeepAlive(bench)
		// Creation itself reports whether the adapter has the extension and
		// its feature, which spares the benchmark two more queries.
		var vkErr *Error
		if errors.As(err, &vkErr) &&
			(vkErr.Result == ErrorExtensionNotPresent || vkErr.Result == ErrorFeatureNotPresent) {
			continue
		}
		check(err)
		name, _, _ := bytes.Cut(properties.DeviceName[:], []byte{0})
		b.Logf("adapter %s, driver %#x", name, properties.DriverVersion)
		bench.functions, err = LoadDeviceFuncs(instanceFunctions, device)
		b.Cleanup(func() { bench.functions.DestroyDevice(device) })
		check(err)
		bench.device, bench.family = device, uint32(family)
		bench.memory = instanceFunctions.GetPhysicalDeviceMemoryProperties(adapter)
		bench.period = float64(properties.Limits.TimestampPeriod)
		// The queue's counter wraps at its valid bits. A shift by 64 yields
		// zero in Go, so a full-width counter gets a mask of all ones.
		bench.timestampMask = 1<<families[family].TimestampValidBits - 1
		bench.begin = instanceFunctions.GetDeviceProcAddr(device, "vkCmdBeginConditionalRenderingEXT")
		bench.end = instanceFunctions.GetDeviceProcAddr(device, "vkCmdEndConditionalRenderingEXT")
		break
	}
	if bench.functions == nil {
		b.Skip("no adapter offers VK_EXT_conditional_rendering on a compute queue with timestamps")
	}
	functions, device := bench.functions, bench.device
	if bench.begin == 0 || bench.end == 0 {
		b.Fatal("the device does not export the conditional rendering commands")
	}
	bench.queue = functions.GetDeviceQueue(device, bench.family, 0)

	storage := BufferUsageStorageBufferBit | BufferUsageTransferDstBit | BufferUsageTransferSrcBit
	for index := range bench.counters {
		bench.counters[index], _ = bench.newBuffer(b, storage, MemoryPropertyDeviceLocalBit)
	}
	bench.arguments, _ = bench.newBuffer(b, storage|BufferUsageIndirectBufferBit, MemoryPropertyDeviceLocalBit)
	bench.predicate, _ = bench.newBuffer(b, storage|conditionalBufferUsage, MemoryPropertyDeviceLocalBit)
	readback, readbackMemory := bench.newBuffer(b, BufferUsageTransferDstBit,
		MemoryPropertyHostVisibleBit|MemoryPropertyHostCoherentBit)
	bench.readback = readback
	bench.readbackPointer, err = functions.MapMemory(device, readbackMemory, 0, 8)
	check(err)
	bench.beginInfo = conditionalRenderingBeginInfo{SType: conditionalBeginStructure, Buffer: bench.predicate}

	spirv, err := shader.Compile(testshaders.PinnedWorkgroups)
	check(err)
	module, err := functions.CreateShaderModule(device, &ShaderModuleCreateInfo{
		SType: StructureTypeShaderModuleCreateInfo, CodeSize: uintptr(len(spirv)), PCode: unsafe.Pointer(&spirv[0]),
	})
	check(err)
	b.Cleanup(func() { functions.DestroyShaderModule(device, module) })
	binding := DescriptorSetLayoutBinding{
		DescriptorType: DescriptorTypeStorageBuffer, DescriptorCount: 1, StageFlags: ShaderStageComputeBit,
	}
	setLayout, err := functions.CreateDescriptorSetLayout(device, &DescriptorSetLayoutCreateInfo{
		SType: StructureTypeDescriptorSetLayoutCreateInfo, BindingCount: 1, PBindings: &binding,
	})
	check(err)
	b.Cleanup(func() { functions.DestroyDescriptorSetLayout(device, setLayout) })
	bench.layout, err = functions.CreatePipelineLayout(device, &PipelineLayoutCreateInfo{
		SType: StructureTypePipelineLayoutCreateInfo, SetLayoutCount: 1, PSetLayouts: &setLayout,
	})
	check(err)
	b.Cleanup(func() { functions.DestroyPipelineLayout(device, bench.layout) })
	entry := []byte("size64\x00")
	for index := range bench.pipelines {
		pipelines, err := functions.CreateComputePipelines(device, []ComputePipelineCreateInfo{{
			SType: StructureTypeComputePipelineCreateInfo,
			Stage: PipelineShaderStageCreateInfo{
				SType: StructureTypePipelineShaderStageCreateInfo, Stage: ShaderStageComputeBit,
				Module: module, PName: &entry[0],
			},
			Layout: bench.layout,
		}})
		check(err)
		bench.pipelines[index] = pipelines[0]
		b.Cleanup(func() { functions.DestroyPipeline(device, pipelines[0]) })
	}

	poolSize := DescriptorPoolSize{Type: DescriptorTypeStorageBuffer, DescriptorCount: 2}
	descriptorPool, err := functions.CreateDescriptorPool(device, &DescriptorPoolCreateInfo{
		SType: StructureTypeDescriptorPoolCreateInfo, MaxSets: 2, PoolSizeCount: 1, PPoolSizes: &poolSize,
	})
	check(err)
	b.Cleanup(func() { functions.DestroyDescriptorPool(device, descriptorPool) })
	layouts := []DescriptorSetLayout{setLayout, setLayout}
	sets, err := functions.AllocateDescriptorSets(device, &DescriptorSetAllocateInfo{
		SType: StructureTypeDescriptorSetAllocateInfo, DescriptorPool: descriptorPool,
		DescriptorSetCount: 2, PSetLayouts: &layouts[0],
	})
	check(err)
	copy(bench.sets[:], sets)
	for index, set := range bench.sets {
		info := DescriptorBufferInfo{Buffer: bench.counters[index], Range: WholeSize}
		functions.WriteDescriptorSets(device, []WriteDescriptorSet{{
			SType: StructureTypeWriteDescriptorSet, DstSet: set, DescriptorCount: 1,
			DescriptorType: DescriptorTypeStorageBuffer, PBufferInfo: &info,
		}})
	}

	bench.pool, err = functions.CreateCommandPool(device, &CommandPoolCreateInfo{
		SType: StructureTypeCommandPoolCreateInfo, Flags: CommandPoolCreateResetCommandBufferBit,
		QueueFamilyIndex: bench.family,
	})
	check(err)
	b.Cleanup(func() { functions.DestroyCommandPool(device, bench.pool) })
	bench.fence, err = functions.CreateFence(device, &FenceCreateInfo{SType: StructureTypeFenceCreateInfo})
	check(err)
	b.Cleanup(func() { functions.DestroyFence(device, bench.fence) })
	bench.queries, err = functions.CreateQueryPool(device, &QueryPoolCreateInfo{
		SType: StructureTypeQueryPoolCreateInfo, QueryType: QueryTypeTimestamp, QueryCount: 2,
	})
	check(err)
	b.Cleanup(func() { functions.DestroyQueryPool(device, bench.queries) })
	// Cleanups run in reverse order, so this wait comes before every
	// destruction above, also when a run failed with work still pending.
	b.Cleanup(func() { _ = functions.DeviceWaitIdle(device) })
	return bench
}

// newBuffer creates a 16-byte buffer, enough for dispatch arguments, with
// memory of its own.
func (c *conditionalBench) newBuffer(
	b *testing.B, usage BufferUsageFlags, properties MemoryPropertyFlags,
) (Buffer, DeviceMemory) {
	b.Helper()
	buffer, err := c.functions.CreateBuffer(c.device, &BufferCreateInfo{
		SType: StructureTypeBufferCreateInfo, Size: 16, Usage: usage, SharingMode: SharingModeExclusive,
	})
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { c.functions.DestroyBuffer(c.device, buffer) })
	requirements := c.functions.GetBufferMemoryRequirements(c.device, buffer)
	for index := range c.memory.MemoryTypeCount {
		if requirements.MemoryTypeBits&(1<<index) == 0 ||
			c.memory.MemoryTypes[index].PropertyFlags&properties != properties {
			continue
		}
		memory, err := c.functions.AllocateMemory(c.device, &MemoryAllocateInfo{
			SType: StructureTypeMemoryAllocateInfo, AllocationSize: requirements.Size, MemoryTypeIndex: index,
		})
		if err != nil {
			b.Fatal(err)
		}
		b.Cleanup(func() { c.functions.FreeMemory(c.device, memory) })
		if err := c.functions.BindBufferMemory(c.device, buffer, memory, 0); err != nil {
			b.Fatal(err)
		}
		return buffer, memory
	}
	b.Fatalf("no memory type with properties %#x", properties)
	return 0, 0
}

func (c *conditionalBench) newCommandBuffer(b *testing.B) CommandBuffer {
	b.Helper()
	commands, err := c.functions.AllocateCommandBuffers(c.device, &CommandBufferAllocateInfo{
		SType: StructureTypeCommandBufferAllocateInfo, CommandPool: c.pool,
		Level: CommandBufferLevelPrimary, CommandBufferCount: 1,
	})
	if err != nil {
		b.Fatal(err)
	}
	return commands[0]
}

func conditionalBarrier(buffer Buffer, source, destination AccessFlags) BufferMemoryBarrier {
	return BufferMemoryBarrier{
		SType: StructureTypeBufferMemoryBarrier, SrcAccessMask: source, DstAccessMask: destination,
		SrcQueueFamilyIndex: QueueFamilyIgnored, DstQueueFamilyIndex: QueueFamilyIgnored,
		Buffer: buffer, Size: WholeSize,
	}
}

// record records arm into command. The recording itself writes the predicate
// and the workgroup count of every stage, clears the invocation counters, and
// copies them to host memory after the timed stages.
func (c *conditionalBench) record(
	b *testing.B, command CommandBuffer, usage CommandBufferUsageFlags, arm conditionalArm,
	predicate, workgroups uint32,
) {
	b.Helper()
	check := func(err error) {
		if err != nil {
			b.Helper()
			b.Fatal(err)
		}
	}
	const (
		shaderAccess = AccessShaderReadBit | AccessShaderWriteBit
		writes       = AccessShaderWriteBit | AccessTransferWriteBit
	)
	functions := c.functions
	check(functions.ResetCommandBuffer(command, 0))
	check(functions.BeginCommandBuffer(command, &CommandBufferBeginInfo{
		SType: StructureTypeCommandBufferBeginInfo, Flags: usage,
	}))
	check(functions.CmdFillBuffer(command, c.arguments, 0, WholeSize, workgroups))
	check(functions.CmdFillBuffer(command, c.predicate, 0, WholeSize, predicate))
	for _, counter := range c.counters {
		check(functions.CmdFillBuffer(command, counter, 0, WholeSize, 0))
	}
	functions.CmdPipelineBarrierBuffers(command, PipelineStageTransferBit,
		PipelineStageComputeShaderBit|PipelineStageDrawIndirectBit|conditionalRenderingStage,
		[]BufferMemoryBarrier{
			conditionalBarrier(c.arguments, AccessTransferWriteBit, AccessIndirectCommandReadBit),
			conditionalBarrier(c.predicate, AccessTransferWriteBit, conditionalRenderingReadBit),
			conditionalBarrier(c.counters[0], AccessTransferWriteBit, shaderAccess),
			conditionalBarrier(c.counters[1], AccessTransferWriteBit, shaderAccess),
		})
	functions.CmdResetQueryPool(command, c.queries, 0, 2)
	functions.CmdWriteTimestamp(command, PipelineStageTopOfPipeBit, c.queries, 0)
	if arm.scoped {
		purego.SyscallN(c.begin, uintptr(command), uintptr(unsafe.Pointer(&c.beginInfo)))
		runtime.KeepAlive(c)
	}
	var barriers []BufferMemoryBarrier
	sourceStage, destinationStage := PipelineStageComputeShaderBit, PipelineStageFlags(0)
	if arm.computeBarrier {
		barriers = append(barriers, conditionalBarrier(c.counters[0], shaderAccess, shaderAccess))
		destinationStage |= PipelineStageComputeShaderBit
	}
	if arm.argumentBarrier {
		barriers = append(barriers, conditionalBarrier(c.arguments, writes, AccessIndirectCommandReadBit))
		sourceStage |= PipelineStageTransferBit
		destinationStage |= PipelineStageDrawIndirectBit
	}
	for stage := range arm.stages {
		if len(barriers) != 0 {
			functions.CmdPipelineBarrierBuffers(command, sourceStage, destinationStage, barriers)
		}
		functions.CmdBindPipeline(command, PipelineBindPointCompute, c.pipelines[stage%2])
		functions.CmdBindDescriptorSets(command, PipelineBindPointCompute, c.layout, 0, c.sets[stage%2:stage%2+1])
		check(functions.CmdDispatchIndirect(command, c.arguments, 0))
	}
	if arm.scoped {
		purego.SyscallN(c.end, uintptr(command))
	}
	functions.CmdWriteTimestamp(command, PipelineStageBottomOfPipeBit, c.queries, 1)
	functions.CmdPipelineBarrierBuffers(command, PipelineStageComputeShaderBit, PipelineStageTransferBit,
		[]BufferMemoryBarrier{
			conditionalBarrier(c.counters[0], AccessShaderWriteBit, AccessTransferReadBit),
			conditionalBarrier(c.counters[1], AccessShaderWriteBit, AccessTransferReadBit),
		})
	for index, counter := range c.counters {
		functions.CmdCopyBuffer(command, counter, c.readback, []BufferCopy{{DstOffset: uint64(4 * index), Size: 4}})
	}
	functions.CmdPipelineBarrierBuffers(command, PipelineStageTransferBit, PipelineStageHostBit,
		[]BufferMemoryBarrier{conditionalBarrier(c.readback, AccessTransferWriteBit, AccessHostReadBit)})
	check(functions.EndCommandBuffer(command))
}

// run submits command, waits, and returns the device nanoseconds between the
// timestamps and the number of workgroups that ran.
func (c *conditionalBench) run(b *testing.B, command CommandBuffer) (float64, int) {
	b.Helper()
	check := func(err error) {
		if err != nil {
			b.Helper()
			b.Fatal(err)
		}
	}
	fences := []Fence{c.fence}
	check(c.functions.QueueSubmit(c.queue, []SubmitInfo{{
		SType: StructureTypeSubmitInfo, CommandBufferCount: 1, PCommandBuffers: &command,
	}}, c.fence))
	check(c.functions.WaitForFences(c.device, fences, true, math.MaxUint64))
	check(c.functions.ResetFences(c.device, fences))
	timestamps := make([]uint64, 2)
	check(c.functions.GetQueryPoolResults(c.device, c.queries, 0, timestamps, QueryResultWait))
	invocations := unsafe.Slice((*uint32)(c.readbackPointer), len(c.counters))
	ticks := (timestamps[1] - timestamps[0]) & c.timestampMask
	return float64(ticks) * c.period, int(invocations[0]+invocations[1]) / 64
}
