package vk

import (
	"errors"
	"strings"
	"testing"
	"unsafe"
)

func TestDeviceCreateWrappersRejectNilInfo(t *testing.T) {
	functions := &DeviceFuncs{}
	tests := []struct {
		name string
		call func() error
		op   string
	}{
		{
			name: "buffer",
			call: func() error {
				_, err := functions.CreateBuffer(Device(1), nil)
				return err
			},
			op: "vkCreateBuffer",
		},
		{
			name: "memory",
			call: func() error {
				_, err := functions.AllocateMemory(Device(1), nil)
				return err
			},
			op: "vkAllocateMemory",
		},
		{
			name: "shader module",
			call: func() error {
				_, err := functions.CreateShaderModule(Device(1), nil)
				return err
			},
			op: "vkCreateShaderModule",
		},
		{
			name: "descriptor set layout",
			call: func() error {
				_, err := functions.CreateDescriptorSetLayout(Device(1), nil)
				return err
			},
			op: "vkCreateDescriptorSetLayout",
		},
		{
			name: "pipeline layout",
			call: func() error {
				_, err := functions.CreatePipelineLayout(Device(1), nil)
				return err
			},
			op: "vkCreatePipelineLayout",
		},
		{
			name: "pipeline cache",
			call: func() error {
				_, err := functions.CreatePipelineCache(Device(1), nil)
				return err
			},
			op: "vkCreatePipelineCache",
		},
		{
			name: "descriptor pool",
			call: func() error {
				_, err := functions.CreateDescriptorPool(Device(1), nil)
				return err
			},
			op: "vkCreateDescriptorPool",
		},
		{
			name: "command pool",
			call: func() error {
				_, err := functions.CreateCommandPool(Device(1), nil)
				return err
			},
			op: "vkCreateCommandPool",
		},
		{
			name: "command buffer begin",
			call: func() error {
				return functions.BeginCommandBuffer(CommandBuffer(1), nil)
			},
			op: "vkBeginCommandBuffer",
		},
		{
			name: "fence",
			call: func() error {
				_, err := functions.CreateFence(Device(1), nil)
				return err
			},
			op: "vkCreateFence",
		},
		{
			name: "query pool",
			call: func() error {
				_, err := functions.CreateQueryPool(Device(1), nil)
				return err
			},
			op: "vkCreateQueryPool",
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			err := test.call()
			if err == nil || !strings.Contains(err.Error(), test.op) {
				t.Fatalf("error = %v, want operation %s", err, test.op)
			}
		})
	}
}

func TestCreateComputePipelinesCleansPartialFailure(t *testing.T) {
	var destroyed []Pipeline
	var gotCache PipelineCache
	functions := &DeviceFuncs{
		createComputePipelines: func(_ Device, cache PipelineCache, count uint32, _ *ComputePipelineCreateInfo, _ uintptr, pipelines *Pipeline) Result {
			gotCache = cache
			results := unsafe.Slice(pipelines, count)
			results[0] = Pipeline(11)
			results[2] = Pipeline(33)
			return ErrorOutOfDeviceMemory
		},
		destroyPipeline: func(_ Device, pipeline Pipeline, _ uintptr) {
			destroyed = append(destroyed, pipeline)
		},
	}

	pipelines, err := functions.CreateComputePipelinesWithCache(
		Device(1),
		PipelineCache(7),
		make([]ComputePipelineCreateInfo, 3),
	)
	if pipelines != nil {
		t.Fatalf("pipelines = %v, want nil", pipelines)
	}
	var vkErr *Error
	if !errors.As(err, &vkErr) || vkErr.Result != ErrorOutOfDeviceMemory {
		t.Fatalf("error = %v, want ErrorOutOfDeviceMemory", err)
	}
	if len(destroyed) != 2 || destroyed[0] != 11 || destroyed[1] != 33 {
		t.Fatalf("destroyed = %v, want [11 33]", destroyed)
	}
	if gotCache != PipelineCache(7) {
		t.Fatalf("pipeline cache = %d, want 7", gotCache)
	}
}

func TestPipelineCacheWrappers(t *testing.T) {
	initial := []byte{1, 2, 3}
	var destroyed PipelineCache
	functions := &DeviceFuncs{
		createPipelineCache: func(_ Device, info *PipelineCacheCreateInfo, allocator uintptr, cache *PipelineCache) Result {
			if allocator != 0 || info.InitialDataSize != uintptr(len(initial)) || info.PInitialData != unsafe.Pointer(&initial[0]) {
				t.Fatalf("create info = %#v, allocator = %d", info, allocator)
			}
			*cache = PipelineCache(19)
			return Success
		},
		destroyPipelineCache: func(_ Device, cache PipelineCache, allocator uintptr) {
			if allocator != 0 {
				t.Fatalf("destroy allocator = %d, want 0", allocator)
			}
			destroyed = cache
		},
	}
	info := &PipelineCacheCreateInfo{
		SType:           StructureTypePipelineCacheCreateInfo,
		InitialDataSize: uintptr(len(initial)),
		PInitialData:    unsafe.Pointer(&initial[0]),
	}
	cache, err := functions.CreatePipelineCache(Device(1), info)
	if err != nil {
		t.Fatalf("CreatePipelineCache: %v", err)
	}
	if cache != PipelineCache(19) {
		t.Fatalf("cache = %d, want 19", cache)
	}
	functions.DestroyPipelineCache(Device(1), cache)
	if destroyed != cache {
		t.Fatalf("destroyed = %d, want %d", destroyed, cache)
	}
}

func TestGetPipelineCacheDataReportsSizeAndIncomplete(t *testing.T) {
	payload := []byte{1, 2, 3, 4, 5}
	functions := &DeviceFuncs{
		getPipelineCacheData: func(_ Device, cache PipelineCache, size *uintptr, data unsafe.Pointer) Result {
			if cache != PipelineCache(9) {
				t.Fatalf("cache = %d, want 9", cache)
			}
			if data == nil {
				*size = uintptr(len(payload))
				return Success
			}
			buffer := unsafe.Slice((*byte)(data), int(*size))
			copy(buffer, payload)
			*size = uintptr(len(buffer))
			return Incomplete
		},
	}
	size, err := functions.GetPipelineCacheData(Device(1), PipelineCache(9), nil)
	if err != nil || size != uintptr(len(payload)) {
		t.Fatalf("size query = %d, %v, want %d, nil", size, err, len(payload))
	}
	written, err := functions.GetPipelineCacheData(Device(1), PipelineCache(9), make([]byte, 3))
	var vkErr *Error
	if !errors.As(err, &vkErr) || vkErr.Result != Incomplete {
		t.Fatalf("data query error = %v, want VK_INCOMPLETE", err)
	}
	if written != 3 {
		t.Fatalf("written = %d, want 3", written)
	}
}

func TestNarrowSliceWrappersHandleEmptyInput(t *testing.T) {
	barrierCalls := 0
	writeCalls := 0
	submitCalls := 0
	functions := &DeviceFuncs{
		cmdPipelineBarrier: func(_ CommandBuffer, _, _ PipelineStageFlags, _ uint32, memoryCount uint32, memory *MemoryBarrier, bufferCount uint32, buffers *BufferMemoryBarrier, imageCount uint32, images uintptr) {
			barrierCalls++
			if memoryCount != 0 || memory != nil || bufferCount != 0 || buffers != nil || imageCount != 0 || images != 0 {
				t.Fatal("empty buffer barrier passed non-empty barrier arguments")
			}
		},
		updateDescriptorSets: func(_ Device, _ uint32, _ *WriteDescriptorSet, _ uint32, _ uintptr) {
			writeCalls++
		},
		queueSubmit: func(_ Queue, count uint32, submits *SubmitInfo, fence Fence) Result {
			submitCalls++
			if count != 0 || submits != nil || fence != Fence(9) {
				t.Fatal("empty queue submission passed incorrect arguments")
			}
			return Success
		},
	}

	functions.CmdPipelineBarrierBuffers(CommandBuffer(1), PipelineStageTransferBit, PipelineStageComputeShaderBit, nil)
	functions.WriteDescriptorSets(Device(1), nil)
	if err := functions.QueueSubmit(Queue(1), nil, Fence(9)); err != nil {
		t.Fatalf("QueueSubmit: %v", err)
	}
	if barrierCalls != 0 || writeCalls != 0 || submitCalls != 1 {
		t.Fatalf("calls = barrier:%d write:%d submit:%d", barrierCalls, writeCalls, submitCalls)
	}
}

func TestCmdUpdateBufferValidation(t *testing.T) {
	calls := 0
	functions := &DeviceFuncs{cmdUpdateBuffer: func(_ CommandBuffer, _ Buffer, _ uint64, size uint64, _ unsafe.Pointer) {
		calls++
		if size != 4 {
			t.Fatalf("size = %d, want 4", size)
		}
	}}

	valid := make([]uint32, 1)
	validBytes := unsafe.Slice((*byte)(unsafe.Pointer(&valid[0])), 4)
	unalignedStorage := make([]byte, 5)
	unalignedOffset := 0
	if uintptr(unsafe.Pointer(&unalignedStorage[0]))%4 == 0 {
		unalignedOffset = 1
	}
	unalignedBytes := unalignedStorage[unalignedOffset : unalignedOffset+4]
	tests := []struct {
		name   string
		cb     CommandBuffer
		dst    Buffer
		offset uint64
		data   []byte
	}{
		{name: "null command buffer", dst: Buffer(1), data: validBytes},
		{name: "null destination", cb: CommandBuffer(1), data: validBytes},
		{name: "unaligned offset", cb: CommandBuffer(1), dst: Buffer(1), offset: 2, data: validBytes},
		{name: "unaligned size", cb: CommandBuffer(1), dst: Buffer(1), data: validBytes[:3]},
		{name: "oversized", cb: CommandBuffer(1), dst: Buffer(1), data: make([]byte, 65540)},
		{name: "unaligned address", cb: CommandBuffer(1), dst: Buffer(1), data: unalignedBytes},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if err := functions.CmdUpdateBuffer(test.cb, test.dst, test.offset, test.data); err == nil {
				t.Fatal("CmdUpdateBuffer succeeded")
			}
		})
	}

	if err := functions.CmdUpdateBuffer(CommandBuffer(1), Buffer(1), 0, nil); err != nil {
		t.Fatalf("empty CmdUpdateBuffer: %v", err)
	}
	if err := functions.CmdUpdateBuffer(CommandBuffer(1), Buffer(1), 0, validBytes); err != nil {
		t.Fatalf("valid CmdUpdateBuffer: %v", err)
	}
	if calls != 1 {
		t.Fatalf("driver calls = %d, want 1", calls)
	}
}

func TestCmdDispatchIndirectValidation(t *testing.T) {
	var gotBuffer Buffer
	var gotOffset uint64
	calls := 0
	functions := &DeviceFuncs{cmdDispatchIndirect: func(_ CommandBuffer, buffer Buffer, offset uint64) {
		calls++
		gotBuffer, gotOffset = buffer, offset
	}}

	if err := (&DeviceFuncs{}).CmdDispatchIndirect(CommandBuffer(1), Buffer(2), 0); err == nil {
		t.Fatal("unloaded CmdDispatchIndirect succeeded")
	}
	tests := []struct {
		name   string
		cb     CommandBuffer
		buffer Buffer
		offset uint64
	}{
		{name: "null command buffer", buffer: Buffer(2)},
		{name: "null argument buffer", cb: CommandBuffer(1)},
		{name: "unaligned offset", cb: CommandBuffer(1), buffer: Buffer(2), offset: 6},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if err := functions.CmdDispatchIndirect(test.cb, test.buffer, test.offset); err == nil {
				t.Fatal("CmdDispatchIndirect succeeded")
			}
		})
	}
	if calls != 0 {
		t.Fatalf("driver calls after invalid input = %d, want 0", calls)
	}

	if err := functions.CmdDispatchIndirect(CommandBuffer(1), Buffer(2), 8); err != nil {
		t.Fatalf("valid CmdDispatchIndirect: %v", err)
	}
	if calls != 1 || gotBuffer != Buffer(2) || gotOffset != 8 {
		t.Fatalf("driver call = %d buffer %d offset %d, want 1 buffer 2 offset 8", calls, gotBuffer, gotOffset)
	}
}

func TestCmdFillBufferValidation(t *testing.T) {
	calls := 0
	var gotOffset, gotSize uint64
	var gotValue uint32
	functions := &DeviceFuncs{cmdFillBuffer: func(_ CommandBuffer, _ Buffer, offset, size uint64, data uint32) {
		calls++
		gotOffset, gotSize, gotValue = offset, size, data
	}}

	if err := (&DeviceFuncs{}).CmdFillBuffer(CommandBuffer(1), Buffer(2), 0, 4, 0); err == nil {
		t.Fatal("unloaded CmdFillBuffer succeeded")
	}
	tests := []struct {
		name   string
		cb     CommandBuffer
		dst    Buffer
		offset uint64
		size   uint64
	}{
		{name: "null command buffer", dst: Buffer(2), size: 4},
		{name: "null destination", cb: CommandBuffer(1), size: 4},
		{name: "unaligned offset", cb: CommandBuffer(1), dst: Buffer(2), offset: 2, size: 4},
		{name: "unaligned size", cb: CommandBuffer(1), dst: Buffer(2), size: 6},
		{name: "zero size", cb: CommandBuffer(1), dst: Buffer(2)},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if err := functions.CmdFillBuffer(test.cb, test.dst, test.offset, test.size, 7); err == nil {
				t.Fatal("CmdFillBuffer succeeded")
			}
		})
	}
	if calls != 0 {
		t.Fatalf("driver calls after invalid input = %d, want 0", calls)
	}

	if err := functions.CmdFillBuffer(CommandBuffer(1), Buffer(2), 8, 12, 0x2a); err != nil {
		t.Fatalf("valid CmdFillBuffer: %v", err)
	}
	if err := functions.CmdFillBuffer(CommandBuffer(1), Buffer(2), 0, WholeSize, 0); err != nil {
		t.Fatalf("whole-size CmdFillBuffer: %v", err)
	}
	if calls != 2 || gotOffset != 0 || gotSize != WholeSize || gotValue != 0 {
		t.Fatalf("driver calls = %d, last offset %d size %d value %d", calls, gotOffset, gotSize, gotValue)
	}
}

func TestGetQueryPoolResultsWrapper(t *testing.T) {
	functions := &DeviceFuncs{}
	if err := functions.GetQueryPoolResults(Device(1), QueryPool(2), 0, nil, 0); err == nil {
		t.Fatal("empty results succeeded")
	}

	var gotFirst, gotCount uint32
	var gotSize uintptr
	var gotStride uint64
	var gotFlags QueryResultFlags
	result := Success
	functions.getQueryPoolResults = func(
		_ Device, _ QueryPool, firstQuery, queryCount uint32,
		dataSize uintptr, pData unsafe.Pointer, stride uint64, flags QueryResultFlags,
	) Result {
		gotFirst, gotCount = firstQuery, queryCount
		gotSize, gotStride, gotFlags = dataSize, stride, flags
		values := unsafe.Slice((*uint64)(pData), queryCount)
		for index := range values {
			values[index] = uint64(index + 1)
		}
		return result
	}
	results := make([]uint64, 3)
	if err := functions.GetQueryPoolResults(Device(1), QueryPool(2), 4, results, QueryResultWait); err != nil {
		t.Fatalf("GetQueryPoolResults: %v", err)
	}
	if gotFirst != 4 || gotCount != 3 || gotSize != 24 || gotStride != 8 {
		t.Fatalf("query parameters = first %d count %d size %d stride %d",
			gotFirst, gotCount, gotSize, gotStride)
	}
	if gotFlags&QueryResult64Bit == 0 || gotFlags&QueryResultWait == 0 {
		t.Fatalf("query flags = %#x, want 64-bit and wait bits", gotFlags)
	}
	if results[0] != 1 || results[2] != 3 {
		t.Fatalf("results = %v, want filled values", results)
	}

	result = NotReady
	err := functions.GetQueryPoolResults(Device(1), QueryPool(2), 0, results, 0)
	var vkErr *Error
	if !errors.As(err, &vkErr) || vkErr.Result != NotReady {
		t.Fatalf("pending result error = %v, want inspectable NotReady", err)
	}
}

func TestLoadDeviceFuncsFailureOwnershipMatrix(t *testing.T) {
	for failureIndex := 0; ; failureIndex++ {
		lookupIndex := 0
		destroyed := false
		instanceFunctions := &InstanceFuncs{
			getDeviceProcAddr: func(Device, *byte) uintptr {
				current := lookupIndex
				lookupIndex++
				if current == failureIndex {
					return 0
				}
				return 1
			},
		}

		functions, err := loadDeviceFuncs(instanceFunctions, Device(1), func(target any, _ uintptr) {
			if destroy, ok := target.(*func(Device, uintptr)); ok {
				*destroy = func(Device, uintptr) { destroyed = true }
			}
		})
		if functions != nil {
			functions.DestroyDevice(Device(1))
			if !destroyed {
				t.Fatalf("failure at resolution index %d returned an unusable cleanup table", failureIndex)
			}
		}
		if err == nil {
			if functions == nil {
				t.Fatal("successful load returned nil functions")
			}
			if failureIndex != lookupIndex {
				t.Fatalf("resolved %d functions after %d failure cases", lookupIndex, failureIndex)
			}
			break
		}
		if failureIndex == 0 && functions != nil {
			t.Fatal("missing vkDestroyDevice returned a cleanup table")
		}
		if failureIndex > 0 && functions == nil {
			t.Fatalf("failure at resolution index %d returned no cleanup table", failureIndex)
		}
	}
}
