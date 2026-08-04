package vulki

import (
	"bytes"
	"errors"
	"fmt"
	"reflect"
	"sync"
	"testing"
	"unsafe"

	"github.com/srlehn/vulki/vk"
)

func TestNewBufferCleansPartialAllocation(t *testing.T) {
	tests := []struct {
		failure string
		want    []string
	}{
		{failure: "create"},
		{failure: "memory-type", want: []string{"destroy-buffer:1"}},
		{failure: "allocate", want: []string{"destroy-buffer:1"}},
		{failure: "bind", want: []string{"destroy-buffer:1", "free-memory:1"}},
	}

	for _, test := range tests {
		t.Run(test.failure, func(t *testing.T) {
			device, events, _ := fakeBufferDevice(test.failure)
			buffer, err := device.NewBuffer(64)
			if err == nil {
				if buffer != nil {
					_ = buffer.Close()
				}
				t.Fatal("NewBuffer succeeded")
			}
			if buffer != nil {
				t.Fatalf("buffer = %#v, want nil", buffer)
			}
			if !reflect.DeepEqual(*events, test.want) {
				t.Fatalf("cleanup = %v, want %v", *events, test.want)
			}
		})
	}
}

func TestBufferStagingIsLazyAndCloseIsIdempotent(t *testing.T) {
	device, events, createCount := fakeBufferDevice("")
	buffer, err := device.NewBuffer(64)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	if got := *createCount; got != 1 {
		t.Fatalf("buffer creations = %d, want only the storage buffer", got)
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	want := []string{"destroy-buffer:1", "free-memory:1"}
	if !reflect.DeepEqual(*events, want) {
		t.Fatalf("cleanup = %v, want %v", *events, want)
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	if !reflect.DeepEqual(*events, want) {
		t.Fatalf("second Close repeated cleanup: %v", *events)
	}
}

func TestNewBufferSupportsUniformBindings(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	createBuffer := device.state.ops.createBuffer
	var usage vk.BufferUsageFlags
	device.state.ops.createBuffer = func(
		functions *vk.DeviceFuncs, native vk.Device, info *vk.BufferCreateInfo,
	) (vk.Buffer, error) {
		usage = info.Usage
		return createBuffer(functions, native, info)
	}
	buffer, err := device.NewBuffer(16)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	defer buffer.Close()
	if usage&vk.BufferUsageUniformBufferBit == 0 {
		t.Fatalf("buffer usage = %#x, want uniform-buffer usage", usage)
	}
}

func TestBufferUsesSeparatePersistentStagingByDirection(t *testing.T) {
	device, events, createCount := fakeBufferDevice("")
	buffer, err := device.NewBuffer(64)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}

	upload, err := buffer.ensureStaging(device.state, TransferUpload)
	if err != nil {
		t.Fatalf("create upload staging: %v", err)
	}
	reusedUpload, err := buffer.ensureStaging(device.state, TransferUpload)
	if err != nil {
		t.Fatalf("reuse upload staging: %v", err)
	}
	download, err := buffer.ensureStaging(device.state, TransferDownload)
	if err != nil {
		t.Fatalf("create download staging: %v", err)
	}
	reusedDownload, err := buffer.ensureStaging(device.state, TransferDownload)
	if err != nil {
		t.Fatalf("reuse download staging: %v", err)
	}
	if upload != reusedUpload || download != reusedDownload {
		t.Fatal("a staging direction did not reuse its persistent resource")
	}
	if upload == download || upload.buffer == download.buffer || upload.memory == download.memory {
		t.Fatal("upload and download share a persistent staging resource")
	}
	if upload.direction != TransferUpload || download.direction != TransferDownload {
		t.Fatalf("staging directions = upload %v download %v", upload.direction, download.direction)
	}
	if got := *createCount; got != 3 {
		t.Fatalf("buffer creations = %d, want storage plus two staging buffers", got)
	}

	if err := buffer.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	closeWant := []string{"destroy-buffer:1", "free-memory:1"}
	if !reflect.DeepEqual(*events, closeWant) {
		t.Fatalf("buffer close = %v, want only the storage buffer %v", *events, closeWant)
	}

	device.drainTransferPool(device.state)
	want := append(closeWant,
		"destroy-buffer:3", "free-memory:3",
		"destroy-buffer:2", "free-memory:2",
	)
	if !reflect.DeepEqual(*events, want) {
		t.Fatalf("cleanup = %v, want %v", *events, want)
	}
}

func TestBufferStagingUsesAndReturnsPooledResources(t *testing.T) {
	device, _, createCount := fakeBufferDevice("")
	if err := device.ReserveTransfer(TransferUpload, 64); err != nil {
		t.Fatalf("ReserveTransfer: %v", err)
	}
	buffer, err := device.NewBuffer(64)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	staging, err := buffer.ensureStaging(device.state, TransferUpload)
	if err != nil {
		t.Fatalf("create upload staging: %v", err)
	}
	if !staging.reserved {
		t.Fatal("buffer staging did not come from the reservation")
	}
	if got := *createCount; got != 2 {
		t.Fatalf("buffer creations = %d, want the reservation plus one storage buffer", got)
	}

	if err := buffer.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	next, err := device.NewBuffer(64)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	reused, err := next.ensureStaging(device.state, TransferUpload)
	if err != nil {
		t.Fatalf("create upload staging for the second buffer: %v", err)
	}
	if reused != staging {
		t.Fatalf("second buffer staging = %p, want the pooled resource %p", reused, staging)
	}
	if got := *createCount; got != 3 {
		t.Fatalf("buffer creations = %d, want only one more storage buffer", got)
	}

	if err := next.Close(); err != nil {
		t.Fatalf("Close second buffer: %v", err)
	}
	device.drainTransferPool(device.state)
}

func TestBufferStagingFailurePreservesOppositeDirection(t *testing.T) {
	tests := []struct {
		name            string
		firstDirection  TransferDirection
		failedDirection TransferDirection
	}{
		{name: "download failure preserves upload", firstDirection: TransferUpload, failedDirection: TransferDownload},
		{name: "upload failure preserves download", firstDirection: TransferDownload, failedDirection: TransferUpload},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			device, events, _ := fakeBufferDevice("")
			buffer, err := device.NewBuffer(64)
			if err != nil {
				t.Fatalf("NewBuffer: %v", err)
			}
			first, err := buffer.ensureStaging(device.state, test.firstDirection)
			if err != nil {
				t.Fatalf("create first staging: %v", err)
			}

			createBuffer := device.state.ops.createBuffer
			device.state.ops.createBuffer = func(functions *vk.DeviceFuncs, deviceHandle vk.Device, info *vk.BufferCreateInfo) (vk.Buffer, error) {
				failedUsage := vk.BufferUsageTransferSrcBit
				if test.failedDirection == TransferDownload {
					failedUsage = vk.BufferUsageTransferDstBit
				}
				if info.Usage == failedUsage {
					return 0, errors.New("injected opposite staging failure")
				}
				return createBuffer(functions, deviceHandle, info)
			}
			if _, err := buffer.ensureStaging(device.state, test.failedDirection); err == nil {
				t.Fatal("opposite staging creation succeeded")
			}
			reused, err := buffer.ensureStaging(device.state, test.firstDirection)
			if err != nil {
				t.Fatalf("reuse first staging: %v", err)
			}
			if reused != first {
				t.Fatal("opposite staging failure replaced the existing resource")
			}
			if err := buffer.Close(); err != nil {
				t.Fatalf("Close: %v", err)
			}
			device.drainTransferPool(device.state)
			want := []string{
				"destroy-buffer:1", "free-memory:1",
				"destroy-buffer:2", "free-memory:2",
			}
			if !reflect.DeepEqual(*events, want) {
				t.Fatalf("cleanup = %v, want %v", *events, want)
			}
		})
	}
}

func TestBufferCleansPartialStagingAllocation(t *testing.T) {
	tests := []struct {
		failure string
		want    []string
	}{
		{failure: "staging-create", want: []string{"destroy-buffer:1", "free-memory:1"}},
		{failure: "staging-memory-type", want: []string{"destroy-buffer:2", "destroy-buffer:1", "free-memory:1"}},
		{failure: "staging-allocate", want: []string{"destroy-buffer:2", "destroy-buffer:1", "free-memory:1"}},
		{failure: "staging-bind", want: []string{"destroy-buffer:2", "free-memory:2", "destroy-buffer:1", "free-memory:1"}},
	}

	for _, test := range tests {
		t.Run(test.failure, func(t *testing.T) {
			device, events, _ := fakeBufferDevice(test.failure)
			buffer, err := device.NewBuffer(64)
			if err != nil {
				t.Fatalf("NewBuffer: %v", err)
			}
			if err := buffer.Upload([]byte{1, 2, 3, 4}); err == nil {
				t.Fatal("Upload succeeded")
			}
			if err := buffer.Close(); err != nil {
				t.Fatalf("Close: %v", err)
			}
			if !reflect.DeepEqual(*events, test.want) {
				t.Fatalf("cleanup = %v, want %v", *events, test.want)
			}
		})
	}
}

func TestBufferRejectsBoundsBeforeTransferAllocation(t *testing.T) {
	device, _, createCount := fakeBufferDevice("")
	buffer, err := device.NewBuffer(8)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	defer buffer.Close()

	tests := []struct {
		name string
		call func() error
	}{
		{name: "upload offset", call: func() error { return buffer.UploadAt(9, nil) }},
		{name: "upload length", call: func() error { return buffer.UploadAt(7, []byte{1, 2}) }},
		{name: "download offset", call: func() error { return buffer.DownloadAt(9, nil) }},
		{name: "download length", call: func() error { return buffer.DownloadAt(7, make([]byte, 2)) }},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if err := test.call(); err == nil {
				t.Fatal("out-of-bounds transfer succeeded")
			}
		})
	}
	if got := *createCount; got != 1 {
		t.Fatalf("buffer creations = %d, bounds errors allocated staging", got)
	}
}

func TestBufferUseAfterClose(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	buffer, err := device.NewBuffer(8)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := buffer.Upload(nil); err == nil {
		t.Fatal("Upload on closed buffer succeeded")
	}
	if err := buffer.Download(nil); err == nil {
		t.Fatal("Download on closed buffer succeeded")
	}
}

func TestReserveTransferServesBufferTransfersDirectVulkan(t *testing.T) {
	device, err := Open()
	if err != nil {
		t.Skipf("direct Vulkan device unavailable: %v", err)
	}
	defer device.Close()

	const size = 1 << 20
	if err := device.ReserveTransfer(TransferUpload, size); err != nil {
		t.Fatalf("ReserveTransfer upload: %v", err)
	}
	if err := device.ReserveTransfer(TransferDownload, size); err != nil {
		t.Fatalf("ReserveTransfer download: %v", err)
	}
	if err := device.ReserveTransfer(TransferUpload, size); err != nil {
		t.Fatalf("repeated ReserveTransfer: %v", err)
	}

	buffer, err := device.NewBuffer(size)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	defer buffer.Close()

	input := make([]byte, size)
	for index := range input {
		input[index] = byte(index*31 + 7)
	}
	if err := buffer.Upload(input); err != nil {
		t.Fatalf("Upload: %v", err)
	}
	upload, err := buffer.ensureStaging(device.state, TransferUpload)
	if err != nil {
		t.Fatalf("inspect upload staging: %v", err)
	}
	if !upload.reserved {
		t.Fatal("upload did not use the reserved staging resource")
	}

	output, err := buffer.Bytes()
	if err != nil {
		t.Fatalf("Bytes: %v", err)
	}
	if !bytes.Equal(output, input) {
		t.Fatal("reserved round trip returned different contents")
	}
	download, err := buffer.ensureStaging(device.state, TransferDownload)
	if err != nil {
		t.Fatalf("inspect download staging: %v", err)
	}
	if !download.reserved {
		t.Fatal("download did not use the reserved staging resource")
	}
}

func TestBufferRoundTripDirectVulkan(t *testing.T) {
	device, err := Open()
	if err != nil {
		t.Skipf("direct Vulkan device unavailable: %v", err)
	}
	defer device.Close()

	buffer, err := device.NewBuffer(32)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	defer buffer.Close()

	input := make([]byte, 32)
	for index := range input {
		input[index] = byte(index*7 + 3)
	}
	if err := buffer.Upload(input); err != nil {
		t.Fatalf("Upload: %v", err)
	}
	output, err := buffer.Bytes()
	if err != nil {
		t.Fatalf("Bytes: %v", err)
	}
	if !bytes.Equal(output, input) {
		t.Fatalf("full round trip = %v, want %v", output, input)
	}

	patch := []byte{91, 92, 93, 94, 95}
	if err := buffer.UploadAt(11, patch); err != nil {
		t.Fatalf("UploadAt: %v", err)
	}
	partial := make([]byte, len(patch))
	if err := buffer.DownloadAt(11, partial); err != nil {
		t.Fatalf("DownloadAt: %v", err)
	}
	if !bytes.Equal(partial, patch) {
		t.Fatalf("partial round trip = %v, want %v", partial, patch)
	}
}

func TestNewBufferRejectsZeroAndClosedDevice(t *testing.T) {
	device, _, createCount := fakeBufferDevice("")
	if _, err := device.NewBuffer(0); err == nil {
		t.Fatal("zero-sized NewBuffer succeeded")
	}
	if got := *createCount; got != 0 {
		t.Fatalf("zero-sized buffer reached backend %d times", got)
	}
	device.mu.Lock()
	device.state = nil
	device.closed = true
	device.mu.Unlock()
	if _, err := device.NewBuffer(1); err == nil {
		t.Fatal("NewBuffer on closed device succeeded")
	}
}

func TestNewBufferRejectsStorageLimit(t *testing.T) {
	device, _, createCount := fakeBufferDevice("")
	device.info.Limits.MaxStorageBufferSize = 8
	if _, err := device.NewBuffer(9); err == nil {
		t.Fatal("oversized NewBuffer succeeded")
	}
	if got := *createCount; got != 0 {
		t.Fatalf("oversized buffer reached backend %d times", got)
	}
}

func fakeBufferDevice(failure string) (*Device, *[]string, *int) {
	events := new([]string)
	createCount := new(int)
	nextMemory := 0
	nextCommandPool := vk.CommandPool(100)
	nextCommandBuffer := vk.CommandBuffer(200)
	nextFence := vk.Fence(300)
	allocationCount := 0
	transferBuffers := make(map[vk.Buffer]bool)
	bufferSizes := make(map[vk.Buffer]uint64)
	mappings := make(map[vk.DeviceMemory][]byte)
	operations := deviceOps{
		createBuffer: func(_ *vk.DeviceFuncs, _ vk.Device, info *vk.BufferCreateInfo) (vk.Buffer, error) {
			if failure == "create" || failure == "staging-create" && *createCount == 1 {
				return 0, errors.New("injected create failure")
			}
			(*createCount)++
			buffer := vk.Buffer(*createCount)
			transferBuffers[buffer] = info.Usage&vk.BufferUsageStorageBufferBit == 0
			bufferSizes[buffer] = info.Size
			return buffer, nil
		},
		destroyBuffer: func(_ *vk.DeviceFuncs, _ vk.Device, buffer vk.Buffer) {
			*events = append(*events, fmt.Sprintf("destroy-buffer:%d", buffer))
		},
		bufferMemoryRequirements: func(_ *vk.DeviceFuncs, _ vk.Device, buffer vk.Buffer) vk.MemoryRequirements {
			bits := uint32(1)
			if failure == "memory-type" && !transferBuffers[buffer] {
				bits = 2
			}
			if transferBuffers[buffer] {
				bits = 2
				if failure == "staging-memory-type" {
					bits = 1
				}
			}
			return vk.MemoryRequirements{Size: bufferSizes[buffer], MemoryTypeBits: bits}
		},
		allocateMemory: func(*vk.DeviceFuncs, vk.Device, *vk.MemoryAllocateInfo) (vk.DeviceMemory, error) {
			allocationCount++
			if failure == "allocate" || failure == "staging-allocate" && allocationCount == 2 {
				return 0, errors.New("injected allocation failure")
			}
			nextMemory++
			return vk.DeviceMemory(nextMemory), nil
		},
		freeMemory: func(_ *vk.DeviceFuncs, _ vk.Device, memory vk.DeviceMemory) {
			*events = append(*events, fmt.Sprintf("free-memory:%d", memory))
		},
		bindBufferMemory: func(_ *vk.DeviceFuncs, _ vk.Device, buffer vk.Buffer, _ vk.DeviceMemory, _ uint64) error {
			if failure == "bind" || failure == "staging-bind" && transferBuffers[buffer] {
				return errors.New("injected bind failure")
			}
			return nil
		},
		createCommandPool: func(*vk.DeviceFuncs, vk.Device, *vk.CommandPoolCreateInfo) (vk.CommandPool, error) {
			nextCommandPool++
			return nextCommandPool, nil
		},
		destroyCommandPool: func(*vk.DeviceFuncs, vk.Device, vk.CommandPool) {},
		allocateCommandBuffers: func(*vk.DeviceFuncs, vk.Device, *vk.CommandBufferAllocateInfo) ([]vk.CommandBuffer, error) {
			nextCommandBuffer++
			return []vk.CommandBuffer{nextCommandBuffer}, nil
		},
		beginCommandBuffer: func(*vk.DeviceFuncs, vk.CommandBuffer, *vk.CommandBufferBeginInfo) error { return nil },
		endCommandBuffer:   func(*vk.DeviceFuncs, vk.CommandBuffer) error { return nil },
		createFence: func(*vk.DeviceFuncs, vk.Device, *vk.FenceCreateInfo) (vk.Fence, error) {
			nextFence++
			return nextFence, nil
		},
		destroyFence:       func(*vk.DeviceFuncs, vk.Device, vk.Fence) {},
		resetFences:        func(*vk.DeviceFuncs, vk.Device, []vk.Fence) error { return nil },
		resetCommandBuffer: func(*vk.DeviceFuncs, vk.CommandBuffer, vk.CommandBufferResetFlags) error { return nil },
		queueSubmit:        func(*vk.DeviceFuncs, vk.Queue, []vk.SubmitInfo, vk.Fence) error { return nil },
		waitForFences:      func(*vk.DeviceFuncs, vk.Device, []vk.Fence, bool, uint64) error { return nil },
		mapMemory: func(_ *vk.DeviceFuncs, _ vk.Device, memory vk.DeviceMemory, offset, size uint64) (unsafe.Pointer, error) {
			// Back every mapping with real memory of the requested extent so
			// that production code writing the whole range stays in bounds.
			end := offset + size
			region := mappings[memory]
			if uint64(len(region)) < end {
				grown := make([]byte, end)
				copy(grown, region)
				region = grown
				mappings[memory] = region
			}
			return unsafe.Pointer(&region[offset]), nil
		},
		unmapMemory: func(*vk.DeviceFuncs, vk.Device, vk.DeviceMemory) {},
	}
	state := &deviceState{
		device: vk.Device(1),
		memory: vk.PhysicalDeviceMemoryProperties{
			MemoryTypeCount: 2,
			MemoryTypes: [vk.MaxMemoryTypes]vk.MemoryType{
				{PropertyFlags: vk.MemoryPropertyDeviceLocalBit},
				{PropertyFlags: vk.MemoryPropertyHostVisibleBit | vk.MemoryPropertyHostCoherentBit},
			},
		},
		ops: operations,
	}
	device := &Device{state: state, closeDone: make(chan struct{})}
	device.cond = sync.NewCond(&device.mu)
	return device, events, createCount
}
