package vulki

import (
	"errors"
	"fmt"
	"math"
	"sync"
	"unsafe"

	"github.com/srlehn/vulki/vk"
)

// Buffer is a fixed-size storage buffer owned by its creating Device.
type Buffer struct {
	mu sync.Mutex
	// transferMu serializes blocking transfers, which share the staging, for
	// their whole duration. It is taken before mu and never by recordings or
	// Close, so a transfer waiting for a conflicting submission holds no lock
	// that another call needs.
	transferMu      sync.Mutex
	device          *Device
	childID         uint64
	size            uint64
	buffer          vk.Buffer
	memory          vk.DeviceMemory
	uploadStaging   *transferResource
	downloadStaging *transferResource
	references      int
	closed          bool
}

type deviceOps struct {
	createBuffer                 func(*vk.DeviceFuncs, vk.Device, *vk.BufferCreateInfo) (vk.Buffer, error)
	destroyBuffer                func(*vk.DeviceFuncs, vk.Device, vk.Buffer)
	bufferMemoryRequirements     func(*vk.DeviceFuncs, vk.Device, vk.Buffer) vk.MemoryRequirements
	allocateMemory               func(*vk.DeviceFuncs, vk.Device, *vk.MemoryAllocateInfo) (vk.DeviceMemory, error)
	freeMemory                   func(*vk.DeviceFuncs, vk.Device, vk.DeviceMemory)
	bindBufferMemory             func(*vk.DeviceFuncs, vk.Device, vk.Buffer, vk.DeviceMemory, uint64) error
	mapMemory                    func(*vk.DeviceFuncs, vk.Device, vk.DeviceMemory, uint64, uint64) (unsafe.Pointer, error)
	unmapMemory                  func(*vk.DeviceFuncs, vk.Device, vk.DeviceMemory)
	invalidateMappedMemoryRanges func(*vk.DeviceFuncs, vk.Device, []vk.MappedMemoryRange) error
	createCommandPool            func(*vk.DeviceFuncs, vk.Device, *vk.CommandPoolCreateInfo) (vk.CommandPool, error)
	destroyCommandPool           func(*vk.DeviceFuncs, vk.Device, vk.CommandPool)
	allocateCommandBuffers       func(*vk.DeviceFuncs, vk.Device, *vk.CommandBufferAllocateInfo) ([]vk.CommandBuffer, error)
	beginCommandBuffer           func(*vk.DeviceFuncs, vk.CommandBuffer, *vk.CommandBufferBeginInfo) error
	bufferBarriers               func(*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineStageFlags, vk.PipelineStageFlags, []vk.BufferMemoryBarrier)
	copyBuffer                   func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, vk.Buffer, []vk.BufferCopy)
	fillBuffer                   func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, uint64, uint64, uint32) error
	endCommandBuffer             func(*vk.DeviceFuncs, vk.CommandBuffer) error
	createFence                  func(*vk.DeviceFuncs, vk.Device, *vk.FenceCreateInfo) (vk.Fence, error)
	destroyFence                 func(*vk.DeviceFuncs, vk.Device, vk.Fence)
	resetFences                  func(*vk.DeviceFuncs, vk.Device, []vk.Fence) error
	resetCommandBuffer           func(*vk.DeviceFuncs, vk.CommandBuffer, vk.CommandBufferResetFlags) error
	queueSubmit                  func(*vk.DeviceFuncs, vk.Queue, []vk.SubmitInfo, vk.Fence) error
	waitForFences                func(*vk.DeviceFuncs, vk.Device, []vk.Fence, bool, uint64) error
	updateBuffer                 func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, uint64, []byte) error
	createQueryPool              func(*vk.DeviceFuncs, vk.Device, *vk.QueryPoolCreateInfo) (vk.QueryPool, error)
	destroyQueryPool             func(*vk.DeviceFuncs, vk.Device, vk.QueryPool)
	resetQueryPool               func(*vk.DeviceFuncs, vk.CommandBuffer, vk.QueryPool, uint32, uint32)
	writeTimestamp               func(*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineStageFlags, vk.QueryPool, uint32)
	queryPoolResults             func(*vk.DeviceFuncs, vk.Device, vk.QueryPool, uint32, []uint64, vk.QueryResultFlags) error
}

var directDeviceOps = deviceOps{
	createBuffer: func(functions *vk.DeviceFuncs, device vk.Device, info *vk.BufferCreateInfo) (vk.Buffer, error) {
		return functions.CreateBuffer(device, info)
	},
	destroyBuffer: func(functions *vk.DeviceFuncs, device vk.Device, buffer vk.Buffer) {
		functions.DestroyBuffer(device, buffer)
	},
	bufferMemoryRequirements: func(functions *vk.DeviceFuncs, device vk.Device, buffer vk.Buffer) vk.MemoryRequirements {
		return functions.GetBufferMemoryRequirements(device, buffer)
	},
	allocateMemory: func(functions *vk.DeviceFuncs, device vk.Device, info *vk.MemoryAllocateInfo) (vk.DeviceMemory, error) {
		return functions.AllocateMemory(device, info)
	},
	freeMemory: func(functions *vk.DeviceFuncs, device vk.Device, memory vk.DeviceMemory) {
		functions.FreeMemory(device, memory)
	},
	bindBufferMemory: func(functions *vk.DeviceFuncs, device vk.Device, buffer vk.Buffer, memory vk.DeviceMemory, offset uint64) error {
		return functions.BindBufferMemory(device, buffer, memory, offset)
	},
	mapMemory: func(functions *vk.DeviceFuncs, device vk.Device, memory vk.DeviceMemory, offset, size uint64) (unsafe.Pointer, error) {
		return functions.MapMemory(device, memory, offset, size)
	},
	unmapMemory: func(functions *vk.DeviceFuncs, device vk.Device, memory vk.DeviceMemory) {
		functions.UnmapMemory(device, memory)
	},
	invalidateMappedMemoryRanges: func(functions *vk.DeviceFuncs, device vk.Device, ranges []vk.MappedMemoryRange) error {
		return functions.InvalidateMappedMemoryRanges(device, ranges)
	},
	createCommandPool: func(functions *vk.DeviceFuncs, device vk.Device, info *vk.CommandPoolCreateInfo) (vk.CommandPool, error) {
		return functions.CreateCommandPool(device, info)
	},
	destroyCommandPool: func(functions *vk.DeviceFuncs, device vk.Device, pool vk.CommandPool) {
		functions.DestroyCommandPool(device, pool)
	},
	allocateCommandBuffers: func(functions *vk.DeviceFuncs, device vk.Device, info *vk.CommandBufferAllocateInfo) ([]vk.CommandBuffer, error) {
		return functions.AllocateCommandBuffers(device, info)
	},
	beginCommandBuffer: func(functions *vk.DeviceFuncs, buffer vk.CommandBuffer, info *vk.CommandBufferBeginInfo) error {
		return functions.BeginCommandBuffer(buffer, info)
	},
	bufferBarriers: func(functions *vk.DeviceFuncs, command vk.CommandBuffer, source, destination vk.PipelineStageFlags, barriers []vk.BufferMemoryBarrier) {
		functions.CmdPipelineBarrierBuffers(command, source, destination, barriers)
	},
	copyBuffer: func(functions *vk.DeviceFuncs, command vk.CommandBuffer, source, destination vk.Buffer, regions []vk.BufferCopy) {
		functions.CmdCopyBuffer(command, source, destination, regions)
	},
	fillBuffer: func(
		functions *vk.DeviceFuncs, command vk.CommandBuffer, buffer vk.Buffer,
		offset, size uint64, value uint32,
	) error {
		return functions.CmdFillBuffer(command, buffer, offset, size, value)
	},
	endCommandBuffer: func(functions *vk.DeviceFuncs, buffer vk.CommandBuffer) error {
		return functions.EndCommandBuffer(buffer)
	},
	createFence: func(functions *vk.DeviceFuncs, device vk.Device, info *vk.FenceCreateInfo) (vk.Fence, error) {
		return functions.CreateFence(device, info)
	},
	destroyFence: func(functions *vk.DeviceFuncs, device vk.Device, fence vk.Fence) {
		functions.DestroyFence(device, fence)
	},
	resetFences: func(functions *vk.DeviceFuncs, device vk.Device, fences []vk.Fence) error {
		return functions.ResetFences(device, fences)
	},
	resetCommandBuffer: func(functions *vk.DeviceFuncs, command vk.CommandBuffer, flags vk.CommandBufferResetFlags) error {
		return functions.ResetCommandBuffer(command, flags)
	},
	queueSubmit: func(functions *vk.DeviceFuncs, queue vk.Queue, submits []vk.SubmitInfo, fence vk.Fence) error {
		return functions.QueueSubmit(queue, submits, fence)
	},
	waitForFences: func(functions *vk.DeviceFuncs, device vk.Device, fences []vk.Fence, waitAll bool, timeout uint64) error {
		return functions.WaitForFences(device, fences, waitAll, timeout)
	},
	updateBuffer: func(functions *vk.DeviceFuncs, command vk.CommandBuffer, buffer vk.Buffer, offset uint64, data []byte) error {
		return functions.CmdUpdateBuffer(command, buffer, offset, data)
	},
	createQueryPool: func(functions *vk.DeviceFuncs, device vk.Device, info *vk.QueryPoolCreateInfo) (vk.QueryPool, error) {
		return functions.CreateQueryPool(device, info)
	},
	destroyQueryPool: func(functions *vk.DeviceFuncs, device vk.Device, pool vk.QueryPool) {
		functions.DestroyQueryPool(device, pool)
	},
	resetQueryPool: func(functions *vk.DeviceFuncs, command vk.CommandBuffer, pool vk.QueryPool, first, count uint32) {
		functions.CmdResetQueryPool(command, pool, first, count)
	},
	writeTimestamp: func(functions *vk.DeviceFuncs, command vk.CommandBuffer, stage vk.PipelineStageFlags, pool vk.QueryPool, query uint32) {
		functions.CmdWriteTimestamp(command, stage, pool, query)
	},
	queryPoolResults: func(functions *vk.DeviceFuncs, device vk.Device, pool vk.QueryPool, first uint32, results []uint64, flags vk.QueryResultFlags) error {
		return functions.GetQueryPoolResults(device, pool, first, results, flags)
	},
}

// NewBuffer creates a fixed-size storage buffer. Host-transfer resources are
// allocated lazily on the first upload or download.
func (d *Device) NewBuffer(size uint64) (*Buffer, error) {
	if size == 0 {
		return nil, fmt.Errorf("vulki: buffer size must be greater than zero")
	}
	limit := d.Info().Limits.MaxStorageBufferSize
	if limit != 0 && size > limit {
		return nil, fmt.Errorf("vulki: buffer size %d exceeds storage-buffer limit %d", size, limit)
	}
	state, err := d.beginOperation()
	if err != nil {
		return nil, err
	}
	defer d.endOperation()

	buffer := &Buffer{device: d, size: size}
	info := vk.BufferCreateInfo{
		SType: vk.StructureTypeBufferCreateInfo,
		Size:  size,
		Usage: vk.BufferUsageStorageBufferBit | vk.BufferUsageUniformBufferBit | vk.BufferUsageTransferSrcBit |
			vk.BufferUsageTransferDstBit | vk.BufferUsageIndirectBufferBit,
		SharingMode: vk.SharingModeExclusive,
	}
	buffer.buffer, err = state.ops.createBuffer(state.deviceFns, state.device, &info)
	if err != nil {
		return nil, fmt.Errorf("vulki: create storage buffer: %w", classifyDeviceError(err))
	}

	requirements := state.ops.bufferMemoryRequirements(state.deviceFns, state.device, buffer.buffer)
	memoryIndex, err := findMemoryType(state.memory, requirements.MemoryTypeBits, vk.MemoryPropertyDeviceLocalBit)
	if err != nil {
		buffer.closeNative(state)
		return nil, fmt.Errorf("vulki: select device-local buffer memory: %w", err)
	}
	allocation := vk.MemoryAllocateInfo{
		SType:           vk.StructureTypeMemoryAllocateInfo,
		AllocationSize:  requirements.Size,
		MemoryTypeIndex: memoryIndex,
	}
	buffer.memory, err = state.ops.allocateMemory(state.deviceFns, state.device, &allocation)
	if err != nil {
		buffer.closeNative(state)
		return nil, fmt.Errorf("vulki: allocate storage buffer memory: %w", classifyDeviceError(err))
	}
	if err := state.ops.bindBufferMemory(state.deviceFns, state.device, buffer.buffer, buffer.memory, 0); err != nil {
		buffer.closeNative(state)
		return nil, fmt.Errorf("vulki: bind storage buffer memory: %w", classifyDeviceError(err))
	}

	buffer.childID, err = d.addChild(buffer)
	if err != nil {
		buffer.closeNative(state)
		return nil, err
	}
	return buffer, nil
}

// Size returns the fixed buffer size in bytes. It returns zero for a nil
// Buffer.
func (b *Buffer) Size() uint64 {
	if b == nil {
		return 0
	}
	return b.size
}

// Buffer transfers deliberately use Upload and Download rather than the io
// interfaces. A Buffer has no stream cursor, uses uint64 resource offsets, and
// reports completion for the entire requested GPU transfer instead of a
// partial byte count. The At variants use absolute byte offsets.

// Upload copies data to the beginning of the buffer and blocks until the copy
// completes.
func (b *Buffer) Upload(data []byte) error {
	return b.UploadAt(0, data)
}

// UploadAt copies data to byte offset and blocks until the copy completes.
func (b *Buffer) UploadAt(offset uint64, data []byte) error {
	if b == nil {
		return fmt.Errorf("vulki: buffer is closed")
	}
	// The transfer mutex serializes the blocking transfers of this buffer,
	// which share its staging, for their whole duration. The buffer mutex is
	// held only to validate and to take or drop the reference that keeps the
	// buffer open, so recordings and Close never wait for this transfer's
	// reservation or fence.
	b.transferMu.Lock()
	defer b.transferMu.Unlock()
	if len(data) == 0 {
		b.mu.Lock()
		defer b.mu.Unlock()
		return b.validateRange(offset, len(data))
	}
	state, staging, handle, err := b.beginTransfer(offset, len(data), TransferUpload)
	if err != nil {
		return err
	}
	defer b.device.endOperation()
	retained, err := b.upload(state, staging, handle, offset, data)
	if !retained {
		b.releaseTransferReference()
	}
	return err
}

// upload writes data into the upload staging and copies it to the buffer.
// It reports whether the buffer reference moved to a submission retained
// until device cleanup.
func (b *Buffer) upload(
	state *deviceState, staging *transferResource, handle vk.Buffer, offset uint64, data []byte,
) (bool, error) {
	pointer, err := state.ops.mapMemory(state.deviceFns, state.device, staging.memory, 0, uint64(len(data)))
	if err != nil {
		return false, fmt.Errorf("vulki: map upload staging memory: %w", err)
	}
	if pointer == nil {
		state.ops.unmapMemory(state.deviceFns, state.device, staging.memory)
		return false, fmt.Errorf("vulki: map upload staging memory returned a nil pointer")
	}
	copy(unsafe.Slice((*byte)(pointer), len(data)), data)
	state.ops.unmapMemory(state.deviceFns, state.device, staging.memory)
	barrier := vk.BufferMemoryBarrier{
		SType:               vk.StructureTypeBufferMemoryBarrier,
		SrcAccessMask:       vk.AccessUniformReadBit | vk.AccessShaderReadBit | vk.AccessShaderWriteBit | vk.AccessTransferWriteBit,
		DstAccessMask:       vk.AccessTransferWriteBit,
		SrcQueueFamilyIndex: vk.QueueFamilyIgnored,
		DstQueueFamilyIndex: vk.QueueFamilyIgnored,
		Buffer:              handle,
		Offset:              offset,
		Size:                uint64(len(data)),
	}
	retained, err := b.device.copyBufferAndWait(
		state,
		b,
		submissionWrite,
		staging.buffer,
		handle,
		0,
		offset,
		uint64(len(data)),
		vk.PipelineStageComputeShaderBit|vk.PipelineStageTransferBit,
		vk.PipelineStageTransferBit,
		barrier,
	)
	if err != nil {
		return retained, fmt.Errorf("vulki: upload buffer: %w", err)
	}
	return false, nil
}

// beginTransfer validates a blocking transfer range under the buffer mutex,
// starts a device operation, leases the staging for direction, and takes the
// buffer reference that keeps the buffer open until the transfer ends. The
// caller holds b.transferMu and, on success, must end the device operation and
// either release the reference or hand it to a retained submission.
func (b *Buffer) beginTransfer(
	offset uint64, length int, direction TransferDirection,
) (*deviceState, *transferResource, vk.Buffer, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if err := b.validateRange(offset, length); err != nil {
		return nil, nil, 0, err
	}
	// A blocking transfer whose completion could not be established keeps its
	// submission, and so this buffer's staging, in use until device close, and
	// marks the device unavailable before releasing the transfer mutex. The
	// caller holds that mutex, so this check sees it before the staging is
	// touched again.
	if err := b.device.Err(); err != nil {
		return nil, nil, 0, fmt.Errorf("vulki: %s buffer: %w", direction, err)
	}
	state, err := b.device.beginOperation()
	if err != nil {
		return nil, nil, 0, err
	}
	staging, err := b.ensureStaging(state, direction)
	if err != nil {
		b.device.endOperation()
		return nil, nil, 0, err
	}
	b.references++
	return state, staging, b.buffer, nil
}

// releaseTransferReference drops the reference beginTransfer took.
func (b *Buffer) releaseTransferReference() {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.references > 0 {
		b.references--
	}
}

// Download copies bytes from the beginning of the buffer into destination and
// blocks until the copy completes.
func (b *Buffer) Download(destination []byte) error {
	return b.DownloadAt(0, destination)
}

// DownloadAt copies bytes from byte offset into destination and blocks until
// the copy completes.
func (b *Buffer) DownloadAt(offset uint64, destination []byte) error {
	if b == nil {
		return fmt.Errorf("vulki: buffer is closed")
	}
	// As for UploadAt, the transfer mutex covers the whole transfer and the
	// buffer mutex only its validation and reference. Both the reference and
	// the device operation stay alive through the host readback.
	b.transferMu.Lock()
	defer b.transferMu.Unlock()
	if len(destination) == 0 {
		b.mu.Lock()
		defer b.mu.Unlock()
		return b.validateRange(offset, len(destination))
	}
	state, staging, handle, err := b.beginTransfer(offset, len(destination), TransferDownload)
	if err != nil {
		return err
	}
	defer b.device.endOperation()
	barrier := vk.BufferMemoryBarrier{
		SType:               vk.StructureTypeBufferMemoryBarrier,
		SrcAccessMask:       vk.AccessShaderWriteBit | vk.AccessTransferWriteBit,
		DstAccessMask:       vk.AccessTransferReadBit,
		SrcQueueFamilyIndex: vk.QueueFamilyIgnored,
		DstQueueFamilyIndex: vk.QueueFamilyIgnored,
		Buffer:              handle,
		Offset:              offset,
		Size:                uint64(len(destination)),
	}
	retained, err := b.device.copyBufferAndWait(
		state,
		b,
		submissionRead,
		handle,
		staging.buffer,
		offset,
		0,
		uint64(len(destination)),
		vk.PipelineStageComputeShaderBit|vk.PipelineStageTransferBit,
		vk.PipelineStageTransferBit,
		barrier,
	)
	if err != nil {
		if !retained {
			b.releaseTransferReference()
		}
		return fmt.Errorf("vulki: download buffer: %w", err)
	}
	err = readTransferMemory(state, staging, 0, destination)
	b.releaseTransferReference()
	if err != nil {
		return fmt.Errorf("vulki: read download staging memory: %w", err)
	}
	return nil
}

// Bytes allocates and downloads the complete buffer contents.
func (b *Buffer) Bytes() ([]byte, error) {
	if b == nil {
		return nil, fmt.Errorf("vulki: buffer is closed")
	}
	if b.size > math.MaxInt {
		return nil, fmt.Errorf("vulki: buffer size %d exceeds the platform slice limit", b.size)
	}
	contents := make([]byte, int(b.size))
	if err := b.Download(contents); err != nil {
		return nil, err
	}
	return contents, nil
}

// Close releases the buffer and any lazily allocated transfer resources.
// Repeated calls return nil.
func (b *Buffer) Close() error {
	if b == nil {
		return nil
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.closed {
		return nil
	}
	if b.references > 0 {
		return fmt.Errorf("vulki: buffer is referenced by %d live resources", b.references)
	}
	if b.device == nil && b.buffer == 0 && b.memory == 0 {
		b.closed = true
		return nil
	}
	state, err := b.device.beginOperation()
	if err != nil {
		return err
	}
	b.closeNative(state)
	b.closed = true
	b.device.endOperation()
	b.device.removeChild(b.childID)
	return nil
}

func (b *Buffer) closeFromDevice() error {
	if b == nil {
		return nil
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.closed {
		return nil
	}
	b.device.mu.Lock()
	state := b.device.state
	b.device.mu.Unlock()
	if state == nil {
		return fmt.Errorf("vulki: buffer owner is closed")
	}
	b.closeNative(state)
	b.closed = true
	return nil
}

func (b *Buffer) validateRange(offset uint64, length int) error {
	if b.closed {
		return fmt.Errorf("vulki: buffer is closed")
	}
	if length < 0 || offset > b.size || uint64(length) > b.size-offset {
		return fmt.Errorf("vulki: buffer range offset %d size %d exceeds buffer size %d", offset, length, b.size)
	}
	return nil
}

// ensureStaging leases the buffer's staging resource from the device transfer
// pool and keeps it for the buffer's lifetime, because a buffer usually
// transfers repeatedly. Drawing from the pool is what lets
// Device.ReserveTransfer move staging creation off the first transfer.
func (b *Buffer) ensureStaging(state *deviceState, direction TransferDirection) (*transferResource, error) {
	var staging **transferResource
	switch direction {
	case TransferUpload:
		staging = &b.uploadStaging
	case TransferDownload:
		staging = &b.downloadStaging
	default:
		return nil, fmt.Errorf("vulki: invalid transfer direction %d", direction)
	}
	if *staging != nil {
		return *staging, nil
	}
	resource, err := b.device.acquireTransfer(state, direction, b.size)
	if err != nil {
		return nil, err
	}
	*staging = resource
	return resource, nil
}

func (b *Buffer) closeNative(state *deviceState) {
	// Buffer staging is only used by blocking transfers, so no submitted
	// command can still reference it here and it can return to the pool.
	b.device.releaseTransfer(state, b.downloadStaging)
	b.downloadStaging = nil
	b.device.releaseTransfer(state, b.uploadStaging)
	b.uploadStaging = nil
	if b.buffer != 0 {
		state.ops.destroyBuffer(state.deviceFns, state.device, b.buffer)
		b.buffer = 0
	}
	if b.memory != 0 {
		state.ops.freeMemory(state.deviceFns, state.device, b.memory)
		b.memory = 0
	}
}

// copyBufferAndWait records, submits, and waits for one copy that a blocking
// transfer of trackedBuffer needs. The caller holds trackedBuffer.transferMu,
// not trackedBuffer.mu, and has taken one reference on trackedBuffer. When
// completion cannot be established, after device loss at submission or a
// failed fence wait, that reference moves to the submission retained until
// device cleanup and copyBufferAndWait reports true. On every other path the
// caller still owns the reference and must release it.
func (d *Device) copyBufferAndWait(
	state *deviceState,
	trackedBuffer *Buffer,
	access submissionAccess,
	source, destination vk.Buffer,
	sourceOffset, destinationOffset, size uint64,
	sourceStage, destinationStage vk.PipelineStageFlags,
	barrier vk.BufferMemoryBarrier,
) (bool, error) {
	commands, err := d.acquireCommandResource(state)
	if err != nil {
		return false, fmt.Errorf("acquire transfer command resources: %w", err)
	}
	command := commands.command
	begin := vk.CommandBufferBeginInfo{
		SType: vk.StructureTypeCommandBufferBeginInfo,
		Flags: vk.CommandBufferUsageOneTimeSubmitBit,
	}
	if err := state.ops.beginCommandBuffer(state.deviceFns, command, &begin); err != nil {
		d.discardCommandResource(state, commands)
		return false, fmt.Errorf("begin transfer command buffer: %w", err)
	}
	state.ops.bufferBarriers(
		state.deviceFns,
		command,
		sourceStage,
		destinationStage,
		[]vk.BufferMemoryBarrier{barrier},
	)
	state.ops.copyBuffer(state.deviceFns, command, source, destination, []vk.BufferCopy{{
		SrcOffset: sourceOffset,
		DstOffset: destinationOffset,
		Size:      size,
	}})
	if err := state.ops.endCommandBuffer(state.deviceFns, command); err != nil {
		resetErr := d.recycleCommandResource(state, commands)
		return false, errors.Join(err, resetErr)
	}

	fence, err := d.acquireFenceResource(state)
	if err != nil {
		resetErr := d.recycleCommandResource(state, commands)
		return false, errors.Join(err, resetErr)
	}
	submit := vk.SubmitInfo{
		SType:              vk.StructureTypeSubmitInfo,
		CommandBufferCount: 1,
		PCommandBuffers:    &command,
	}

	submission := &transientSubmission{device: d, commands: commands, fence: fence}
	resources := submissionResources{{buffer: trackedBuffer, access: access}}
	submission.reservation, err = d.acquireSubmission(resources)
	if err != nil {
		d.releaseUnusedFenceResource(state, submission.fence)
		submission.fence = nil
		resetErr := d.recycleCommandResource(state, submission.commands)
		submission.commands = nil
		return false, errors.Join(err, resetErr)
	}
	if err := d.submitQueue(state, []vk.SubmitInfo{submit}, submission.fence.fence); err != nil {
		if errors.Is(err, ErrDeviceLost) {
			submission.buffer = trackedBuffer
			d.retainUnknownTransientSubmission(submission, err)
			return true, err
		}
		submission.cleanup(state)
		return false, err
	}
	if err := state.ops.waitForFences(
		state.deviceFns,
		state.device,
		[]vk.Fence{submission.fence.fence},
		true,
		math.MaxUint64,
	); err != nil {
		err = classifyDeviceError(err)
		submission.buffer = trackedBuffer
		d.retainUnknownTransientSubmission(submission, err)
		return true, err
	}
	d.releaseSubmission(submission.reservation)
	submission.reservation = nil
	commandErr := d.recycleCommandResource(state, submission.commands)
	submission.commands = nil
	fenceErr := d.recycleFenceResource(state, submission.fence)
	submission.fence = nil
	return false, errors.Join(commandErr, fenceErr)
}

func findMemoryType(properties vk.PhysicalDeviceMemoryProperties, typeBits uint32, required vk.MemoryPropertyFlags) (uint32, error) {
	count := min(properties.MemoryTypeCount, uint32(len(properties.MemoryTypes)))
	for index := range count {
		memoryType := properties.MemoryTypes[index]
		if typeBits&(1<<index) != 0 && memoryType.PropertyFlags&required == required {
			return index, nil
		}
	}
	return 0, fmt.Errorf("no memory type satisfies properties %#x", uint32(required))
}
