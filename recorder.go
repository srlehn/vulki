package vulki

import (
	"errors"
	"fmt"
	"slices"
	"sync"
	"unsafe"

	"github.com/srlehn/vulki/vk"
)

type recorderState uint8

const (
	recorderRecording recorderState = iota + 1
	recorderSubmitted
	recorderAborted
	recorderCompletionUnknown
)

type recorderTransferDisposition uint8

const (
	recorderRecycleTransfers recorderTransferDisposition = iota + 1
	recorderDiscardTransfers
)

type recorderCommandDisposition uint8

const (
	recorderRecycleCommands recorderCommandDisposition = iota + 1
	recorderDiscardCommands
)

// Recorder batches buffer updates, barriers, and dispatches into one queue
// submission. A Recorder is not safe for concurrent method calls. Separate
// recorders may submit concurrently when their buffer access is compatible.
type Recorder struct {
	mu          sync.Mutex
	device      *Device
	childID     uint64
	commands    *commandResource
	command     vk.CommandBuffer
	state       recorderState
	buffers     []*Buffer
	bindingSets []*BindingSet
	transfers   []recorderTransfer
	resources   submissionResources
	tsPool      vk.QueryPool
	tsLabels    []string
	tsOpen      bool
	tsResolved  bool
	tsResults   []TimestampSpan
	tsErr       error
}

type recorderTransfer struct {
	resource    *transferResource
	destination []byte
	reusable    bool
}

// NewRecorder begins a command recording owned by d.
func (d *Device) NewRecorder() (*Recorder, error) {
	state, err := d.beginOperation()
	if err != nil {
		return nil, err
	}
	defer d.endOperation()

	commands, err := d.acquireCommandResource(state)
	if err != nil {
		return nil, fmt.Errorf("vulki: acquire recorder command resources: %w", err)
	}
	recorder := &Recorder{
		device:   d,
		commands: commands,
		command:  commands.command,
		state:    recorderRecording,
	}
	begin := vk.CommandBufferBeginInfo{
		SType: vk.StructureTypeCommandBufferBeginInfo,
		Flags: vk.CommandBufferUsageOneTimeSubmitBit,
	}
	if err := state.ops.beginCommandBuffer(state.deviceFns, recorder.command, &begin); err != nil {
		d.discardCommandResource(state, commands)
		recorder.commands = nil
		recorder.command = 0
		return nil, fmt.Errorf("vulki: begin recorder command buffer: %w", err)
	}
	recorder.childID, err = d.addChild(recorder)
	if err != nil {
		d.discardCommandResource(state, commands)
		recorder.commands = nil
		recorder.command = 0
		return nil, err
	}
	return recorder, nil
}

// Update records an inline buffer update. Offset and data length must be
// divisible by four, and data must not exceed 65536 bytes.
func (r *Recorder) Update(buffer *Buffer, offset uint64, data []byte) error {
	if r == nil {
		return fmt.Errorf("vulki: recorder is closed")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if err := r.requireRecording(); err != nil {
		return err
	}
	if buffer == nil || buffer.device != r.device {
		return fmt.Errorf("vulki: update buffer belongs to another device")
	}
	if len(data) == 0 {
		return nil
	}
	if offset%4 != 0 || len(data)%4 != 0 {
		return fmt.Errorf("vulki: update offset and size must be divisible by four")
	}
	if len(data) > 65536 {
		return fmt.Errorf("vulki: update size %d exceeds 65536 bytes", len(data))
	}
	buffer.mu.Lock()
	if err := buffer.validateRange(offset, len(data)); err != nil {
		buffer.mu.Unlock()
		return err
	}
	handle := buffer.buffer
	r.retainBufferLocked(buffer)
	r.resources.add(buffer, submissionWrite)
	buffer.mu.Unlock()
	words := make([]uint32, len(data)/4)
	aligned := unsafe.Slice((*byte)(unsafe.Pointer(&words[0])), len(data))
	copy(aligned, data)

	state, err := r.device.beginOperation()
	if err != nil {
		return err
	}
	defer r.device.endOperation()
	pre := vk.BufferMemoryBarrier{
		SType:               vk.StructureTypeBufferMemoryBarrier,
		SrcAccessMask:       vk.AccessShaderReadBit | vk.AccessShaderWriteBit,
		DstAccessMask:       vk.AccessTransferWriteBit,
		SrcQueueFamilyIndex: ^uint32(0), DstQueueFamilyIndex: ^uint32(0),
		Buffer: handle, Offset: offset, Size: uint64(len(data)),
	}
	state.ops.bufferBarriers(
		state.deviceFns, r.command,
		vk.PipelineStageComputeShaderBit, vk.PipelineStageTransferBit,
		[]vk.BufferMemoryBarrier{pre},
	)
	if err := state.ops.updateBuffer(state.deviceFns, r.command, handle, offset, aligned); err != nil {
		return fmt.Errorf("vulki: record buffer update: %w", err)
	}
	post := vk.BufferMemoryBarrier{
		SType:               vk.StructureTypeBufferMemoryBarrier,
		SrcAccessMask:       vk.AccessTransferWriteBit,
		DstAccessMask:       vk.AccessShaderReadBit | vk.AccessShaderWriteBit,
		SrcQueueFamilyIndex: ^uint32(0), DstQueueFamilyIndex: ^uint32(0),
		Buffer: handle, Offset: offset, Size: uint64(len(data)),
	}
	state.ops.bufferBarriers(
		state.deviceFns, r.command,
		vk.PipelineStageTransferBit, vk.PipelineStageComputeShaderBit,
		[]vk.BufferMemoryBarrier{post},
	)
	return nil
}

// Upload records an arbitrary-size host upload to buffer at byte offset. The
// input is copied before Upload returns and may be reused immediately.
func (r *Recorder) Upload(buffer *Buffer, offset uint64, data []byte) error {
	if r == nil {
		return fmt.Errorf("vulki: recorder is closed")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if err := r.requireRecording(); err != nil {
		return err
	}
	if buffer == nil || buffer.device != r.device {
		return fmt.Errorf("vulki: upload buffer belongs to another device")
	}
	buffer.mu.Lock()
	defer buffer.mu.Unlock()
	if err := buffer.validateRange(offset, len(data)); err != nil {
		return err
	}
	if len(data) == 0 {
		return nil
	}

	state, err := r.device.beginOperation()
	if err != nil {
		return err
	}
	defer r.device.endOperation()
	transfer, err := r.device.acquireTransfer(state, TransferUpload, uint64(len(data)))
	if err != nil {
		return fmt.Errorf("vulki: prepare recorded upload: %w", err)
	}
	keepTransfer := false
	defer func() {
		if !keepTransfer {
			r.device.discardTransfer(state, transfer)
		}
	}()
	pointer, err := state.ops.mapMemory(state.deviceFns, state.device, transfer.memory, 0, uint64(len(data)))
	if err != nil {
		return fmt.Errorf("vulki: map recorded upload memory: %w", err)
	}
	if pointer == nil {
		state.ops.unmapMemory(state.deviceFns, state.device, transfer.memory)
		return fmt.Errorf("vulki: map recorded upload memory returned a nil pointer")
	}
	copy(unsafe.Slice((*byte)(pointer), len(data)), data)
	state.ops.unmapMemory(state.deviceFns, state.device, transfer.memory)

	pre := vk.BufferMemoryBarrier{
		SType:               vk.StructureTypeBufferMemoryBarrier,
		SrcAccessMask:       vk.AccessShaderReadBit | vk.AccessShaderWriteBit | vk.AccessTransferWriteBit,
		DstAccessMask:       vk.AccessTransferWriteBit,
		SrcQueueFamilyIndex: ^uint32(0), DstQueueFamilyIndex: ^uint32(0),
		Buffer: buffer.buffer, Offset: offset, Size: uint64(len(data)),
	}
	state.ops.bufferBarriers(
		state.deviceFns, r.command,
		vk.PipelineStageComputeShaderBit|vk.PipelineStageTransferBit,
		vk.PipelineStageTransferBit,
		[]vk.BufferMemoryBarrier{pre},
	)
	state.ops.copyBuffer(state.deviceFns, r.command, transfer.buffer, buffer.buffer, []vk.BufferCopy{{
		DstOffset: offset,
		Size:      uint64(len(data)),
	}})
	post := vk.BufferMemoryBarrier{
		SType:               vk.StructureTypeBufferMemoryBarrier,
		SrcAccessMask:       vk.AccessTransferWriteBit,
		DstAccessMask:       vk.AccessShaderReadBit | vk.AccessShaderWriteBit,
		SrcQueueFamilyIndex: ^uint32(0), DstQueueFamilyIndex: ^uint32(0),
		Buffer: buffer.buffer, Offset: offset, Size: uint64(len(data)),
	}
	state.ops.bufferBarriers(
		state.deviceFns, r.command,
		vk.PipelineStageTransferBit, vk.PipelineStageComputeShaderBit,
		[]vk.BufferMemoryBarrier{post},
	)
	r.retainBufferLocked(buffer)
	r.resources.add(buffer, submissionWrite)
	r.transfers = append(r.transfers, recorderTransfer{resource: transfer, reusable: true})
	keepTransfer = true
	return nil
}

// Download records a readback from buffer at byte offset. The destination is
// filled after GPU completion, when SubmitAndWait returns or, after Submit,
// when Submission.Wait or Submission.Poll observes completion. The caller must
// not access or modify destination until then.
func (r *Recorder) Download(buffer *Buffer, offset uint64, destination []byte) error {
	if r == nil {
		return fmt.Errorf("vulki: recorder is closed")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if err := r.requireRecording(); err != nil {
		return err
	}
	if buffer == nil || buffer.device != r.device {
		return fmt.Errorf("vulki: download buffer belongs to another device")
	}
	buffer.mu.Lock()
	defer buffer.mu.Unlock()
	if err := buffer.validateRange(offset, len(destination)); err != nil {
		return err
	}
	if len(destination) == 0 {
		return nil
	}

	state, err := r.device.beginOperation()
	if err != nil {
		return err
	}
	defer r.device.endOperation()
	transfer, err := r.device.acquireTransfer(state, TransferDownload, uint64(len(destination)))
	if err != nil {
		return fmt.Errorf("vulki: prepare recorded download: %w", err)
	}
	pre := vk.BufferMemoryBarrier{
		SType:               vk.StructureTypeBufferMemoryBarrier,
		SrcAccessMask:       vk.AccessShaderWriteBit | vk.AccessTransferWriteBit,
		DstAccessMask:       vk.AccessTransferReadBit,
		SrcQueueFamilyIndex: ^uint32(0), DstQueueFamilyIndex: ^uint32(0),
		Buffer: buffer.buffer, Offset: offset, Size: uint64(len(destination)),
	}
	state.ops.bufferBarriers(
		state.deviceFns, r.command,
		vk.PipelineStageComputeShaderBit|vk.PipelineStageTransferBit,
		vk.PipelineStageTransferBit,
		[]vk.BufferMemoryBarrier{pre},
	)
	state.ops.copyBuffer(state.deviceFns, r.command, buffer.buffer, transfer.buffer, []vk.BufferCopy{{
		SrcOffset: offset,
		Size:      uint64(len(destination)),
	}})
	host := vk.BufferMemoryBarrier{
		SType:               vk.StructureTypeBufferMemoryBarrier,
		SrcAccessMask:       vk.AccessTransferWriteBit,
		DstAccessMask:       vk.AccessHostReadBit,
		SrcQueueFamilyIndex: ^uint32(0), DstQueueFamilyIndex: ^uint32(0),
		Buffer: transfer.buffer, Size: uint64(len(destination)),
	}
	state.ops.bufferBarriers(
		state.deviceFns, r.command,
		vk.PipelineStageTransferBit, vk.PipelineStageHostBit,
		[]vk.BufferMemoryBarrier{host},
	)
	r.retainBufferLocked(buffer)
	r.resources.add(buffer, submissionRead)
	r.transfers = append(r.transfers, recorderTransfer{
		resource: transfer, destination: destination, reusable: true,
	})
	return nil
}

// Fill records a device-side fill of size bytes at byte offset with a repeated
// 32-bit value, which clears a counter or a region without a host upload.
// Offset and size must be divisible by four. A zero size records nothing.
func (r *Recorder) Fill(buffer *Buffer, offset, size uint64, value uint32) error {
	if r == nil {
		return fmt.Errorf("vulki: recorder is closed")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if err := r.requireRecording(); err != nil {
		return err
	}
	if buffer == nil || buffer.device != r.device {
		return fmt.Errorf("vulki: fill buffer belongs to another device")
	}
	if size == 0 {
		return nil
	}
	if offset%4 != 0 || size%4 != 0 {
		return fmt.Errorf("vulki: fill offset and size must be divisible by four")
	}
	if size > uint64(^uint(0)>>1) {
		return fmt.Errorf("vulki: fill size %d exceeds the platform range limit", size)
	}
	buffer.mu.Lock()
	if err := buffer.validateRange(offset, int(size)); err != nil {
		buffer.mu.Unlock()
		return err
	}
	handle := buffer.buffer
	r.retainBufferLocked(buffer)
	r.resources.add(buffer, submissionWrite)
	buffer.mu.Unlock()

	state, err := r.device.beginOperation()
	if err != nil {
		return err
	}
	defer r.device.endOperation()
	pre := vk.BufferMemoryBarrier{
		SType:               vk.StructureTypeBufferMemoryBarrier,
		SrcAccessMask:       vk.AccessShaderReadBit | vk.AccessShaderWriteBit | vk.AccessTransferWriteBit,
		DstAccessMask:       vk.AccessTransferWriteBit,
		SrcQueueFamilyIndex: ^uint32(0), DstQueueFamilyIndex: ^uint32(0),
		Buffer: handle, Offset: offset, Size: size,
	}
	state.ops.bufferBarriers(
		state.deviceFns, r.command,
		vk.PipelineStageComputeShaderBit|vk.PipelineStageTransferBit,
		vk.PipelineStageTransferBit,
		[]vk.BufferMemoryBarrier{pre},
	)
	if err := state.ops.fillBuffer(state.deviceFns, r.command, handle, offset, size, value); err != nil {
		return fmt.Errorf("vulki: record buffer fill: %w", err)
	}
	post := vk.BufferMemoryBarrier{
		SType:               vk.StructureTypeBufferMemoryBarrier,
		SrcAccessMask:       vk.AccessTransferWriteBit,
		DstAccessMask:       vk.AccessShaderReadBit | vk.AccessShaderWriteBit,
		SrcQueueFamilyIndex: ^uint32(0), DstQueueFamilyIndex: ^uint32(0),
		Buffer: handle, Offset: offset, Size: size,
	}
	state.ops.bufferBarriers(
		state.deviceFns, r.command,
		vk.PipelineStageTransferBit, vk.PipelineStageComputeShaderBit,
		[]vk.BufferMemoryBarrier{post},
	)
	return nil
}

// Copy records a device-side copy of size bytes between two buffers owned by
// this device, without a host round trip. Source and destination may be the
// same buffer, but Vulkan forbids overlapping source and destination ranges
// within one buffer, so Copy rejects them. A zero size records nothing.
func (r *Recorder) Copy(
	destination *Buffer, destinationOffset uint64,
	source *Buffer, sourceOffset uint64,
	size uint64,
) error {
	if r == nil {
		return fmt.Errorf("vulki: recorder is closed")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if err := r.requireRecording(); err != nil {
		return err
	}
	if destination == nil || destination.device != r.device {
		return fmt.Errorf("vulki: copy destination buffer belongs to another device")
	}
	if source == nil || source.device != r.device {
		return fmt.Errorf("vulki: copy source buffer belongs to another device")
	}
	if size == 0 {
		return nil
	}
	if size > uint64(^uint(0)>>1) {
		return fmt.Errorf("vulki: copy size %d exceeds the platform range limit", size)
	}
	if source == destination &&
		sourceOffset < destinationOffset+size && destinationOffset < sourceOffset+size {
		return fmt.Errorf("vulki: copy ranges within one buffer must not overlap")
	}

	// Validate both ranges before retaining anything, so a rejected copy leaves
	// no buffer reference behind.
	sourceHandle, err := checkBufferRange(source, sourceOffset, size)
	if err != nil {
		return err
	}
	destinationHandle, err := checkBufferRange(destination, destinationOffset, size)
	if err != nil {
		return err
	}
	r.retainForAccess(source, submissionRead)
	r.retainForAccess(destination, submissionWrite)

	state, err := r.device.beginOperation()
	if err != nil {
		return err
	}
	defer r.device.endOperation()
	pre := []vk.BufferMemoryBarrier{{
		SType:               vk.StructureTypeBufferMemoryBarrier,
		SrcAccessMask:       vk.AccessShaderWriteBit | vk.AccessTransferWriteBit,
		DstAccessMask:       vk.AccessTransferReadBit,
		SrcQueueFamilyIndex: ^uint32(0), DstQueueFamilyIndex: ^uint32(0),
		Buffer: sourceHandle, Offset: sourceOffset, Size: size,
	}, {
		SType:               vk.StructureTypeBufferMemoryBarrier,
		SrcAccessMask:       vk.AccessShaderReadBit | vk.AccessShaderWriteBit | vk.AccessTransferWriteBit,
		DstAccessMask:       vk.AccessTransferWriteBit,
		SrcQueueFamilyIndex: ^uint32(0), DstQueueFamilyIndex: ^uint32(0),
		Buffer: destinationHandle, Offset: destinationOffset, Size: size,
	}}
	state.ops.bufferBarriers(
		state.deviceFns, r.command,
		vk.PipelineStageComputeShaderBit|vk.PipelineStageTransferBit,
		vk.PipelineStageTransferBit,
		pre,
	)
	state.ops.copyBuffer(state.deviceFns, r.command, sourceHandle, destinationHandle, []vk.BufferCopy{{
		SrcOffset: sourceOffset,
		DstOffset: destinationOffset,
		Size:      size,
	}})
	post := vk.BufferMemoryBarrier{
		SType:               vk.StructureTypeBufferMemoryBarrier,
		SrcAccessMask:       vk.AccessTransferWriteBit,
		DstAccessMask:       vk.AccessShaderReadBit | vk.AccessShaderWriteBit,
		SrcQueueFamilyIndex: ^uint32(0), DstQueueFamilyIndex: ^uint32(0),
		Buffer: destinationHandle, Offset: destinationOffset, Size: size,
	}
	state.ops.bufferBarriers(
		state.deviceFns, r.command,
		vk.PipelineStageTransferBit, vk.PipelineStageComputeShaderBit,
		[]vk.BufferMemoryBarrier{post},
	)
	return nil
}

// checkBufferRange validates a byte range and returns the native handle.
func checkBufferRange(buffer *Buffer, offset, size uint64) (vk.Buffer, error) {
	buffer.mu.Lock()
	defer buffer.mu.Unlock()
	if err := buffer.validateRange(offset, int(size)); err != nil {
		return 0, err
	}
	return buffer.buffer, nil
}

// retainForAccess retains buffer for this recording and records how the
// submission accesses it. Buffers are locked one at a time, so a command using
// two of them cannot order their mutexes inconsistently. Repeated calls for one
// buffer keep a single reference and merge the access.
func (r *Recorder) retainForAccess(buffer *Buffer, access submissionAccess) {
	buffer.mu.Lock()
	defer buffer.mu.Unlock()
	r.retainBufferLocked(buffer)
	r.resources.add(buffer, access)
}

// Barrier records a compute-to-compute memory dependency for buffers.
func (r *Recorder) Barrier(buffers ...*Buffer) error {
	if r == nil {
		return fmt.Errorf("vulki: recorder is closed")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if err := r.requireRecording(); err != nil {
		return err
	}
	if len(buffers) == 0 {
		return nil
	}
	barriers := make([]vk.BufferMemoryBarrier, len(buffers))
	for index, buffer := range buffers {
		if buffer == nil || buffer.device != r.device {
			return fmt.Errorf("vulki: barrier buffer %d belongs to another device", index)
		}
		buffer.mu.Lock()
		if buffer.closed || buffer.buffer == 0 {
			buffer.mu.Unlock()
			return fmt.Errorf("vulki: barrier buffer %d is closed", index)
		}
		handle := buffer.buffer
		r.retainBufferLocked(buffer)
		buffer.mu.Unlock()
		// The barrier orders accesses recorded elsewhere but does not itself
		// read or write the buffer, so it does not change hazard classification.
		barriers[index] = vk.BufferMemoryBarrier{
			SType:               vk.StructureTypeBufferMemoryBarrier,
			SrcAccessMask:       vk.AccessShaderReadBit | vk.AccessShaderWriteBit,
			DstAccessMask:       vk.AccessShaderReadBit | vk.AccessShaderWriteBit,
			SrcQueueFamilyIndex: ^uint32(0), DstQueueFamilyIndex: ^uint32(0),
			Buffer: handle, Size: vk.WholeSize,
		}
	}
	state, err := r.device.beginOperation()
	if err != nil {
		return err
	}
	defer r.device.endOperation()
	state.ops.bufferBarriers(
		state.deviceFns, r.command,
		vk.PipelineStageComputeShaderBit, vk.PipelineStageComputeShaderBit,
		barriers,
	)
	return nil
}

// Dispatch records one dispatch using kernel and bindings.
func (r *Recorder) Dispatch(kernel *Kernel, bindings *BindingSet, groups Workgroups) error {
	if r == nil {
		return fmt.Errorf("vulki: recorder is closed")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if err := r.requireRecording(); err != nil {
		return err
	}
	if kernel == nil || bindings == nil || kernel.device != r.device || bindings.device != r.device || bindings.kernel != kernel {
		return fmt.Errorf("vulki: dispatch resources do not belong to this recorder and kernel")
	}
	if err := r.device.validateWorkgroups(groups); err != nil {
		return err
	}
	bindings.mu.Lock()
	if bindings.closed {
		bindings.mu.Unlock()
		return fmt.Errorf("vulki: binding set is closed")
	}
	state, err := r.device.beginOperation()
	if err != nil {
		bindings.mu.Unlock()
		return err
	}
	defer r.device.endOperation()
	r.retainBindingSet(bindings)
	r.resources.merge(bindings.resources)
	state.kernelOps.bindPipeline(state.deviceFns, r.command, vk.PipelineBindPointCompute, kernel.pipeline)
	state.kernelOps.bindDescriptorSets(
		state.deviceFns, r.command, vk.PipelineBindPointCompute,
		kernel.pipelineLayout, 0, []vk.DescriptorSet{bindings.set},
	)
	state.kernelOps.dispatch(state.deviceFns, r.command, groups.X, groups.Y, groups.Z)
	bindings.mu.Unlock()
	return nil
}

// DispatchIndirectCommandSize is the byte size of the dispatch arguments read
// by DispatchIndirect: three consecutive uint32 workgroup counts for the x, y,
// and z dimensions.
const DispatchIndirectCommandSize uint64 = uint64(unsafe.Sizeof(vk.DispatchIndirectCommand{}))

// DispatchIndirect records one dispatch whose workgroup counts are read from
// arguments at byte offset instead of from the host. The offset must be
// divisible by four and the DispatchIndirectCommandSize bytes at that offset
// must lie inside the buffer. An earlier dispatch or recorded write in the same
// recording may produce the counts; DispatchIndirect orders that write before
// the indirect read. Vulkan reads the counts after this call returns, so they
// are not validated here and the producing kernel must keep them within
// Limits.MaxComputeWorkGroupCount.
func (r *Recorder) DispatchIndirect(kernel *Kernel, bindings *BindingSet, arguments *Buffer, offset uint64) error {
	if r == nil {
		return fmt.Errorf("vulki: recorder is closed")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if err := r.requireRecording(); err != nil {
		return err
	}
	if kernel == nil || bindings == nil || kernel.device != r.device || bindings.device != r.device || bindings.kernel != kernel {
		return fmt.Errorf("vulki: dispatch resources do not belong to this recorder and kernel")
	}
	if arguments == nil || arguments.device != r.device {
		return fmt.Errorf("vulki: dispatch argument buffer belongs to another device")
	}
	if offset%4 != 0 {
		return fmt.Errorf("vulki: dispatch argument offset %d must be divisible by four", offset)
	}
	bindings.mu.Lock()
	if bindings.closed {
		bindings.mu.Unlock()
		return fmt.Errorf("vulki: binding set is closed")
	}
	arguments.mu.Lock()
	if err := arguments.validateRange(offset, int(DispatchIndirectCommandSize)); err != nil {
		arguments.mu.Unlock()
		bindings.mu.Unlock()
		return err
	}
	handle := arguments.buffer
	r.retainBufferLocked(arguments)
	r.resources.add(arguments, submissionRead)
	arguments.mu.Unlock()
	state, err := r.device.beginOperation()
	if err != nil {
		bindings.mu.Unlock()
		return err
	}
	defer r.device.endOperation()
	defer bindings.mu.Unlock()

	r.retainBindingSet(bindings)
	r.resources.merge(bindings.resources)
	barrier := vk.BufferMemoryBarrier{
		SType:               vk.StructureTypeBufferMemoryBarrier,
		SrcAccessMask:       vk.AccessShaderWriteBit | vk.AccessTransferWriteBit,
		DstAccessMask:       vk.AccessIndirectCommandReadBit,
		SrcQueueFamilyIndex: ^uint32(0), DstQueueFamilyIndex: ^uint32(0),
		Buffer: handle, Offset: offset, Size: DispatchIndirectCommandSize,
	}
	state.ops.bufferBarriers(
		state.deviceFns, r.command,
		vk.PipelineStageComputeShaderBit|vk.PipelineStageTransferBit,
		vk.PipelineStageDrawIndirectBit,
		[]vk.BufferMemoryBarrier{barrier},
	)
	state.kernelOps.bindPipeline(state.deviceFns, r.command, vk.PipelineBindPointCompute, kernel.pipeline)
	state.kernelOps.bindDescriptorSets(
		state.deviceFns, r.command, vk.PipelineBindPointCompute,
		kernel.pipelineLayout, 0, []vk.DescriptorSet{bindings.set},
	)
	if err := state.kernelOps.dispatchIndirect(state.deviceFns, r.command, handle, offset); err != nil {
		return fmt.Errorf("vulki: record indirect dispatch: %w", err)
	}
	return nil
}

// Submit ends recording, submits once without waiting, and hands completion
// tracking to the returned Submission. It may be called only while recording.
// After Submit succeeds the Recorder accepts no further commands; the caller
// must observe completion through Submission.Wait or Submission.Poll before
// reusing recorded download destinations. On error the recording is aborted
// and its resources are released.
func (r *Recorder) Submit() (*Submission, error) {
	if r == nil {
		return nil, fmt.Errorf("vulki: recorder is closed")
	}
	return r.device.Submit(r)
}

// SubmitAndWait ends recording, submits once, waits for completion, and closes
// the Recorder. It may be called only while recording. If submission succeeds
// but completion cannot be established, referenced resources remain retained
// until the Device is closed.
func (r *Recorder) SubmitAndWait() error {
	submission, err := r.Submit()
	if err != nil {
		return err
	}
	return submission.Wait()
}

// completeSubmitted fills recorded download destinations and releases the
// recorder after its queue submission is known to have completed.
func (r *Recorder) completeSubmitted(state *deviceState) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.state != recorderCompletionUnknown {
		return nil
	}
	r.resolveTimestamps(state)
	readErr := r.readDownloads(state)
	finishErr := r.finish(
		state,
		recorderSubmitted,
		recorderRecycleCommands,
		recorderRecycleTransfers,
	)
	return errors.Join(readErr, finishErr)
}

// Abort discards an unsubmitted recording and releases its resources.
// Repeated calls return nil.
func (r *Recorder) Abort() error {
	return r.abort(false)
}

// Close is equivalent to Abort for a recording and is otherwise a no-op.
func (r *Recorder) Close() error {
	return r.Abort()
}

func (r *Recorder) closeFromDevice() error {
	return r.abort(true)
}

func (r *Recorder) abort(fromDevice bool) error {
	if r == nil {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.state != recorderRecording && (!fromDevice || r.state != recorderCompletionUnknown) {
		return nil
	}
	var state *deviceState
	if fromDevice {
		r.device.mu.Lock()
		state = r.device.state
		r.device.mu.Unlock()
		if state == nil {
			return fmt.Errorf("vulki: recorder owner is closed")
		}
	} else {
		var err error
		state, err = r.device.beginOperation()
		if err != nil {
			return err
		}
		defer r.device.endOperation()
	}
	if r.state == recorderCompletionUnknown {
		return r.finish(
			state,
			recorderSubmitted,
			recorderDiscardCommands,
			recorderDiscardTransfers,
		)
	}
	commandDisposition := recorderRecycleCommands
	if fromDevice {
		commandDisposition = recorderDiscardCommands
	}
	return r.finish(
		state,
		recorderAborted,
		commandDisposition,
		recorderRecycleTransfers,
	)
}

func (r *Recorder) requireRecording() error {
	if r.state != recorderRecording {
		return fmt.Errorf("vulki: recorder is not recording")
	}
	return nil
}

func (r *Recorder) retainBufferLocked(buffer *Buffer) {
	if slices.Contains(r.buffers, buffer) {
		return
	}
	buffer.references++
	r.buffers = append(r.buffers, buffer)
}

func (r *Recorder) retainBindingSet(set *BindingSet) {
	if slices.Contains(r.bindingSets, set) {
		return
	}
	set.recorders++
	r.bindingSets = append(r.bindingSets, set)
}

func (r *Recorder) finish(
	state *deviceState,
	final recorderState,
	commandDisposition recorderCommandDisposition,
	transferDisposition recorderTransferDisposition,
) error {
	err := r.closeNative(state, commandDisposition, transferDisposition)
	r.releaseReferences()
	r.state = final
	r.device.removeChild(r.childID)
	return err
}

func (r *Recorder) closeNative(
	state *deviceState,
	commandDisposition recorderCommandDisposition,
	transferDisposition recorderTransferDisposition,
) error {
	if r.tsPool != 0 {
		state.ops.destroyQueryPool(state.deviceFns, state.device, r.tsPool)
		r.tsPool = 0
	}
	var commandErr error
	if r.commands != nil {
		commands := r.commands
		r.commands = nil
		r.command = 0
		if commandDisposition == recorderRecycleCommands {
			commandErr = r.device.recycleCommandResource(state, commands)
		} else {
			r.device.discardCommandResource(state, commands)
		}
	}
	for index := len(r.transfers) - 1; index >= 0; index-- {
		transfer := r.transfers[index]
		if transferDisposition == recorderRecycleTransfers && transfer.reusable {
			r.device.releaseTransfer(state, transfer.resource)
		} else {
			r.device.discardTransfer(state, transfer.resource)
		}
		transfer.destination = nil
	}
	r.transfers = nil
	r.resources = nil
	return commandErr
}

func (r *Recorder) readDownloads(state *deviceState) error {
	for index := range r.transfers {
		transfer := &r.transfers[index]
		if transfer.destination == nil {
			continue
		}
		if err := readTransferMemory(state, transfer.resource, 0, transfer.destination); err != nil {
			transfer.reusable = false
			return fmt.Errorf("vulki: read recorded download memory: %w", err)
		}
	}
	return nil
}

func (r *Recorder) releaseReferences() {
	for _, buffer := range r.buffers {
		buffer.mu.Lock()
		if buffer.references > 0 {
			buffer.references--
		}
		buffer.mu.Unlock()
	}
	r.buffers = nil
	for _, set := range r.bindingSets {
		set.mu.Lock()
		if set.recorders > 0 {
			set.recorders--
		}
		set.mu.Unlock()
	}
	r.bindingSets = nil
}
