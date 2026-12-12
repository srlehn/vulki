package vulki

import (
	"cmp"
	"fmt"
	"math"
	"slices"
	"sync"
	"unsafe"

	"github.com/srlehn/vulki/vk"
)

type recorderState uint8

const (
	// recorderRecording accepts commands.
	recorderRecording recorderState = iota + 1
	// recorderSealed is a sealed Recording with no submission in flight.
	recorderSealed
	// recorderClaimed is a sealed Recording that a Submit call has claimed and
	// not yet handed to the queue.
	recorderClaimed
	// recorderPending is a sealed Recording whose submission has not had its
	// completion observed.
	recorderPending
	// recorderUnknown is a sealed Recording whose submission completion could
	// not be established; its resources stay retained until device close.
	recorderUnknown
	// recorderClosed has released its resources.
	recorderClosed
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

// Recorder records buffer transfers, updates, barriers, and dispatches into
// one command buffer, which Seal turns into a Recording for submission. A
// Recorder is not safe for concurrent method calls.
type Recorder struct {
	mu sync.Mutex
	// submitMu is held by the Submit call that is handling this recording, from
	// before its claim until it returns.
	submitMu  sync.Mutex
	device    *Device
	childID   uint64
	commands  *commandResource
	command   vk.CommandBuffer
	state     recorderState
	reusable  bool
	submitted bool
	closing   bool
	// submitFailed marks a command buffer that a failed queue submission
	// referenced. It stays submittable, but is discarded rather than returned
	// to the idle pool on release.
	submitFailed bool
	// claim identifies the Submit call that holds a claimed recording.
	claim       *submissionReservation
	inflight    *Submission
	releaseErr  error
	buffers     []*Buffer
	bindingSets []*BindingSet
	transfers   []recorderTransfer
	slots       []*UploadSlot
	resources   submissionResources
	tsPool      vk.QueryPool
	tsLabels    []string
	tsOpen      bool
	// pendingBarriers holds the current run of consecutive barriers, recorded
	// as one vkCmdPipelineBarrier by flushBarriers.
	pendingBarriers    []vk.BufferMemoryBarrier
	pendingSource      vk.PipelineStageFlags
	pendingDestination vk.PipelineStageFlags
	// retainedBuffers, retainedSets, and resourceIndex index buffers,
	// bindingSets, and resources, so recording a command that names an
	// already retained object costs a map lookup instead of a scan.
	retainedBuffers map[*Buffer]struct{}
	retainedSets    map[*BindingSet]struct{}
	resourceIndex   map[*Buffer]int
	// visibleArguments holds the argument buffers whose every write recorded
	// so far is already visible to the indirect-command reads of later
	// dispatches, so DispatchIndirect needs no further barrier for them.
	visibleArguments map[*Buffer]struct{}
	// setScratch and copyScratch carry the single descriptor set or copy
	// region of a command to the driver without a per-call allocation.
	setScratch  [1]vk.DescriptorSet
	copyScratch [1]vk.BufferCopy
	// fillOne, fillPlans, and fillOrdered are reused by every fill call.
	fillOne     [1]FillRegion
	fillPlans   []fillPlan
	fillOrdered []fillPlan
	// The compute pipeline and descriptor set last bound in this command
	// buffer. Bind state persists across every later command in it.
	pipelineBound bool
	boundPipeline vk.Pipeline
	setBound      bool
	boundLayout   vk.PipelineLayout
	boundSet      vk.DescriptorSet
}

type recorderTransfer struct {
	resource    *transferResource
	destination []byte
	reusable    bool
}

// NewRecorder begins a one-shot command recording owned by d. Its Recording is
// submitted once and releases its resources when that submission completes.
// The command buffer carries the one-time-submit usage, which lets drivers
// execute it faster than a reusable one. It records host uploads with Upload
// and UploadRegions.
func (d *Device) NewRecorder() (*Recorder, error) {
	return d.newRecorder(false)
}

// NewReusableRecorder begins a command recording owned by d whose Recording
// can be submitted many times without recording again. Host data that changes
// per submission goes through UploadSlot; Upload and UploadRegions are
// refused, because a fixed upload would be copied from host memory again on
// every submission. Upload fixed data once with a one-shot recording and Copy
// it inside the reusable one instead.
func (d *Device) NewReusableRecorder() (*Recorder, error) {
	return d.newRecorder(true)
}

func (d *Device) newRecorder(reusable bool) (*Recorder, error) {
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
		reusable: reusable,
	}
	// A reusable command buffer is resubmitted after each observed completion,
	// which the one-time-submit usage forbids.
	begin := vk.CommandBufferBeginInfo{SType: vk.StructureTypeCommandBufferBeginInfo}
	if !reusable {
		begin.Flags = vk.CommandBufferUsageOneTimeSubmitBit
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
// divisible by four, and data must not exceed 65536 bytes. The data becomes
// part of the command buffer, so every submission of a sealed Recording writes
// the same bytes; use UploadSlot for data that changes between submissions.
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
	r.addResource(buffer, submissionWrite)
	buffer.mu.Unlock()
	words := make([]uint32, len(data)/4)
	aligned := unsafe.Slice((*byte)(unsafe.Pointer(&words[0])), len(data))
	copy(aligned, data)

	state, err := r.device.beginOperation()
	if err != nil {
		return err
	}
	defer r.device.endOperation()
	// The source scope names transfer writes as well as shader accesses, so an
	// earlier fill, copy, upload, or update of the same bytes is ordered before
	// this write directly, whether or not its own barrier ends up merged with
	// this one or was recorded in an earlier command buffer.
	r.queueBarrier(
		vk.PipelineStageComputeShaderBit|vk.PipelineStageTransferBit,
		vk.PipelineStageTransferBit,
		vk.BufferMemoryBarrier{
			SType:               vk.StructureTypeBufferMemoryBarrier,
			SrcAccessMask:       vk.AccessUniformReadBit | vk.AccessShaderReadBit | vk.AccessShaderWriteBit | vk.AccessTransferWriteBit,
			DstAccessMask:       vk.AccessTransferWriteBit,
			SrcQueueFamilyIndex: vk.QueueFamilyIgnored, DstQueueFamilyIndex: vk.QueueFamilyIgnored,
			Buffer: handle, Offset: offset, Size: uint64(len(data)),
		},
	)
	r.flushBarriers(state)
	if err := state.ops.updateBuffer(state.deviceFns, r.command, handle, offset, aligned); err != nil {
		return fmt.Errorf("vulki: record buffer update: %w", err)
	}
	r.queueBarrier(vk.PipelineStageTransferBit, vk.PipelineStageComputeShaderBit, vk.BufferMemoryBarrier{
		SType:               vk.StructureTypeBufferMemoryBarrier,
		SrcAccessMask:       vk.AccessTransferWriteBit,
		DstAccessMask:       vk.AccessUniformReadBit | vk.AccessShaderReadBit | vk.AccessShaderWriteBit,
		SrcQueueFamilyIndex: vk.QueueFamilyIgnored, DstQueueFamilyIndex: vk.QueueFamilyIgnored,
		Buffer: handle, Offset: offset, Size: uint64(len(data)),
	})
	return nil
}

// queueBarrier adds a buffer barrier to the pending run instead of recording
// it. A run of barriers with no command between them records as one
// vkCmdPipelineBarrier whose stage masks are the union of the run's masks and
// which carries every buffer barrier of the run. The merged stage masks keep
// every execution dependency of the run, but each buffer barrier keeps its own
// access masks, so a memory dependency that only arose by chaining two
// separate barriers is not carried over. Every barrier the recorder queues in
// front of a write therefore names in its own source scope each earlier write
// it must order, instead of relying on a chain.
func (r *Recorder) queueBarrier(source, destination vk.PipelineStageFlags, barrier vk.BufferMemoryBarrier) {
	r.pendingBarriers = append(r.pendingBarriers, barrier)
	r.pendingSource |= source
	r.pendingDestination |= destination
}

// flushBarriers records the pending barrier run, if any. Every command other
// than a barrier is recorded after a flush, and Seal flushes before ending the
// command buffer, so barriers keep their position relative to commands.
func (r *Recorder) flushBarriers(state *deviceState) {
	if len(r.pendingBarriers) == 0 {
		return
	}
	state.ops.bufferBarriers(
		state.deviceFns, r.command,
		r.pendingSource, r.pendingDestination,
		r.pendingBarriers,
	)
	r.pendingBarriers = r.pendingBarriers[:0]
	r.pendingSource, r.pendingDestination = 0, 0
}

// Upload records an arbitrary-size host upload to buffer at byte offset. The
// input is copied before Upload returns and may be reused immediately. It is
// the single-region case of UploadRegions and requires a one-shot recorder.
func (r *Recorder) Upload(buffer *Buffer, offset uint64, data []byte) error {
	if r == nil {
		return fmt.Errorf("vulki: recorder is closed")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.uploadRegions([]UploadRegion{{Buffer: buffer, Offset: offset, Data: data}})
}

// UploadRegion is one destination range of a batched host upload recorded by
// Recorder.UploadRegions.
type UploadRegion struct {
	// Buffer receives Data and must belong to the recording device.
	Buffer *Buffer
	// Offset is the byte offset in Buffer at which Data lands.
	Offset uint64
	// Data is copied into staging before UploadRegions returns and may be
	// reused immediately. An empty Data records nothing.
	Data []byte
}

// uploadGroup collects the copy regions of one destination buffer so that all
// regions of a buffer are recorded as a single copy command.
type uploadGroup struct {
	buffer  *Buffer
	handle  vk.Buffer
	regions []vk.BufferCopy
}

// UploadRegions records one host upload that writes several disjoint ranges,
// using one staging resource and one host-visible mapping for the whole batch
// instead of one per range. Regions naming the same destination buffer are
// recorded as a single copy command; each further destination buffer adds one
// more copy command. All inputs are copied before UploadRegions returns and may
// be reused immediately.
//
// Staging holds the region data packed tightly in argument order, so the batch
// acquires exactly the sum of the region lengths and a matching
// Device.ReserveTransfer reservation serves it without allocating.
//
// Destination ranges must not overlap, because Vulkan forbids writing one
// location through more than one region of a copy. Empty regions are validated
// and then ignored, and a batch with no non-empty region records nothing and
// returns nil. UploadRegions requires a one-shot recorder.
func (r *Recorder) UploadRegions(regions ...UploadRegion) error {
	if r == nil {
		return fmt.Errorf("vulki: recorder is closed")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.uploadRegions(regions)
}

func (r *Recorder) uploadRegions(regions []UploadRegion) error {
	if err := r.requireRecording(); err != nil {
		return err
	}
	if r.reusable {
		return fmt.Errorf("vulki: a reusable recorder takes host data through UploadSlot; " +
			"upload fixed data with a one-shot recording and Copy it")
	}
	groups, total, err := r.planUploadRegions(regions)
	if err != nil || total == 0 {
		return err
	}
	_, err = r.recordUpload(groups, total, func(state *deviceState, transfer *transferResource) error {
		return writeUploadStaging(state, transfer, regions, total)
	})
	return err
}

// recordUpload acquires one staging resource of total bytes, lets fill write
// it when fill is not nil, and records the copies of every group between one
// pre-barrier and one post-barrier command. The staging lease is retained by
// the recording and returned for callers that rewrite it later.
func (r *Recorder) recordUpload(
	groups []uploadGroup,
	total uint64,
	fill func(*deviceState, *transferResource) error,
) (*transferResource, error) {
	state, err := r.device.beginOperation()
	if err != nil {
		return nil, err
	}
	defer r.device.endOperation()
	transfer, err := r.device.acquireTransfer(state, TransferUpload, total)
	if err != nil {
		return nil, fmt.Errorf("vulki: prepare recorded upload: %w", err)
	}
	keepTransfer := false
	defer func() {
		if !keepTransfer {
			r.device.discardTransfer(state, transfer)
		}
	}()
	if fill != nil {
		if err := fill(state, transfer); err != nil {
			return nil, err
		}
	}

	for _, group := range groups {
		for _, region := range group.regions {
			r.queueBarrier(
				vk.PipelineStageComputeShaderBit|vk.PipelineStageTransferBit,
				vk.PipelineStageTransferBit,
				vk.BufferMemoryBarrier{
					SType:               vk.StructureTypeBufferMemoryBarrier,
					SrcAccessMask:       vk.AccessUniformReadBit | vk.AccessShaderReadBit | vk.AccessShaderWriteBit | vk.AccessTransferWriteBit,
					DstAccessMask:       vk.AccessTransferWriteBit,
					SrcQueueFamilyIndex: vk.QueueFamilyIgnored, DstQueueFamilyIndex: vk.QueueFamilyIgnored,
					Buffer: group.handle, Offset: region.DstOffset, Size: region.Size,
				},
			)
		}
	}
	r.flushBarriers(state)
	// Every copy sits between the two barrier runs, so one barrier per side
	// covers the whole batch however many destinations it names.
	for _, group := range groups {
		state.ops.copyBuffer(state.deviceFns, r.command, transfer.buffer, group.handle, group.regions)
	}
	for _, group := range groups {
		for _, region := range group.regions {
			r.queueBarrier(vk.PipelineStageTransferBit, vk.PipelineStageComputeShaderBit, vk.BufferMemoryBarrier{
				SType:               vk.StructureTypeBufferMemoryBarrier,
				SrcAccessMask:       vk.AccessTransferWriteBit,
				DstAccessMask:       vk.AccessUniformReadBit | vk.AccessShaderReadBit | vk.AccessShaderWriteBit,
				SrcQueueFamilyIndex: vk.QueueFamilyIgnored, DstQueueFamilyIndex: vk.QueueFamilyIgnored,
				Buffer: group.handle, Offset: region.DstOffset, Size: region.Size,
			})
		}
	}
	for _, group := range groups {
		r.retainForAccess(group.buffer, submissionWrite)
	}
	r.transfers = append(r.transfers, recorderTransfer{resource: transfer, reusable: true})
	keepTransfer = true
	return transfer, nil
}

// planUploadRegions validates every region and groups the non-empty ones by
// destination buffer, without acquiring staging or retaining a buffer, so a
// rejected batch leaves nothing behind. Buffers are locked one at a time, so a
// batch naming several destinations cannot order their mutexes inconsistently
// against a concurrent recording.
func (r *Recorder) planUploadRegions(regions []UploadRegion) ([]uploadGroup, uint64, error) {
	var groups []uploadGroup
	total := uint64(0)
	for index, region := range regions {
		if region.Buffer == nil || region.Buffer.device != r.device {
			return nil, 0, fmt.Errorf("vulki: upload region %d buffer belongs to another device", index)
		}
		handle, err := checkBufferRange(region.Buffer, region.Offset, uint64(len(region.Data)))
		if err != nil {
			return nil, 0, err
		}
		if len(region.Data) == 0 {
			continue
		}
		size := uint64(len(region.Data))
		if size > math.MaxInt-total {
			return nil, 0, fmt.Errorf("vulki: upload region total size exceeds the platform range limit")
		}
		copyRegion := vk.BufferCopy{SrcOffset: total, DstOffset: region.Offset, Size: size}
		total += size
		position := slices.IndexFunc(groups, func(group uploadGroup) bool {
			return group.buffer == region.Buffer
		})
		if position < 0 {
			groups = append(groups, uploadGroup{buffer: region.Buffer, handle: handle})
			position = len(groups) - 1
		}
		groups[position].regions = append(groups[position].regions, copyRegion)
	}
	if err := checkUploadRegionOverlap(groups); err != nil {
		return nil, 0, err
	}
	return groups, total, nil
}

// checkUploadRegionOverlap rejects destination ranges that overlap within one
// buffer, which Vulkan forbids within a single copy command.
func checkUploadRegionOverlap(groups []uploadGroup) error {
	for _, group := range groups {
		if len(group.regions) < 2 {
			continue
		}
		ordered := slices.Clone(group.regions)
		slices.SortFunc(ordered, func(first, second vk.BufferCopy) int {
			return cmp.Compare(first.DstOffset, second.DstOffset)
		})
		for index := 1; index < len(ordered); index++ {
			previous := ordered[index-1]
			if ordered[index].DstOffset < previous.DstOffset+previous.Size {
				return fmt.Errorf(
					"vulki: upload regions overlap in one destination at offsets %d and %d",
					previous.DstOffset, ordered[index].DstOffset,
				)
			}
		}
	}
	return nil
}

// writeUploadStaging maps the staging allocation once and packs the non-empty
// region data into it in argument order, which keeps the host writes sequential
// through a mapping that is usually uncached. Upload staging always selects
// host-coherent memory, so no flush is needed.
func writeUploadStaging(
	state *deviceState,
	transfer *transferResource,
	regions []UploadRegion,
	total uint64,
) error {
	pointer, err := state.ops.mapMemory(state.deviceFns, state.device, transfer.memory, 0, total)
	if err != nil {
		return fmt.Errorf("vulki: map recorded upload memory: %w", err)
	}
	if pointer == nil {
		state.ops.unmapMemory(state.deviceFns, state.device, transfer.memory)
		return fmt.Errorf("vulki: map recorded upload memory returned a nil pointer")
	}
	staging := unsafe.Slice((*byte)(pointer), int(total))
	written := 0
	for _, region := range regions {
		if len(region.Data) == 0 {
			continue
		}
		written += copy(staging[written:], region.Data)
	}
	state.ops.unmapMemory(state.deviceFns, state.device, transfer.memory)
	return nil
}

// Download records a readback from buffer at byte offset. The destination is
// filled when Submission.Wait or Submission.Poll observes completion, and the
// caller must not access or modify it until then. The destination is fixed at
// record time: every completed submission of a reusable Recording refills it.
// A submission whose Recording was closed before Wait or Poll began to read it
// back leaves it untouched; see Recording.Close.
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
	r.queueBarrier(
		vk.PipelineStageComputeShaderBit|vk.PipelineStageTransferBit,
		vk.PipelineStageTransferBit,
		vk.BufferMemoryBarrier{
			SType:               vk.StructureTypeBufferMemoryBarrier,
			SrcAccessMask:       vk.AccessShaderWriteBit | vk.AccessTransferWriteBit,
			DstAccessMask:       vk.AccessTransferReadBit,
			SrcQueueFamilyIndex: vk.QueueFamilyIgnored, DstQueueFamilyIndex: vk.QueueFamilyIgnored,
			Buffer: buffer.buffer, Offset: offset, Size: uint64(len(destination)),
		},
	)
	r.flushBarriers(state)
	r.copyScratch[0] = vk.BufferCopy{SrcOffset: offset, Size: uint64(len(destination))}
	state.ops.copyBuffer(state.deviceFns, r.command, buffer.buffer, transfer.buffer, r.copyScratch[:])
	// The compute destination stage orders the copy's read of buffer before a
	// later dispatch that writes it; a write after a read needs only that
	// execution dependency.
	r.queueBarrier(
		vk.PipelineStageTransferBit,
		vk.PipelineStageHostBit|vk.PipelineStageComputeShaderBit,
		vk.BufferMemoryBarrier{
			SType:               vk.StructureTypeBufferMemoryBarrier,
			SrcAccessMask:       vk.AccessTransferWriteBit,
			DstAccessMask:       vk.AccessHostReadBit,
			SrcQueueFamilyIndex: vk.QueueFamilyIgnored, DstQueueFamilyIndex: vk.QueueFamilyIgnored,
			Buffer: transfer.buffer, Size: uint64(len(destination)),
		},
	)
	r.retainBufferLocked(buffer)
	r.addResource(buffer, submissionRead)
	r.transfers = append(r.transfers, recorderTransfer{
		resource: transfer, destination: destination, reusable: true,
	})
	return nil
}

// Fill records a device-side fill of size bytes at byte offset with a repeated
// 32-bit value, which clears a counter or a region without a host upload.
// Offset and size must be divisible by four. A zero size records nothing. It
// is the single-region case of FillRegions.
func (r *Recorder) Fill(buffer *Buffer, offset, size uint64, value uint32) error {
	if r == nil {
		return fmt.Errorf("vulki: recorder is closed")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.fillOne[0] = FillRegion{Buffer: buffer, Offset: offset, Size: size, Value: value}
	return r.fillRegions(r.fillOne[:])
}

// FillRegion is one range of a batched device-side fill recorded by
// Recorder.FillRegions.
type FillRegion struct {
	// Buffer receives the fill and must belong to the recording device.
	Buffer *Buffer
	// Offset is the byte offset of the range and must be divisible by four.
	Offset uint64
	// Size is the byte length of the range and must be divisible by four. An
	// empty region records nothing.
	Size uint64
	// Value is the 32-bit pattern repeated across the range.
	Value uint32
}

// fillPlan is one validated, non-empty region of a fill batch.
type fillPlan struct {
	buffer *Buffer
	handle vk.Buffer
	offset uint64
	size   uint64
	value  uint32
}

// FillRegions records device-side fills of several ranges, each with its own
// repeated 32-bit value, as one batch: one barrier before all fills and one
// after them, instead of a pair around every fill. Vulkan has no multi-range
// fill, so each non-empty region is still one fill command. Ranges within one
// buffer must not overlap, because the fills of a batch are not ordered
// against each other. The whole batch is validated before anything is
// recorded or retained; empty regions are checked for their buffer and then
// ignored, and a batch with no non-empty region records nothing.
func (r *Recorder) FillRegions(regions ...FillRegion) error {
	if r == nil {
		return fmt.Errorf("vulki: recorder is closed")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.fillRegions(regions)
}

func (r *Recorder) fillRegions(regions []FillRegion) error {
	if err := r.requireRecording(); err != nil {
		return err
	}
	plans, err := r.planFillRegions(regions)
	if err != nil || len(plans) == 0 {
		return err
	}
	state, err := r.device.beginOperation()
	if err != nil {
		return err
	}
	defer r.device.endOperation()
	for _, plan := range plans {
		r.retainForAccess(plan.buffer, submissionWrite)
		r.queueBarrier(
			vk.PipelineStageComputeShaderBit|vk.PipelineStageTransferBit,
			vk.PipelineStageTransferBit,
			vk.BufferMemoryBarrier{
				SType:               vk.StructureTypeBufferMemoryBarrier,
				SrcAccessMask:       vk.AccessUniformReadBit | vk.AccessShaderReadBit | vk.AccessShaderWriteBit | vk.AccessTransferWriteBit,
				DstAccessMask:       vk.AccessTransferWriteBit,
				SrcQueueFamilyIndex: vk.QueueFamilyIgnored, DstQueueFamilyIndex: vk.QueueFamilyIgnored,
				Buffer: plan.handle, Offset: plan.offset, Size: plan.size,
			},
		)
	}
	r.flushBarriers(state)
	for _, plan := range plans {
		if err := state.ops.fillBuffer(state.deviceFns, r.command, plan.handle, plan.offset, plan.size, plan.value); err != nil {
			return fmt.Errorf("vulki: record buffer fill: %w", err)
		}
	}
	for _, plan := range plans {
		r.queueBarrier(vk.PipelineStageTransferBit, vk.PipelineStageComputeShaderBit, vk.BufferMemoryBarrier{
			SType:               vk.StructureTypeBufferMemoryBarrier,
			SrcAccessMask:       vk.AccessTransferWriteBit,
			DstAccessMask:       vk.AccessUniformReadBit | vk.AccessShaderReadBit | vk.AccessShaderWriteBit,
			SrcQueueFamilyIndex: vk.QueueFamilyIgnored, DstQueueFamilyIndex: vk.QueueFamilyIgnored,
			Buffer: plan.handle, Offset: plan.offset, Size: plan.size,
		})
	}
	return nil
}

// planFillRegions validates every region and returns the non-empty ones in
// argument order, without retaining anything. The returned slice is recorder
// scratch storage, valid until the next fill call.
func (r *Recorder) planFillRegions(regions []FillRegion) ([]fillPlan, error) {
	plans := r.fillPlans[:0]
	for index, region := range regions {
		if region.Buffer == nil || region.Buffer.device != r.device {
			return nil, fmt.Errorf("vulki: fill region %d buffer belongs to another device", index)
		}
		if region.Size == 0 {
			continue
		}
		if region.Offset%4 != 0 || region.Size%4 != 0 {
			return nil, fmt.Errorf("vulki: fill region %d offset and size must be divisible by four", index)
		}
		if region.Size > math.MaxInt {
			return nil, fmt.Errorf("vulki: fill region %d size %d exceeds the platform range limit", index, region.Size)
		}
		handle, err := checkBufferRange(region.Buffer, region.Offset, region.Size)
		if err != nil {
			return nil, err
		}
		plans = append(plans, fillPlan{
			buffer: region.Buffer, handle: handle,
			offset: region.Offset, size: region.Size, value: region.Value,
		})
	}
	r.fillPlans = plans
	if len(plans) < 2 {
		return plans, nil
	}
	ordered := append(r.fillOrdered[:0], plans...)
	r.fillOrdered = ordered
	slices.SortFunc(ordered, func(first, second fillPlan) int {
		if order := cmp.Compare(first.handle, second.handle); order != 0 {
			return order
		}
		return cmp.Compare(first.offset, second.offset)
	})
	for index := 1; index < len(ordered); index++ {
		previous, current := ordered[index-1], ordered[index]
		if current.handle == previous.handle && current.offset < previous.offset+previous.size {
			return nil, fmt.Errorf("vulki: fill regions overlap in one buffer at offsets %d and %d",
				previous.offset, current.offset)
		}
	}
	return plans, nil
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
	if size > math.MaxInt {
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
	preSource := vk.PipelineStageComputeShaderBit | vk.PipelineStageTransferBit
	r.queueBarrier(preSource, vk.PipelineStageTransferBit, vk.BufferMemoryBarrier{
		SType:               vk.StructureTypeBufferMemoryBarrier,
		SrcAccessMask:       vk.AccessShaderWriteBit | vk.AccessTransferWriteBit,
		DstAccessMask:       vk.AccessTransferReadBit,
		SrcQueueFamilyIndex: vk.QueueFamilyIgnored, DstQueueFamilyIndex: vk.QueueFamilyIgnored,
		Buffer: sourceHandle, Offset: sourceOffset, Size: size,
	})
	r.queueBarrier(preSource, vk.PipelineStageTransferBit, vk.BufferMemoryBarrier{
		SType:               vk.StructureTypeBufferMemoryBarrier,
		SrcAccessMask:       vk.AccessUniformReadBit | vk.AccessShaderReadBit | vk.AccessShaderWriteBit | vk.AccessTransferWriteBit,
		DstAccessMask:       vk.AccessTransferWriteBit,
		SrcQueueFamilyIndex: vk.QueueFamilyIgnored, DstQueueFamilyIndex: vk.QueueFamilyIgnored,
		Buffer: destinationHandle, Offset: destinationOffset, Size: size,
	})
	r.flushBarriers(state)
	r.copyScratch[0] = vk.BufferCopy{SrcOffset: sourceOffset, DstOffset: destinationOffset, Size: size}
	state.ops.copyBuffer(state.deviceFns, r.command, sourceHandle, destinationHandle, r.copyScratch[:])
	r.queueBarrier(vk.PipelineStageTransferBit, vk.PipelineStageComputeShaderBit, vk.BufferMemoryBarrier{
		SType:               vk.StructureTypeBufferMemoryBarrier,
		SrcAccessMask:       vk.AccessTransferWriteBit,
		DstAccessMask:       vk.AccessUniformReadBit | vk.AccessShaderReadBit | vk.AccessShaderWriteBit,
		SrcQueueFamilyIndex: vk.QueueFamilyIgnored, DstQueueFamilyIndex: vk.QueueFamilyIgnored,
		Buffer: destinationHandle, Offset: destinationOffset, Size: size,
	})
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
	r.addResource(buffer, access)
}

// Barrier records a compute-to-compute memory dependency for buffers. Two
// dispatches that access one buffer need it between them when either writes,
// also when the later one is a DispatchIndirect, which orders only writes of
// its arguments. Barrier does not itself make a write visible to the argument
// read of a DispatchIndirect; DispatchIndirect takes care of that.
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
	// The barriers join the pending run. A rejected buffer rolls back the
	// barriers and the references this call took, so a failed call neither
	// records nor retains anything; references held before the call stay.
	barrierStart, bufferStart := len(r.pendingBarriers), len(r.buffers)
	rollback := func() {
		r.pendingBarriers = r.pendingBarriers[:barrierStart]
		for _, buffer := range r.buffers[bufferStart:] {
			buffer.mu.Lock()
			buffer.references--
			buffer.mu.Unlock()
			delete(r.retainedBuffers, buffer)
		}
		clear(r.buffers[bufferStart:])
		r.buffers = r.buffers[:bufferStart]
	}
	for index, buffer := range buffers {
		if buffer == nil || buffer.device != r.device {
			rollback()
			return fmt.Errorf("vulki: barrier buffer %d belongs to another device", index)
		}
		buffer.mu.Lock()
		if buffer.closed || buffer.buffer == 0 {
			buffer.mu.Unlock()
			rollback()
			return fmt.Errorf("vulki: barrier buffer %d is closed", index)
		}
		handle := buffer.buffer
		r.retainBufferLocked(buffer)
		buffer.mu.Unlock()
		// The barrier orders accesses recorded elsewhere but does not itself
		// read or write the buffer, so it does not change hazard classification.
		r.pendingBarriers = append(r.pendingBarriers, vk.BufferMemoryBarrier{
			SType:               vk.StructureTypeBufferMemoryBarrier,
			SrcAccessMask:       vk.AccessUniformReadBit | vk.AccessShaderReadBit | vk.AccessShaderWriteBit,
			DstAccessMask:       vk.AccessUniformReadBit | vk.AccessShaderReadBit | vk.AccessShaderWriteBit,
			SrcQueueFamilyIndex: vk.QueueFamilyIgnored, DstQueueFamilyIndex: vk.QueueFamilyIgnored,
			Buffer: handle, Size: vk.WholeSize,
		})
	}
	r.pendingSource |= vk.PipelineStageComputeShaderBit
	r.pendingDestination |= vk.PipelineStageComputeShaderBit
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
	r.flushBarriers(state)
	r.bindDispatch(state, kernel, bindings)
	state.kernelOps.dispatch(state.deviceFns, r.command, groups.X, groups.Y, groups.Z)
	r.forgetWrittenArguments(bindings)
	bindings.mu.Unlock()
	return nil
}

// bindDispatch binds the kernel pipeline and binding set for the next
// dispatch, skipping either bind when it is already current in this command
// buffer. Barriers and transfer commands leave compute bind state alone. Each
// kernel owns its pipeline layout, so the set is rebound whenever the layout
// changes and never relied on across layouts. The caller holds bindings.mu and
// has flushed pending barriers.
func (r *Recorder) bindDispatch(state *deviceState, kernel *Kernel, bindings *BindingSet) {
	if !r.pipelineBound || r.boundPipeline != kernel.pipeline {
		state.kernelOps.bindPipeline(state.deviceFns, r.command, vk.PipelineBindPointCompute, kernel.pipeline)
		r.pipelineBound, r.boundPipeline = true, kernel.pipeline
	}
	if !r.setBound || r.boundLayout != kernel.pipelineLayout || r.boundSet != bindings.set {
		r.setScratch[0] = bindings.set
		state.kernelOps.bindDescriptorSets(
			state.deviceFns, r.command, vk.PipelineBindPointCompute,
			kernel.pipelineLayout, 0, r.setScratch[:],
		)
		r.setBound, r.boundLayout, r.boundSet = true, kernel.pipelineLayout, bindings.set
	}
}

// DispatchIndirectCommandSize is the byte size of the dispatch arguments read
// by DispatchIndirect: three consecutive uint32 workgroup counts for the x, y,
// and z dimensions.
const DispatchIndirectCommandSize uint64 = uint64(unsafe.Sizeof(vk.DispatchIndirectCommand{}))

// DispatchIndirect records one dispatch whose workgroup counts are read from
// arguments at byte offset instead of from the host. The offset must be
// divisible by four and the DispatchIndirectCommandSize bytes at that offset
// must lie inside the buffer. An earlier dispatch or recorded write in the same
// recording, or an earlier submission, may produce the counts;
// DispatchIndirect orders every such write of the argument buffer before the
// indirect read. Vulkan reads the counts after this call returns, so they
// are not validated here and the producing kernel must keep them within
// Limits.MaxComputeWorkGroupCount.
//
// That is the only ordering DispatchIndirect provides. An access in kernel
// that conflicts with an earlier dispatch needs an explicit Barrier, as with
// Dispatch. The barrier for the arguments is recorded only when something may
// have written the argument buffer since the last one: an update, upload,
// fill, or copy into it, or a dispatch whose kernel binds it as
// BufferReadWrite. Independent stages that read their counts from one buffer,
// written once, therefore run side by side between two explicit barriers.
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
	r.addResource(arguments, submissionRead)
	arguments.mu.Unlock()
	state, err := r.device.beginOperation()
	if err != nil {
		bindings.mu.Unlock()
		return err
	}
	defer r.device.endOperation()
	defer bindings.mu.Unlock()

	r.retainBindingSet(bindings)
	// The barrier covers the whole buffer, so it also serves later dispatches
	// that read their counts at another offset. A write recorded after an
	// indirect read needs no more than an execution dependency on it, which
	// every barrier in front of that write provides: its compute source stage
	// includes the earlier draw-indirect stage.
	if _, visible := r.visibleArguments[arguments]; !visible {
		r.queueBarrier(
			vk.PipelineStageComputeShaderBit|vk.PipelineStageTransferBit,
			vk.PipelineStageDrawIndirectBit,
			vk.BufferMemoryBarrier{
				SType:               vk.StructureTypeBufferMemoryBarrier,
				SrcAccessMask:       vk.AccessShaderWriteBit | vk.AccessTransferWriteBit,
				DstAccessMask:       vk.AccessIndirectCommandReadBit,
				SrcQueueFamilyIndex: vk.QueueFamilyIgnored, DstQueueFamilyIndex: vk.QueueFamilyIgnored,
				Buffer: handle, Size: vk.WholeSize,
			},
		)
		if r.visibleArguments == nil {
			r.visibleArguments = make(map[*Buffer]struct{})
		}
		r.visibleArguments[arguments] = struct{}{}
	}
	r.flushBarriers(state)
	r.bindDispatch(state, kernel, bindings)
	if err := state.kernelOps.dispatchIndirect(state.deviceFns, r.command, handle, offset); err != nil {
		return fmt.Errorf("vulki: record indirect dispatch: %w", err)
	}
	r.forgetWrittenArguments(bindings)
	return nil
}

// forgetWrittenArguments drops every buffer that a dispatch with set may have
// written from visibleArguments. It runs after each dispatch is recorded,
// also when set was retained before, because each dispatch writes anew, and
// after rather than before an indirect dispatch, whose kernel may write the
// buffer that holds its own counts.
func (r *Recorder) forgetWrittenArguments(set *BindingSet) {
	if len(r.visibleArguments) == 0 {
		return
	}
	for _, resource := range set.resources {
		if resource.access == submissionWrite {
			delete(r.visibleArguments, resource.buffer)
		}
	}
}

// Close discards a recording that has not been sealed and releases its
// resources. After Seal it does nothing, because the Recording owns the
// resources; close the Recording instead. Repeated calls return nil.
func (r *Recorder) Close() error {
	if r == nil {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.state != recorderRecording {
		return nil
	}
	state, err := r.device.beginOperation()
	if err != nil {
		return err
	}
	defer r.device.endOperation()
	return r.finish(state, recorderClosed, recorderRecycleCommands, recorderRecycleTransfers)
}

// closeFromDevice releases the recorder in any live state. Device close has
// already waited for the queue to go idle, but command buffers are discarded
// because the pools are drained next, and staging of a submission whose
// completion was never observed is not trusted for reuse.
func (r *Recorder) closeFromDevice() error {
	if r == nil {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.state == recorderClosed {
		return nil
	}
	r.device.mu.Lock()
	state := r.device.state
	r.device.mu.Unlock()
	if state == nil {
		return fmt.Errorf("vulki: recorder owner is closed")
	}
	transferDisposition := recorderRecycleTransfers
	if r.state == recorderPending || r.state == recorderUnknown {
		transferDisposition = recorderDiscardTransfers
	}
	// Device close has already refused every waiting submit and waited for it
	// to return, so a claim can only be left behind by a submit that is gone.
	r.claim = nil
	r.inflight = nil
	return r.finish(state, recorderClosed, recorderDiscardCommands, transferDisposition)
}

func (r *Recorder) requireRecording() error {
	if r.state != recorderRecording {
		return fmt.Errorf("vulki: recorder is not recording")
	}
	return nil
}

func (r *Recorder) retainBufferLocked(buffer *Buffer) {
	if _, ok := r.retainedBuffers[buffer]; ok {
		return
	}
	if r.retainedBuffers == nil {
		r.retainedBuffers = make(map[*Buffer]struct{})
	}
	r.retainedBuffers[buffer] = struct{}{}
	buffer.references++
	r.buffers = append(r.buffers, buffer)
}

// retainBindingSet retains set and, the first time only, adds the buffer
// accesses it declares. A binding set is immutable, so its accesses are
// already tracked whenever it is retained again.
func (r *Recorder) retainBindingSet(set *BindingSet) {
	if _, ok := r.retainedSets[set]; ok {
		return
	}
	if r.retainedSets == nil {
		r.retainedSets = make(map[*BindingSet]struct{})
	}
	r.retainedSets[set] = struct{}{}
	set.recorders++
	r.bindingSets = append(r.bindingSets, set)
	for _, resource := range set.resources {
		r.addResource(resource.buffer, resource.access)
	}
}

// addResource records how the submission accesses buffer, merging a write
// into an earlier read of the same buffer. Every transfer command that writes
// a buffer calls it, so a write also ends the visibility of the buffer's
// earlier contents to indirect-command reads.
func (r *Recorder) addResource(buffer *Buffer, access submissionAccess) {
	if buffer == nil {
		return
	}
	if access == submissionWrite {
		delete(r.visibleArguments, buffer)
	}
	if r.resourceIndex == nil {
		r.resourceIndex = make(map[*Buffer]int, len(r.resources)+1)
		for index, resource := range r.resources {
			r.resourceIndex[resource.buffer] = index
		}
	}
	if index, ok := r.resourceIndex[buffer]; ok {
		if access == submissionWrite {
			r.resources[index].access = submissionWrite
		}
		return
	}
	r.resourceIndex[buffer] = len(r.resources)
	r.resources = append(r.resources, submissionResource{buffer: buffer, access: access})
}

func (r *Recorder) finish(
	state *deviceState,
	final recorderState,
	commandDisposition recorderCommandDisposition,
	transferDisposition recorderTransferDisposition,
) error {
	if r.submitFailed {
		commandDisposition = recorderDiscardCommands
	}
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
	for _, slot := range r.slots {
		slot.transfer = nil
	}
	r.slots = nil
	r.resources = nil
	r.resourceIndex = nil
	r.visibleArguments = nil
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
	r.retainedBuffers = nil
	for _, set := range r.bindingSets {
		set.mu.Lock()
		if set.recorders > 0 {
			set.recorders--
		}
		set.mu.Unlock()
	}
	r.bindingSets = nil
	r.retainedSets = nil
}
