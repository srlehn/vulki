package vulki

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"slices"
	"sync"

	"github.com/srlehn/vulki/vk"
)

type submissionAccess uint8

const (
	submissionRead submissionAccess = iota + 1
	submissionWrite
)

type submissionResource struct {
	buffer *Buffer
	access submissionAccess
}

type submissionResources []submissionResource

func (resources *submissionResources) add(buffer *Buffer, access submissionAccess) {
	if buffer == nil {
		return
	}
	for index := range *resources {
		resource := &(*resources)[index]
		if resource.buffer != buffer {
			continue
		}
		if access == submissionWrite {
			resource.access = submissionWrite
		}
		return
	}
	*resources = append(*resources, submissionResource{buffer: buffer, access: access})
}

func (resources *submissionResources) merge(other submissionResources) {
	for _, resource := range other {
		resources.add(resource.buffer, resource.access)
	}
}

func submissionResourcesConflict(left, right submissionResources) bool {
	for _, leftResource := range left {
		for _, rightResource := range right {
			if leftResource.buffer == rightResource.buffer &&
				(leftResource.access == submissionWrite || rightResource.access == submissionWrite) {
				return true
			}
		}
	}
	return false
}

type submissionReservation struct {
	resources submissionResources
	active    bool
}

func (d *Device) acquireSubmission(resources submissionResources) (*submissionReservation, error) {
	reservation := &submissionReservation{resources: resources}
	d.submissionMu.Lock()
	if d.submissionCond == nil {
		d.submissionCond = sync.NewCond(&d.submissionMu)
	}
	if err := d.submissionRefusalLocked(); err != nil {
		d.submissionMu.Unlock()
		return nil, err
	}
	d.pendingSubmissions = append(d.pendingSubmissions, reservation)
	for {
		if err := d.submissionRefusalLocked(); err != nil {
			d.pendingSubmissions = removeSubmissionReservation(d.pendingSubmissions, reservation)
			d.submissionCond.Broadcast()
			d.submissionMu.Unlock()
			return nil, err
		}
		if d.canActivateSubmissionLocked(reservation) {
			d.pendingSubmissions = removeSubmissionReservation(d.pendingSubmissions, reservation)
			reservation.active = true
			d.activeSubmissions = append(d.activeSubmissions, reservation)
			d.submissionMu.Unlock()
			return reservation, nil
		}
		d.submissionCond.Wait()
	}
}

// submissionRefusalLocked reports why a new or waiting reservation must not be
// granted: an earlier completion is unknown, or the device is closing.
func (d *Device) submissionRefusalLocked() error {
	if d.submissionErr != nil {
		return d.submissionUnavailableErrorLocked()
	}
	if d.submissionClosing {
		return fmt.Errorf("vulki: device is closed")
	}
	return nil
}

// rejectSubmissionWaiters makes every new and waiting reservation fail. A
// submit waiting for a conflicting reservation holds an active operation,
// and once the device is closing no Wait or Poll can release the conflict, so
// Device.Close wakes and refuses those submits before it waits for active
// operations to finish.
func (d *Device) rejectSubmissionWaiters() {
	d.submissionMu.Lock()
	d.submissionClosing = true
	if d.submissionCond != nil {
		d.submissionCond.Broadcast()
	}
	d.submissionMu.Unlock()
}

func (d *Device) canActivateSubmissionLocked(candidate *submissionReservation) bool {
	for _, active := range d.activeSubmissions {
		if submissionResourcesConflict(active.resources, candidate.resources) {
			return false
		}
	}
	for _, pending := range d.pendingSubmissions {
		if pending == candidate {
			break
		}
		if submissionResourcesConflict(pending.resources, candidate.resources) {
			return false
		}
	}
	return true
}

func (d *Device) releaseSubmission(reservation *submissionReservation) {
	if d == nil || reservation == nil {
		return
	}
	d.submissionMu.Lock()
	if reservation.active {
		d.activeSubmissions = removeSubmissionReservation(d.activeSubmissions, reservation)
		reservation.active = false
		if d.submissionCond != nil {
			d.submissionCond.Broadcast()
		}
	}
	d.submissionMu.Unlock()
}

func (d *Device) markSubmissionUnknown(reservation *submissionReservation, cause error) {
	if d == nil || reservation == nil {
		return
	}
	if cause == nil {
		cause = errors.New("submission completion is unknown")
	}
	cause = classifyDeviceError(cause)
	d.submissionMu.Lock()
	d.submissionErr = errors.Join(d.submissionErr, cause)
	if d.submissionCond != nil {
		d.submissionCond.Broadcast()
	}
	d.submissionMu.Unlock()
}

func (d *Device) submissionUnavailableErrorLocked() error {
	return fmt.Errorf("%w: %w", ErrDeviceUnavailable, d.submissionErr)
}

func removeSubmissionReservation(
	reservations []*submissionReservation,
	target *submissionReservation,
) []*submissionReservation {
	for index, reservation := range reservations {
		if reservation != target {
			continue
		}
		copy(reservations[index:], reservations[index+1:])
		reservations[len(reservations)-1] = nil
		return reservations[:len(reservations)-1]
	}
	return reservations
}

// submitQueue serializes only host access to the shared Vulkan queue. Callers
// wait on their exclusively owned fences after this method releases queueMu.
//
// An error matching ErrDeviceLost counts as a successful submission when
// Vulkan decides whether command buffers are pending and resources are in
// use, so callers retain everything the batch references until device close,
// as for a submission whose completion is unknown. Out-of-memory failures
// leave that state unaffected, so the batch may be released or retried.
func (d *Device) submitQueue(
	state *deviceState,
	submits []vk.SubmitInfo,
	fence vk.Fence,
) error {
	d.queueMu.Lock()
	defer d.queueMu.Unlock()
	return classifyDeviceError(state.ops.queueSubmit(state.deviceFns, state.queue, submits, fence))
}

type submissionState uint8

const (
	submissionPending submissionState = iota + 1
	submissionUnknown
	submissionDone
)

// Submission tracks one in-flight queue submission created by Device.Submit or
// Recording.Submit. Completion must be observed through Wait or Poll before
// recorded download destinations are valid. Wait and Poll are safe for
// concurrent use; once completion is observed the result is final and repeated
// calls return it unchanged. A Submission that is never observed keeps its
// resources retained until the Device is closed, unless Recording.Close waits
// for it.
type Submission struct {
	mu          sync.Mutex
	device      *Device
	childID     uint64
	fence       *fenceResource
	reservation *submissionReservation
	recordings  []*Recorder
	spans       []recordingSpans
	observed    bool
	state       submissionState
	result      error
}

// Submit submits recordings in argument order as one queue submission,
// without waiting for completion. One-shot and reusable recordings may be
// mixed, so a one-shot recording can prepare data that a later reusable
// recording in the same call consumes. Recordings execute in submission order
// on the shared queue, observing the barriers they recorded.
//
// Each recording must belong to this device, appear only once, and be
// submittable: a one-shot recording not yet submitted, or a reusable recording
// whose previous submission has had its completion observed, with every
// upload slot written. On success every recording has this submission in
// flight and the returned Submission owns completion tracking. On error every
// recording stays sealed and can be submitted again or closed; a recording
// whose queue submission failed discards its command buffer on release
// instead of returning it to the device pool.
func (d *Device) Submit(recordings ...*Recording) (*Submission, error) {
	if len(recordings) == 0 {
		return nil, fmt.Errorf("vulki: submit requires at least one recording")
	}
	recorders := make([]*Recorder, len(recordings))
	for index, recording := range recordings {
		var recorder *Recorder
		if recording != nil {
			recorder = recording.recorder
		}
		if recorder == nil || recorder.device != d {
			return nil, fmt.Errorf("vulki: submit recording %d does not belong to this device", index)
		}
		if slices.Contains(recorders[:index], recorder) {
			return nil, fmt.Errorf("vulki: submit recording %d is duplicated", index)
		}
		recorders[index] = recorder
	}
	state, err := d.beginOperation()
	if err != nil {
		return nil, err
	}
	defer d.endOperation()
	// Lock in device-child order rather than argument order, so concurrent
	// submissions of the same recordings in different orders cannot deadlock.
	locked := slices.Clone(recorders)
	slices.SortStableFunc(locked, func(first, second *Recorder) int {
		return cmp.Compare(first.childID, second.childID)
	})
	for _, recorder := range locked {
		recorder.mu.Lock()
	}
	defer func() {
		for _, recorder := range locked {
			recorder.mu.Unlock()
		}
	}()
	// A recording with a submission in flight is refused here, before the
	// hazard reservation, so a submit blocked on a conflict never holds the
	// mutex of a recording that the conflicting submission must complete.
	for _, recorder := range recorders {
		if err := recorder.requireSubmittable(); err != nil {
			return nil, err
		}
	}
	fence, err := d.acquireFenceResource(state)
	if err != nil {
		return nil, fmt.Errorf("vulki: acquire submission fence: %w", err)
	}
	var merged submissionResources
	for _, recorder := range recorders {
		merged.merge(recorder.resources)
	}
	reservation, err := d.acquireSubmission(merged)
	if err != nil {
		d.releaseUnusedFenceResource(state, fence)
		return nil, fmt.Errorf("vulki: reserve submission resources: %w", err)
	}
	commands := make([]vk.CommandBuffer, len(recorders))
	for index, recorder := range recorders {
		commands[index] = recorder.command
	}
	submit := vk.SubmitInfo{
		SType:              vk.StructureTypeSubmitInfo,
		CommandBufferCount: uint32(len(commands)),
		PCommandBuffers:    &commands[0],
	}
	if err := d.submitQueue(state, []vk.SubmitInfo{submit}, fence.fence); err != nil {
		if errors.Is(err, ErrDeviceLost) {
			d.retainUnknownTransientSubmission(&transientSubmission{
				device:      d,
				fence:       fence,
				reservation: reservation,
			}, err)
			for _, recorder := range recorders {
				recorder.state = recorderUnknown
				recorder.submitted = true
				recorder.inflight = nil
			}
			return nil, fmt.Errorf("vulki: submit recordings: %w", err)
		}
		// Any other vkQueueSubmit failure leaves the command buffers in their
		// prior state, so the recordings stay sealed and submittable. Their
		// command buffers are still never returned to the idle pool.
		d.releaseSubmission(reservation)
		d.discardFenceResource(state, fence)
		for _, recorder := range recorders {
			recorder.submitFailed = true
		}
		return nil, fmt.Errorf("vulki: submit recordings: %w", err)
	}
	submission := &Submission{
		device:      d,
		fence:       fence,
		reservation: reservation,
		recordings:  recorders,
		state:       submissionPending,
	}
	for _, recorder := range recorders {
		recorder.state = recorderPending
		recorder.submitted = true
		recorder.inflight = submission
	}
	submission.childID, err = d.addChild(submission)
	if err != nil {
		// The batch is already on the queue and can no longer be tracked, so
		// retain the fence and reservation until device-idle cleanup.
		d.retainUnknownTransientSubmission(&transientSubmission{
			device:      d,
			fence:       fence,
			reservation: reservation,
		}, err)
		for _, recorder := range recorders {
			recorder.state = recorderUnknown
			recorder.inflight = nil
		}
		return nil, err
	}
	return submission, nil
}

// Wait blocks until the submission completes, fills recorded download
// destinations, releases one-shot recordings, returns reusable recordings to
// the submittable state, and returns the submission result. If completion
// cannot be established, the affected resources remain retained until the
// Device is closed and later submissions are refused.
func (s *Submission) Wait() error {
	_, err := s.observe(true)
	return err
}

// Poll reports whether the submission has completed, without blocking. When it
// returns true the submission result is final and recorded download
// destinations are filled.
func (s *Submission) Poll() (bool, error) {
	return s.observe(false)
}

func (s *Submission) observe(block bool) (bool, error) {
	if s == nil {
		return false, fmt.Errorf("vulki: submission is not tracked")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.state == submissionDone || s.state == submissionUnknown {
		return true, s.result
	}
	state, err := s.device.beginOperation()
	if err != nil {
		return false, err
	}
	defer s.device.endOperation()
	timeout := uint64(0)
	if block {
		timeout = math.MaxUint64
	}
	err = state.ops.waitForFences(
		state.deviceFns,
		state.device,
		[]vk.Fence{s.fence.fence},
		true,
		timeout,
	)
	if err != nil {
		var vkErr *vk.Error
		if !block && errors.As(err, &vkErr) &&
			(vkErr.Result == vk.Timeout || vkErr.Result == vk.NotReady) {
			return false, nil
		}
		err = classifyDeviceError(err)
		s.device.markSubmissionUnknown(s.reservation, err)
		for _, recorder := range s.recordings {
			recorder.markReplayUnknown()
		}
		s.recordings = nil
		s.state = submissionUnknown
		s.result = fmt.Errorf("vulki: wait for submission completion: %w", err)
		return true, s.result
	}
	s.device.releaseSubmission(s.reservation)
	s.reservation = nil
	var completionErrors []error
	for _, recorder := range s.recordings {
		spans, err := recorder.completeReplay(state)
		s.spans = append(s.spans, spans)
		if err != nil {
			completionErrors = append(completionErrors, err)
		}
	}
	s.recordings = nil
	if err := s.device.recycleFenceResource(state, s.fence); err != nil {
		completionErrors = append(completionErrors, err)
	}
	s.fence = nil
	s.observed = true
	s.state = submissionDone
	s.result = errors.Join(completionErrors...)
	s.device.removeChild(s.childID)
	return true, s.result
}

// Timestamps returns the labeled GPU timing spans that recording measured in
// this submission, in recording order. It is valid once completion has been
// observed through Wait or Poll, and recording must be part of this
// submission. On a device without usable compute timestamps it returns an
// error matching ErrTimestampsUnsupported when spans were recorded. The spans
// stay readable after a one-shot recording has released itself.
func (s *Submission) Timestamps(recording *Recording) ([]TimestampSpan, error) {
	if s == nil {
		return nil, fmt.Errorf("vulki: submission is not tracked")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.state == submissionPending {
		return nil, fmt.Errorf("vulki: timestamps require observed submission completion")
	}
	if recording != nil {
		for _, result := range s.spans {
			if result.recorder != recording.recorder {
				continue
			}
			if result.err != nil {
				return nil, result.err
			}
			return slices.Clone(result.spans), nil
		}
	}
	if !s.observed && s.result != nil {
		return nil, s.result
	}
	return nil, fmt.Errorf("vulki: recording is not part of this submission")
}

func (s *Submission) closeFromDevice() error {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.state == submissionDone {
		return nil
	}
	s.device.mu.Lock()
	state := s.device.state
	s.device.mu.Unlock()
	if state == nil {
		return fmt.Errorf("vulki: submission owner is closed")
	}
	s.device.releaseSubmission(s.reservation)
	s.reservation = nil
	if s.fence != nil {
		s.device.discardFenceResource(state, s.fence)
		s.fence = nil
	}
	if s.state == submissionPending {
		s.result = fmt.Errorf("vulki: device closed before submission completion was observed")
	}
	s.state = submissionDone
	// Recordings are device children of their own and are released by device
	// close in whatever state they are in.
	s.recordings = nil
	return nil
}

type transientSubmission struct {
	device      *Device
	commands    *commandResource
	fence       *fenceResource
	reservation *submissionReservation
	buffer      *Buffer
	bindings    *BindingSet
}

func (submission *transientSubmission) retainBufferLocked(buffer *Buffer) {
	buffer.references++
	submission.buffer = buffer
}

func (submission *transientSubmission) releaseBufferLocked(buffer *Buffer) {
	if submission.buffer != buffer {
		return
	}
	if buffer.references > 0 {
		buffer.references--
	}
	submission.buffer = nil
}

func (submission *transientSubmission) retainBindingsLocked(bindings *BindingSet) {
	bindings.recorders++
	submission.bindings = bindings
}

// cleanup destroys the native resources, releases the reservation, and drops
// retained references. It locks the retained buffer and binding set, so a
// caller holding one of those mutexes must release that reference first.
func (submission *transientSubmission) cleanup(state *deviceState) {
	if submission == nil {
		return
	}
	if submission.fence != nil {
		submission.device.discardFenceResource(state, submission.fence)
		submission.fence = nil
	}
	if submission.commands != nil {
		submission.device.discardCommandResource(state, submission.commands)
		submission.commands = nil
	}
	submission.device.releaseSubmission(submission.reservation)
	submission.reservation = nil
	if submission.bindings != nil {
		submission.bindings.mu.Lock()
		if submission.bindings.recorders > 0 {
			submission.bindings.recorders--
		}
		submission.bindings.mu.Unlock()
		submission.bindings = nil
	}
	if submission.buffer != nil {
		submission.buffer.mu.Lock()
		if submission.buffer.references > 0 {
			submission.buffer.references--
		}
		submission.buffer.mu.Unlock()
		submission.buffer = nil
	}
}

func (d *Device) retainUnknownTransientSubmission(
	submission *transientSubmission,
	cause error,
) {
	d.markSubmissionUnknown(submission.reservation, cause)
	d.submissionMu.Lock()
	d.unknownTransientSubmissions = append(d.unknownTransientSubmissions, submission)
	d.submissionMu.Unlock()
}

func (d *Device) cleanupUnknownTransientSubmissions(state *deviceState) {
	d.submissionMu.Lock()
	submissions := d.unknownTransientSubmissions
	d.unknownTransientSubmissions = nil
	d.submissionMu.Unlock()
	for index := len(submissions) - 1; index >= 0; index-- {
		submissions[index].cleanup(state)
	}
}
