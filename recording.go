package vulki

import (
	"errors"
	"fmt"
	"math"

	"github.com/srlehn/vulki/vk"
)

// Recording is a sealed command recording ready for submission. Recorder.Seal
// creates it and it takes over everything the recorder retained: the command
// buffer, buffers, binding sets, upload and download staging, and timestamp
// queries.
//
// A Recording from a one-shot recorder (Device.NewRecorder) is submitted once
// and releases its resources when completion of that submission is observed.
// A Recording from a reusable recorder (Device.NewReusableRecorder) can be
// submitted again after each observed completion; every submission replays
// every recorded command, upload slots carry new host data into it, and every
// completed submission refills the recorded download destinations.
//
// A Recording allows one submission in flight. While it is alive, the buffers
// and binding sets it references refuse Close. Close behaves the same for
// both kinds, so a deferred Close is always correct. Its methods are safe for
// concurrent use.
type Recording struct {
	recorder *Recorder
}

// UploadSlot is a host upload recorded into a reusable recording whose staging
// the caller rewrites before each submission. Recorder.UploadSlot creates it,
// and it lives as long as the recording.
type UploadSlot struct {
	recorder *Recorder
	transfer *transferResource
	size     uint64
	written  bool
}

// recordingSpans holds the timestamp spans one recording measured in one
// completed submission.
type recordingSpans struct {
	recorder *Recorder
	spans    []TimestampSpan
	err      error
}

// Seal ends the recording and returns it as a Recording for submission. Every
// timestamp span must be ended. After Seal the Recorder accepts no further
// commands and its Close does nothing; close the Recording instead. If ending
// the command buffer fails, the recording is discarded and its resources are
// released.
func (r *Recorder) Seal() (*Recording, error) {
	if r == nil {
		return nil, fmt.Errorf("vulki: recorder is closed")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if err := r.requireRecording(); err != nil {
		return nil, err
	}
	if r.tsOpen {
		return nil, fmt.Errorf("vulki: timestamp span %q is not ended", r.tsLabels[len(r.tsLabels)-1])
	}
	state, err := r.device.beginOperation()
	if err != nil {
		return nil, err
	}
	defer r.device.endOperation()
	r.flushBarriers(state)
	if err := state.ops.endCommandBuffer(state.deviceFns, r.command); err != nil {
		releaseErr := r.finish(state, recorderClosed, recorderRecycleCommands, recorderRecycleTransfers)
		return nil, errors.Join(fmt.Errorf("vulki: end recorder command buffer: %w", err), releaseErr)
	}
	r.state = recorderSealed
	return &Recording{recorder: r}, nil
}

// UploadSlot records an upload of size bytes to buffer at byte offset whose
// data UploadSlot.Write supplies before each submission of the Recording. It
// requires a reusable recorder. The staging contents are unspecified until the
// first Write, so a Recording refuses to submit while any of its slots has
// never been written.
func (r *Recorder) UploadSlot(buffer *Buffer, offset, size uint64) (*UploadSlot, error) {
	if r == nil {
		return nil, fmt.Errorf("vulki: recorder is closed")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if err := r.requireRecording(); err != nil {
		return nil, err
	}
	if !r.reusable {
		return nil, fmt.Errorf("vulki: upload slots require a recorder from NewReusableRecorder")
	}
	if buffer == nil || buffer.device != r.device {
		return nil, fmt.Errorf("vulki: upload slot buffer belongs to another device")
	}
	if size == 0 {
		return nil, fmt.Errorf("vulki: upload slot size must be greater than zero")
	}
	if size > math.MaxInt {
		return nil, fmt.Errorf("vulki: upload slot size %d exceeds the platform range limit", size)
	}
	handle, err := checkBufferRange(buffer, offset, size)
	if err != nil {
		return nil, err
	}
	groups := []uploadGroup{{
		buffer:  buffer,
		handle:  handle,
		regions: []vk.BufferCopy{{DstOffset: offset, Size: size}},
	}}
	transfer, err := r.recordUpload(groups, size, nil)
	if err != nil {
		return nil, err
	}
	slot := &UploadSlot{recorder: r, transfer: transfer, size: size}
	r.slots = append(r.slots, slot)
	return slot, nil
}

// Size returns the byte length that every Write must supply.
func (s *UploadSlot) Size() uint64 {
	if s == nil {
		return 0
	}
	return s.size
}

// Write copies data into the slot's staging, where the next submission of the
// recording reads it. Data must be exactly Size bytes and may be reused as
// soon as Write returns. Write is refused while a submission of the recording
// has not had its completion observed, because the device may still be
// reading the staging. Writing before Seal is allowed.
func (s *UploadSlot) Write(data []byte) error {
	if s == nil || s.recorder == nil {
		return fmt.Errorf("vulki: upload slot is closed")
	}
	r := s.recorder
	r.mu.Lock()
	defer r.mu.Unlock()
	switch r.state {
	case recorderRecording, recorderSealed:
	case recorderClaimed:
		return errRecordingClaimed()
	case recorderPending:
		return errRecordingPending()
	case recorderUnknown:
		return errRecordingUnknown()
	default:
		return fmt.Errorf("vulki: upload slot is closed")
	}
	if uint64(len(data)) != s.size {
		return fmt.Errorf("vulki: upload slot write of %d bytes, want exactly %d", len(data), s.size)
	}
	state, err := r.device.beginOperation()
	if err != nil {
		return err
	}
	defer r.device.endOperation()
	if err := writeUploadStaging(state, s.transfer, []UploadRegion{{Data: data}}, s.size); err != nil {
		return err
	}
	s.written = true
	return nil
}

// Submit submits the recording and returns a Submission that tracks its
// completion. It is Device.Submit with one recording; see Device.Submit for
// when the call can block. It returns an error for a one-shot recording that
// was already submitted, while an earlier submission of a reusable recording
// has not had its completion observed, and while an upload slot has never
// been written; such a validation failure leaves the recording unchanged. If
// Close cancels this Submit while it waits for its turn on the queue, the
// recording stays closed. Any other failure before the queue accepts it leaves
// the recording sealed and submittable, and after device loss it counts as
// submitted with unknown completion, as described on Device.Submit.
func (rec *Recording) Submit() (*Submission, error) {
	if rec == nil || rec.recorder == nil {
		return nil, fmt.Errorf("vulki: recording is closed")
	}
	return rec.recorder.device.Submit(rec)
}

// Close releases the recording and everything it retained, returning its
// command buffer and staging to the device pools. While a submission is in
// flight, Close waits for it to complete and then releases. The submission's
// download destinations stay untouched unless another goroutine's
// Submission.Wait or Submission.Poll had already seen the fence signaled and
// begun reading this recording back when Close was called; that call then
// still fills them. Nothing writes the destinations once Close has returned,
// so reuse them only then.
//
// A Submit that has claimed the recording but still waits for a conflicting
// submission or for another call to leave the queue is cancelled instead: its
// batch never executes and Close releases at once. A Submit that has taken the
// queue is committed, even if it has not called vkQueueSubmit yet: Close waits
// for it to return and then for the submission as above. A one-shot recording
// whose submission completed has already released itself, so Close returns nil.
//
// When completion cannot be established, Close returns an error matching
// ErrDeviceUnavailable and the resources stay retained until the Device is
// closed. If device shutdown has already taken over a pending recording,
// Close can return a shutdown error before the device releases it.
// Repeated calls after release return nil.
func (rec *Recording) Close() error {
	if rec == nil || rec.recorder == nil {
		return nil
	}
	r := rec.recorder
	r.mu.Lock()
	// Cancelling the claim of a Submit makes this recording releasable at
	// once: the Submit touches no native handle of a batch it could not
	// commit. A Submit that has committed its batch is about to take this
	// mutex for the driver call, so Close lets it finish and looks again.
	for r.state == recorderClaimed && !r.device.cancelSubmission(r.claim) {
		r.mu.Unlock()
		r.awaitSubmit()
		r.mu.Lock()
	}
	switch r.state {
	case recorderSealed, recorderClaimed:
		defer r.mu.Unlock()
		state, err := r.device.beginOperation()
		if err != nil {
			return err
		}
		defer r.device.endOperation()
		r.claim = nil
		return r.finish(state, recorderClosed, recorderRecycleCommands, recorderRecycleTransfers)
	case recorderPending:
		// Completion runs through the submission, which locks the submission
		// before this recorder, so the recorder mutex is released before
		// waiting. With closing set, an observer that has not yet taken this
		// recording over in completeReplay skips its downloads.
		r.closing = true
		submission := r.inflight
		r.mu.Unlock()
		waitErr := submission.Wait()
		r.mu.Lock()
		defer r.mu.Unlock()
		switch r.state {
		case recorderUnknown:
			return errRecordingUnknown()
		case recorderPending:
			return waitErr
		default:
			return r.releaseErr
		}
	case recorderUnknown:
		r.mu.Unlock()
		return errRecordingUnknown()
	default:
		r.mu.Unlock()
		return nil
	}
}

// awaitSubmit waits until the Submit call that is handling r has returned. The
// caller holds no recording mutex.
func (r *Recorder) awaitSubmit() {
	r.submitMu.Lock()
	defer r.submitMu.Unlock()
}

// requireSubmittable checks a recording before submission. The caller holds
// r.mu.
func (r *Recorder) requireSubmittable() error {
	// Unknown completion is reported first: after device loss a one-shot
	// recording also counts as submitted, and the caller needs to learn that
	// the device is unavailable rather than that the recording was used.
	if r.state == recorderUnknown {
		return errRecordingUnknown()
	}
	if !r.reusable && r.submitted {
		return fmt.Errorf("vulki: a one-shot recording can be submitted only once")
	}
	switch r.state {
	case recorderSealed:
	case recorderRecording:
		return fmt.Errorf("vulki: recorder must be sealed before submission")
	case recorderClaimed:
		return errRecordingClaimed()
	case recorderPending:
		return errRecordingPending()
	case recorderUnknown:
		return errRecordingUnknown()
	default:
		return fmt.Errorf("vulki: recording is closed")
	}
	for _, slot := range r.slots {
		if !slot.written {
			return fmt.Errorf("vulki: recording has an upload slot that was never written")
		}
	}
	return nil
}

// completeReplay reads the timestamps and downloads of one completed
// submission. A one-shot recording, or one closed while in flight, releases
// its resources. A reusable recording stays pending with its submission in
// flight, and reseal reports that sealReplay must still return it to the
// sealed state.
//
// The first look at closing under the recorder mutex decides the downloads: a
// Close that began before it leaves the destinations untouched, and a later
// one waits while they are filled.
//
// The host readback runs without the recorder mutex, so Submit,
// UploadSlot.Write, and Close of the recording refuse or proceed at once
// instead of waiting for it. While the recording is pending, every other
// method checks its state before touching the timestamp queries or the
// download staging, and device close waits for the observer's device
// operation, so the observer is their only user.
func (r *Recorder) completeReplay(state *deviceState) (spans recordingSpans, reseal bool, err error) {
	spans = recordingSpans{recorder: r}
	r.mu.Lock()
	if r.state != recorderPending {
		r.mu.Unlock()
		return spans, false, nil
	}
	closing := r.closing
	r.mu.Unlock()
	spans.spans, spans.err = r.readTimestampSpans(state)
	var readErr error
	if !closing {
		readErr = r.readDownloads(state)
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.reusable && !r.closing {
		return spans, true, readErr
	}
	r.inflight = nil
	r.releaseErr = r.finish(state, recorderClosed, recorderRecycleCommands, recorderRecycleTransfers)
	return spans, false, errors.Join(readErr, r.releaseErr)
}

// sealReplay makes a reusable recording that completeReplay kept pending
// submittable again. The submission calls it while publishing its outcome,
// so the recording never accepts a new Submit while Poll of its previous
// submission still reports false. If Close began meanwhile, the recording
// stays pending and sealReplay reports that releaseReplay must release it.
func (r *Recorder) sealReplay() (release bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.state != recorderPending {
		return false
	}
	if r.closing {
		return true
	}
	r.inflight = nil
	r.state = recorderSealed
	return false
}

// releaseReplay releases a recording that Close began to close after its
// submission completed. Close waits for this through Submission.Wait and
// reports the release error.
func (r *Recorder) releaseReplay(state *deviceState) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.state != recorderPending {
		return
	}
	r.inflight = nil
	r.releaseErr = r.finish(state, recorderClosed, recorderRecycleCommands, recorderRecycleTransfers)
}

// markReplayUnknown records that completion of the in-flight submission could
// not be established, so the recording keeps its resources until device close.
func (r *Recorder) markReplayUnknown() {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.state == recorderPending {
		r.state = recorderUnknown
		r.inflight = nil
	}
}

func errRecordingClaimed() error {
	return fmt.Errorf("vulki: recording is being submitted by another call")
}

func errRecordingPending() error {
	return fmt.Errorf("vulki: recording has a submission whose completion is not observed")
}

func errRecordingUnknown() error {
	return fmt.Errorf(
		"vulki: recording completion is unknown and its resources stay retained until the device closes: %w",
		ErrDeviceUnavailable,
	)
}
