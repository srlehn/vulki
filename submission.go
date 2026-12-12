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

// indexedReservationEntries is the longest resource list that is merged and
// compared pairwise. Up to this length no map is needed, so the reservations
// of ordinary batches and blocking transfers allocate nothing beyond their
// list; longer lists go through maps, which keeps construction and conflict
// checks linear in the number of entries.
const indexedReservationEntries = 256

// submissionReservation tracks the buffer accesses of one queue submission.
// Its resources are compared only by buffer identity, never dereferenced for a
// native handle, so a reservation stays valid even if a buffer it names has
// been closed in the meantime.
type submissionReservation struct {
	resources submissionResources
	active    bool
	// canceled and committed, guarded by Device.submissionMu, decide between a
	// Submit and a Recording.Close of its batch: whichever is set first wins
	// and the other is never set. A canceled reservation gives up instead of
	// being granted, and its batch never reaches the queue. A committed one
	// belongs to a batch that is entering the driver.
	canceled  bool
	committed bool
}

// newBatchReservation builds the reservation of the recordings of one Submit,
// listing each buffer once in first-seen order with a write from any
// recording taking precedence over reads. Recording resource lists hold each
// buffer once and do not change after Seal, so one recording is cloned
// without a scan. A batch of at most indexedReservationEntries entries in
// total merges pairwise without a map; a larger one merges through a map.
func newBatchReservation(recorders []*Recorder) *submissionReservation {
	if len(recorders) == 1 {
		return &submissionReservation{resources: slices.Clone(recorders[0].resources)}
	}
	total := 0
	for _, recorder := range recorders {
		total += len(recorder.resources)
	}
	resources := make(submissionResources, 0, total)
	if total <= indexedReservationEntries {
		for _, recorder := range recorders {
			resources.merge(recorder.resources)
		}
		return &submissionReservation{resources: resources}
	}
	merged := make(map[*Buffer]submissionAccess, total)
	for _, recorder := range recorders {
		for _, resource := range recorder.resources {
			if resource.buffer == nil {
				continue
			}
			access, seen := merged[resource.buffer]
			if !seen {
				resources = append(resources, resource)
			}
			if access != submissionWrite {
				merged[resource.buffer] = resource.access
			}
		}
	}
	for position := range resources {
		resources[position].access = merged[resources[position].buffer]
	}
	return &submissionReservation{resources: resources}
}

// newSubmissionIndex maps each buffer of a list longer than
// indexedReservationEntries to its strongest access, and returns nil for a
// shorter list. A buffer listed more than once is indexed as a write if any
// of its entries writes it.
func newSubmissionIndex(resources submissionResources) map[*Buffer]submissionAccess {
	if len(resources) <= indexedReservationEntries {
		return nil
	}
	index := make(map[*Buffer]submissionAccess, len(resources))
	for _, resource := range resources {
		if index[resource.buffer] != submissionWrite {
			index[resource.buffer] = resource.access
		}
	}
	return index
}

// scheduledReservation is an entry of the scheduler's pending and active
// lists. Its index is newSubmissionIndex of the reservation's resources, so
// only a reservation longer than indexedReservationEntries pays for a map,
// and the reservation that every Submit and blocking transfer allocates stays
// compact. The index is built before the entry is published, outside
// submissionMu, and never changes.
type scheduledReservation struct {
	reservation *submissionReservation
	index       map[*Buffer]submissionAccess
}

// indexedReservationsConflict reports whether two scheduled reservations, at
// least one of them indexed, share a buffer that either of them writes. It
// walks one list and looks each buffer up in the other's index, choosing the
// longer indexed list for the lookups when both have one.
func indexedReservationsConflict(first, second scheduledReservation) bool {
	walked, indexed := first, second
	if indexed.index == nil ||
		(walked.index != nil && len(walked.reservation.resources) > len(indexed.reservation.resources)) {
		walked, indexed = indexed, walked
	}
	for _, resource := range walked.reservation.resources {
		access, ok := indexed.index[resource.buffer]
		if ok && (access == submissionWrite || resource.access == submissionWrite) {
			return true
		}
	}
	return false
}

// errSubmissionCanceled reports a submit whose recording was closed while the
// submit waited for its reservation or for the queue.
var errSubmissionCanceled = errors.New("vulki: a submitted recording was closed before it reached the queue")

func (d *Device) acquireSubmission(resources submissionResources) (*submissionReservation, error) {
	reservation := &submissionReservation{resources: resources}
	if err := d.waitForSubmission(reservation); err != nil {
		return nil, err
	}
	return reservation, nil
}

// waitForSubmission blocks until reservation conflicts with no active or
// earlier waiting submission and then grants it. It returns an error instead
// when earlier completion is unknown, the device closes, or cancelSubmission
// cancels the reservation.
func (d *Device) waitForSubmission(reservation *submissionReservation) error {
	candidate := scheduledReservation{
		reservation: reservation,
		index:       newSubmissionIndex(reservation.resources),
	}
	d.submissionMu.Lock()
	if d.submissionCond == nil {
		d.submissionCond = sync.NewCond(&d.submissionMu)
	}
	if err := d.submissionRefusalLocked(); err != nil {
		d.submissionMu.Unlock()
		return err
	}
	if reservation.canceled {
		d.submissionMu.Unlock()
		return errSubmissionCanceled
	}
	d.pendingSubmissions = append(d.pendingSubmissions, candidate)
	for {
		err := d.submissionRefusalLocked()
		if err == nil && reservation.canceled {
			err = errSubmissionCanceled
		}
		if err != nil {
			d.pendingSubmissions = removeSubmissionReservation(d.pendingSubmissions, reservation)
			d.submissionCond.Broadcast()
			d.submissionMu.Unlock()
			return err
		}
		if d.canActivateSubmissionLocked(candidate) {
			d.pendingSubmissions = removeSubmissionReservation(d.pendingSubmissions, reservation)
			reservation.active = true
			d.activeSubmissions = append(d.activeSubmissions, candidate)
			d.submissionMu.Unlock()
			return nil
		}
		d.submissionCond.Wait()
	}
}

// cancelSubmission cancels the reservation of a claimed batch for
// Recording.Close and reports whether it did. A waiting reservation fails at
// once and a granted one is released, so submissions and transfers waiting
// behind either proceed. The batch must pass commitSubmission before it
// reaches the queue, so releasing a granted reservation never uncovers a
// queued submission. It returns false, changing nothing, when the batch has
// already been committed.
func (d *Device) cancelSubmission(reservation *submissionReservation) bool {
	d.submissionMu.Lock()
	defer d.submissionMu.Unlock()
	if reservation.committed {
		return false
	}
	reservation.canceled = true
	if reservation.active {
		d.activeSubmissions = removeSubmissionReservation(d.activeSubmissions, reservation)
		reservation.active = false
	} else {
		d.pendingSubmissions = removeSubmissionReservation(d.pendingSubmissions, reservation)
	}
	if d.submissionCond != nil {
		d.submissionCond.Broadcast()
	}
	return true
}

// commitSubmission decides that a batch with a granted reservation enters the
// driver, and reports false when cancelSubmission came first. It takes no
// recording mutex, so a cancelled Submit that holds the queue learns of it
// without waiting for the Close that cancelled it.
func (d *Device) commitSubmission(reservation *submissionReservation) bool {
	d.submissionMu.Lock()
	defer d.submissionMu.Unlock()
	if reservation.canceled {
		return false
	}
	reservation.committed = true
	return true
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

// canActivateSubmissionLocked reports whether candidate conflicts with no
// active and no earlier waiting reservation. Two reservations conflict when
// they share a buffer that either of them writes. Two unindexed lists, each
// at most indexedReservationEntries long, are compared pairwise in place, so
// the common case of small reservations runs without a call; a pair with an
// index goes through indexedReservationsConflict.
func (d *Device) canActivateSubmissionLocked(candidate scheduledReservation) bool {
	for _, active := range d.activeSubmissions {
		if active.index == nil && candidate.index == nil {
			if submissionResourcesConflict(active.reservation.resources, candidate.reservation.resources) {
				return false
			}
		} else if indexedReservationsConflict(active, candidate) {
			return false
		}
	}
	for _, pending := range d.pendingSubmissions {
		if pending.reservation == candidate.reservation {
			break
		}
		if pending.index == nil && candidate.index == nil {
			if submissionResourcesConflict(pending.reservation.resources, candidate.reservation.resources) {
				return false
			}
		} else if indexedReservationsConflict(pending, candidate) {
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
	scheduled []scheduledReservation,
	target *submissionReservation,
) []scheduledReservation {
	for index, entry := range scheduled {
		if entry.reservation != target {
			continue
		}
		copy(scheduled[index:], scheduled[index+1:])
		scheduled[len(scheduled)-1] = scheduledReservation{}
		return scheduled[:len(scheduled)-1]
	}
	return scheduled
}

// submitQueue serializes only host access to the shared Vulkan queue. Callers
// wait on their exclusively owned fences after this method releases queueMu.
// Errors are those of submitQueueLocked.
func (d *Device) submitQueue(
	state *deviceState,
	submits []vk.SubmitInfo,
	fence vk.Fence,
) error {
	d.queueMu.Lock()
	defer d.queueMu.Unlock()
	return d.submitQueueLocked(state, submits, fence)
}

// submitQueueLocked submits to the shared Vulkan queue. The caller holds
// queueMu.
//
// An error matching ErrDeviceLost counts as a successful submission when
// Vulkan decides whether command buffers are pending and resources are in
// use, so callers retain everything the batch references until device close,
// as for a submission whose completion is unknown. Out-of-memory failures
// leave that state unaffected, so the batch may be released or retried.
func (d *Device) submitQueueLocked(
	state *deviceState,
	submits []vk.SubmitInfo,
	fence vk.Fence,
) error {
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
	// observeMu admits one observer at a time to the fence wait and to
	// completion. Wait holds it while blocked on the fence; Poll only tries
	// it, so Poll never waits behind a blocked Wait.
	observeMu sync.Mutex
	// mu guards spans, observed, state, and result, the published outcome.
	// It is held only to publish or read that outcome, never across a driver
	// call or the reading of downloads.
	mu      sync.Mutex
	device  *Device
	childID uint64
	// fence, reservation, and recordings belong to the observer holding
	// observeMu during its device operation, and otherwise to device close,
	// which waits for every device operation to end before it closes the
	// submission.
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
// flight and the returned Submission owns completion tracking.
//
// Four rules say when Submit blocks:
//
//   - Driver time: Submit can spend a long time inside the driver even when
//     nothing else is in flight. A caller that records its next recording
//     meanwhile can submit from another goroutine.
//   - Conflict wait: when the batch shares a buffer with a submission A in
//     flight and either side writes it, Submit waits until an observer of A
//     finds A's fence signaled: Submission.Wait, Submission.Poll, or
//     Recording.Close of A's recording. Completion on the device alone does
//     not end the wait. A Submit that conflicts with an earlier Submit still
//     waiting also waits behind it. The wait instead ends with an error when
//     a recording of the waiting batch is closed (which cancels this Submit),
//     when the device becomes unavailable, or when the device closes. If this
//     goroutine is responsible for observing A, wait for A before submitting
//     a different recording that conflicts with it; otherwise the second
//     Submit can block indefinitely.
//   - Fence and publication: the conflict wait ends as soon as the observer
//     has seen A's fence, before it reads A's download staging into the
//     destinations and publishes A's result. This Submit can therefore
//     return, and its commands can write A's buffers, while A's Wait has not
//     returned and A's Poll still reports false. The device has finished A
//     by then, and that host readback reads only A's own staging, so this
//     Submit cannot change what A delivers. A's download destinations and
//     timestamps are valid only after A's Wait returns or A's Poll reports
//     true.
//   - Own pending submission: submitting a recording whose previous
//     submission has not yet published its completion fails at once instead
//     of waiting. Publication precedes the return of that submission's Wait
//     and a Poll that reports true, so the recording can be submitted again
//     after either one.
//
// Submit claims its recordings before any conflict wait and keeps the claim
// until it returns, through the conflict wait and the driver call alike. A
// concurrent Submit naming a recording this call has claimed fails at once.
//
// Recording.Close can cancel this Submit until the batch gets its turn on the
// queue: during the conflict wait, and while another Submit or a blocking
// transfer or dispatch occupies the queue. Taking the queue commits the batch,
// shortly before vkQueueSubmit is called. From then on Recording.Close waits
// for this Submit to return and then for the submission, and
// UploadSlot.Write on a recording of the batch is refused, possibly only
// after the driver returns. An error leaves the recordings as follows:
//
//   - A validation failure, including a recording already claimed by a
//     concurrent Submit, changes none of them.
//   - When Recording.Close cancels this Submit, the closed recording stays
//     closed and the other recordings this call claimed return to sealed.
//   - Any other failure before the queue accepts the batch returns every
//     recording this call claimed to sealed, ready to be submitted again or
//     closed. A recording whose queue submission failed discards its command
//     buffer on release instead of returning it to the device pool.
//   - If the queue reports device loss, the error matches ErrDeviceLost and
//     the batch counts as submitted with unknown completion: its recordings
//     refuse further submits with an error matching ErrDeviceUnavailable and
//     keep their resources until the Device is closed.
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
	// Recording mutexes are always taken in device-child order rather than
	// argument order, so concurrent submits of the same recordings in
	// different orders cannot deadlock.
	locked := slices.Clone(recorders)
	slices.SortStableFunc(locked, func(first, second *Recorder) int {
		return cmp.Compare(first.childID, second.childID)
	})
	// submitMu marks a recording as taken by this call until it returns. Submit
	// only tries it and never waits for it, so a competing submit fails at once
	// even while this call holds the recording mutexes across the driver call.
	held := 0
	defer func() {
		for _, recorder := range locked[:held] {
			recorder.submitMu.Unlock()
		}
	}()
	for _, recorder := range locked {
		if !recorder.submitMu.TryLock() {
			return nil, errRecordingClaimed()
		}
		held++
	}
	state, err := d.beginOperation()
	if err != nil {
		return nil, err
	}
	defer d.endOperation()
	reservation, err := claimRecordings(recorders, locked)
	if err != nil {
		return nil, err
	}
	// The wait for a conflicting submission holds no recording mutex, so Close,
	// slot writes, and the completion of other submissions proceed meanwhile,
	// and a competing submit of a claimed recording fails at once.
	fence, err := d.acquireFenceResource(state)
	if err != nil {
		releaseClaims(locked, reservation)
		return nil, fmt.Errorf("vulki: acquire submission fence: %w", err)
	}
	if err := d.waitForSubmission(reservation); err != nil {
		d.releaseUnusedFenceResource(state, fence)
		releaseClaims(locked, reservation)
		return nil, fmt.Errorf("vulki: reserve submission resources: %w", err)
	}
	// The queue is taken before the recording mutexes, so while another call
	// is inside the driver this one still holds no recording lock and
	// Recording.Close can cancel it. A cancelled batch gives the queue back
	// before it touches its recordings, because a Close that cancelled it can
	// still hold a recording mutex while it releases native objects. Once the
	// batch is committed, no Close releases its recordings and their mutexes
	// are held only briefly, so taking them while holding the queue adds no
	// long wait. No path that takes queueMu holds a recording mutex.
	d.queueMu.Lock()
	if !d.commitSubmission(reservation) {
		d.queueMu.Unlock()
		d.releaseUnusedFenceResource(state, fence)
		releaseClaims(locked, reservation)
		return nil, errSubmissionCanceled
	}
	for _, recorder := range locked {
		recorder.mu.Lock()
	}
	defer func() {
		for _, recorder := range locked {
			recorder.mu.Unlock()
		}
	}()
	commands := make([]vk.CommandBuffer, len(recorders))
	for index, recorder := range recorders {
		commands[index] = recorder.command
	}
	submit := vk.SubmitInfo{
		SType:              vk.StructureTypeSubmitInfo,
		CommandBufferCount: uint32(len(commands)),
		PCommandBuffers:    &commands[0],
	}
	err = d.submitQueueLocked(state, []vk.SubmitInfo{submit}, fence.fence)
	d.queueMu.Unlock()
	if err != nil {
		if errors.Is(err, ErrDeviceLost) {
			d.retainUnknownTransientSubmission(&transientSubmission{
				device:      d,
				fence:       fence,
				reservation: reservation,
			}, err)
			for _, recorder := range recorders {
				recorder.state = recorderUnknown
				recorder.claim = nil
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
			recorder.unclaimLocked(reservation)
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
		recorder.claim = nil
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

// claimRecordings takes the mutexes of locked in device-child order and
// validates each recording as soon as its mutex is held, so a rejected batch
// never waits for a later recording's mutex while holding an earlier one,
// such as that of a recording whose completion someone must still observe.
// Only once every recording is valid is the whole batch marked as claimed by
// the returned reservation, which holds a snapshot of the batch's buffer
// accesses. All the mutexes are released again before it returns. A
// recording that is not submittable, including one claimed by a concurrent
// submit, rejects the whole batch without claiming any of it.
func claimRecordings(recorders, locked []*Recorder) (*submissionReservation, error) {
	held := 0
	defer func() {
		for _, recorder := range locked[:held] {
			recorder.mu.Unlock()
		}
	}()
	for _, recorder := range locked {
		recorder.mu.Lock()
		held++
		if err := recorder.requireSubmittable(); err != nil {
			return nil, err
		}
	}
	reservation := newBatchReservation(recorders)
	for _, recorder := range recorders {
		recorder.state = recorderClaimed
		recorder.claim = reservation
	}
	return reservation, nil
}

// releaseClaims returns the recordings still claimed by reservation to the
// sealed state after a submit gave up before reaching the queue. Each mutex is
// taken on its own.
func releaseClaims(locked []*Recorder, reservation *submissionReservation) {
	for _, recorder := range locked {
		recorder.mu.Lock()
		recorder.unclaimLocked(reservation)
		recorder.mu.Unlock()
	}
}

// unclaimLocked returns r to the sealed state if reservation still claims it.
// The caller holds r.mu.
func (r *Recorder) unclaimLocked(reservation *submissionReservation) {
	if r.state == recorderClaimed && r.claim == reservation {
		r.state = recorderSealed
		r.claim = nil
	}
}

// Wait blocks until the submission completes, fills recorded download
// destinations, releases one-shot recordings, returns reusable recordings to
// the submittable state, and returns the submission result. A recording whose
// Recording.Close began before its readback did keeps its destinations
// untouched, which is not an error. If completion cannot be established, the
// affected resources remain retained until the Device is closed and later
// submissions are refused.
func (s *Submission) Wait() error {
	_, err := s.observe(true)
	return err
}

// Poll reports whether the submission has completed, without blocking. When it
// returns true the submission result is final and recorded download
// destinations are filled, with the exception described on Wait. While another
// Wait or Poll is waiting for the fence or completing the submission, Poll
// reports false and a nil error instead of waiting for it; once completion is
// published it reports true.
func (s *Submission) Poll() (bool, error) {
	return s.observe(false)
}

func (s *Submission) observe(block bool) (bool, error) {
	if s == nil {
		return false, fmt.Errorf("vulki: submission is not tracked")
	}
	if block {
		s.observeMu.Lock()
	} else if !s.observeMu.TryLock() {
		return s.published()
	}
	defer s.observeMu.Unlock()
	if done, err := s.published(); done {
		return true, err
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
		result := fmt.Errorf("vulki: wait for submission completion: %w", err)
		s.mu.Lock()
		s.state = submissionUnknown
		s.result = result
		s.mu.Unlock()
		return true, result
	}
	s.device.releaseSubmission(s.reservation)
	s.reservation = nil
	var spans []recordingSpans
	var reseal, release []*Recorder
	var completionErrors []error
	for _, recorder := range s.recordings {
		recorderSpans, pending, err := recorder.completeReplay(state)
		spans = append(spans, recorderSpans)
		if pending {
			reseal = append(reseal, recorder)
		}
		if err != nil {
			completionErrors = append(completionErrors, err)
		}
	}
	s.recordings = nil
	if err := s.device.recycleFenceResource(state, s.fence); err != nil {
		completionErrors = append(completionErrors, err)
	}
	s.fence = nil
	result := errors.Join(completionErrors...)
	// Reusable recordings become submittable in the same critical section
	// that publishes completion, so Poll never reports false for a
	// submission whose recording has already been submitted again.
	s.mu.Lock()
	for _, recorder := range reseal {
		if recorder.sealReplay() {
			release = append(release, recorder)
		}
	}
	s.spans = spans
	s.observed = true
	s.state = submissionDone
	s.result = result
	s.mu.Unlock()
	for _, recorder := range release {
		recorder.releaseReplay(state)
	}
	s.device.removeChild(s.childID)
	return true, result
}

// published reports the outcome an observer or device close has published.
func (s *Submission) published() (bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.state == submissionDone || s.state == submissionUnknown {
		return true, s.result
	}
	return false, nil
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
	if s.state == submissionDone {
		s.mu.Unlock()
		return nil
	}
	s.device.mu.Lock()
	state := s.device.state
	s.device.mu.Unlock()
	if state == nil {
		s.mu.Unlock()
		return fmt.Errorf("vulki: submission owner is closed")
	}
	if s.state == submissionPending {
		s.result = fmt.Errorf("vulki: device closed before submission completion was observed")
	}
	s.state = submissionDone
	reservation, fence := s.reservation, s.fence
	s.reservation, s.fence = nil, nil
	// Recordings are device children of their own and are released by device
	// close in whatever state they are in.
	s.recordings = nil
	s.mu.Unlock()
	// The outcome is published first and the fence destroyed without the
	// result mutex, so a concurrent Poll does not wait for the driver.
	s.device.releaseSubmission(reservation)
	if fence != nil {
		s.device.discardFenceResource(state, fence)
	}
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
