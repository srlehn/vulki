package vulki

import (
	"bytes"
	"errors"
	"fmt"
	"reflect"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
	"unsafe"

	"github.com/srlehn/vulki/internal/testshaders"
	"github.com/srlehn/vulki/vk"
)

const submissionTestTimeout = 2 * time.Second

type submissionReservationResult struct {
	reservation *submissionReservation
	err         error
}

func TestSubmissionSchedulerAllowsCompatibleAccess(t *testing.T) {
	tests := []struct {
		name   string
		first  func(*Buffer, *Buffer) submissionResources
		second func(*Buffer, *Buffer) submissionResources
	}{
		{
			name: "disjoint writes",
			first: func(first, _ *Buffer) submissionResources {
				return submissionResources{{buffer: first, access: submissionWrite}}
			},
			second: func(_, second *Buffer) submissionResources {
				return submissionResources{{buffer: second, access: submissionWrite}}
			},
		},
		{
			name: "shared reads",
			first: func(first, _ *Buffer) submissionResources {
				return submissionResources{{buffer: first, access: submissionRead}}
			},
			second: func(first, _ *Buffer) submissionResources {
				return submissionResources{{buffer: first, access: submissionRead}}
			},
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			device := &Device{}
			firstBuffer := &Buffer{}
			secondBuffer := &Buffer{}
			first, err := device.acquireSubmission(test.first(firstBuffer, secondBuffer))
			if err != nil {
				t.Fatalf("acquire first submission: %v", err)
			}
			defer device.releaseSubmission(first)

			result := make(chan submissionReservationResult, 1)
			go func() {
				reservation, err := device.acquireSubmission(test.second(firstBuffer, secondBuffer))
				result <- submissionReservationResult{reservation: reservation, err: err}
			}()
			second := receiveReservationResult(t, result, "compatible submission")
			if second.err != nil {
				t.Fatalf("acquire compatible submission: %v", second.err)
			}
			device.releaseSubmission(second.reservation)
		})
	}
}

func TestSubmissionSchedulerOrdersWriteHazards(t *testing.T) {
	tests := []struct {
		name   string
		first  submissionAccess
		second submissionAccess
	}{
		{name: "read then write", first: submissionRead, second: submissionWrite},
		{name: "write then read", first: submissionWrite, second: submissionRead},
		{name: "write then write", first: submissionWrite, second: submissionWrite},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			device := &Device{}
			buffer := &Buffer{}
			first, err := device.acquireSubmission(submissionResources{{buffer: buffer, access: test.first}})
			if err != nil {
				t.Fatalf("acquire first submission: %v", err)
			}
			defer device.releaseSubmission(first)

			result := make(chan submissionReservationResult, 1)
			go func() {
				reservation, err := device.acquireSubmission(submissionResources{{buffer: buffer, access: test.second}})
				result <- submissionReservationResult{reservation: reservation, err: err}
			}()
			waitForPendingSubmissions(t, device, 1)
			select {
			case acquired := <-result:
				device.releaseSubmission(acquired.reservation)
				t.Fatal("hazardous submission acquired before earlier completion")
			default:
			}

			device.releaseSubmission(first)
			second := receiveReservationResult(t, result, "ordered hazardous submission")
			if second.err != nil {
				t.Fatalf("acquire hazardous submission after release: %v", second.err)
			}
			device.releaseSubmission(second.reservation)
		})
	}
}

func TestSubmissionSchedulerDoesNotBypassWaitingWriter(t *testing.T) {
	device := &Device{}
	buffer := &Buffer{}
	activeRead, err := device.acquireSubmission(submissionResources{{buffer: buffer, access: submissionRead}})
	if err != nil {
		t.Fatalf("acquire active read: %v", err)
	}
	defer device.releaseSubmission(activeRead)

	writerResult := make(chan submissionReservationResult, 1)
	go func() {
		reservation, err := device.acquireSubmission(submissionResources{{buffer: buffer, access: submissionWrite}})
		writerResult <- submissionReservationResult{reservation: reservation, err: err}
	}()
	waitForPendingSubmissions(t, device, 1)

	readerResult := make(chan submissionReservationResult, 1)
	go func() {
		reservation, err := device.acquireSubmission(submissionResources{{buffer: buffer, access: submissionRead}})
		readerResult <- submissionReservationResult{reservation: reservation, err: err}
	}()
	waitForPendingSubmissions(t, device, 2)

	device.releaseSubmission(activeRead)
	writer := receiveReservationResult(t, writerResult, "waiting writer")
	if writer.err != nil {
		t.Fatalf("acquire waiting writer: %v", writer.err)
	}
	select {
	case reader := <-readerResult:
		device.releaseSubmission(reader.reservation)
		t.Fatal("later reader bypassed waiting writer")
	default:
	}
	device.releaseSubmission(writer.reservation)
	reader := receiveReservationResult(t, readerResult, "reader after writer")
	if reader.err != nil {
		t.Fatalf("acquire reader after writer: %v", reader.err)
	}
	device.releaseSubmission(reader.reservation)
}

func TestBatchReservationOfOneRecordingClonesItsList(t *testing.T) {
	buffers := newSyntheticBuffers(3)
	recorder := &Recorder{state: recorderSealed, resources: submissionResources{
		{buffer: buffers[0], access: submissionRead},
		{buffer: buffers[1], access: submissionWrite},
		{buffer: buffers[2], access: submissionRead},
	}}
	reservation := newBatchReservation([]*Recorder{recorder})
	if !reflect.DeepEqual(reservation.resources, recorder.resources) {
		t.Fatalf("reservation = %v, want the recording's list %v", reservation.resources, recorder.resources)
	}
	if &reservation.resources[0] == &recorder.resources[0] {
		t.Fatal("reservation shares the recording's list instead of cloning it")
	}
}

func TestBatchReservationMergesSharedBuffers(t *testing.T) {
	accessCases := []struct {
		name   string
		first  submissionAccess
		second submissionAccess
		want   submissionAccess
	}{
		{name: "read then write", first: submissionRead, second: submissionWrite, want: submissionWrite},
		{name: "write then read", first: submissionWrite, second: submissionRead, want: submissionWrite},
		{name: "read and read", first: submissionRead, second: submissionRead, want: submissionRead},
	}
	sizeCases := []struct {
		name    string
		padding int
		above   bool
	}{
		{name: "below threshold", padding: 3},
		{name: "above threshold", padding: indexedReservationEntries, above: true},
	}
	for _, size := range sizeCases {
		for _, access := range accessCases {
			t.Run(size.name+"/"+access.name, func(t *testing.T) {
				shared := &Buffer{}
				firstPadding := newSyntheticBuffers(size.padding)
				secondPadding := newSyntheticBuffers(size.padding)
				first := &Recorder{state: recorderSealed, resources: append(
					syntheticResources(firstPadding, submissionRead),
					submissionResource{buffer: shared, access: access.first},
				)}
				second := &Recorder{state: recorderSealed, resources: append(
					submissionResources{{buffer: shared, access: access.second}},
					syntheticResources(secondPadding, submissionWrite)...,
				)}
				total := len(first.resources) + len(second.resources)
				if above := total > indexedReservationEntries; above != size.above {
					t.Fatalf("%d entries in total do not exercise the %s case", total, size.name)
				}
				reservation := newBatchReservation([]*Recorder{first, second})

				want := syntheticResources(firstPadding, submissionRead)
				want = append(want, submissionResource{buffer: shared, access: access.want})
				want = append(want, syntheticResources(secondPadding, submissionWrite)...)
				if !reflect.DeepEqual(reservation.resources, want) {
					t.Fatalf("merged reservation has %d entries, want each buffer once in first-seen order (%d)",
						len(reservation.resources), len(want))
				}

				index := newSubmissionIndex(reservation.resources)
				if !size.above {
					if index != nil {
						t.Fatalf("index of %d entries = %v, want none below the threshold", len(want), index)
					}
					return
				}
				if len(index) != len(reservation.resources) {
					t.Fatalf("index has %d buffers, want %d", len(index), len(reservation.resources))
				}
				for _, resource := range reservation.resources {
					if got := index[resource.buffer]; got != resource.access {
						t.Fatalf("index access = %d, want the list's %d", got, resource.access)
					}
				}
			})
		}
	}
}

func TestSubmissionIndexKeepsTheStrongestAccess(t *testing.T) {
	buffers := newSyntheticBuffers(indexedReservationEntries)
	repeated := &Buffer{}
	resources := append(
		syntheticResources(buffers, submissionRead),
		submissionResource{buffer: repeated, access: submissionRead},
		submissionResource{buffer: repeated, access: submissionWrite},
		submissionResource{buffer: repeated, access: submissionRead},
	)
	index := newSubmissionIndex(resources)
	if got := index[repeated]; got != submissionWrite {
		t.Fatalf("repeated buffer indexed as %d, want a write", got)
	}
	if got := index[buffers[0]]; got != submissionRead {
		t.Fatalf("read buffer indexed as %d, want a read", got)
	}
}

func TestSubmissionReservationsConflictMatrix(t *testing.T) {
	sizes := map[string]int{
		"small":  8,
		"large":  indexedReservationEntries + 44,
		"larger": indexedReservationEntries + 144,
	}
	sizePairs := [][2]string{
		{"small", "small"},
		{"small", "large"},
		{"large", "small"},
		{"large", "larger"},
		{"larger", "large"},
	}
	cases := []struct {
		name     string
		first    submissionAccess
		second   submissionAccess
		shared   bool
		conflict bool
	}{
		{name: "disjoint writes", first: submissionWrite, second: submissionWrite},
		{name: "shared reads", first: submissionRead, second: submissionRead, shared: true},
		{name: "first writes shared", first: submissionWrite, second: submissionRead, shared: true, conflict: true},
		{name: "second writes shared", first: submissionRead, second: submissionWrite, shared: true, conflict: true},
	}
	for _, pair := range sizePairs {
		for _, test := range cases {
			t.Run(pair[0]+"/"+pair[1]+"/"+test.name, func(t *testing.T) {
				// The last entry of each list carries the tested access, and of
				// both lists when the buffer is shared, so a check must walk
				// the whole list to find it.
				firstResources := syntheticResources(newSyntheticBuffers(sizes[pair[0]]), submissionRead)
				secondResources := syntheticResources(newSyntheticBuffers(sizes[pair[1]]), submissionRead)
				firstLast := &firstResources[len(firstResources)-1]
				secondLast := &secondResources[len(secondResources)-1]
				firstLast.access = test.first
				secondLast.access = test.second
				if test.shared {
					secondLast.buffer = firstLast.buffer
				}
				first := newScheduledReservation(firstResources)
				second := newScheduledReservation(secondResources)
				if indexed := first.index != nil; indexed != (pair[0] != "small") {
					t.Fatalf("first %s reservation indexed = %v", pair[0], indexed)
				}
				if indexed := second.index != nil; indexed != (pair[1] != "small") {
					t.Fatalf("second %s reservation indexed = %v", pair[1], indexed)
				}
				// The scheduler compares the candidate with active and with
				// earlier waiting reservations in separate loops; both run.
				placements := map[string]*Device{
					"active":  {activeSubmissions: []scheduledReservation{first}},
					"pending": {pendingSubmissions: []scheduledReservation{first, second}},
				}
				for placement, device := range placements {
					device.submissionMu.Lock()
					conflict := !device.canActivateSubmissionLocked(second)
					device.submissionMu.Unlock()
					if conflict != test.conflict {
						t.Fatalf("conflict with the %s reservation = %v, want %v", placement, conflict, test.conflict)
					}
				}
			})
		}
	}
}

func TestSubmissionSchedulerOrdersLargeReservations(t *testing.T) {
	size := indexedReservationEntries + 44
	device := &Device{}
	shared := &Buffer{}
	readerBuffers := append(newSyntheticBuffers(size-1), shared)
	reader, err := device.acquireSubmission(syntheticResources(readerBuffers, submissionRead))
	if err != nil {
		t.Fatalf("acquire large reader: %v", err)
	}
	defer device.releaseSubmission(reader)

	writerResources := append(
		submissionResources{{buffer: shared, access: submissionWrite}},
		syntheticResources(newSyntheticBuffers(size-1), submissionWrite)...,
	)
	writerResult := make(chan submissionReservationResult, 1)
	go func() {
		reservation, err := device.acquireSubmission(writerResources)
		writerResult <- submissionReservationResult{reservation: reservation, err: err}
	}()
	waitForPendingSubmissions(t, device, 1)

	disjointResult := make(chan submissionReservationResult, 1)
	go func() {
		reservation, err := device.acquireSubmission(syntheticResources(newSyntheticBuffers(size), submissionWrite))
		disjointResult <- submissionReservationResult{reservation: reservation, err: err}
	}()
	disjoint := receiveReservationResult(t, disjointResult, "disjoint large reservation")
	if disjoint.err != nil {
		t.Fatalf("acquire disjoint large reservation: %v", disjoint.err)
	}
	device.releaseSubmission(disjoint.reservation)
	select {
	case acquired := <-writerResult:
		device.releaseSubmission(acquired.reservation)
		t.Fatal("large writer acquired while a large reader of the shared buffer was active")
	default:
	}

	device.releaseSubmission(reader)
	writer := receiveReservationResult(t, writerResult, "large writer after reader")
	if writer.err != nil {
		t.Fatalf("acquire large writer after reader: %v", writer.err)
	}
	device.releaseSubmission(writer.reservation)
}

func newScheduledReservation(resources submissionResources) scheduledReservation {
	return scheduledReservation{
		reservation: &submissionReservation{resources: resources},
		index:       newSubmissionIndex(resources),
	}
}

func TestRecorderCompatibleSubmissionsWaitConcurrently(t *testing.T) {
	tests := []struct {
		name      string
		resources func(*Buffer, *Buffer) (submissionResources, submissionResources)
	}{
		{
			name: "disjoint writes",
			resources: func(first, second *Buffer) (submissionResources, submissionResources) {
				return submissionResources{{buffer: first, access: submissionWrite}},
					submissionResources{{buffer: second, access: submissionWrite}}
			},
		},
		{
			name: "shared reads",
			resources: func(first, _ *Buffer) (submissionResources, submissionResources) {
				return submissionResources{{buffer: first, access: submissionRead}},
					submissionResources{{buffer: first, access: submissionRead}}
			},
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			device, _, _ := fakeBufferDevice("")
			firstBuffer := &Buffer{device: device}
			secondBuffer := &Buffer{device: device}
			firstResources, secondResources := test.resources(firstBuffer, secondBuffer)
			runCompatibleRecorderSubmissions(t, device, firstResources, secondResources)
		})
	}
}

func TestRecorderConcurrentSharedReadDirectVulkan(t *testing.T) {
	device, err := Open()
	if err != nil {
		t.Skipf("direct Vulkan device unavailable: %v", err)
	}
	t.Cleanup(func() {
		if err := device.Close(); err != nil {
			t.Errorf("Device.Close: %v", err)
		}
	})
	input, err := device.NewBuffer(64 * 4)
	if err != nil {
		t.Fatalf("new input buffer: %v", err)
	}
	t.Cleanup(func() { _ = input.Close() })
	firstOutput, err := device.NewBuffer(64 * 4)
	if err != nil {
		t.Fatalf("new first output buffer: %v", err)
	}
	t.Cleanup(func() { _ = firstOutput.Close() })
	secondOutput, err := device.NewBuffer(64 * 4)
	if err != nil {
		t.Fatalf("new second output buffer: %v", err)
	}
	t.Cleanup(func() { _ = secondOutput.Close() })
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
	t.Cleanup(func() { _ = kernel.Close() })
	firstBindings, err := kernel.NewBindings(
		BindBuffer(0, input),
		BindBuffer(1, firstOutput),
	)
	if err != nil {
		t.Fatalf("new first bindings: %v", err)
	}
	t.Cleanup(func() { _ = firstBindings.Close() })
	secondBindings, err := kernel.NewBindings(
		BindBuffer(0, input),
		BindBuffer(1, secondOutput),
	)
	if err != nil {
		t.Fatalf("new second bindings: %v", err)
	}
	t.Cleanup(func() { _ = secondBindings.Close() })
	values := make([]float32, 64)
	for index := range values {
		values[index] = float32(index + 1)
	}
	if err := input.Upload(encodeFloat32s(values)); err != nil {
		t.Fatalf("upload input: %v", err)
	}
	firstRecorder, err := device.NewRecorder()
	if err != nil {
		t.Fatalf("new first recorder: %v", err)
	}
	t.Cleanup(func() { _ = firstRecorder.Close() })
	if err := firstRecorder.Dispatch(kernel, firstBindings, Workgroups{X: 1, Y: 1, Z: 1}); err != nil {
		t.Fatalf("record first dispatch: %v", err)
	}
	secondRecorder, err := device.NewRecorder()
	if err != nil {
		t.Fatalf("new second recorder: %v", err)
	}
	t.Cleanup(func() { _ = secondRecorder.Close() })
	if err := secondRecorder.Dispatch(kernel, secondBindings, Workgroups{X: 1, Y: 1, Z: 1}); err != nil {
		t.Fatalf("record second dispatch: %v", err)
	}

	results := make(chan error, 2)
	go func() { results <- submitAndWait(firstRecorder) }()
	go func() { results <- submitAndWait(secondRecorder) }()
	for index := 0; index < 2; index++ {
		if err := receiveError(t, results, "direct Vulkan recorder result"); err != nil {
			t.Fatalf("submit and wait: %v", err)
		}
	}
	for name, output := range map[string]*Buffer{
		"first":  firstOutput,
		"second": secondOutput,
	} {
		encoded := make([]byte, 64*4)
		if err := output.Download(encoded); err != nil {
			t.Fatalf("download %s output: %v", name, err)
		}
		for index, value := range decodeFloat32s(encoded) {
			if want := values[index] * 2; value != want {
				t.Fatalf("%s output[%d] = %v, want %v", name, index, value, want)
			}
		}
	}
}

func TestRecorderWriteHazardWaitsForCompletion(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	buffer := &Buffer{device: device}
	var nextFence atomic.Uint64
	submitted := make(chan vk.Fence, 2)
	waiting := make(chan vk.Fence, 2)
	firstWait := make(chan struct{})
	secondWait := make(chan struct{})
	releaseFirst := closeChannelOnce(firstWait)
	releaseSecond := closeChannelOnce(secondWait)
	t.Cleanup(releaseFirst)
	t.Cleanup(releaseSecond)
	configureRecorderSubmissionOps(device, &nextFence, submitted, waiting, func(fence vk.Fence) {
		if fence == 1 {
			<-firstWait
			return
		}
		<-secondWait
	})

	first := &Recorder{
		device:    device,
		state:     recorderRecording,
		resources: submissionResources{{buffer: buffer, access: submissionRead}},
	}
	second := &Recorder{
		device:    device,
		state:     recorderRecording,
		resources: submissionResources{{buffer: buffer, access: submissionWrite}},
	}
	results := make(chan error, 2)
	go func() { results <- submitAndWait(first) }()
	if fence := receiveFence(t, submitted, "first submission"); fence != 1 {
		t.Fatalf("first submitted fence = %d, want 1", fence)
	}
	if fence := receiveFence(t, waiting, "first fence wait"); fence != 1 {
		t.Fatalf("first waited fence = %d, want 1", fence)
	}

	go func() { results <- submitAndWait(second) }()
	waitForPendingSubmissions(t, device, 1)
	select {
	case fence := <-submitted:
		t.Fatalf("hazardous fence %d submitted before first completion", fence)
	default:
	}

	releaseFirst()
	if err := receiveError(t, results, "first submission result"); err != nil {
		t.Fatalf("first submit and wait: %v", err)
	}
	if fence := receiveFence(t, submitted, "second submission"); fence != 2 {
		t.Fatalf("second submitted fence = %d, want 2", fence)
	}
	if fence := receiveFence(t, waiting, "second fence wait"); fence != 2 {
		t.Fatalf("second waited fence = %d, want 2", fence)
	}
	releaseSecond()
	if err := receiveError(t, results, "second submission result"); err != nil {
		t.Fatalf("second submit and wait: %v", err)
	}
}

func TestDeviceCloseWaitsForConcurrentSubmissionWaits(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	firstBuffer := &Buffer{device: device}
	secondBuffer := &Buffer{device: device}
	var nextFence atomic.Uint64
	submitted := make(chan vk.Fence, 2)
	waiting := make(chan vk.Fence, 2)
	firstWait := make(chan struct{})
	secondWait := make(chan struct{})
	releaseFirst := closeChannelOnce(firstWait)
	releaseSecond := closeChannelOnce(secondWait)
	t.Cleanup(releaseFirst)
	t.Cleanup(releaseSecond)
	configureRecorderSubmissionOps(device, &nextFence, submitted, waiting, func(fence vk.Fence) {
		if fence == 1 {
			<-firstWait
			return
		}
		<-secondWait
	})
	waitIdle := make(chan struct{}, 1)
	device.state.deviceFns = &vk.DeviceFuncs{}
	device.state.hooks.deviceWaitIdle = func(*vk.DeviceFuncs, vk.Device) error {
		waitIdle <- struct{}{}
		return nil
	}
	device.state.hooks.destroyDevice = func(*vk.DeviceFuncs, vk.Device) {}

	results := make(chan error, 2)
	first := &Recorder{
		device: device, state: recorderRecording,
		resources: submissionResources{{buffer: firstBuffer, access: submissionWrite}},
	}
	second := &Recorder{
		device: device, state: recorderRecording,
		resources: submissionResources{{buffer: secondBuffer, access: submissionWrite}},
	}
	go func() { results <- submitAndWait(first) }()
	go func() { results <- submitAndWait(second) }()
	receiveFence(t, submitted, "first close-test submission")
	receiveFence(t, submitted, "second close-test submission")
	receiveFence(t, waiting, "first close-test wait")
	receiveFence(t, waiting, "second close-test wait")

	closed := make(chan error, 1)
	go func() { closed <- device.Close() }()
	waitForDeviceClosing(t, device)
	select {
	case <-waitIdle:
		t.Fatal("Device.Close waited for idle before active submissions completed")
	default:
	}
	releaseFirst()
	if err := receiveError(t, results, "first close-test result"); err != nil {
		t.Fatalf("first submit and wait: %v", err)
	}
	select {
	case <-waitIdle:
		t.Fatal("Device.Close waited for idle while one submission was active")
	default:
	}
	releaseSecond()
	if err := receiveError(t, results, "second close-test result"); err != nil {
		t.Fatalf("second submit and wait: %v", err)
	}
	select {
	case <-waitIdle:
	case <-time.After(submissionTestTimeout):
		t.Fatal("Device.Close did not wait for device idle")
	}
	if err := receiveError(t, closed, "Device.Close result"); err != nil {
		t.Fatalf("Device.Close: %v", err)
	}
}

func TestRecorderWaitFailureRejectsLaterSubmissions(t *testing.T) {
	waitErr := errors.New("injected uncertain completion")
	device, _, _ := fakeBufferDevice("")
	buffer := &Buffer{device: device}
	var nextFence atomic.Uint64
	queueSubmits := atomic.Int32{}
	device.state.ops.endCommandBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer) error { return nil }
	device.state.ops.createFence = func(*vk.DeviceFuncs, vk.Device, *vk.FenceCreateInfo) (vk.Fence, error) {
		return vk.Fence(nextFence.Add(1)), nil
	}
	device.state.ops.destroyFence = func(*vk.DeviceFuncs, vk.Device, vk.Fence) {}
	device.state.ops.queueSubmit = func(*vk.DeviceFuncs, vk.Queue, []vk.SubmitInfo, vk.Fence) error {
		queueSubmits.Add(1)
		return nil
	}
	device.state.ops.waitForFences = func(*vk.DeviceFuncs, vk.Device, []vk.Fence, bool, uint64) error {
		return waitErr
	}
	device.state.deviceFns = &vk.DeviceFuncs{}
	device.state.hooks.deviceWaitIdle = func(*vk.DeviceFuncs, vk.Device) error { return nil }
	device.state.hooks.destroyDevice = func(*vk.DeviceFuncs, vk.Device) {}

	first := &Recorder{
		device: device, state: recorderRecording,
		resources: submissionResources{{buffer: buffer, access: submissionWrite}},
	}
	var err error
	first.childID, err = device.addChild(first)
	if err != nil {
		t.Fatalf("add first recorder: %v", err)
	}
	if err := submitAndWait(first); !errors.Is(err, waitErr) {
		t.Fatalf("first submit and wait error = %v, want wait failure", err)
	}

	second := &Recorder{
		device: device, state: recorderRecording,
		resources: submissionResources{{buffer: &Buffer{device: device}, access: submissionRead}},
	}
	second.childID, err = device.addChild(second)
	if err != nil {
		t.Fatalf("add second recorder: %v", err)
	}
	if err := submitAndWait(second); !errors.Is(err, waitErr) {
		t.Fatalf("second submit and wait error = %v, want earlier wait failure", err)
	}
	if got := queueSubmits.Load(); got != 1 {
		t.Fatalf("queue submissions after uncertain completion = %d, want 1", got)
	}
	if err := device.Close(); err != nil {
		t.Fatalf("Device.Close: %v", err)
	}
	device.submissionMu.Lock()
	active := len(device.activeSubmissions)
	device.submissionMu.Unlock()
	if active != 0 {
		t.Fatalf("active reservations after Device.Close = %d, want 0", active)
	}
}

func TestBufferWaitFailureRetainsTransientResourcesUntilDeviceClose(t *testing.T) {
	waitErr := errors.New("injected buffer wait failure")
	device, _, _ := fakeBufferDevice("")
	buffer, err := device.NewBuffer(4)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	mapped := make([]byte, 4)
	device.state.ops.mapMemory = func(*vk.DeviceFuncs, vk.Device, vk.DeviceMemory, uint64, uint64) (unsafe.Pointer, error) {
		return unsafe.Pointer(&mapped[0]), nil
	}
	device.state.ops.unmapMemory = func(*vk.DeviceFuncs, vk.Device, vk.DeviceMemory) {}
	device.state.ops.bufferBarriers = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineStageFlags, vk.PipelineStageFlags, []vk.BufferMemoryBarrier) {
	}
	device.state.ops.copyBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, vk.Buffer, []vk.BufferCopy) {}
	device.state.ops.createCommandPool = func(*vk.DeviceFuncs, vk.Device, *vk.CommandPoolCreateInfo) (vk.CommandPool, error) {
		return vk.CommandPool(20), nil
	}
	device.state.ops.allocateCommandBuffers = func(*vk.DeviceFuncs, vk.Device, *vk.CommandBufferAllocateInfo) ([]vk.CommandBuffer, error) {
		return []vk.CommandBuffer{21}, nil
	}
	device.state.ops.beginCommandBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, *vk.CommandBufferBeginInfo) error { return nil }
	device.state.ops.endCommandBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer) error { return nil }
	device.state.ops.createFence = func(*vk.DeviceFuncs, vk.Device, *vk.FenceCreateInfo) (vk.Fence, error) {
		return vk.Fence(22), nil
	}
	destroyedPools := 0
	destroyedFences := 0
	device.state.ops.destroyCommandPool = func(*vk.DeviceFuncs, vk.Device, vk.CommandPool) { destroyedPools++ }
	device.state.ops.destroyFence = func(*vk.DeviceFuncs, vk.Device, vk.Fence) { destroyedFences++ }
	device.state.ops.queueSubmit = func(*vk.DeviceFuncs, vk.Queue, []vk.SubmitInfo, vk.Fence) error { return nil }
	device.state.ops.waitForFences = func(*vk.DeviceFuncs, vk.Device, []vk.Fence, bool, uint64) error {
		return waitErr
	}
	waitIdleCalls := 0
	device.state.deviceFns = &vk.DeviceFuncs{}
	device.state.hooks.deviceWaitIdle = func(*vk.DeviceFuncs, vk.Device) error {
		waitIdleCalls++
		return nil
	}
	device.state.hooks.destroyDevice = func(*vk.DeviceFuncs, vk.Device) {}

	if err := buffer.Upload([]byte{1, 2, 3, 4}); !errors.Is(err, waitErr) {
		t.Fatalf("Upload error = %v, want wait failure", err)
	}
	if destroyedPools != 0 || destroyedFences != 0 {
		t.Fatalf("transient resources destroyed early: pools=%d fences=%d", destroyedPools, destroyedFences)
	}
	if err := buffer.Close(); err == nil {
		t.Fatal("Buffer.Close succeeded while completion was unknown")
	}
	if err := device.Close(); err != nil {
		t.Fatalf("Device.Close: %v", err)
	}
	if waitIdleCalls != 1 || destroyedPools != 1 || destroyedFences != 1 {
		t.Fatalf("cleanup counts: waits=%d pools=%d fences=%d, want 1 each",
			waitIdleCalls, destroyedPools, destroyedFences)
	}
}

func configureFakeTransferOps(device *Device, mapped []byte) {
	device.state.ops.mapMemory = func(*vk.DeviceFuncs, vk.Device, vk.DeviceMemory, uint64, uint64) (unsafe.Pointer, error) {
		return unsafe.Pointer(&mapped[0]), nil
	}
	device.state.ops.unmapMemory = func(*vk.DeviceFuncs, vk.Device, vk.DeviceMemory) {}
	device.state.ops.bufferBarriers = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineStageFlags, vk.PipelineStageFlags, []vk.BufferMemoryBarrier) {
	}
	device.state.ops.copyBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, vk.Buffer, []vk.BufferCopy) {}
}

func TestSubmissionPollObservesCompletionWithoutBlocking(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	buffer, err := device.NewBuffer(16)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	mapped := []byte{5, 6, 7, 8}
	configureFakeTransferOps(device, mapped)
	device.state.ops.endCommandBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer) error { return nil }
	device.state.ops.createFence = func(*vk.DeviceFuncs, vk.Device, *vk.FenceCreateInfo) (vk.Fence, error) {
		return vk.Fence(31), nil
	}
	destroyedFences := 0
	device.state.ops.destroyFence = func(*vk.DeviceFuncs, vk.Device, vk.Fence) { destroyedFences++ }
	device.state.ops.queueSubmit = func(*vk.DeviceFuncs, vk.Queue, []vk.SubmitInfo, vk.Fence) error { return nil }
	var signaled atomic.Bool
	polledTimeouts := 0
	device.state.ops.waitForFences = func(_ *vk.DeviceFuncs, _ vk.Device, _ []vk.Fence, _ bool, timeout uint64) error {
		if signaled.Load() {
			return nil
		}
		if timeout == 0 {
			polledTimeouts++
			return &vk.Error{Op: "vkWaitForFences", Result: vk.Timeout}
		}
		return nil
	}

	recorder := &Recorder{device: device, state: recorderRecording}
	if err := recorder.Upload(buffer, 0, []byte{1, 2, 3, 4}); err != nil {
		t.Fatalf("Upload: %v", err)
	}
	destination := []byte{9, 9, 9, 9}
	if err := recorder.Download(buffer, 0, destination); err != nil {
		t.Fatalf("Download: %v", err)
	}
	submission, err := sealAndSubmit(recorder)
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	if err := recorder.Barrier(buffer); err == nil {
		t.Fatal("recording accepted after Submit")
	}
	done, err := submission.Poll()
	if err != nil {
		t.Fatalf("pending Poll: %v", err)
	}
	if done {
		t.Fatal("Poll reported completion before the fence signaled")
	}
	if !reflect.DeepEqual(destination, []byte{9, 9, 9, 9}) {
		t.Fatalf("destination changed before completion: %v", destination)
	}
	if got := idleTransferCountForTest(device); got != 0 {
		t.Fatalf("idle transfers while pending = %d, want leases held", got)
	}
	signaled.Store(true)
	done, err = submission.Poll()
	if err != nil {
		t.Fatalf("completed Poll: %v", err)
	}
	if !done {
		t.Fatal("Poll did not report completion after the fence signaled")
	}
	if polledTimeouts != 1 {
		t.Fatalf("polled timeouts = %d, want 1", polledTimeouts)
	}
	// Upload and download staging share the fake mapped array, so completion
	// round-trips the uploaded bytes into the destination.
	if !reflect.DeepEqual(destination, []byte{1, 2, 3, 4}) {
		t.Fatalf("destination after completion = %v, want uploaded bytes", destination)
	}
	if recorder.state != recorderClosed {
		t.Fatalf("recorder state = %d, want submitted", recorder.state)
	}
	if destroyedFences != 0 {
		t.Fatalf("destroyed fences = %d, want 0 while the reusable fence is idle", destroyedFences)
	}
	if _, fences := idleCommandResourceCounts(device); fences != 1 {
		t.Fatalf("idle fences after completion = %d, want 1", fences)
	}
	if got := idleTransferCountForTest(device); got != 2 {
		t.Fatalf("idle transfers after completion = %d, want 2", got)
	}
	if done, err := submission.Poll(); !done || err != nil {
		t.Fatalf("repeated Poll = %v, %v, want true, nil", done, err)
	}
	if err := submission.Wait(); err != nil {
		t.Fatalf("Wait after completion: %v", err)
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("buffer Close: %v", err)
	}
	device.drainTransferPool(device.state)
}

func TestDeviceSubmitFusesBatchesInOneQueueSubmission(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	buffer, err := device.NewBuffer(16)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	mapped := []byte{1, 2, 3, 4}
	configureFakeTransferOps(device, mapped)
	device.state.ops.endCommandBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer) error { return nil }
	device.state.ops.createFence = func(*vk.DeviceFuncs, vk.Device, *vk.FenceCreateInfo) (vk.Fence, error) {
		return vk.Fence(41), nil
	}
	device.state.ops.destroyFence = func(*vk.DeviceFuncs, vk.Device, vk.Fence) {}
	submitCalls := 0
	var submittedCommands []vk.CommandBuffer
	device.state.ops.queueSubmit = func(_ *vk.DeviceFuncs, _ vk.Queue, submits []vk.SubmitInfo, _ vk.Fence) error {
		submitCalls++
		for _, submit := range submits {
			buffers := unsafe.Slice(submit.PCommandBuffers, submit.CommandBufferCount)
			submittedCommands = append(submittedCommands, buffers...)
		}
		return nil
	}
	device.state.ops.waitForFences = func(*vk.DeviceFuncs, vk.Device, []vk.Fence, bool, uint64) error { return nil }

	first := &Recorder{device: device, state: recorderRecording, command: vk.CommandBuffer(101)}
	second := &Recorder{device: device, state: recorderRecording, command: vk.CommandBuffer(102)}
	firstDestination := []byte{0, 0, 0, 0}
	secondDestination := []byte{0, 0, 0, 0}
	if err := first.Download(buffer, 0, firstDestination); err != nil {
		t.Fatalf("first Download: %v", err)
	}
	if err := second.Download(buffer, 0, secondDestination); err != nil {
		t.Fatalf("second Download: %v", err)
	}
	submission, err := device.Submit(sealForTest(t, first), sealForTest(t, second))
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	if first.state != recorderPending || second.state != recorderPending {
		t.Fatalf("recorder states = %d, %d, want pending", first.state, second.state)
	}
	if err := submission.Wait(); err != nil {
		t.Fatalf("Wait: %v", err)
	}
	if submitCalls != 1 {
		t.Fatalf("queue submissions = %d, want 1 fused call", submitCalls)
	}
	want := []vk.CommandBuffer{101, 102}
	if !reflect.DeepEqual(submittedCommands, want) {
		t.Fatalf("submitted command buffers = %v, want %v", submittedCommands, want)
	}
	if !reflect.DeepEqual(firstDestination, mapped) || !reflect.DeepEqual(secondDestination, mapped) {
		t.Fatalf("destinations = %v, %v, want mapped bytes", firstDestination, secondDestination)
	}
	if first.state != recorderClosed || second.state != recorderClosed {
		t.Fatalf("one-shot states after Wait = %d, %d, want released", first.state, second.state)
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("buffer Close: %v", err)
	}
	device.drainTransferPool(device.state)
}

func TestDeviceSubmitValidatesRecordings(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	device.state.ops.endCommandBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer) error { return nil }
	other, _, _ := fakeBufferDevice("")
	other.state.ops.endCommandBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer) error { return nil }
	recorder := &Recorder{device: device, state: recorderRecording}
	recording := sealForTest(t, recorder)
	foreign := sealForTest(t, &Recorder{device: other, state: recorderRecording})
	closed := &Recording{recorder: &Recorder{device: device, state: recorderClosed}}
	unsealed := &Recording{recorder: &Recorder{device: device, state: recorderRecording}}
	var nilRecording *Recording
	tests := []struct {
		name string
		call func() (*Submission, error)
	}{
		{name: "no recordings", call: func() (*Submission, error) { return device.Submit() }},
		{name: "nil recording", call: func() (*Submission, error) { return device.Submit(recording, nil) }},
		{name: "nil recording pointer", call: func() (*Submission, error) { return device.Submit(nilRecording) }},
		{name: "foreign recording", call: func() (*Submission, error) { return device.Submit(foreign) }},
		{name: "duplicate recording", call: func() (*Submission, error) { return device.Submit(recording, recording) }},
		{name: "closed recording", call: func() (*Submission, error) { return device.Submit(recording, closed) }},
		{name: "unsealed recording", call: func() (*Submission, error) { return device.Submit(unsealed) }},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if _, err := test.call(); err == nil {
				t.Fatal("invalid submit succeeded")
			}
		})
	}
	if recorder.state != recorderSealed {
		t.Fatalf("recording state after rejected submits = %d, want sealed", recorder.state)
	}
}

func TestRecorderSealEndFailureReleasesOnlyThatRecorder(t *testing.T) {
	endErr := errors.New("injected end failure")
	device, _, _ := fakeBufferDevice("")
	buffer, err := device.NewBuffer(16)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	mapped := make([]byte, 16)
	configureFakeTransferOps(device, mapped)
	endedCommands := 0
	device.state.ops.endCommandBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer) error {
		endedCommands++
		if endedCommands == 2 {
			return endErr
		}
		return nil
	}
	createdFences := 0
	device.state.ops.createFence = func(*vk.DeviceFuncs, vk.Device, *vk.FenceCreateInfo) (vk.Fence, error) {
		createdFences++
		return vk.Fence(51), nil
	}

	first := &Recorder{device: device, state: recorderRecording}
	second := &Recorder{device: device, state: recorderRecording}
	if err := first.Upload(buffer, 0, []byte{1}); err != nil {
		t.Fatalf("first Upload: %v", err)
	}
	if err := second.Upload(buffer, 1, []byte{2}); err != nil {
		t.Fatalf("second Upload: %v", err)
	}
	firstRecording := sealForTest(t, first)
	if _, err := second.Seal(); !errors.Is(err, endErr) {
		t.Fatalf("Seal error = %v, want end failure", err)
	}
	if first.state != recorderSealed || second.state != recorderClosed {
		t.Fatalf("recorder states = %d, %d, want sealed and released", first.state, second.state)
	}
	if createdFences != 0 {
		t.Fatalf("created fences = %d, want 0", createdFences)
	}
	if got := idleTransferCountForTest(device); got != 1 {
		t.Fatalf("idle transfers after end failure = %d, want the failed recorder's 1", got)
	}
	if err := firstRecording.Close(); err != nil {
		t.Fatalf("Recording.Close: %v", err)
	}
	if got := idleTransferCountForTest(device); got != 2 {
		t.Fatalf("idle transfers after Recording.Close = %d, want 2", got)
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("buffer Close: %v", err)
	}
	device.drainTransferPool(device.state)
}

func TestDeviceSubmitQueueFailureKeepsRecordingsSealed(t *testing.T) {
	submitErr := errors.New("injected fused submit failure")
	device, _, _ := fakeBufferDevice("")
	buffer, err := device.NewBuffer(16)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	mapped := make([]byte, 16)
	configureFakeTransferOps(device, mapped)
	device.state.ops.endCommandBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer) error { return nil }
	device.state.ops.createFence = func(*vk.DeviceFuncs, vk.Device, *vk.FenceCreateInfo) (vk.Fence, error) {
		return vk.Fence(52), nil
	}
	destroyedFences := 0
	device.state.ops.destroyFence = func(*vk.DeviceFuncs, vk.Device, vk.Fence) { destroyedFences++ }
	device.state.ops.queueSubmit = func(*vk.DeviceFuncs, vk.Queue, []vk.SubmitInfo, vk.Fence) error {
		return submitErr
	}

	first := &Recorder{device: device, state: recorderRecording}
	second := &Recorder{device: device, state: recorderRecording}
	if err := first.Upload(buffer, 0, []byte{1}); err != nil {
		t.Fatalf("first Upload: %v", err)
	}
	if err := second.Upload(buffer, 1, []byte{2}); err != nil {
		t.Fatalf("second Upload: %v", err)
	}
	firstRecording, secondRecording := sealForTest(t, first), sealForTest(t, second)
	if _, err := device.Submit(firstRecording, secondRecording); !errors.Is(err, submitErr) {
		t.Fatalf("Submit error = %v, want submit failure", err)
	}
	if first.state != recorderSealed || second.state != recorderSealed {
		t.Fatalf("recording states = %d, %d, want sealed", first.state, second.state)
	}
	if destroyedFences != 1 {
		t.Fatalf("destroyed fences = %d, want 1", destroyedFences)
	}
	if got := idleTransferCountForTest(device); got != 0 {
		t.Fatalf("idle transfers after submit failure = %d, want 0 held by the recordings", got)
	}
	if err := firstRecording.Close(); err != nil {
		t.Fatalf("first Recording.Close: %v", err)
	}
	if err := secondRecording.Close(); err != nil {
		t.Fatalf("second Recording.Close: %v", err)
	}
	if got := idleTransferCountForTest(device); got != 2 {
		t.Fatalf("idle transfers after Recording.Close = %d, want 2", got)
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("buffer Close: %v", err)
	}
	device.drainTransferPool(device.state)
}

func TestSubmitPipelinesTwoBatchesBeforeWaiting(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	firstBuffer := &Buffer{device: device}
	secondBuffer := &Buffer{device: device}
	var nextFence atomic.Uint64
	submitted := make(chan vk.Fence, 2)
	firstDone := make(chan struct{})
	secondDone := make(chan struct{})
	releaseFirst := closeChannelOnce(firstDone)
	releaseSecond := closeChannelOnce(secondDone)
	t.Cleanup(releaseFirst)
	t.Cleanup(releaseSecond)
	device.state.ops.endCommandBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer) error { return nil }
	device.state.ops.createFence = func(*vk.DeviceFuncs, vk.Device, *vk.FenceCreateInfo) (vk.Fence, error) {
		return vk.Fence(nextFence.Add(1)), nil
	}
	device.state.ops.destroyFence = func(*vk.DeviceFuncs, vk.Device, vk.Fence) {}
	device.state.ops.queueSubmit = func(_ *vk.DeviceFuncs, _ vk.Queue, _ []vk.SubmitInfo, fence vk.Fence) error {
		submitted <- fence
		return nil
	}
	device.state.ops.waitForFences = func(_ *vk.DeviceFuncs, _ vk.Device, fences []vk.Fence, _ bool, _ uint64) error {
		if fences[0] == 1 {
			<-firstDone
		} else {
			<-secondDone
		}
		return nil
	}

	first := &Recorder{
		device: device, state: recorderRecording,
		resources: submissionResources{{buffer: firstBuffer, access: submissionWrite}},
	}
	second := &Recorder{
		device: device, state: recorderRecording,
		resources: submissionResources{{buffer: secondBuffer, access: submissionWrite}},
	}
	firstSubmission, err := sealAndSubmit(first)
	if err != nil {
		t.Fatalf("first Submit: %v", err)
	}
	secondSubmission, err := sealAndSubmit(second)
	if err != nil {
		t.Fatalf("second Submit: %v", err)
	}
	if fence := receiveFence(t, submitted, "first pipelined submission"); fence != 1 {
		t.Fatalf("first submitted fence = %d, want 1", fence)
	}
	if fence := receiveFence(t, submitted, "second pipelined submission"); fence != 2 {
		t.Fatalf("second submitted fence = %d, want 2", fence)
	}

	releaseSecond()
	if err := secondSubmission.Wait(); err != nil {
		t.Fatalf("second Wait: %v", err)
	}
	releaseFirst()
	if err := firstSubmission.Wait(); err != nil {
		t.Fatalf("first Wait: %v", err)
	}
	if first.state != recorderClosed || second.state != recorderClosed {
		t.Fatalf("recorder states = %d, %d, want submitted", first.state, second.state)
	}
	device.submissionMu.Lock()
	active := len(device.activeSubmissions)
	device.submissionMu.Unlock()
	if active != 0 {
		t.Fatalf("active reservations after out-of-order waits = %d, want 0", active)
	}
}

func TestSubmissionWaitFailureLatchesResultAndRefusesLaterSubmits(t *testing.T) {
	waitErr := errors.New("injected async wait failure")
	device, _, _ := fakeBufferDevice("")
	buffer := &Buffer{device: device}
	device.state.ops.endCommandBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer) error { return nil }
	device.state.ops.createFence = func(*vk.DeviceFuncs, vk.Device, *vk.FenceCreateInfo) (vk.Fence, error) {
		return vk.Fence(61), nil
	}
	destroyedFences := 0
	device.state.ops.destroyFence = func(*vk.DeviceFuncs, vk.Device, vk.Fence) { destroyedFences++ }
	device.state.ops.queueSubmit = func(*vk.DeviceFuncs, vk.Queue, []vk.SubmitInfo, vk.Fence) error { return nil }
	fenceWaits := 0
	device.state.ops.waitForFences = func(*vk.DeviceFuncs, vk.Device, []vk.Fence, bool, uint64) error {
		fenceWaits++
		return waitErr
	}
	device.state.deviceFns = &vk.DeviceFuncs{}
	device.state.hooks.deviceWaitIdle = func(*vk.DeviceFuncs, vk.Device) error { return nil }
	device.state.hooks.destroyDevice = func(*vk.DeviceFuncs, vk.Device) {}

	recorder := &Recorder{
		device: device, state: recorderRecording,
		resources: submissionResources{{buffer: buffer, access: submissionWrite}},
	}
	submission, err := sealAndSubmit(recorder)
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	if err := submission.Wait(); !errors.Is(err, waitErr) {
		t.Fatalf("Wait error = %v, want wait failure", err)
	}
	if err := submission.Wait(); !errors.Is(err, waitErr) {
		t.Fatalf("repeated Wait error = %v, want latched wait failure", err)
	}
	if done, err := submission.Poll(); !done || !errors.Is(err, waitErr) {
		t.Fatalf("Poll after failure = %v, %v, want true and latched failure", done, err)
	}
	if fenceWaits != 1 {
		t.Fatalf("fence waits = %d, want 1 latched attempt", fenceWaits)
	}
	if err := device.Err(); !errors.Is(err, ErrDeviceUnavailable) {
		t.Fatalf("Device.Err = %v, want ErrDeviceUnavailable", err)
	}
	if destroyedFences != 0 {
		t.Fatalf("destroyed fences before later submit = %d, want 0", destroyedFences)
	}
	later := &Recorder{device: device, state: recorderRecording}
	if _, err := sealAndSubmit(later); !errors.Is(err, ErrDeviceUnavailable) {
		t.Fatalf("later Submit error = %v, want ErrDeviceUnavailable", err)
	}
	if err := device.Close(); err != nil {
		t.Fatalf("Device.Close: %v", err)
	}
	// The refused later submit destroyed its own fence before reservation
	// failed; device close destroyed the retained unknown-completion fence.
	if destroyedFences != 2 {
		t.Fatalf("destroyed fences after close = %d, want 2", destroyedFences)
	}
	device.submissionMu.Lock()
	active := len(device.activeSubmissions)
	device.submissionMu.Unlock()
	if active != 0 {
		t.Fatalf("active reservations after Device.Close = %d, want 0", active)
	}
}

func TestDeviceCloseResolvesUnobservedSubmission(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	buffer, err := device.NewBuffer(16)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	mapped := make([]byte, 16)
	configureFakeTransferOps(device, mapped)
	device.state.ops.endCommandBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer) error { return nil }
	device.state.ops.createFence = func(*vk.DeviceFuncs, vk.Device, *vk.FenceCreateInfo) (vk.Fence, error) {
		return vk.Fence(71), nil
	}
	destroyedFences := 0
	device.state.ops.destroyFence = func(*vk.DeviceFuncs, vk.Device, vk.Fence) { destroyedFences++ }
	device.state.ops.queueSubmit = func(*vk.DeviceFuncs, vk.Queue, []vk.SubmitInfo, vk.Fence) error { return nil }
	device.state.deviceFns = &vk.DeviceFuncs{}
	device.state.hooks.deviceWaitIdle = func(*vk.DeviceFuncs, vk.Device) error { return nil }
	device.state.hooks.destroyDevice = func(*vk.DeviceFuncs, vk.Device) {}

	recorder := &Recorder{device: device, state: recorderRecording}
	if err := recorder.Upload(buffer, 0, []byte{1, 2, 3}); err != nil {
		t.Fatalf("Upload: %v", err)
	}
	submission, err := sealAndSubmit(recorder)
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	if err := device.Close(); err != nil {
		t.Fatalf("Device.Close: %v", err)
	}
	if destroyedFences != 1 {
		t.Fatalf("destroyed fences after close = %d, want 1", destroyedFences)
	}
	if err := submission.Wait(); err == nil {
		t.Fatal("Wait succeeded after device close resolved the submission")
	}
	if done, err := submission.Poll(); !done || err == nil {
		t.Fatalf("Poll after close = %v, %v, want true and an error", done, err)
	}
}

func TestDeviceSubmitFusedAsyncDirectVulkan(t *testing.T) {
	device, err := Open()
	if err != nil {
		t.Skipf("direct Vulkan device unavailable: %v", err)
	}
	t.Cleanup(func() {
		if err := device.Close(); err != nil {
			t.Errorf("Device.Close: %v", err)
		}
	})
	firstBuffer, err := device.NewBuffer(1024)
	if err != nil {
		t.Fatalf("new first buffer: %v", err)
	}
	t.Cleanup(func() { _ = firstBuffer.Close() })
	secondBuffer, err := device.NewBuffer(1024)
	if err != nil {
		t.Fatalf("new second buffer: %v", err)
	}
	t.Cleanup(func() { _ = secondBuffer.Close() })
	firstInput := make([]byte, 1024)
	secondInput := make([]byte, 1024)
	for index := range firstInput {
		firstInput[index] = byte(index*3 + 1)
		secondInput[index] = byte(index*7 + 2)
	}
	first, err := device.NewRecorder()
	if err != nil {
		t.Fatalf("new first recorder: %v", err)
	}
	t.Cleanup(func() { _ = first.Close() })
	second, err := device.NewRecorder()
	if err != nil {
		t.Fatalf("new second recorder: %v", err)
	}
	t.Cleanup(func() { _ = second.Close() })
	firstOutput := make([]byte, 1024)
	secondOutput := make([]byte, 1024)
	if err := first.Upload(firstBuffer, 0, firstInput); err != nil {
		t.Fatalf("first Upload: %v", err)
	}
	if err := first.Download(firstBuffer, 0, firstOutput); err != nil {
		t.Fatalf("first Download: %v", err)
	}
	if err := second.Upload(secondBuffer, 0, secondInput); err != nil {
		t.Fatalf("second Upload: %v", err)
	}
	if err := second.Download(secondBuffer, 0, secondOutput); err != nil {
		t.Fatalf("second Download: %v", err)
	}

	submission, err := device.Submit(sealForTest(t, first), sealForTest(t, second))
	if err != nil {
		t.Fatalf("fused Submit: %v", err)
	}
	deadline := time.Now().Add(10 * submissionTestTimeout)
	for {
		done, err := submission.Poll()
		if err != nil {
			t.Fatalf("Poll: %v", err)
		}
		if done {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("fused submission did not complete before the poll deadline")
		}
		runtime.Gosched()
	}
	if err := submission.Wait(); err != nil {
		t.Fatalf("Wait after Poll completion: %v", err)
	}
	if !reflect.DeepEqual(firstOutput, firstInput) {
		t.Fatal("first fused batch round trip differs")
	}
	if !reflect.DeepEqual(secondOutput, secondInput) {
		t.Fatal("second fused batch round trip differs")
	}
}

func TestSubmissionOverlapsRecordingDirectVulkan(t *testing.T) {
	device, err := Open()
	if err != nil {
		t.Skipf("direct Vulkan device unavailable: %v", err)
	}
	t.Cleanup(func() {
		if err := device.Close(); err != nil {
			t.Errorf("Device.Close: %v", err)
		}
	})
	firstBuffer, err := device.NewBuffer(512)
	if err != nil {
		t.Fatalf("new first buffer: %v", err)
	}
	t.Cleanup(func() { _ = firstBuffer.Close() })
	secondBuffer, err := device.NewBuffer(512)
	if err != nil {
		t.Fatalf("new second buffer: %v", err)
	}
	t.Cleanup(func() { _ = secondBuffer.Close() })
	firstInput := make([]byte, 512)
	secondInput := make([]byte, 512)
	for index := range firstInput {
		firstInput[index] = byte(index*5 + 3)
		secondInput[index] = byte(index*11 + 4)
	}
	first, err := device.NewRecorder()
	if err != nil {
		t.Fatalf("new first recorder: %v", err)
	}
	t.Cleanup(func() { _ = first.Close() })
	firstOutput := make([]byte, 512)
	if err := first.Upload(firstBuffer, 0, firstInput); err != nil {
		t.Fatalf("first Upload: %v", err)
	}
	if err := first.Download(firstBuffer, 0, firstOutput); err != nil {
		t.Fatalf("first Download: %v", err)
	}
	firstSubmission, err := sealAndSubmit(first)
	if err != nil {
		t.Fatalf("first Submit: %v", err)
	}

	// Record and submit the next batch while the first is in flight.
	second, err := device.NewRecorder()
	if err != nil {
		t.Fatalf("new second recorder: %v", err)
	}
	t.Cleanup(func() { _ = second.Close() })
	secondOutput := make([]byte, 512)
	if err := second.Upload(secondBuffer, 0, secondInput); err != nil {
		t.Fatalf("second Upload: %v", err)
	}
	if err := second.Download(secondBuffer, 0, secondOutput); err != nil {
		t.Fatalf("second Download: %v", err)
	}
	secondSubmission, err := sealAndSubmit(second)
	if err != nil {
		t.Fatalf("second Submit: %v", err)
	}

	if err := secondSubmission.Wait(); err != nil {
		t.Fatalf("second Wait: %v", err)
	}
	if err := firstSubmission.Wait(); err != nil {
		t.Fatalf("first Wait: %v", err)
	}
	if !reflect.DeepEqual(firstOutput, firstInput) {
		t.Fatal("first overlapped batch round trip differs")
	}
	if !reflect.DeepEqual(secondOutput, secondInput) {
		t.Fatal("second overlapped batch round trip differs")
	}
}

func runCompatibleRecorderSubmissions(
	t *testing.T,
	device *Device,
	firstResources, secondResources submissionResources,
) {
	t.Helper()
	var nextFence atomic.Uint64
	created := make(chan vk.Fence, 2)
	submitted := make(chan vk.Fence, 2)
	waiting := make(chan vk.Fence, 2)
	firstSubmit := make(chan struct{})
	firstWait := make(chan struct{})
	secondWait := make(chan struct{})
	releaseSubmit := closeChannelOnce(firstSubmit)
	releaseFirstWait := closeChannelOnce(firstWait)
	releaseSecondWait := closeChannelOnce(secondWait)
	t.Cleanup(releaseSubmit)
	t.Cleanup(releaseFirstWait)
	t.Cleanup(releaseSecondWait)
	var submitsInCall atomic.Int32
	var overlappingSubmitCalls atomic.Bool
	device.state.ops.endCommandBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer) error { return nil }
	device.state.ops.createFence = func(*vk.DeviceFuncs, vk.Device, *vk.FenceCreateInfo) (vk.Fence, error) {
		fence := vk.Fence(nextFence.Add(1))
		created <- fence
		return fence, nil
	}
	device.state.ops.destroyFence = func(*vk.DeviceFuncs, vk.Device, vk.Fence) {}
	device.state.ops.queueSubmit = func(_ *vk.DeviceFuncs, _ vk.Queue, _ []vk.SubmitInfo, fence vk.Fence) error {
		if submitsInCall.Add(1) != 1 {
			overlappingSubmitCalls.Store(true)
		}
		submitted <- fence
		if fence == 1 {
			<-firstSubmit
		}
		submitsInCall.Add(-1)
		return nil
	}
	device.state.ops.waitForFences = func(_ *vk.DeviceFuncs, _ vk.Device, fences []vk.Fence, _ bool, _ uint64) error {
		fence := fences[0]
		waiting <- fence
		if fence == 1 {
			<-firstWait
		} else {
			<-secondWait
		}
		return nil
	}

	first := &Recorder{device: device, state: recorderRecording, resources: firstResources}
	second := &Recorder{device: device, state: recorderRecording, resources: secondResources}
	results := make(chan error, 2)
	go func() { results <- submitAndWait(first) }()
	if fence := receiveFence(t, created, "first fence creation"); fence != 1 {
		t.Fatalf("first created fence = %d, want 1", fence)
	}
	if fence := receiveFence(t, submitted, "first queue submission"); fence != 1 {
		t.Fatalf("first submitted fence = %d, want 1", fence)
	}

	go func() { results <- submitAndWait(second) }()
	if fence := receiveFence(t, created, "second fence creation"); fence != 2 {
		t.Fatalf("second created fence = %d, want 2", fence)
	}
	waitForActiveSubmissions(t, device, 2)
	releaseSubmit()
	if fence := receiveFence(t, submitted, "second queue submission"); fence != 2 {
		t.Fatalf("second submitted fence = %d, want 2", fence)
	}
	waited := map[vk.Fence]bool{
		receiveFence(t, waiting, "first concurrent wait"):  true,
		receiveFence(t, waiting, "second concurrent wait"): true,
	}
	if !waited[1] || !waited[2] {
		t.Fatalf("waited fences = %v, want 1 and 2", waited)
	}
	if overlappingSubmitCalls.Load() {
		t.Fatal("vkQueueSubmit calls overlapped")
	}
	releaseFirstWait()
	releaseSecondWait()
	for index := 0; index < 2; index++ {
		if err := receiveError(t, results, "compatible recorder result"); err != nil {
			t.Fatalf("submit and wait: %v", err)
		}
	}
}

func configureRecorderSubmissionOps(
	device *Device,
	nextFence *atomic.Uint64,
	submitted, waiting chan<- vk.Fence,
	wait func(vk.Fence),
) {
	device.state.ops.endCommandBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer) error { return nil }
	device.state.ops.createFence = func(*vk.DeviceFuncs, vk.Device, *vk.FenceCreateInfo) (vk.Fence, error) {
		return vk.Fence(nextFence.Add(1)), nil
	}
	device.state.ops.destroyFence = func(*vk.DeviceFuncs, vk.Device, vk.Fence) {}
	device.state.ops.queueSubmit = func(_ *vk.DeviceFuncs, _ vk.Queue, _ []vk.SubmitInfo, fence vk.Fence) error {
		submitted <- fence
		return nil
	}
	device.state.ops.waitForFences = func(_ *vk.DeviceFuncs, _ vk.Device, fences []vk.Fence, _ bool, _ uint64) error {
		fence := fences[0]
		waiting <- fence
		wait(fence)
		return nil
	}
}

func waitForPendingSubmissions(t *testing.T, device *Device, want int) {
	t.Helper()
	deadline := time.Now().Add(submissionTestTimeout)
	for {
		device.submissionMu.Lock()
		got := len(device.pendingSubmissions)
		device.submissionMu.Unlock()
		if got == want {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("pending submissions = %d, want %d", got, want)
		}
		runtime.Gosched()
	}
}

func waitForActiveSubmissions(t *testing.T, device *Device, want int) {
	t.Helper()
	deadline := time.Now().Add(submissionTestTimeout)
	for {
		device.submissionMu.Lock()
		got := len(device.activeSubmissions)
		device.submissionMu.Unlock()
		if got == want {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("active submissions = %d, want %d", got, want)
		}
		runtime.Gosched()
	}
}

func waitForDeviceClosing(t *testing.T, device *Device) {
	t.Helper()
	deadline := time.Now().Add(submissionTestTimeout)
	for {
		device.mu.Lock()
		closing := device.closing
		device.mu.Unlock()
		if closing {
			return
		}
		if time.Now().After(deadline) {
			t.Fatal("Device.Close did not enter closing state")
		}
		runtime.Gosched()
	}
}

func receiveReservationResult(
	t *testing.T,
	results <-chan submissionReservationResult,
	name string,
) submissionReservationResult {
	t.Helper()
	select {
	case result := <-results:
		return result
	case <-time.After(submissionTestTimeout):
		t.Fatalf("timed out waiting for %s", name)
		return submissionReservationResult{}
	}
}

func receiveFence(t *testing.T, fences <-chan vk.Fence, name string) vk.Fence {
	t.Helper()
	select {
	case fence := <-fences:
		return fence
	case <-time.After(submissionTestTimeout):
		t.Fatalf("timed out waiting for %s", name)
		return 0
	}
}

func receiveError(t *testing.T, results <-chan error, name string) error {
	t.Helper()
	select {
	case err := <-results:
		return err
	case <-time.After(submissionTestTimeout):
		t.Fatalf("timed out waiting for %s", name)
		return nil
	}
}

func closeChannelOnce(channel chan struct{}) func() {
	var once sync.Once
	return func() {
		once.Do(func() { close(channel) })
	}
}

func TestQueueSubmitDeviceLossRetainsRecordingsUntilDeviceClose(t *testing.T) {
	fixture := newRecordingFixture(8)
	device := fixture.device
	buffer, err := device.NewBuffer(8)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	recorder, err := device.NewReusableRecorder()
	if err != nil {
		t.Fatalf("NewReusableRecorder: %v", err)
	}
	slot, err := recorder.UploadSlot(buffer, 0, 8)
	if err != nil {
		t.Fatalf("UploadSlot: %v", err)
	}
	if err := recorder.Download(buffer, 0, make([]byte, 8)); err != nil {
		t.Fatalf("Download: %v", err)
	}
	recording := sealForTest(t, recorder)
	if err := slot.Write(make([]byte, 8)); err != nil {
		t.Fatalf("Write: %v", err)
	}

	fixture.submitErr = &vk.Error{Op: "vkQueueSubmit", Result: vk.ErrorDeviceLost}
	if _, err := recording.Submit(); !errors.Is(err, ErrDeviceLost) {
		t.Fatalf("Submit error = %v, want ErrDeviceLost", err)
	}
	fixture.submitErr = nil
	if recorder.state != recorderUnknown {
		t.Fatalf("recording state = %d, want unknown: device loss counts as submitted", recorder.state)
	}
	if err := device.Err(); !errors.Is(err, ErrDeviceUnavailable) || !errors.Is(err, ErrDeviceLost) {
		t.Fatalf("Device.Err = %v, want ErrDeviceUnavailable wrapping ErrDeviceLost", err)
	}
	if _, err := recording.Submit(); !errors.Is(err, ErrDeviceUnavailable) {
		t.Fatalf("resubmit error = %v, want ErrDeviceUnavailable", err)
	}
	if err := slot.Write(make([]byte, 8)); !errors.Is(err, ErrDeviceUnavailable) {
		t.Fatalf("slot Write error = %v, want ErrDeviceUnavailable", err)
	}
	if err := recording.Close(); !errors.Is(err, ErrDeviceUnavailable) {
		t.Fatalf("Recording.Close error = %v, want ErrDeviceUnavailable", err)
	}
	if err := buffer.Close(); err == nil {
		t.Fatal("buffer closed while a lost submission may still use it")
	}
	if fixture.counts.fenceDestroys != 0 || fixture.counts.poolDestroys != 0 {
		t.Fatalf("lost submission released fences=%d pools=%d before device close",
			fixture.counts.fenceDestroys, fixture.counts.poolDestroys)
	}
	if err := device.Close(); err != nil {
		t.Fatalf("Device.Close: %v", err)
	}
	fixture.requireNoNativeLeaks(t)
}

func TestQueueSubmitOutOfMemoryKeepsRecordingsSubmittable(t *testing.T) {
	fixture := newRecordingFixture(8)
	device := fixture.device
	recorder, err := device.NewReusableRecorder()
	if err != nil {
		t.Fatalf("NewReusableRecorder: %v", err)
	}
	recording := sealForTest(t, recorder)
	fixture.submitErr = &vk.Error{Op: "vkQueueSubmit", Result: vk.ErrorOutOfDeviceMemory}
	if _, err := recording.Submit(); !errors.Is(err, ErrOutOfDeviceMemory) {
		t.Fatalf("Submit error = %v, want ErrOutOfDeviceMemory", err)
	}
	fixture.submitErr = nil
	if recorder.state != recorderSealed || device.Err() != nil {
		t.Fatalf("after out of memory: state %d, Device.Err %v, want sealed and available",
			recorder.state, device.Err())
	}
	submission, err := recording.Submit()
	if err != nil {
		t.Fatalf("retry Submit: %v", err)
	}
	if err := submission.Wait(); err != nil {
		t.Fatalf("Wait: %v", err)
	}
	if err := recording.Close(); err != nil {
		t.Fatalf("Recording.Close: %v", err)
	}
}

func TestBufferUploadNeverRewritesStagingOfAnUnknownSubmission(t *testing.T) {
	lost := &vk.Error{Op: "vkQueueSubmit", Result: vk.ErrorDeviceLost}
	waitErr := errors.New("injected upload wait failure")
	tests := []struct {
		name      string
		submitErr error
		waitErr   error
		want      error
	}{
		{name: "lost submit", submitErr: lost, want: ErrDeviceLost},
		{name: "failed wait", waitErr: waitErr, want: waitErr},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			device, _, _ := fakeBufferDevice("")
			maps := 0
			mapMemory := device.state.ops.mapMemory
			device.state.ops.mapMemory = func(
				functions *vk.DeviceFuncs, handle vk.Device, memory vk.DeviceMemory, offset, size uint64,
			) (unsafe.Pointer, error) {
				maps++
				return mapMemory(functions, handle, memory, offset, size)
			}
			device.state.ops.bufferBarriers = func(
				*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineStageFlags, vk.PipelineStageFlags, []vk.BufferMemoryBarrier,
			) {
			}
			device.state.ops.copyBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, vk.Buffer, []vk.BufferCopy) {}
			device.state.ops.queueSubmit = func(*vk.DeviceFuncs, vk.Queue, []vk.SubmitInfo, vk.Fence) error {
				return test.submitErr
			}
			device.state.ops.waitForFences = func(*vk.DeviceFuncs, vk.Device, []vk.Fence, bool, uint64) error {
				return test.waitErr
			}
			device.state.deviceFns = &vk.DeviceFuncs{}
			device.state.hooks.deviceWaitIdle = func(*vk.DeviceFuncs, vk.Device) error { return nil }
			device.state.hooks.destroyDevice = func(*vk.DeviceFuncs, vk.Device) {}
			buffer, err := device.NewBuffer(16)
			if err != nil {
				t.Fatalf("NewBuffer: %v", err)
			}
			if err := buffer.UploadAt(0, []byte{1, 2, 3, 4}); !errors.Is(err, test.want) {
				t.Fatalf("first UploadAt error = %v, want %v", err, test.want)
			}
			mapped := maps
			if err := buffer.UploadAt(0, []byte{5, 6, 7, 8}); !errors.Is(err, ErrDeviceUnavailable) {
				t.Fatalf("retry UploadAt error = %v, want ErrDeviceUnavailable", err)
			}
			if maps != mapped {
				t.Fatalf("retry mapped the staging %d more times, want none", maps-mapped)
			}
			if err := buffer.Close(); err == nil {
				t.Fatal("buffer closed while its unknown submission may still use it")
			}
			if err := device.Close(); err != nil {
				t.Fatalf("Device.Close: %v", err)
			}
		})
	}
}

func TestDispatchAndWaitDeviceLossRetainsBindings(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	device.state.ops.bufferBarriers = func(
		*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineStageFlags, vk.PipelineStageFlags, []vk.BufferMemoryBarrier,
	) {
	}
	device.state.ops.queueSubmit = func(*vk.DeviceFuncs, vk.Queue, []vk.SubmitInfo, vk.Fence) error {
		return &vk.Error{Op: "vkQueueSubmit", Result: vk.ErrorDeviceLost}
	}
	destroyedPools := 0
	device.state.ops.destroyCommandPool = func(*vk.DeviceFuncs, vk.Device, vk.CommandPool) { destroyedPools++ }
	device.state.deviceFns = &vk.DeviceFuncs{}
	device.state.hooks.deviceWaitIdle = func(*vk.DeviceFuncs, vk.Device) error { return nil }
	device.state.hooks.destroyDevice = func(*vk.DeviceFuncs, vk.Device) {}
	var cleanup []string
	operations := fakeKernelOperations("", &cleanup)
	operations.bindPipeline = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineBindPoint, vk.Pipeline) {}
	operations.bindDescriptorSets = func(
		*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineBindPoint, vk.PipelineLayout, uint32, []vk.DescriptorSet,
	) {
	}
	operations.dispatch = func(*vk.DeviceFuncs, vk.CommandBuffer, uint32, uint32, uint32) {}
	device.state.kernelOps = operations
	buffer, err := device.NewBuffer(16)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	kernel := &Kernel{device: device, descriptorLayout: 2, layouts: map[uint32]BufferAccess{0: BufferReadWrite}}
	bindings, err := kernel.NewBindings(BindBuffer(0, buffer))
	if err != nil {
		t.Fatalf("NewBindings: %v", err)
	}
	if err := device.DispatchAndWait(kernel, bindings, Workgroups{X: 1, Y: 1, Z: 1}); !errors.Is(err, ErrDeviceLost) {
		t.Fatalf("DispatchAndWait error = %v, want ErrDeviceLost", err)
	}
	if err := device.Err(); !errors.Is(err, ErrDeviceUnavailable) {
		t.Fatalf("Device.Err = %v, want ErrDeviceUnavailable", err)
	}
	if err := bindings.Close(); err == nil {
		t.Fatal("binding set closed while a lost dispatch may still use it")
	}
	if destroyedPools != 0 {
		t.Fatalf("lost dispatch destroyed %d command pools before device close", destroyedPools)
	}
	if err := device.Close(); err != nil {
		t.Fatalf("Device.Close: %v", err)
	}
	if destroyedPools != 1 {
		t.Fatalf("destroyed command pools after device close = %d, want 1", destroyedPools)
	}
}

func TestDeviceCloseRejectsSubmitWaitingForAConflict(t *testing.T) {
	fixture := newRecordingFixture(8)
	device := fixture.device
	buffer, err := device.NewBuffer(8)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	newWriter := func() *Recording {
		t.Helper()
		recorder, err := device.NewReusableRecorder()
		if err != nil {
			t.Fatalf("NewReusableRecorder: %v", err)
		}
		slot, err := recorder.UploadSlot(buffer, 0, 8)
		if err != nil {
			t.Fatalf("UploadSlot: %v", err)
		}
		recording := sealForTest(t, recorder)
		if err := slot.Write(make([]byte, 8)); err != nil {
			t.Fatalf("Write: %v", err)
		}
		return recording
	}
	first, second := newWriter(), newWriter()
	// The first submission stays in flight: nobody ever calls Wait or Poll.
	if _, err := first.Submit(); err != nil {
		t.Fatalf("first Submit: %v", err)
	}
	submitted := make(chan error, 1)
	go func() {
		_, err := second.Submit()
		submitted <- err
	}()
	waitForPendingSubmissions(t, device, 1)

	closed := make(chan error, 1)
	go func() { closed <- device.Close() }()
	if err := receiveError(t, submitted, "the conflicting submit"); err == nil {
		t.Fatal("conflicting submit succeeded while the device closed")
	}
	if err := receiveError(t, closed, "Device.Close"); err != nil {
		t.Fatalf("Device.Close: %v", err)
	}
	fixture.requireNoNativeLeaks(t)
}

// newSlotRecording records one upload slot into buffer, so the recording
// writes buffer, and returns it sealed with the slot written.
func newSlotRecording(t *testing.T, device *Device, buffer *Buffer) (*Recording, *Recorder, *UploadSlot) {
	t.Helper()
	recorder, err := device.NewReusableRecorder()
	if err != nil {
		t.Fatalf("NewReusableRecorder: %v", err)
	}
	slot, err := recorder.UploadSlot(buffer, 0, buffer.Size())
	if err != nil {
		t.Fatalf("UploadSlot: %v", err)
	}
	recording := sealForTest(t, recorder)
	if err := slot.Write(make([]byte, buffer.Size())); err != nil {
		t.Fatalf("Write: %v", err)
	}
	return recording, recorder, slot
}

// submitAsync submits recordings on another goroutine.
func submitAsync(device *Device, recordings ...*Recording) (<-chan *Submission, <-chan error) {
	submissions := make(chan *Submission, 1)
	errs := make(chan error, 1)
	go func() {
		submission, err := device.Submit(recordings...)
		submissions <- submission
		errs <- err
	}()
	return submissions, errs
}

func TestConcurrentSubmitsOfOneRecordingNeverWaitForTheWinner(t *testing.T) {
	for attempt := range 50 {
		fixture := newRecordingFixture(8)
		device := fixture.device
		buffer, err := device.NewBuffer(8)
		if err != nil {
			t.Fatalf("NewBuffer: %v", err)
		}
		recording, _, _ := newSlotRecording(t, device, buffer)
		// Both callers are joined before anyone observes the winner: the loser
		// must not wait for a completion that only Wait or Poll would release.
		firstSubmission, firstErr := submitAsync(device, recording)
		secondSubmission, secondErr := submitAsync(device, recording)
		results := []struct {
			submission *Submission
			err        error
		}{}
		for _, pair := range []struct {
			submissions <-chan *Submission
			errs        <-chan error
		}{{firstSubmission, firstErr}, {secondSubmission, secondErr}} {
			select {
			case submission := <-pair.submissions:
				results = append(results, struct {
					submission *Submission
					err        error
				}{submission, <-pair.errs})
			case <-time.After(submissionTestTimeout):
				t.Fatalf("attempt %d: a concurrent submit did not return before Wait", attempt)
			}
		}
		var winners []*Submission
		for _, result := range results {
			if result.err == nil {
				winners = append(winners, result.submission)
			}
		}
		if len(winners) != 1 {
			t.Fatalf("attempt %d: %d of 2 concurrent submits succeeded, want exactly 1 (errors %v, %v)",
				attempt, len(winners), results[0].err, results[1].err)
		}
		if err := winners[0].Wait(); err != nil {
			t.Fatalf("attempt %d: Wait: %v", attempt, err)
		}
		if err := recording.Close(); err != nil {
			t.Fatalf("attempt %d: Recording.Close: %v", attempt, err)
		}
		if err := device.Close(); err != nil {
			t.Fatalf("attempt %d: Device.Close: %v", attempt, err)
		}
		fixture.requireNoNativeLeaks(t)
	}
}

func TestClaimedRecordingRefusesCompetingSubmitAndSlotWrite(t *testing.T) {
	fixture := newRecordingFixture(8)
	device := fixture.device
	buffer, err := device.NewBuffer(8)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	blocker, _, _ := newSlotRecording(t, device, buffer)
	target, targetRecorder, slot := newSlotRecording(t, device, buffer)
	blocked, err := blocker.Submit()
	if err != nil {
		t.Fatalf("blocker Submit: %v", err)
	}
	// The target conflicts with the blocker, so its submit claims it and
	// waits for the blocker's completion to be observed.
	claimedSubmission, claimedErr := submitAsync(device, target)
	waitForPendingSubmissions(t, device, 1)
	targetRecorder.mu.Lock()
	state := targetRecorder.state
	targetRecorder.mu.Unlock()
	if state != recorderClaimed {
		t.Fatalf("target state while its submit waits = %d, want claimed", state)
	}
	_, competingErr := submitAsync(device, target)
	if err := receiveError(t, competingErr, "the competing submit"); err == nil {
		t.Fatal("competing submit of a claimed recording succeeded")
	}
	if err := slot.Write(make([]byte, 8)); err == nil {
		t.Fatal("slot write succeeded while a submit holds the recording")
	}
	if err := blocked.Wait(); err != nil {
		t.Fatalf("blocker Wait: %v", err)
	}
	if err := receiveError(t, claimedErr, "the claimed submit"); err != nil {
		t.Fatalf("claimed submit after the conflict cleared: %v", err)
	}
	if err := (<-claimedSubmission).Wait(); err != nil {
		t.Fatalf("target Wait: %v", err)
	}
	if err := device.Close(); err != nil {
		t.Fatalf("Device.Close: %v", err)
	}
	fixture.requireNoNativeLeaks(t)
}

func TestCloseCancelsSubmitWaitingForItsReservation(t *testing.T) {
	fixture := newRecordingFixture(8)
	device := fixture.device
	shared, err := device.NewBuffer(8)
	if err != nil {
		t.Fatalf("shared NewBuffer: %v", err)
	}
	private, err := device.NewBuffer(8)
	if err != nil {
		t.Fatalf("private NewBuffer: %v", err)
	}
	blocker, _, _ := newSlotRecording(t, device, shared)
	target, targetRecorder, _ := newSlotRecording(t, device, shared)
	partner, partnerRecorder, _ := newSlotRecording(t, device, private)
	blocked, err := blocker.Submit()
	if err != nil {
		t.Fatalf("blocker Submit: %v", err)
	}
	_, fusedErr := submitAsync(device, target, partner)
	waitForPendingSubmissions(t, device, 1)

	// Close wins before the queue submission: it cancels the waiting submit
	// and releases the target without anyone observing the blocker.
	closed := make(chan error, 1)
	go func() { closed <- target.Close() }()
	if err := receiveError(t, closed, "Close of the claimed recording"); err != nil {
		t.Fatalf("Recording.Close: %v", err)
	}
	if err := receiveError(t, fusedErr, "the cancelled submit"); !errors.Is(err, errSubmissionCanceled) {
		t.Fatalf("cancelled submit error = %v, want the cancellation", err)
	}
	waitForPendingSubmissions(t, device, 0)
	targetRecorder.mu.Lock()
	targetState := targetRecorder.state
	targetRecorder.mu.Unlock()
	partnerRecorder.mu.Lock()
	partnerState := partnerRecorder.state
	partnerRecorder.mu.Unlock()
	if targetState != recorderClosed || partnerState != recorderSealed {
		t.Fatalf("states after cancellation = %d, %d, want closed target and sealed partner",
			targetState, partnerState)
	}
	// The partner was returned unclaimed and submits on its own.
	submission, err := partner.Submit()
	if err != nil {
		t.Fatalf("partner Submit after cancellation: %v", err)
	}
	if err := submission.Wait(); err != nil {
		t.Fatalf("partner Wait: %v", err)
	}
	if err := blocked.Wait(); err != nil {
		t.Fatalf("blocker Wait: %v", err)
	}
	if err := device.Close(); err != nil {
		t.Fatalf("Device.Close: %v", err)
	}
	fixture.requireNoNativeLeaks(t)
}

func TestCloseObservesCompletionWhileAConflictingSubmitWaits(t *testing.T) {
	fixture := newRecordingFixture(8)
	device := fixture.device
	buffer, err := device.NewBuffer(8)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	first, _, _ := newSlotRecording(t, device, buffer)
	second, _, _ := newSlotRecording(t, device, buffer)
	if _, err := first.Submit(); err != nil {
		t.Fatalf("first Submit: %v", err)
	}
	// The second submit waits for the first, which nobody observes except the
	// Close below. A fused submit of both must fail without holding the first
	// recording, so that Close can still observe its completion.
	secondSubmission, secondErr := submitAsync(device, second)
	waitForPendingSubmissions(t, device, 1)
	_, fusedErr := submitAsync(device, first, second)
	if err := receiveError(t, fusedErr, "the fused submit"); err == nil {
		t.Fatal("fused submit of an in-flight and a claimed recording succeeded")
	}
	closed := make(chan error, 1)
	go func() { closed <- first.Close() }()
	if err := receiveError(t, closed, "Close of the in-flight recording"); err != nil {
		t.Fatalf("Recording.Close: %v", err)
	}
	if err := receiveError(t, secondErr, "the waiting submit"); err != nil {
		t.Fatalf("waiting submit after Close observed the conflict: %v", err)
	}
	if err := (<-secondSubmission).Wait(); err != nil {
		t.Fatalf("second Wait: %v", err)
	}
	if err := device.Close(); err != nil {
		t.Fatalf("Device.Close: %v", err)
	}
	fixture.requireNoNativeLeaks(t)
}

func TestCloseReleasesGrantedReservationOfAClaimedSubmit(t *testing.T) {
	fixture := newRecordingFixture(8)
	device := fixture.device
	shared, err := device.NewBuffer(8)
	if err != nil {
		t.Fatalf("shared NewBuffer: %v", err)
	}
	private, err := device.NewBuffer(8)
	if err != nil {
		t.Fatalf("private NewBuffer: %v", err)
	}
	partner, partnerRecorder, _ := newSlotRecording(t, device, private)
	target, _, _ := newSlotRecording(t, device, shared)
	blocker, _, _ := newSlotRecording(t, device, shared)
	blocked, err := blocker.Submit()
	if err != nil {
		t.Fatalf("blocker Submit: %v", err)
	}
	_, fusedErr := submitAsync(device, partner, target)
	waitForPendingSubmissions(t, device, 1)
	// A blocking upload of the shared buffer waits behind the fused submit.
	uploaded := make(chan error, 1)
	go func() { uploaded <- shared.UploadAt(0, make([]byte, 8)) }()
	waitForPendingSubmissions(t, device, 2)

	// Hold the queue, as another call inside the driver does, so the fused
	// submit stalls right after its reservation is granted.
	device.queueMu.Lock()
	unlockQueue := sync.OnceFunc(device.queueMu.Unlock)
	defer unlockQueue()
	if err := blocked.Wait(); err != nil {
		t.Fatalf("blocker Wait: %v", err)
	}
	waitForActiveSubmissions(t, device, 1)

	// Close must release the granted reservation, so the upload waiting behind
	// it is granted although the fused submit has not returned. The upload then
	// waits only for the queue.
	closed := make(chan error, 1)
	go func() { closed <- target.Close() }()
	if err := receiveError(t, closed, "Close of the claimed recording"); err != nil {
		t.Fatalf("Recording.Close: %v", err)
	}
	waitForPendingSubmissions(t, device, 0)
	unlockQueue()
	if err := receiveError(t, uploaded, "the blocking upload"); err != nil {
		t.Fatalf("UploadAt after the cancellation: %v", err)
	}
	if err := receiveError(t, fusedErr, "the cancelled submit"); !errors.Is(err, errSubmissionCanceled) {
		t.Fatalf("cancelled submit error = %v, want the cancellation", err)
	}
	waitForActiveSubmissions(t, device, 0)
	partnerRecorder.mu.Lock()
	partnerState := partnerRecorder.state
	partnerRecorder.mu.Unlock()
	if partnerState != recorderSealed {
		t.Fatalf("partner state after cancellation = %d, want sealed", partnerState)
	}
	if err := device.Close(); err != nil {
		t.Fatalf("Device.Close: %v", err)
	}
	fixture.requireNoNativeLeaks(t)
}

func TestOneShotRetryAfterDeviceLossReportsTheDevice(t *testing.T) {
	fixture := newRecordingFixture(8)
	device := fixture.device
	recorder, err := device.NewRecorder()
	if err != nil {
		t.Fatalf("NewRecorder: %v", err)
	}
	recording := sealForTest(t, recorder)
	fixture.submitErr = &vk.Error{Op: "vkQueueSubmit", Result: vk.ErrorDeviceLost}
	if _, err := recording.Submit(); !errors.Is(err, ErrDeviceLost) {
		t.Fatalf("Submit error = %v, want ErrDeviceLost", err)
	}
	fixture.submitErr = nil
	if _, err := recording.Submit(); !errors.Is(err, ErrDeviceUnavailable) {
		t.Fatalf("retry error = %v, want ErrDeviceUnavailable rather than a one-shot refusal", err)
	}
	if err := device.Close(); err != nil {
		t.Fatalf("Device.Close: %v", err)
	}
	fixture.requireNoNativeLeaks(t)
}

func TestBlockingUploadWaitsWithoutHoldingTheBufferMutex(t *testing.T) {
	fixture := newRecordingFixture(8)
	device := fixture.device
	device.state.ops.fillBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, uint64, uint64, uint32) error {
		return nil
	}
	buffer, err := device.NewBuffer(8)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	blocker, _, _ := newSlotRecording(t, device, buffer)
	blocked, err := blocker.Submit()
	if err != nil {
		t.Fatalf("blocker Submit: %v", err)
	}
	uploaded := make(chan error, 1)
	go func() { uploaded <- buffer.UploadAt(0, []byte{1, 2, 3, 4, 5, 6, 7, 8}) }()
	waitForPendingSubmissions(t, device, 1)

	// Recording a command on the buffer and closing it both take the buffer
	// mutex, which the waiting upload must not hold.
	recorder, err := device.NewRecorder()
	if err != nil {
		t.Fatalf("NewRecorder: %v", err)
	}
	filled := make(chan error, 1)
	go func() { filled <- recorder.Fill(buffer, 0, 8, 1) }()
	if err := receiveError(t, filled, "Fill while an upload waits"); err != nil {
		t.Fatalf("Fill: %v", err)
	}
	closed := make(chan error, 1)
	go func() { closed <- buffer.Close() }()
	if err := receiveError(t, closed, "Buffer.Close while an upload waits"); err == nil {
		t.Fatal("buffer closed while a waiting upload references it")
	}
	if err := recorder.Close(); err != nil {
		t.Fatalf("Recorder.Close: %v", err)
	}
	if err := blocked.Wait(); err != nil {
		t.Fatalf("blocker Wait: %v", err)
	}
	if err := receiveError(t, uploaded, "the upload"); err != nil {
		t.Fatalf("UploadAt: %v", err)
	}
	if err := blocker.Close(); err != nil {
		t.Fatalf("blocker Close: %v", err)
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("Buffer.Close after the upload: %v", err)
	}
	if err := device.Close(); err != nil {
		t.Fatalf("Device.Close: %v", err)
	}
	fixture.requireNoNativeLeaks(t)
}

func TestConcurrentBlockingUploadsKeepTheStagingOfTheFirst(t *testing.T) {
	fixture := newRecordingFixture(8)
	device := fixture.device
	var maps atomic.Int32
	mapMemory := device.state.ops.mapMemory
	device.state.ops.mapMemory = func(
		functions *vk.DeviceFuncs, handle vk.Device, memory vk.DeviceMemory, offset, size uint64,
	) (unsafe.Pointer, error) {
		maps.Add(1)
		return mapMemory(functions, handle, memory, offset, size)
	}
	var waits atomic.Int32
	firstWaiting := make(chan struct{})
	release := make(chan struct{})
	device.state.ops.waitForFences = func(*vk.DeviceFuncs, vk.Device, []vk.Fence, bool, uint64) error {
		if waits.Add(1) == 1 {
			close(firstWaiting)
			<-release
		}
		return nil
	}
	buffer, err := device.NewBuffer(8)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	first := []byte{1, 2, 3, 4, 5, 6, 7, 8}
	second := []byte{9, 10, 11, 12, 13, 14, 15, 16}
	firstDone := make(chan error, 1)
	go func() { firstDone <- buffer.UploadAt(0, first) }()
	<-firstWaiting
	secondDone := make(chan error, 1)
	go func() { secondDone <- buffer.UploadAt(0, second) }()
	// While the first copy's fence is outstanding, the second upload must not
	// map or rewrite the shared staging.
	time.Sleep(50 * time.Millisecond)
	if got := maps.Load(); got != 1 {
		close(release)
		t.Fatalf("staging mapped %d times while the first fence is outstanding, want 1", got)
	}
	if !bytes.Equal(fixture.mapped, first) {
		close(release)
		t.Fatalf("staging = %v while the first fence is outstanding, want %v", fixture.mapped, first)
	}
	close(release)
	if err := receiveError(t, firstDone, "the first upload"); err != nil {
		t.Fatalf("first UploadAt: %v", err)
	}
	if err := receiveError(t, secondDone, "the second upload"); err != nil {
		t.Fatalf("second UploadAt: %v", err)
	}
	if !bytes.Equal(fixture.mapped, second) || maps.Load() != 2 {
		t.Fatalf("staging after both uploads = %v after %d mappings, want %v after 2",
			fixture.mapped, maps.Load(), second)
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("Buffer.Close: %v", err)
	}
	if err := device.Close(); err != nil {
		t.Fatalf("Device.Close: %v", err)
	}
	fixture.requireNoNativeLeaks(t)
}

func TestSubmitRejectsWithoutWaitingForALaterRecordingLock(t *testing.T) {
	fixture := newRecordingFixture(8)
	device := fixture.device
	buffer, err := device.NewBuffer(8)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	inflight, _, _ := newSlotRecording(t, device, buffer)
	later, laterRecorder, _ := newSlotRecording(t, device, buffer)
	submission, err := inflight.Submit()
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	// The in-flight recording is first in device-child order. Its rejection
	// must not wait for the later recording's mutex, which the test holds.
	laterRecorder.mu.Lock()
	_, fusedErr := submitAsync(device, inflight, later)
	err = receiveError(t, fusedErr, "the rejected fused submit")
	laterRecorder.mu.Unlock()
	if err == nil {
		t.Fatal("fused submit of an in-flight recording succeeded")
	}
	if err := submission.Wait(); err != nil {
		t.Fatalf("Wait: %v", err)
	}
	if err := device.Close(); err != nil {
		t.Fatalf("Device.Close: %v", err)
	}
	fixture.requireNoNativeLeaks(t)
}

func TestCloseCompletesAgainstAWaitingUploadAndAClaimedSubmit(t *testing.T) {
	fixture := newRecordingFixture(8)
	device := fixture.device
	buffer, err := device.NewBuffer(8)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	first, _, _ := newSlotRecording(t, device, buffer)
	second, _, _ := newSlotRecording(t, device, buffer)
	if _, err := first.Submit(); err != nil {
		t.Fatalf("first Submit: %v", err)
	}
	// An upload and a submit of the second recording both wait for the first,
	// which nobody observes except the Close of the first below.
	uploaded := make(chan error, 1)
	go func() { uploaded <- buffer.UploadAt(0, make([]byte, 8)) }()
	waitForPendingSubmissions(t, device, 1)
	_, secondErr := submitAsync(device, second)
	waitForPendingSubmissions(t, device, 2)
	secondClosed := make(chan error, 1)
	go func() { secondClosed <- second.Close() }()
	// The second submit can only be cancelled while the first is unobserved,
	// so wait for the cancellation to take it off the waiting list before
	// anything can observe the first; only the upload is left waiting.
	waitForPendingSubmissions(t, device, 1)
	_, fusedErr := submitAsync(device, first, second)
	firstClosed := make(chan error, 1)
	go func() { firstClosed <- first.Close() }()

	if err := receiveError(t, firstClosed, "Close of the in-flight recording"); err != nil {
		t.Fatalf("first Close: %v", err)
	}
	if err := receiveError(t, secondClosed, "Close of the claimed recording"); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	if err := receiveError(t, secondErr, "the cancelled submit"); !errors.Is(err, errSubmissionCanceled) {
		t.Fatalf("cancelled submit error = %v, want the cancellation", err)
	}
	if err := receiveError(t, fusedErr, "the fused submit"); err == nil {
		t.Fatal("fused submit of closing recordings succeeded")
	}
	if err := receiveError(t, uploaded, "the waiting upload"); err != nil {
		t.Fatalf("UploadAt: %v", err)
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("Buffer.Close: %v", err)
	}
	if err := device.Close(); err != nil {
		t.Fatalf("Device.Close: %v", err)
	}
	fixture.requireNoNativeLeaks(t)
}

func TestCompetingSubmitReturnsWhileQueueSubmitIsInDriver(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	recorder, err := device.NewReusableRecorder()
	if err != nil {
		t.Fatal(err)
	}
	recording := sealForTest(t, recorder)
	entered := make(chan struct{})
	unblock := make(chan struct{})
	release := closeChannelOnce(unblock)
	defer release()
	device.state.ops.queueSubmit = func(*vk.DeviceFuncs, vk.Queue, []vk.SubmitInfo, vk.Fence) error {
		close(entered)
		<-unblock
		return nil
	}
	winner, winnerErr := submitAsync(device, recording)
	select {
	case <-entered:
	case <-time.After(submissionTestTimeout):
		t.Fatal("first submit did not reach the queue")
	}
	_, competingErr := submitAsync(device, recording)
	if err := receiveError(t, competingErr, "competing Submit"); err == nil ||
		!strings.Contains(err.Error(), "being submitted") {
		t.Fatalf("competing Submit: %v", err)
	}
	release()
	if err := receiveError(t, winnerErr, "first Submit"); err != nil {
		t.Fatal(err)
	}
	if err := (<-winner).Wait(); err != nil {
		t.Fatal(err)
	}
	if err := recording.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestPollReturnsWhileWaitIsInDriver(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	recorder, err := device.NewRecorder()
	if err != nil {
		t.Fatal(err)
	}
	submission, err := sealAndSubmit(recorder)
	if err != nil {
		t.Fatal(err)
	}
	entered := make(chan struct{})
	unblock := make(chan struct{})
	release := closeChannelOnce(unblock)
	defer release()
	var waits, resets int
	device.state.ops.waitForFences = func(*vk.DeviceFuncs, vk.Device, []vk.Fence, bool, uint64) error {
		waits++
		close(entered)
		<-unblock
		return nil
	}
	device.state.ops.resetFences = func(*vk.DeviceFuncs, vk.Device, []vk.Fence) error {
		resets++
		return nil
	}
	waited := make(chan error, 1)
	go func() { waited <- submission.Wait() }()
	select {
	case <-entered:
	case <-time.After(submissionTestTimeout):
		t.Fatal("Wait did not reach the fence")
	}
	polled := make(chan error, 1)
	go func() {
		done, err := submission.Poll()
		if done || err != nil {
			polled <- fmt.Errorf("Poll = %v, %v, want false and nil", done, err)
			return
		}
		polled <- nil
	}()
	if err := receiveError(t, polled, "concurrent Poll"); err != nil {
		t.Fatal(err)
	}
	release()
	if err := receiveError(t, waited, "Wait completion"); err != nil {
		t.Fatal(err)
	}
	if done, err := submission.Poll(); !done || err != nil || waits != 1 || resets != 1 {
		t.Fatalf("final Poll = %v, %v, fence waits=%d and resets=%d", done, err, waits, resets)
	}
	// Once completion is published, a Poll that finds another observer in
	// progress still reports it.
	submission.observeMu.Lock()
	done, err := submission.Poll()
	submission.observeMu.Unlock()
	if !done || err != nil {
		t.Fatalf("Poll beside another observer after completion = %v, %v, want true and nil", done, err)
	}
}

func TestDeviceCloseReleasesRecordingBeforeLaterDependencies(t *testing.T) {
	for _, pending := range []bool{false, true} {
		t.Run(fmt.Sprintf("pending=%t", pending), func(t *testing.T) {
			device, buffers, _ := fakeBufferDevice("")
			var kernels []string
			device.state.kernelOps = fakeKernelOperations("", &kernels)
			device.state.kernelOps.bindPipeline = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineBindPoint, vk.Pipeline) {}
			device.state.kernelOps.bindDescriptorSets = func(
				*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineBindPoint, vk.PipelineLayout, uint32, []vk.DescriptorSet,
			) {
			}
			device.state.kernelOps.dispatch = func(*vk.DeviceFuncs, vk.CommandBuffer, uint32, uint32, uint32) {}

			recorder, err := device.NewReusableRecorder()
			if err != nil {
				t.Fatal(err)
			}
			buffer, err := device.NewBuffer(16)
			if err != nil {
				t.Fatal(err)
			}
			kernel, err := device.NewKernel(KernelOptions{
				WGSL:     testshaders.DoubleKernel,
				Bindings: []BindingLayout{{Binding: 0, Access: BufferReadWrite}, {Binding: 1, Access: BufferReadWrite}},
			})
			if err != nil {
				t.Fatal(err)
			}
			bindings, err := kernel.NewBindings(BindBuffer(0, buffer), BindBuffer(1, buffer))
			if err != nil {
				t.Fatal(err)
			}
			if err := recorder.Dispatch(kernel, bindings, Workgroups{X: 1, Y: 1, Z: 1}); err != nil {
				t.Fatal(err)
			}
			recording := sealForTest(t, recorder)
			if pending {
				if _, err := recording.Submit(); err != nil {
					t.Fatal(err)
				}
			}

			entered := make(chan struct{})
			unblock := make(chan struct{})
			release := closeChannelOnce(unblock)
			defer release()
			device.state.deviceFns = &vk.DeviceFuncs{}
			device.state.hooks.destroyDevice = func(*vk.DeviceFuncs, vk.Device) {}
			device.state.hooks.deviceWaitIdle = func(*vk.DeviceFuncs, vk.Device) error {
				close(entered)
				<-unblock
				return nil
			}
			closed := make(chan error, 1)
			go func() { closed <- device.Close() }()
			select {
			case <-entered:
			case <-time.After(submissionTestTimeout):
				t.Fatal("Device.Close did not reach its idle wait")
			}
			if pending {
				if err := recording.Close(); err == nil || !strings.Contains(err.Error(), "device is closed") {
					t.Fatalf("Recording.Close during shutdown = %v, want shutdown error", err)
				}
				if recorder.state != recorderPending {
					t.Fatalf("recorder state during idle wait = %v, want pending", recorder.state)
				}
			}
			release()
			if err := receiveError(t, closed, "Device.Close"); err != nil {
				t.Fatal(err)
			}
			if err := recording.Close(); err != nil {
				t.Fatal(err)
			}
			if want := []string{"pool:5", "pipeline:4", "layout:3", "descriptor:2", "shader:1"}; !reflect.DeepEqual(kernels, want) {
				t.Fatalf("kernel cleanup = %v, want %v", kernels, want)
			}
			if want := []string{"destroy-buffer:1", "free-memory:1"}; !reflect.DeepEqual(*buffers, want) {
				t.Fatalf("buffer cleanup = %v, want %v", *buffers, want)
			}
		})
	}
}

// Device close publishes the outcome of a pending submission before it
// destroys the fence, so a Poll during that driver call reports the outcome
// at once instead of waiting for the driver.
func TestPollReturnsWhileDeviceCloseDestroysTheFence(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	recorder, err := device.NewRecorder()
	if err != nil {
		t.Fatal(err)
	}
	submission, err := sealAndSubmit(recorder)
	if err != nil {
		t.Fatal(err)
	}
	fence := submission.fence.fence
	entered := make(chan struct{})
	unblock := make(chan struct{})
	release := closeChannelOnce(unblock)
	defer release()
	device.state.ops.destroyFence = func(_ *vk.DeviceFuncs, _ vk.Device, destroyed vk.Fence) {
		if destroyed == fence {
			close(entered)
			<-unblock
		}
	}
	device.state.deviceFns = &vk.DeviceFuncs{}
	device.state.hooks.destroyDevice = func(*vk.DeviceFuncs, vk.Device) {}
	device.state.hooks.deviceWaitIdle = func(*vk.DeviceFuncs, vk.Device) error { return nil }
	closed := make(chan error, 1)
	go func() { closed <- device.Close() }()
	select {
	case <-entered:
	case <-time.After(submissionTestTimeout):
		t.Fatal("Device.Close did not destroy the submission fence")
	}
	polled := make(chan error, 1)
	go func() {
		done, err := submission.Poll()
		if !done || err == nil || !strings.Contains(err.Error(), "device closed before submission completion") {
			polled <- fmt.Errorf("Poll = %v, %v, want true and the device-close error", done, err)
			return
		}
		polled <- nil
	}()
	if err := receiveError(t, polled, "Poll during fence destruction"); err != nil {
		t.Fatal(err)
	}
	release()
	if err := receiveError(t, closed, "Device.Close"); err != nil {
		t.Fatal(err)
	}
}

// A reusable recording becomes submittable again in the same step that
// publishes its submission's completion. While completion holds the fence
// reset in the driver, Poll reports false and a new Submit of the recording
// fails as pending; once Wait returns, Poll reports completion and Submit
// succeeds.
func TestReusableRecordingResubmitsOnlyAfterCompletionIsPublished(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	recorder, err := device.NewReusableRecorder()
	if err != nil {
		t.Fatal(err)
	}
	recording := sealForTest(t, recorder)
	first, err := recording.Submit()
	if err != nil {
		t.Fatal(err)
	}
	entered := make(chan struct{})
	unblock := make(chan struct{})
	release := closeChannelOnce(unblock)
	defer release()
	var paused sync.Once
	device.state.ops.resetFences = func(*vk.DeviceFuncs, vk.Device, []vk.Fence) error {
		paused.Do(func() {
			close(entered)
			<-unblock
		})
		return nil
	}
	waited := make(chan error, 1)
	go func() { waited <- first.Wait() }()
	select {
	case <-entered:
	case <-time.After(submissionTestTimeout):
		t.Fatal("Wait did not reach the fence reset")
	}
	if done, err := first.Poll(); done || err != nil {
		t.Fatalf("Poll during completion = %v, %v, want false and nil", done, err)
	}
	if _, err := recording.Submit(); err == nil || !strings.Contains(err.Error(), "completion is not observed") {
		t.Fatalf("Submit during completion = %v, want the pending-submission error", err)
	}
	release()
	if err := receiveError(t, waited, "Wait completion"); err != nil {
		t.Fatal(err)
	}
	if done, err := first.Poll(); !done || err != nil {
		t.Fatalf("Poll after completion = %v, %v, want true and nil", done, err)
	}
	second, err := recording.Submit()
	if err != nil {
		t.Fatalf("Submit after completion: %v", err)
	}
	if err := second.Wait(); err != nil {
		t.Fatal(err)
	}
	if err := recording.Close(); err != nil {
		t.Fatal(err)
	}
}

// A granted Submit that waits for another call to leave the driver holds no
// recording lock, so Close cancels it: Close returns while the other call is
// still inside the driver, and the cancelled batch never reaches the queue.
func TestCloseCancelsSubmitWaitingForTheQueue(t *testing.T) {
	fixture := newRecordingFixture(8)
	device := fixture.device
	firstRecorder, err := device.NewReusableRecorder()
	if err != nil {
		t.Fatal(err)
	}
	first := sealForTest(t, firstRecorder)
	secondRecorder, err := device.NewReusableRecorder()
	if err != nil {
		t.Fatal(err)
	}
	second := sealForTest(t, secondRecorder)
	entered := make(chan struct{})
	unblock := make(chan struct{})
	release := closeChannelOnce(unblock)
	defer release()
	var queueSubmits atomic.Int32
	device.state.ops.queueSubmit = func(*vk.DeviceFuncs, vk.Queue, []vk.SubmitInfo, vk.Fence) error {
		if queueSubmits.Add(1) == 1 {
			close(entered)
			<-unblock
		}
		return nil
	}
	firstSubmission, firstErr := submitAsync(device, first)
	select {
	case <-entered:
	case <-time.After(submissionTestTimeout):
		t.Fatal("first submit did not reach the queue")
	}
	// The recordings share no buffer, so the second reservation is granted at
	// once and its submit then waits for the queue that the first one holds.
	_, secondErr := submitAsync(device, second)
	waitForActiveSubmissions(t, device, 2)
	closed := make(chan error, 1)
	go func() { closed <- second.Close() }()
	if err := receiveError(t, closed, "Close of the recording waiting for the queue"); err != nil {
		t.Fatalf("Recording.Close: %v", err)
	}
	secondRecorder.mu.Lock()
	state := secondRecorder.state
	secondRecorder.mu.Unlock()
	if state != recorderClosed {
		t.Fatalf("second recording state after Close = %d, want closed", state)
	}
	release()
	if err := receiveError(t, secondErr, "the cancelled submit"); !errors.Is(err, errSubmissionCanceled) {
		t.Fatalf("cancelled submit error = %v, want the cancellation", err)
	}
	if err := receiveError(t, firstErr, "first submit"); err != nil {
		t.Fatalf("first submit: %v", err)
	}
	if got := queueSubmits.Load(); got != 1 {
		t.Fatalf("queue submissions = %d, want only the first", got)
	}
	waitForActiveSubmissions(t, device, 1)
	if err := (<-firstSubmission).Wait(); err != nil {
		t.Fatalf("first Wait: %v", err)
	}
	waitForActiveSubmissions(t, device, 0)
	if err := first.Close(); err != nil {
		t.Fatalf("first Close: %v", err)
	}
	if err := device.Close(); err != nil {
		t.Fatalf("Device.Close: %v", err)
	}
	fixture.requireNoNativeLeaks(t)
}

// The conflict wait of a different recording ends once an observer has seen
// the earlier fence, before that observer reads back the earlier downloads
// and publishes completion, while a replay of the earlier recording itself
// waits for publication. With the earlier observer paused inside its
// readback, a conflicting writer submits while the earlier Poll still reports
// false, and the earlier destination still receives the earlier data.
func TestConflictingSubmitProceedsWhileEarlierReadbackIsPaused(t *testing.T) {
	fixture := newRecordingFixture(8)
	device := fixture.device
	buffer, err := device.NewBuffer(8)
	if err != nil {
		t.Fatal(err)
	}
	reader, err := device.NewReusableRecorder()
	if err != nil {
		t.Fatal(err)
	}
	destination := make([]byte, 8)
	if err := reader.Download(buffer, 0, destination); err != nil {
		t.Fatal(err)
	}
	readerRecording := sealForTest(t, reader)
	writer, _, _ := newSlotRecording(t, device, buffer)
	// Every staging mapping of the fixture is this one slice, so the reader's
	// readback delivers these bytes.
	want := []byte{1, 2, 3, 4, 5, 6, 7, 8}
	copy(fixture.mapped, want)

	entered := make(chan struct{})
	unblock := make(chan struct{})
	release := closeChannelOnce(unblock)
	defer release()
	var paused sync.Once
	mapMemory := device.state.ops.mapMemory
	device.state.ops.mapMemory = func(
		functions *vk.DeviceFuncs, handle vk.Device, memory vk.DeviceMemory, offset, size uint64,
	) (unsafe.Pointer, error) {
		paused.Do(func() {
			close(entered)
			<-unblock
		})
		return mapMemory(functions, handle, memory, offset, size)
	}
	first, err := readerRecording.Submit()
	if err != nil {
		t.Fatalf("reader Submit: %v", err)
	}
	waited := make(chan error, 1)
	go func() { waited <- first.Wait() }()
	select {
	case <-entered:
	case <-time.After(submissionTestTimeout):
		t.Fatal("reader Wait did not reach its readback")
	}
	if done, err := first.Poll(); done || err != nil {
		t.Fatalf("reader Poll during readback = %v, %v, want false and nil", done, err)
	}
	// The readback holds no recorder lock, so the replay is refused at once.
	_, replayErr := submitAsync(device, readerRecording)
	if err := receiveError(t, replayErr, "the reader replay"); err == nil ||
		!strings.Contains(err.Error(), "completion is not observed") {
		t.Fatalf("reader replay during readback = %v, want the pending-submission error", err)
	}
	writerSubmission, writerErr := submitAsync(device, writer)
	if err := receiveError(t, writerErr, "the conflicting writer"); err != nil {
		t.Fatalf("conflicting writer during the reader's readback: %v", err)
	}
	if done, err := first.Poll(); done || err != nil {
		t.Fatalf("reader Poll after the writer submitted = %v, %v, want false and nil", done, err)
	}
	release()
	if err := receiveError(t, waited, "reader Wait"); err != nil {
		t.Fatalf("reader Wait: %v", err)
	}
	if !bytes.Equal(destination, want) {
		t.Fatalf("reader destination = %v, want %v", destination, want)
	}
	if done, err := first.Poll(); !done || err != nil {
		t.Fatalf("reader Poll after Wait = %v, %v, want true and nil", done, err)
	}
	if err := (<-writerSubmission).Wait(); err != nil {
		t.Fatalf("writer Wait: %v", err)
	}
	second, err := readerRecording.Submit()
	if err != nil {
		t.Fatalf("reader replay after publication: %v", err)
	}
	if err := second.Wait(); err != nil {
		t.Fatalf("reader replay Wait: %v", err)
	}
	if err := readerRecording.Close(); err != nil {
		t.Fatalf("reader Close: %v", err)
	}
	if err := writer.Close(); err != nil {
		t.Fatalf("writer Close: %v", err)
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("Buffer.Close: %v", err)
	}
	if err := device.Close(); err != nil {
		t.Fatalf("Device.Close: %v", err)
	}
	fixture.requireNoNativeLeaks(t)
}

// A cancelled batch leaves the queue to others at once. The fused submit of
// two recordings waits for the queue while Close of one of them is still
// resetting its command buffer. Once the queue is free, the cancelled batch
// must not hold it until that reset returns, so a disjoint recording submits
// meanwhile, and the batch itself never reaches the driver.
func TestCancelledSubmitDoesNotHoldTheQueue(t *testing.T) {
	fixture := newRecordingFixture(8)
	device := fixture.device
	recordings := make([]*Recording, 4)
	commands := make([]vk.CommandBuffer, 4)
	recorders := make([]*Recorder, 4)
	for index := range recordings {
		recorder, err := device.NewReusableRecorder()
		if err != nil {
			t.Fatal(err)
		}
		recorders[index], commands[index] = recorder, recorder.command
		recordings[index] = sealForTest(t, recorder)
	}
	blocker, partner, target, disjoint := recordings[0], recordings[1], recordings[2], recordings[3]

	inDriver := make(chan struct{})
	leaveDriver := make(chan struct{})
	releaseDriver := closeChannelOnce(leaveDriver)
	defer releaseDriver()
	var submitted []vk.CommandBuffer
	device.state.ops.queueSubmit = func(_ *vk.DeviceFuncs, _ vk.Queue, submits []vk.SubmitInfo, _ vk.Fence) error {
		// queueMu serializes these calls.
		submitted = append(submitted, unsafe.Slice(submits[0].PCommandBuffers, submits[0].CommandBufferCount)...)
		if len(submitted) == 1 {
			close(inDriver)
			<-leaveDriver
		}
		return nil
	}
	inReset := make(chan struct{})
	finishReset := make(chan struct{})
	releaseReset := closeChannelOnce(finishReset)
	defer releaseReset()
	reset := device.state.ops.resetCommandBuffer
	device.state.ops.resetCommandBuffer = func(
		functions *vk.DeviceFuncs, command vk.CommandBuffer, flags vk.CommandBufferResetFlags,
	) error {
		if command == commands[2] {
			close(inReset)
			<-finishReset
		}
		return reset(functions, command, flags)
	}

	blockerSubmission, blockerErr := submitAsync(device, blocker)
	receiveSignal(t, inDriver, "the first queue submission")
	_, fusedErr := submitAsync(device, partner, target)
	waitForActiveSubmissions(t, device, 2)
	closed := make(chan error, 1)
	go func() { closed <- target.Close() }()
	receiveSignal(t, inReset, "the command buffer reset of Close")
	waitForActiveSubmissions(t, device, 1)

	releaseDriver()
	if err := receiveError(t, blockerErr, "the first submit"); err != nil {
		t.Fatalf("first Submit: %v", err)
	}
	// A newly arriving submit can overtake a waiter the mutex has just woken,
	// so let the cancelled batch take its turn at the queue first.
	time.Sleep(50 * time.Millisecond)
	disjointSubmission, disjointErr := submitAsync(device, disjoint)
	if err := receiveError(t, disjointErr, "the disjoint submit during the reset"); err != nil {
		t.Fatalf("disjoint Submit: %v", err)
	}
	releaseReset()
	if err := receiveError(t, closed, "Close of the claimed recording"); err != nil {
		t.Fatalf("Recording.Close: %v", err)
	}
	if err := receiveError(t, fusedErr, "the cancelled submit"); !errors.Is(err, errSubmissionCanceled) {
		t.Fatalf("cancelled submit error = %v, want the cancellation", err)
	}
	if want := []vk.CommandBuffer{commands[0], commands[3]}; !reflect.DeepEqual(submitted, want) {
		t.Fatalf("submitted command buffers = %v, want %v without the cancelled batch", submitted, want)
	}
	recorders[1].mu.Lock()
	partnerState := recorders[1].state
	recorders[1].mu.Unlock()
	if partnerState != recorderSealed {
		t.Fatalf("partner state after cancellation = %d, want sealed", partnerState)
	}
	for _, submissions := range []<-chan *Submission{blockerSubmission, disjointSubmission} {
		if err := (<-submissions).Wait(); err != nil {
			t.Fatalf("Wait: %v", err)
		}
	}
	if err := device.Close(); err != nil {
		t.Fatalf("Device.Close: %v", err)
	}
	fixture.requireNoNativeLeaks(t)
}

// Once a Submit has taken the queue and passed the point where Close can
// cancel it, the batch executes. Close then waits for the Submit and for the
// submission instead of releasing a command buffer that is about to be
// queued. The test stops the Submit between that point and the driver by
// holding the mutex of the other recording in its batch.
func TestCloseWaitsForASubmitPastCancellation(t *testing.T) {
	fixture := newRecordingFixture(8)
	device := fixture.device
	partnerRecorder, err := device.NewReusableRecorder()
	if err != nil {
		t.Fatal(err)
	}
	partner := sealForTest(t, partnerRecorder)
	targetRecorder, err := device.NewReusableRecorder()
	if err != nil {
		t.Fatal(err)
	}
	target := sealForTest(t, targetRecorder)

	// The reservation wait holds no recording mutex, so holding the queue
	// stops the batch after its claim, where the partner's mutex is free.
	device.queueMu.Lock()
	unlockQueue := sync.OnceFunc(device.queueMu.Unlock)
	defer unlockQueue()
	fusedSubmission, fusedErr := submitAsync(device, partner, target)
	waitForActiveSubmissions(t, device, 1)
	partnerRecorder.mu.Lock()
	unlockPartner := sync.OnceFunc(partnerRecorder.mu.Unlock)
	defer unlockPartner()
	claim := partnerRecorder.claim
	unlockQueue()
	waitForCommittedSubmission(t, device, claim)

	closed := make(chan error, 1)
	go func() { closed <- target.Close() }()
	select {
	case err := <-closed:
		t.Fatalf("Close returned %v before the submit it could not cancel", err)
	case <-time.After(50 * time.Millisecond):
	}
	unlockPartner()
	if err := receiveError(t, fusedErr, "the fused submit"); err != nil {
		t.Fatalf("fused Submit: %v", err)
	}
	if err := receiveError(t, closed, "Close of the submitted recording"); err != nil {
		t.Fatalf("Recording.Close: %v", err)
	}
	if len(fixture.submitted) != 1 || len(fixture.submitted[0]) != 2 {
		t.Fatalf("queue submissions = %v, want the batch of two", fixture.submitted)
	}
	if err := (<-fusedSubmission).Wait(); err != nil {
		t.Fatalf("Wait: %v", err)
	}
	targetRecorder.mu.Lock()
	targetState := targetRecorder.state
	targetRecorder.mu.Unlock()
	if targetState != recorderClosed {
		t.Fatalf("target state after Close = %d, want closed", targetState)
	}
	if err := device.Close(); err != nil {
		t.Fatalf("Device.Close: %v", err)
	}
	fixture.requireNoNativeLeaks(t)
}

// Whether an in-flight recording still delivers its downloads is decided when
// an observer that has seen the fence takes the recording over. A Close that
// began before leaves the destination untouched; a Close that begins after
// waits while the observer fills it. In both orders Wait and Close succeed
// and nothing writes the destination once Close has returned.
func TestCloseAndObserverOrderDecidesDownloads(t *testing.T) {
	payload := []byte{1, 2, 3, 4, 5, 6, 7, 8}
	for _, reusable := range []bool{false, true} {
		for _, closeFirst := range []bool{false, true} {
			t.Run(fmt.Sprintf("reusable=%t/closeFirst=%t", reusable, closeFirst), func(t *testing.T) {
				fixture := newRecordingFixture(8)
				device := fixture.device
				configureTimestampFakes(device, 64, 1, &timestampFakes{})
				inFence, inReadback := make(chan struct{}), make(chan struct{})
				signalFence, finishReadback := make(chan struct{}), make(chan struct{})
				releaseFence := closeChannelOnce(signalFence)
				releaseReadback := closeChannelOnce(finishReadback)
				defer releaseFence()
				defer releaseReadback()
				device.state.ops.waitForFences = func(*vk.DeviceFuncs, vk.Device, []vk.Fence, bool, uint64) error {
					close(inFence)
					<-signalFence
					return nil
				}
				// The timestamps are the first thing the observer reads back.
				device.state.ops.queryPoolResults = func(
					*vk.DeviceFuncs, vk.Device, vk.QueryPool, uint32, []uint64, vk.QueryResultFlags,
				) error {
					close(inReadback)
					<-finishReadback
					return nil
				}

				buffer, err := device.NewBuffer(8)
				if err != nil {
					t.Fatal(err)
				}
				recorder, err := device.newRecorder(reusable)
				if err != nil {
					t.Fatal(err)
				}
				if err := recorder.TimestampBegin("span"); err != nil {
					t.Fatal(err)
				}
				if err := recorder.TimestampEnd("span"); err != nil {
					t.Fatal(err)
				}
				destination := make([]byte, 8)
				if err := recorder.Download(buffer, 0, destination); err != nil {
					t.Fatal(err)
				}
				recording := sealForTest(t, recorder)
				copy(fixture.mapped, payload)
				submission, err := recording.Submit()
				if err != nil {
					t.Fatal(err)
				}

				waited := make(chan error, 1)
				go func() { waited <- submission.Wait() }()
				receiveSignal(t, inFence, "the fence wait")
				if !closeFirst {
					releaseFence()
					receiveSignal(t, inReadback, "the readback")
				}
				closed := make(chan error, 1)
				go func() { closed <- recording.Close() }()
				waitForClosingRecorder(t, recorder)
				if !bytes.Equal(destination, make([]byte, 8)) {
					t.Fatalf("destination = %v before the readback, want it untouched", destination)
				}
				releaseFence()
				receiveSignal(t, inReadback, "the readback")
				select {
				case err := <-closed:
					t.Fatalf("Close returned %v during the readback", err)
				default:
				}
				releaseReadback()
				if err := receiveError(t, waited, "Wait"); err != nil {
					t.Fatalf("Wait: %v", err)
				}
				if err := receiveError(t, closed, "Close"); err != nil {
					t.Fatalf("Recording.Close: %v", err)
				}
				want := payload
				if closeFirst {
					want = make([]byte, 8)
				}
				if !bytes.Equal(destination, want) {
					t.Fatalf("destination after Close = %v, want %v", destination, want)
				}
				if err := device.Close(); err != nil {
					t.Fatalf("Device.Close: %v", err)
				}
				fixture.requireNoNativeLeaks(t)
			})
		}
	}
}

// receiveSignal waits until signal is closed.
func receiveSignal(t *testing.T, signal <-chan struct{}, name string) {
	t.Helper()
	select {
	case <-signal:
	case <-time.After(submissionTestTimeout):
		t.Fatalf("timed out waiting for %s", name)
	}
}

// waitForCommittedSubmission waits until the Submit that owns reservation has
// passed the point where Recording.Close can cancel it.
func waitForCommittedSubmission(t *testing.T, device *Device, reservation *submissionReservation) {
	t.Helper()
	deadline := time.Now().Add(submissionTestTimeout)
	for time.Now().Before(deadline) {
		device.submissionMu.Lock()
		committed := reservation.committed
		device.submissionMu.Unlock()
		if committed {
			return
		}
		runtime.Gosched()
	}
	t.Fatal("timed out waiting for the submit to commit its reservation")
}

// waitForClosingRecorder waits until Close has marked an in-flight recording.
func waitForClosingRecorder(t *testing.T, recorder *Recorder) {
	t.Helper()
	deadline := time.Now().Add(submissionTestTimeout)
	for time.Now().Before(deadline) {
		recorder.mu.Lock()
		closing := recorder.closing
		recorder.mu.Unlock()
		if closing {
			return
		}
		runtime.Gosched()
	}
	t.Fatal("timed out waiting for Recording.Close to mark the recording")
}
