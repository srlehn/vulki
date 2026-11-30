package vulki

import (
	"bytes"
	"encoding/binary"
	"errors"
	"reflect"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"
	"unsafe"

	"github.com/srlehn/vulki/internal/testshaders"
	"github.com/srlehn/vulki/vk"
)

// sealAndSubmit seals recorder and submits its recording once, as a one-shot
// caller does. A failed submit closes the recording, so its resources return
// to the pools.
func sealAndSubmit(recorder *Recorder) (*Submission, error) {
	recording, err := recorder.Seal()
	if err != nil {
		return nil, err
	}
	submission, err := recording.Submit()
	if err != nil {
		return nil, errors.Join(err, recording.Close())
	}
	return submission, nil
}

// submitAndWait seals recorder, submits its recording once, and waits.
func submitAndWait(recorder *Recorder) error {
	submission, err := sealAndSubmit(recorder)
	if err != nil {
		return err
	}
	return submission.Wait()
}

// sealForTest seals recorder or fails the test.
func sealForTest(t testing.TB, recorder *Recorder) *Recording {
	t.Helper()
	recording, err := recorder.Seal()
	if err != nil {
		t.Fatalf("Seal: %v", err)
	}
	return recording
}

// recordingFixture is a fake device whose command, fence, and transfer
// operations are counted, so tests can assert native object lifetimes across
// repeated submissions of one recording.
type recordingFixture struct {
	device      *Device
	counts      *commandResourceCounts
	events      *[]string
	created     *int
	allocations int
	mapped      []byte
	begins      []vk.CommandBufferBeginInfo
	ends        int
	endErr      error
	submitted   [][]vk.CommandBuffer
	submitErr   error
}

func newRecordingFixture(stagingSize int) *recordingFixture {
	device, events, created := fakeBufferDevice("")
	fixture := &recordingFixture{
		device:  device,
		counts:  &commandResourceCounts{},
		events:  events,
		created: created,
		mapped:  make([]byte, stagingSize),
	}
	configureCommandResourceTestOps(device, fixture.counts)
	// Upload and download staging share one fake mapping, so completion
	// round-trips the uploaded bytes into every download destination.
	configureFakeTransferOps(device, fixture.mapped)
	allocate := device.state.ops.allocateMemory
	device.state.ops.allocateMemory = func(
		functions *vk.DeviceFuncs, handle vk.Device, info *vk.MemoryAllocateInfo,
	) (vk.DeviceMemory, error) {
		fixture.allocations++
		return allocate(functions, handle, info)
	}
	device.state.ops.beginCommandBuffer = func(
		_ *vk.DeviceFuncs, _ vk.CommandBuffer, info *vk.CommandBufferBeginInfo,
	) error {
		fixture.begins = append(fixture.begins, *info)
		return nil
	}
	device.state.ops.endCommandBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer) error {
		fixture.ends++
		return fixture.endErr
	}
	device.state.ops.queueSubmit = func(
		_ *vk.DeviceFuncs, _ vk.Queue, submits []vk.SubmitInfo, _ vk.Fence,
	) error {
		if fixture.submitErr != nil {
			return fixture.submitErr
		}
		commands := unsafe.Slice(submits[0].PCommandBuffers, submits[0].CommandBufferCount)
		fixture.submitted = append(fixture.submitted, slices.Clone(commands))
		return nil
	}
	device.state.deviceFns = &vk.DeviceFuncs{}
	device.state.hooks.deviceWaitIdle = func(*vk.DeviceFuncs, vk.Device) error { return nil }
	device.state.hooks.destroyDevice = func(*vk.DeviceFuncs, vk.Device) {}
	return fixture
}

// countEvents counts cleanup events with the given prefix.
func (fixture *recordingFixture) countEvents(prefix string) int {
	count := 0
	for _, event := range *fixture.events {
		if strings.HasPrefix(event, prefix) {
			count++
		}
	}
	return count
}

// requireNoNativeLeaks checks that every created native object was destroyed.
func (fixture *recordingFixture) requireNoNativeLeaks(t *testing.T) {
	t.Helper()
	if got, want := fixture.countEvents("destroy-buffer:"), *fixture.created; got != want {
		t.Fatalf("destroyed buffers = %d, want all %d created", got, want)
	}
	if got, want := fixture.countEvents("free-memory:"), fixture.allocations; got != want {
		t.Fatalf("freed allocations = %d, want all %d", got, want)
	}
	if fixture.counts.poolDestroys != fixture.counts.poolCreates {
		t.Fatalf("destroyed command pools = %d, want all %d",
			fixture.counts.poolDestroys, fixture.counts.poolCreates)
	}
	if fixture.counts.fenceDestroys != fixture.counts.fenceCreates {
		t.Fatalf("destroyed fences = %d, want all %d",
			fixture.counts.fenceDestroys, fixture.counts.fenceCreates)
	}
}

func TestRecordingRepeatedSubmitsRefillDownloadsWithoutNewObjects(t *testing.T) {
	fixture := newRecordingFixture(16)
	device := fixture.device
	buffer, err := device.NewBuffer(16)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	recorder, err := device.NewReusableRecorder()
	if err != nil {
		t.Fatalf("NewReusableRecorder: %v", err)
	}
	slot, err := recorder.UploadSlot(buffer, 0, 16)
	if err != nil {
		t.Fatalf("UploadSlot: %v", err)
	}
	destination := make([]byte, 16)
	if err := recorder.Download(buffer, 0, destination); err != nil {
		t.Fatalf("Download: %v", err)
	}
	recording, err := recorder.Seal()
	if err != nil {
		t.Fatalf("Seal: %v", err)
	}

	var created, allocations, pools, fences int
	for submit := range 3 {
		data := bytes.Repeat([]byte{byte(submit + 1)}, 16)
		if err := slot.Write(data); err != nil {
			t.Fatalf("submit %d Write: %v", submit, err)
		}
		submission, err := recording.Submit()
		if err != nil {
			t.Fatalf("submit %d: %v", submit, err)
		}
		if err := submission.Wait(); err != nil {
			t.Fatalf("submit %d Wait: %v", submit, err)
		}
		if !bytes.Equal(destination, data) {
			t.Fatalf("submit %d destination = %v, want %v", submit, destination, data)
		}
		if submit == 0 {
			created, allocations = *fixture.created, fixture.allocations
			pools, fences = fixture.counts.poolCreates, fixture.counts.fenceCreates
			continue
		}
		if *fixture.created != created || fixture.allocations != allocations ||
			fixture.counts.poolCreates != pools || fixture.counts.fenceCreates != fences {
			t.Fatalf("submit %d created buffers=%d allocations=%d pools=%d fences=%d, "+
				"want %d, %d, %d, %d as after the first submit", submit,
				*fixture.created, fixture.allocations, fixture.counts.poolCreates,
				fixture.counts.fenceCreates, created, allocations, pools, fences)
		}
	}
	if fixture.ends != 1 {
		t.Fatalf("command buffer ended %d times, want once at Seal", fixture.ends)
	}
	if len(fixture.begins) != 1 || fixture.begins[0].Flags&vk.CommandBufferUsageOneTimeSubmitBit != 0 {
		t.Fatalf("reusable begin info = %+v, want one begin without one-time submit", fixture.begins)
	}
	if len(fixture.submitted) != 3 {
		t.Fatalf("queue submissions = %d, want 3", len(fixture.submitted))
	}
	for index, commands := range fixture.submitted {
		if !reflect.DeepEqual(commands, fixture.submitted[0]) || len(commands) != 1 {
			t.Fatalf("submission %d command buffers = %v, want the recorded buffer %v",
				index, commands, fixture.submitted[0])
		}
	}
	if fixture.counts.commandResets != 0 {
		t.Fatalf("command buffer resets = %d, want none while the recording lives", fixture.counts.commandResets)
	}

	if err := buffer.Close(); err == nil {
		t.Fatal("buffer closed while a recording references it")
	}
	if err := recording.Close(); err != nil {
		t.Fatalf("Recording.Close: %v", err)
	}
	if err := recording.Close(); err != nil {
		t.Fatalf("repeated Recording.Close: %v", err)
	}
	if err := slot.Write(make([]byte, 16)); err == nil {
		t.Fatal("upload slot write succeeded after Recording.Close")
	}
	if _, err := recording.Submit(); err == nil {
		t.Fatal("Submit succeeded after Recording.Close")
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("buffer Close after Recording.Close: %v", err)
	}
	if commands, _ := idleCommandResourceCounts(device); commands != 1 {
		t.Fatalf("idle command resources = %d, want the recycled recording buffer", commands)
	}
	if got := idleTransferCountForTest(device); got != 2 {
		t.Fatalf("idle transfers = %d, want both recording staging resources returned", got)
	}

	oneShot, err := device.NewRecorder()
	if err != nil {
		t.Fatalf("NewRecorder: %v", err)
	}
	if len(fixture.begins) != 2 || fixture.begins[1].Flags&vk.CommandBufferUsageOneTimeSubmitBit == 0 {
		t.Fatalf("one-shot begin info = %+v, want one-time submit", fixture.begins)
	}
	if err := oneShot.Close(); err != nil {
		t.Fatalf("Recorder.Close: %v", err)
	}
	device.drainTransferPool(device.state)
}

func TestRecordingRefusesResubmitAndWriteUntilCompletionIsObserved(t *testing.T) {
	fixture := newRecordingFixture(8)
	device := fixture.device
	var signaled atomic.Bool
	device.state.ops.waitForFences = func(_ *vk.DeviceFuncs, _ vk.Device, _ []vk.Fence, _ bool, timeout uint64) error {
		if signaled.Load() {
			return nil
		}
		if timeout == 0 {
			return &vk.Error{Op: "vkWaitForFences", Result: vk.Timeout}
		}
		return errors.New("blocking wait before the fence signaled")
	}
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
	recording, err := recorder.Seal()
	if err != nil {
		t.Fatalf("Seal: %v", err)
	}
	if _, err := recording.Submit(); err == nil {
		t.Fatal("Submit succeeded with a never-written upload slot")
	}
	if fixture.counts.fenceCreates != 0 {
		t.Fatalf("fences created by a refused submit = %d, want 0", fixture.counts.fenceCreates)
	}
	if err := slot.Write(make([]byte, 8)); err != nil {
		t.Fatalf("Write: %v", err)
	}
	submission, err := recording.Submit()
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	if _, err := recording.Submit(); err == nil {
		t.Fatal("resubmit succeeded before completion was observed")
	}
	if err := slot.Write(make([]byte, 8)); err == nil {
		t.Fatal("slot write succeeded while the device may read the staging")
	}
	if done, err := submission.Poll(); done || err != nil {
		t.Fatalf("pending Poll = %v, %v, want false, nil", done, err)
	}
	if len(fixture.submitted) != 1 {
		t.Fatalf("queue submissions = %d, want only the accepted one", len(fixture.submitted))
	}

	signaled.Store(true)
	if done, err := submission.Poll(); !done || err != nil {
		t.Fatalf("completed Poll = %v, %v, want true, nil", done, err)
	}
	if err := slot.Write(make([]byte, 8)); err != nil {
		t.Fatalf("Write after completion: %v", err)
	}
	second, err := recording.Submit()
	if err != nil {
		t.Fatalf("resubmit after completion: %v", err)
	}
	if err := second.Wait(); err != nil {
		t.Fatalf("second Wait: %v", err)
	}
	if err := recording.Close(); err != nil {
		t.Fatalf("Recording.Close: %v", err)
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("buffer Close: %v", err)
	}
	device.drainTransferPool(device.state)
}

func TestRecordingCloseDuringSubmissionWaitsAndSkipsDownloads(t *testing.T) {
	waitErr := errors.New("injected close wait failure")
	tests := []struct {
		name     string
		reusable bool
		waitErr  error
	}{
		{name: "one-shot", reusable: false},
		{name: "reusable", reusable: true},
		{name: "failed wait", reusable: true, waitErr: waitErr},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			fixture := newRecordingFixture(8)
			device := fixture.device
			blockingWaits := 0
			device.state.ops.waitForFences = func(_ *vk.DeviceFuncs, _ vk.Device, _ []vk.Fence, _ bool, timeout uint64) error {
				if timeout == 0 {
					return &vk.Error{Op: "vkWaitForFences", Result: vk.Timeout}
				}
				blockingWaits++
				return test.waitErr
			}
			buffer, err := device.NewBuffer(8)
			if err != nil {
				t.Fatalf("NewBuffer: %v", err)
			}
			payload := []byte{1, 2, 3, 4, 5, 6, 7, 8}
			var recorder *Recorder
			var slot *UploadSlot
			if test.reusable {
				recorder, err = device.NewReusableRecorder()
				if err == nil {
					slot, err = recorder.UploadSlot(buffer, 0, 8)
				}
			} else {
				recorder, err = device.NewRecorder()
				if err == nil {
					err = recorder.Upload(buffer, 0, payload)
				}
			}
			if err != nil {
				t.Fatalf("record upload: %v", err)
			}
			destination := make([]byte, 8)
			if err := recorder.Download(buffer, 0, destination); err != nil {
				t.Fatalf("Download: %v", err)
			}
			recording := sealForTest(t, recorder)
			if slot != nil {
				if err := slot.Write(payload); err != nil {
					t.Fatalf("Write: %v", err)
				}
			}
			submission, err := recording.Submit()
			if err != nil {
				t.Fatalf("Submit: %v", err)
			}
			if done, err := submission.Poll(); done || err != nil {
				t.Fatalf("pending Poll = %v, %v, want false, nil", done, err)
			}

			err = recording.Close()
			if blockingWaits != 1 {
				t.Fatalf("blocking fence waits = %d, want Close to wait once", blockingWaits)
			}
			if test.waitErr != nil {
				if !errors.Is(err, ErrDeviceUnavailable) || recorder.state != recorderUnknown {
					t.Fatalf("Close after failed wait = %v with state %d, want ErrDeviceUnavailable and unknown",
						err, recorder.state)
				}
				if err := device.Close(); err != nil {
					t.Fatalf("Device.Close: %v", err)
				}
				fixture.requireNoNativeLeaks(t)
				return
			}
			if err != nil {
				t.Fatalf("Close during submission: %v", err)
			}
			if recorder.state != recorderClosed {
				t.Fatalf("state after Close = %d, want released", recorder.state)
			}
			// The shared fake mapping holds the payload, so a filled download
			// would have copied it into the destination.
			if !bytes.Equal(destination, make([]byte, 8)) {
				t.Fatalf("destination = %v, want untouched after Close", destination)
			}
			if err := submission.Wait(); err != nil {
				t.Fatalf("Wait after Close: %v", err)
			}
			if err := recording.Close(); err != nil {
				t.Fatalf("repeated Close: %v", err)
			}
			if err := buffer.Close(); err != nil {
				t.Fatalf("buffer Close after Recording.Close: %v", err)
			}
			if got := idleTransferCountForTest(device); got != 2 {
				t.Fatalf("idle transfers = %d, want both staging resources returned", got)
			}
			if commands, _ := idleCommandResourceCounts(device); commands != 1 {
				t.Fatalf("idle command resources = %d, want the recycled buffer", commands)
			}
			device.drainTransferPool(device.state)
		})
	}
}

func TestRecordingRetainsBuffersAndBindingSetsUntilClose(t *testing.T) {
	fixture := newRecordingFixture(8)
	device := fixture.device
	var cleanup []string
	operations := fakeKernelOperations("", &cleanup)
	dispatches := 0
	operations.bindPipeline = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineBindPoint, vk.Pipeline) {}
	operations.bindDescriptorSets = func(
		*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineBindPoint, vk.PipelineLayout, uint32, []vk.DescriptorSet,
	) {
	}
	operations.dispatch = func(*vk.DeviceFuncs, vk.CommandBuffer, uint32, uint32, uint32) { dispatches++ }
	device.state.kernelOps = operations
	kernel := &Kernel{
		device:           device,
		descriptorLayout: 2,
		layouts:          map[uint32]BufferAccess{0: BufferReadWrite},
	}
	buffer, err := device.NewBuffer(16)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	bindings, err := kernel.NewBindings(BindBuffer(0, buffer))
	if err != nil {
		t.Fatalf("NewBindings: %v", err)
	}
	recorder, err := device.NewReusableRecorder()
	if err != nil {
		t.Fatalf("NewReusableRecorder: %v", err)
	}
	if err := recorder.Dispatch(kernel, bindings, Workgroups{X: 1, Y: 1, Z: 1}); err != nil {
		t.Fatalf("Dispatch: %v", err)
	}
	recording, err := recorder.Seal()
	if err != nil {
		t.Fatalf("Seal: %v", err)
	}
	// A deferred Recorder.Close written for the one-shot case must not release
	// the sealed recording.
	if err := recorder.Close(); err != nil {
		t.Fatalf("Recorder.Close after Seal: %v", err)
	}
	for submit := range 2 {
		submission, err := recording.Submit()
		if err != nil {
			t.Fatalf("submit %d: %v", submit, err)
		}
		if err := submission.Wait(); err != nil {
			t.Fatalf("submit %d Wait: %v", submit, err)
		}
		if err := bindings.Close(); err == nil {
			t.Fatal("binding set closed while a recording uses it")
		}
		if err := buffer.Close(); err == nil {
			t.Fatal("buffer closed while a recording uses it")
		}
	}
	if dispatches != 1 {
		t.Fatalf("recorded dispatches = %d, want 1 replayed by the device", dispatches)
	}
	if err := recording.Close(); err != nil {
		t.Fatalf("Recording.Close: %v", err)
	}
	if err := bindings.Close(); err != nil {
		t.Fatalf("bindings Close after Recording.Close: %v", err)
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("buffer Close after Recording.Close: %v", err)
	}
}

func TestRecordingReportsTimestampsPerSubmission(t *testing.T) {
	fixture := newRecordingFixture(8)
	device := fixture.device
	fakes := &timestampFakes{rawValues: []uint64{100, 150}}
	configureTimestampFakes(device, 64, 1, fakes)
	recorder, err := device.NewReusableRecorder()
	if err != nil {
		t.Fatalf("NewReusableRecorder: %v", err)
	}
	if err := recorder.TimestampBegin("frame"); err != nil {
		t.Fatalf("TimestampBegin: %v", err)
	}
	if err := recorder.TimestampEnd("frame"); err != nil {
		t.Fatalf("TimestampEnd: %v", err)
	}
	recording, err := recorder.Seal()
	if err != nil {
		t.Fatalf("Seal: %v", err)
	}
	untimed, err := device.NewReusableRecorder()
	if err != nil {
		t.Fatalf("second NewReusableRecorder: %v", err)
	}
	other, err := untimed.Seal()
	if err != nil {
		t.Fatalf("second Seal: %v", err)
	}

	first, err := recording.Submit()
	if err != nil {
		t.Fatalf("first Submit: %v", err)
	}
	if _, err := first.Timestamps(recording); err == nil {
		t.Fatal("Timestamps succeeded before completion was observed")
	}
	if err := first.Wait(); err != nil {
		t.Fatalf("first Wait: %v", err)
	}
	fakes.rawValues = []uint64{200, 290}
	second, err := device.Submit(recording, other)
	if err != nil {
		t.Fatalf("second Submit: %v", err)
	}
	if err := second.Wait(); err != nil {
		t.Fatalf("second Wait: %v", err)
	}

	tests := []struct {
		submission *Submission
		want       []TimestampSpan
	}{
		{first, []TimestampSpan{{Label: "frame", Duration: 50 * time.Nanosecond}}},
		{second, []TimestampSpan{{Label: "frame", Duration: 90 * time.Nanosecond}}},
	}
	for index, test := range tests {
		spans, err := test.submission.Timestamps(recording)
		if err != nil {
			t.Fatalf("submission %d Timestamps: %v", index, err)
		}
		if !reflect.DeepEqual(spans, test.want) {
			t.Fatalf("submission %d spans = %v, want %v", index, spans, test.want)
		}
	}
	if spans, err := second.Timestamps(other); err != nil || len(spans) != 0 {
		t.Fatalf("untimed recording spans = %v, %v, want none", spans, err)
	}
	if _, err := first.Timestamps(other); err == nil {
		t.Fatal("Timestamps succeeded for a recording outside the submission")
	}
	if _, err := first.Timestamps(nil); err == nil {
		t.Fatal("Timestamps succeeded for a nil recording")
	}
	if fakes.createdPools != 1 || fakes.resets != 1 || fakes.reads != 2 {
		t.Fatalf("query pools=%d resets=%d reads=%d, want one pool and recorded reset, two reads",
			fakes.createdPools, fakes.resets, fakes.reads)
	}
	if err := recording.Close(); err != nil {
		t.Fatalf("Recording.Close: %v", err)
	}
	if err := other.Close(); err != nil {
		t.Fatalf("other Recording.Close: %v", err)
	}
	if fakes.destroyedPools != 1 {
		t.Fatalf("destroyed query pools = %d, want 1", fakes.destroyedPools)
	}
}

func TestDeviceSubmitFusesOneShotAndReusableRecordings(t *testing.T) {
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
	destination := make([]byte, 8)
	if err := recorder.Download(buffer, 0, destination); err != nil {
		t.Fatalf("Download: %v", err)
	}
	recording, err := recorder.Seal()
	if err != nil {
		t.Fatalf("Seal: %v", err)
	}
	prepare, err := device.NewRecorder()
	if err != nil {
		t.Fatalf("NewRecorder: %v", err)
	}
	payload := []byte{1, 2, 3, 4, 5, 6, 7, 8}
	if err := prepare.Upload(buffer, 0, payload); err != nil {
		t.Fatalf("Upload: %v", err)
	}
	prepareCommand, recordingCommand := prepare.command, recorder.command
	prepared := sealForTest(t, prepare)

	submission, err := device.Submit(prepared, recording)
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	if err := submission.Wait(); err != nil {
		t.Fatalf("Wait: %v", err)
	}
	want := [][]vk.CommandBuffer{{prepareCommand, recordingCommand}}
	if !reflect.DeepEqual(fixture.submitted, want) {
		t.Fatalf("submitted command buffers = %v, want %v in one queue submission", fixture.submitted, want)
	}
	if !bytes.Equal(destination, payload) {
		t.Fatalf("destination = %v, want the one-shot upload %v", destination, payload)
	}
	if prepare.state != recorderClosed {
		t.Fatalf("one-shot state after completion = %d, want released", prepare.state)
	}
	if _, err := prepared.Submit(); err == nil {
		t.Fatal("one-shot recording submitted twice")
	}
	if err := prepared.Close(); err != nil {
		t.Fatalf("Close of a released one-shot recording: %v", err)
	}
	again, err := recording.Submit()
	if err != nil {
		t.Fatalf("recording resubmit: %v", err)
	}
	if err := again.Wait(); err != nil {
		t.Fatalf("recording resubmit Wait: %v", err)
	}

	foreignFixture := newRecordingFixture(8)
	foreignRecorder, err := foreignFixture.device.NewReusableRecorder()
	if err != nil {
		t.Fatalf("foreign NewReusableRecorder: %v", err)
	}
	foreign, err := foreignRecorder.Seal()
	if err != nil {
		t.Fatalf("foreign Seal: %v", err)
	}
	invalid := []struct {
		name       string
		recordings []*Recording
	}{
		{name: "no recordings"},
		{name: "nil recording", recordings: []*Recording{nil}},
		{name: "duplicate recording", recordings: []*Recording{recording, recording}},
		{name: "foreign recording", recordings: []*Recording{foreign}},
		{name: "consumed one-shot recording", recordings: []*Recording{prepared, recording}},
	}
	for _, test := range invalid {
		if _, err := device.Submit(test.recordings...); err == nil {
			t.Fatalf("%s: Submit succeeded", test.name)
		}
	}
	if recorder.state != recorderSealed {
		t.Fatalf("recording state after refused submits = %d, want sealed", recorder.state)
	}
	if err := foreign.Close(); err != nil {
		t.Fatalf("foreign Recording.Close: %v", err)
	}
	if err := recording.Close(); err != nil {
		t.Fatalf("Recording.Close: %v", err)
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("buffer Close: %v", err)
	}
}

func TestDeviceSubmitFailureKeepsBothKindsSubmittable(t *testing.T) {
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
	destination := make([]byte, 8)
	if err := recorder.Download(buffer, 0, destination); err != nil {
		t.Fatalf("Download: %v", err)
	}
	recording, err := recorder.Seal()
	if err != nil {
		t.Fatalf("Seal: %v", err)
	}

	prepare, err := device.NewRecorder()
	if err != nil {
		t.Fatalf("NewRecorder: %v", err)
	}
	if err := prepare.Upload(buffer, 0, []byte{9, 9, 9, 9}); err != nil {
		t.Fatalf("Upload: %v", err)
	}
	prepared := sealForTest(t, prepare)

	submitErr := errors.New("injected fused submit failure")
	fixture.submitErr = submitErr
	if _, err := device.Submit(prepared, recording); !errors.Is(err, submitErr) {
		t.Fatalf("Submit error = %v, want queue failure", err)
	}
	if prepare.state != recorderSealed || recorder.state != recorderSealed {
		t.Fatalf("states after queue failure = %d, %d, want both sealed", prepare.state, recorder.state)
	}
	fixture.submitErr = nil

	// The same pair submits once the queue accepts it, and the one-shot
	// recording counts as submitted only after the queue accepted it.
	submission, err := device.Submit(prepared, recording)
	if err != nil {
		t.Fatalf("Submit after the failure: %v", err)
	}
	if err := submission.Wait(); err != nil {
		t.Fatalf("Wait: %v", err)
	}
	if prepare.state != recorderClosed || recorder.state != recorderSealed {
		t.Fatalf("states after completion = %d, %d, want released one-shot and sealed recording",
			prepare.state, recorder.state)
	}
	if err := recording.Close(); err != nil {
		t.Fatalf("Recording.Close: %v", err)
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("buffer Close: %v", err)
	}
}

func TestDeviceCloseReleasesIdleAndPendingRecordings(t *testing.T) {
	fixture := newRecordingFixture(8)
	device := fixture.device
	fakes := &timestampFakes{rawValues: []uint64{1, 2}}
	configureTimestampFakes(device, 64, 1, fakes)
	buffer, err := device.NewBuffer(8)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}

	idleRecorder, err := device.NewReusableRecorder()
	if err != nil {
		t.Fatalf("idle NewReusableRecorder: %v", err)
	}
	if err := idleRecorder.TimestampBegin("idle"); err != nil {
		t.Fatalf("TimestampBegin: %v", err)
	}
	slot, err := idleRecorder.UploadSlot(buffer, 0, 8)
	if err != nil {
		t.Fatalf("UploadSlot: %v", err)
	}
	if err := idleRecorder.TimestampEnd("idle"); err != nil {
		t.Fatalf("TimestampEnd: %v", err)
	}
	idle, err := idleRecorder.Seal()
	if err != nil {
		t.Fatalf("idle Seal: %v", err)
	}
	if err := slot.Write(make([]byte, 8)); err != nil {
		t.Fatalf("Write: %v", err)
	}

	pendingRecorder, err := device.NewReusableRecorder()
	if err != nil {
		t.Fatalf("pending NewReusableRecorder: %v", err)
	}
	if err := pendingRecorder.Download(buffer, 0, make([]byte, 8)); err != nil {
		t.Fatalf("Download: %v", err)
	}
	pending, err := pendingRecorder.Seal()
	if err != nil {
		t.Fatalf("pending Seal: %v", err)
	}
	submission, err := pending.Submit()
	if err != nil {
		t.Fatalf("pending Submit: %v", err)
	}

	if err := device.Close(); err != nil {
		t.Fatalf("Device.Close: %v", err)
	}
	fixture.requireNoNativeLeaks(t)
	if fakes.createdPools != 1 || fakes.destroyedPools != 1 {
		t.Fatalf("query pools created=%d destroyed=%d, want 1 each", fakes.createdPools, fakes.destroyedPools)
	}
	if idleRecorder.state != recorderClosed || pendingRecorder.state != recorderClosed {
		t.Fatalf("recording states = %d, %d, want closed", idleRecorder.state, pendingRecorder.state)
	}
	if err := submission.Wait(); err == nil {
		t.Fatal("Wait succeeded after device close resolved the submission")
	}
	if err := idle.Close(); err != nil {
		t.Fatalf("idle Recording.Close after Device.Close: %v", err)
	}
	if err := pending.Close(); err != nil {
		t.Fatalf("pending Recording.Close after Device.Close: %v", err)
	}
	if err := slot.Write(make([]byte, 8)); err == nil {
		t.Fatal("slot write succeeded after Device.Close")
	}
}

func TestRecordingWaitFailureRetainsResourcesUntilDeviceClose(t *testing.T) {
	waitErr := errors.New("injected recording wait failure")
	fixture := newRecordingFixture(8)
	device := fixture.device
	device.state.ops.waitForFences = func(*vk.DeviceFuncs, vk.Device, []vk.Fence, bool, uint64) error {
		return waitErr
	}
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
	recording, err := recorder.Seal()
	if err != nil {
		t.Fatalf("Seal: %v", err)
	}
	if err := slot.Write(make([]byte, 8)); err != nil {
		t.Fatalf("Write: %v", err)
	}
	submission, err := recording.Submit()
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	if err := submission.Wait(); !errors.Is(err, waitErr) {
		t.Fatalf("Wait error = %v, want wait failure", err)
	}
	if recorder.state != recorderUnknown {
		t.Fatalf("recording state = %d, want sealed unknown", recorder.state)
	}
	if _, err := recording.Submit(); !errors.Is(err, ErrDeviceUnavailable) {
		t.Fatalf("Submit error = %v, want ErrDeviceUnavailable", err)
	}
	if err := slot.Write(make([]byte, 8)); !errors.Is(err, ErrDeviceUnavailable) {
		t.Fatalf("Write error = %v, want ErrDeviceUnavailable", err)
	}
	if err := recording.Close(); !errors.Is(err, ErrDeviceUnavailable) {
		t.Fatalf("Recording.Close error = %v, want ErrDeviceUnavailable", err)
	}
	if _, err := submission.Timestamps(recording); !errors.Is(err, waitErr) {
		t.Fatalf("Timestamps error = %v, want the latched wait failure", err)
	}
	if err := buffer.Close(); err == nil {
		t.Fatal("buffer closed while an unknown-completion recording retains it")
	}
	if err := device.Close(); err != nil {
		t.Fatalf("Device.Close: %v", err)
	}
	fixture.requireNoNativeLeaks(t)
	if err := recording.Close(); err != nil {
		t.Fatalf("Recording.Close after Device.Close: %v", err)
	}
}

func TestReusableRecordingRejectsMisuse(t *testing.T) {
	fixture := newRecordingFixture(16)
	device := fixture.device
	buffer, err := device.NewBuffer(16)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	other := newRecordingFixture(16)
	foreignBuffer, err := other.device.NewBuffer(16)
	if err != nil {
		t.Fatalf("foreign NewBuffer: %v", err)
	}

	oneShot, err := device.NewRecorder()
	if err != nil {
		t.Fatalf("NewRecorder: %v", err)
	}
	if _, err := oneShot.UploadSlot(buffer, 0, 4); err == nil {
		t.Fatal("upload slot recorded into a one-shot recorder")
	}
	if err := oneShot.Close(); err != nil {
		t.Fatalf("Recorder.Close: %v", err)
	}

	recorder, err := device.NewReusableRecorder()
	if err != nil {
		t.Fatalf("NewReusableRecorder: %v", err)
	}
	// A fixed upload in a reusable recording would be copied from host memory
	// again on every submission.
	if err := recorder.Upload(buffer, 0, []byte{1, 2, 3, 4}); err == nil {
		t.Fatal("reusable recorder accepted a fixed upload")
	}
	if err := recorder.UploadRegions(UploadRegion{Buffer: buffer, Data: []byte{1}}); err == nil {
		t.Fatal("reusable recorder accepted fixed upload regions")
	}
	if recorder.state != recorderRecording {
		t.Fatalf("state after refused uploads = %d, want recording", recorder.state)
	}
	slotErrors := []struct {
		name   string
		buffer *Buffer
		offset uint64
		size   uint64
	}{
		{name: "nil buffer", buffer: nil, size: 4},
		{name: "foreign buffer", buffer: foreignBuffer, size: 4},
		{name: "zero size", buffer: buffer, size: 0},
		{name: "past end", buffer: buffer, offset: 12, size: 8},
	}
	for _, test := range slotErrors {
		if _, err := recorder.UploadSlot(test.buffer, test.offset, test.size); err == nil {
			t.Fatalf("%s: UploadSlot succeeded", test.name)
		}
	}
	if got := idleTransferCountForTest(device); got != 0 || *fixture.created != 1 {
		t.Fatalf("rejected slots acquired staging: idle=%d created=%d", got, *fixture.created)
	}
	slot, err := recorder.UploadSlot(buffer, 4, 8)
	if err != nil {
		t.Fatalf("UploadSlot: %v", err)
	}
	if slot.Size() != 8 {
		t.Fatalf("slot Size = %d, want 8", slot.Size())
	}
	for _, length := range []int{0, 7, 9} {
		if err := slot.Write(make([]byte, length)); err == nil {
			t.Fatalf("slot accepted a %d-byte write", length)
		}
	}
	if err := slot.Write(make([]byte, 8)); err != nil {
		t.Fatalf("Write before Seal: %v", err)
	}
	if err := recorder.TimestampBegin("open"); err != nil {
		t.Fatalf("TimestampBegin: %v", err)
	}
	if _, err := recorder.Seal(); err == nil {
		t.Fatal("Seal succeeded with an open timestamp span")
	}
	if err := recorder.TimestampEnd("open"); err != nil {
		t.Fatalf("TimestampEnd: %v", err)
	}
	recording, err := recorder.Seal()
	if err != nil {
		t.Fatalf("Seal: %v", err)
	}
	if _, err := recorder.Seal(); err == nil {
		t.Fatal("recorder sealed twice")
	}
	if err := recorder.Barrier(buffer); err == nil {
		t.Fatal("sealed recorder accepted a command")
	}
	if err := recorder.Close(); err != nil || recorder.state != recorderSealed {
		t.Fatalf("Recorder.Close after Seal = %v with state %d, want a no-op", err, recorder.state)
	}

	var nilSlot *UploadSlot
	if err := nilSlot.Write(nil); err == nil || nilSlot.Size() != 0 {
		t.Fatal("nil upload slot accepted a write or reported a size")
	}
	var nilRecording *Recording
	if _, err := nilRecording.Submit(); err == nil {
		t.Fatal("nil recording submitted")
	}
	if err := nilRecording.Close(); err != nil {
		t.Fatalf("nil Recording.Close: %v", err)
	}

	aborted, err := device.NewReusableRecorder()
	if err != nil {
		t.Fatalf("second NewReusableRecorder: %v", err)
	}
	abortedSlot, err := aborted.UploadSlot(buffer, 0, 4)
	if err != nil {
		t.Fatalf("second UploadSlot: %v", err)
	}
	if err := aborted.Close(); err != nil {
		t.Fatalf("Recorder.Close: %v", err)
	}
	if err := abortedSlot.Write(make([]byte, 4)); err == nil {
		t.Fatal("slot of a closed recorder accepted a write")
	}

	if err := recording.Close(); err != nil {
		t.Fatalf("Recording.Close: %v", err)
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("buffer Close: %v", err)
	}
	device.drainTransferPool(device.state)
}

func TestRecorderSealEndFailureReleasesRecording(t *testing.T) {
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
	endErr := errors.New("injected seal end failure")
	fixture.endErr = endErr
	if _, err := recorder.Seal(); !errors.Is(err, endErr) {
		t.Fatalf("Seal error = %v, want end failure", err)
	}
	if recorder.state != recorderClosed {
		t.Fatalf("state after failed Seal = %d, want released", recorder.state)
	}
	if err := slot.Write(make([]byte, 8)); err == nil {
		t.Fatal("slot of a failed Seal accepted a write")
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("buffer Close after failed Seal: %v", err)
	}
	if got := idleTransferCountForTest(device); got != 1 {
		t.Fatalf("idle transfers = %d, want the slot staging returned", got)
	}
	if commands, _ := idleCommandResourceCounts(device); commands != 1 {
		t.Fatalf("idle command resources = %d, want the reset command buffer", commands)
	}
	device.drainTransferPool(device.state)
}

// openRecordingTestDevice opens a direct Vulkan device or skips the test.
func openRecordingTestDevice(t *testing.T) *Device {
	t.Helper()
	device, err := Open()
	if err != nil {
		t.Skipf("direct Vulkan device unavailable: %v", err)
	}
	t.Cleanup(func() {
		if err := device.Close(); err != nil {
			t.Errorf("Device.Close: %v", err)
		}
	})
	return device
}

// newInPlaceDoubleKernel builds the 64-element in-place doubling kernel bound
// to buffer.
func newInPlaceDoubleKernel(t *testing.T, device *Device, buffer *Buffer) (*Kernel, *BindingSet) {
	t.Helper()
	kernel, err := device.NewKernel(KernelOptions{
		WGSL:     testshaders.InPlaceDouble,
		Bindings: []BindingLayout{{Binding: 0, Access: BufferReadWrite}},
	})
	if err != nil {
		t.Fatalf("NewKernel: %v", err)
	}
	t.Cleanup(func() { _ = kernel.Close() })
	bindings, err := kernel.NewBindings(BindBuffer(0, buffer))
	if err != nil {
		t.Fatalf("NewBindings: %v", err)
	}
	t.Cleanup(func() { _ = bindings.Close() })
	return kernel, bindings
}

func TestRecordingReplaysUploadSlotDispatchAndDownloadDirectVulkan(t *testing.T) {
	device := openRecordingTestDevice(t)
	buffer, err := device.NewBuffer(64 * 4)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	t.Cleanup(func() { _ = buffer.Close() })
	kernel, bindings := newInPlaceDoubleKernel(t, device, buffer)

	recorder, err := device.NewReusableRecorder()
	if err != nil {
		t.Fatalf("NewReusableRecorder: %v", err)
	}
	slot, err := recorder.UploadSlot(buffer, 0, 64*4)
	if err != nil {
		t.Fatalf("UploadSlot: %v", err)
	}
	if err := recorder.Dispatch(kernel, bindings, Workgroups{X: 1, Y: 1, Z: 1}); err != nil {
		t.Fatalf("Dispatch: %v", err)
	}
	output := make([]byte, 64*4)
	if err := recorder.Download(buffer, 0, output); err != nil {
		t.Fatalf("Download: %v", err)
	}
	recording, err := recorder.Seal()
	if err != nil {
		t.Fatalf("Seal: %v", err)
	}
	t.Cleanup(func() { _ = recording.Close() })

	for submit := range 3 {
		values := make([]float32, 64)
		for index := range values {
			values[index] = float32(index + 1 + 100*submit)
		}
		if err := slot.Write(encodeFloat32s(values)); err != nil {
			t.Fatalf("submit %d Write: %v", submit, err)
		}
		submission, err := recording.Submit()
		if err != nil {
			t.Fatalf("submit %d: %v", submit, err)
		}
		if err := submission.Wait(); err != nil {
			t.Fatalf("submit %d Wait: %v", submit, err)
		}
		for index, got := range decodeFloat32s(output) {
			if want := values[index] * 2; got != want {
				t.Fatalf("submit %d value[%d] = %v, want %v", submit, index, got, want)
			}
		}
	}
	if err := bindings.Close(); err == nil {
		t.Fatal("binding set closed while a recording uses it")
	}
	if err := buffer.Close(); err == nil {
		t.Fatal("buffer closed while a recording uses it")
	}
	if err := recording.Close(); err != nil {
		t.Fatalf("Recording.Close: %v", err)
	}
	if err := bindings.Close(); err != nil {
		t.Fatalf("bindings Close after Recording.Close: %v", err)
	}
}

func TestRecordingReplaysDeviceWrittenIndirectCountsDirectVulkan(t *testing.T) {
	device := openRecordingTestDevice(t)
	const elements = 128
	control, err := device.NewBuffer(4 * 4)
	if err != nil {
		t.Fatalf("control NewBuffer: %v", err)
	}
	t.Cleanup(func() { _ = control.Close() })
	arguments, err := device.NewBuffer(DispatchIndirectCommandSize)
	if err != nil {
		t.Fatalf("arguments NewBuffer: %v", err)
	}
	t.Cleanup(func() { _ = arguments.Close() })
	values, err := device.NewBuffer(elements * 4)
	if err != nil {
		t.Fatalf("values NewBuffer: %v", err)
	}
	t.Cleanup(func() { _ = values.Close() })
	writer, err := device.NewKernel(KernelOptions{
		WGSL: testshaders.IndirectArguments,
		Bindings: []BindingLayout{
			{Binding: 0, Access: BufferReadOnly},
			{Binding: 1, Access: BufferReadWrite},
		},
	})
	if err != nil {
		t.Fatalf("writer NewKernel: %v", err)
	}
	t.Cleanup(func() { _ = writer.Close() })
	consumer, err := device.NewKernel(KernelOptions{
		WGSL:     testshaders.IndirectDouble,
		Bindings: []BindingLayout{{Binding: 0, Access: BufferReadWrite}},
	})
	if err != nil {
		t.Fatalf("consumer NewKernel: %v", err)
	}
	t.Cleanup(func() { _ = consumer.Close() })
	writerBindings, err := writer.NewBindings(BindBuffer(0, control), BindBuffer(1, arguments))
	if err != nil {
		t.Fatalf("writer NewBindings: %v", err)
	}
	t.Cleanup(func() { _ = writerBindings.Close() })
	consumerBindings, err := consumer.NewBindings(BindBuffer(0, values))
	if err != nil {
		t.Fatalf("consumer NewBindings: %v", err)
	}
	t.Cleanup(func() { _ = consumerBindings.Close() })

	recorder, err := device.NewReusableRecorder()
	if err != nil {
		t.Fatalf("NewReusableRecorder: %v", err)
	}
	controlSlot, err := recorder.UploadSlot(control, 0, 16)
	if err != nil {
		t.Fatalf("control UploadSlot: %v", err)
	}
	valuesSlot, err := recorder.UploadSlot(values, 0, elements*4)
	if err != nil {
		t.Fatalf("values UploadSlot: %v", err)
	}
	if err := recorder.Dispatch(writer, writerBindings, Workgroups{X: 1, Y: 1, Z: 1}); err != nil {
		t.Fatalf("writer Dispatch: %v", err)
	}
	if err := recorder.DispatchIndirect(consumer, consumerBindings, arguments, 0); err != nil {
		t.Fatalf("DispatchIndirect: %v", err)
	}
	results := make([]byte, elements*4)
	if err := recorder.Download(values, 0, results); err != nil {
		t.Fatalf("values Download: %v", err)
	}
	recordedArguments := make([]byte, DispatchIndirectCommandSize)
	if err := recorder.Download(arguments, 0, recordedArguments); err != nil {
		t.Fatalf("arguments Download: %v", err)
	}
	recording, err := recorder.Seal()
	if err != nil {
		t.Fatalf("Seal: %v", err)
	}
	t.Cleanup(func() { _ = recording.Close() })

	initial := make([]float32, elements)
	for index := range initial {
		initial[index] = float32(index + 1)
	}
	encodedInitial := encodeFloat32s(initial)
	// The writer sizes the dispatch from the uploaded count, so a zero count
	// must dispatch nothing and later counts must take effect on replay.
	for submit, count := range []uint32{0, 64, 128, 0} {
		counts := make([]byte, 16)
		binary.LittleEndian.PutUint32(counts, count)
		if err := controlSlot.Write(counts); err != nil {
			t.Fatalf("submit %d control Write: %v", submit, err)
		}
		if err := valuesSlot.Write(encodedInitial); err != nil {
			t.Fatalf("submit %d values Write: %v", submit, err)
		}
		submission, err := recording.Submit()
		if err != nil {
			t.Fatalf("submit %d: %v", submit, err)
		}
		if err := submission.Wait(); err != nil {
			t.Fatalf("submit %d Wait: %v", submit, err)
		}
		groups := (count + 63) / 64
		if got := binary.LittleEndian.Uint32(recordedArguments); got != groups {
			t.Fatalf("submit %d device-written group count = %d, want %d", submit, got, groups)
		}
		for index, got := range decodeFloat32s(results) {
			want := initial[index]
			if uint32(index) < groups*64 {
				want *= 2
			}
			if got != want {
				t.Fatalf("submit %d count %d value[%d] = %v, want %v", submit, count, index, got, want)
			}
		}
	}
}

func TestDeviceSubmitFeedsRecordingFromOneShotDirectVulkan(t *testing.T) {
	device := openRecordingTestDevice(t)
	buffer, err := device.NewBuffer(64 * 4)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	t.Cleanup(func() { _ = buffer.Close() })
	kernel, bindings := newInPlaceDoubleKernel(t, device, buffer)

	recorder, err := device.NewReusableRecorder()
	if err != nil {
		t.Fatalf("NewReusableRecorder: %v", err)
	}
	if err := recorder.Dispatch(kernel, bindings, Workgroups{X: 1, Y: 1, Z: 1}); err != nil {
		t.Fatalf("Dispatch: %v", err)
	}
	output := make([]byte, 64*4)
	if err := recorder.Download(buffer, 0, output); err != nil {
		t.Fatalf("Download: %v", err)
	}
	recording, err := recorder.Seal()
	if err != nil {
		t.Fatalf("Seal: %v", err)
	}
	t.Cleanup(func() { _ = recording.Close() })

	values := make([]float32, 64)
	for index := range values {
		values[index] = float32(index + 1)
	}
	prepare, err := device.NewRecorder()
	if err != nil {
		t.Fatalf("NewRecorder: %v", err)
	}
	if err := prepare.Upload(buffer, 0, encodeFloat32s(values)); err != nil {
		t.Fatalf("Upload: %v", err)
	}
	// The one-shot upload runs ahead of the recording in the first submission
	// only. The second submission replays the recording alone on the doubled
	// contents, so it must quadruple the original values.
	prepared := sealForTest(t, prepare)
	t.Cleanup(func() { _ = prepared.Close() })
	first, err := device.Submit(prepared, recording)
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	if err := first.Wait(); err != nil {
		t.Fatalf("first Wait: %v", err)
	}
	for index, got := range decodeFloat32s(output) {
		if want := values[index] * 2; got != want {
			t.Fatalf("first value[%d] = %v, want %v", index, got, want)
		}
	}
	second, err := recording.Submit()
	if err != nil {
		t.Fatalf("second Submit: %v", err)
	}
	if err := second.Wait(); err != nil {
		t.Fatalf("second Wait: %v", err)
	}
	for index, got := range decodeFloat32s(output) {
		if want := values[index] * 4; got != want {
			t.Fatalf("second value[%d] = %v, want %v", index, got, want)
		}
	}
}

func TestRecordingTimestampsPerSubmissionDirectVulkan(t *testing.T) {
	device := openRecordingTestDevice(t)
	buffer, err := device.NewBuffer(4096)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	t.Cleanup(func() { _ = buffer.Close() })
	recorder, err := device.NewReusableRecorder()
	if err != nil {
		t.Fatalf("NewReusableRecorder: %v", err)
	}
	if err := recorder.TimestampBegin("round-trip"); err != nil {
		t.Fatalf("TimestampBegin: %v", err)
	}
	slot, err := recorder.UploadSlot(buffer, 0, 4096)
	if err != nil {
		t.Fatalf("UploadSlot: %v", err)
	}
	output := make([]byte, 4096)
	if err := recorder.Download(buffer, 0, output); err != nil {
		t.Fatalf("Download: %v", err)
	}
	if err := recorder.TimestampEnd("round-trip"); err != nil {
		t.Fatalf("TimestampEnd: %v", err)
	}
	recording, err := recorder.Seal()
	if err != nil {
		t.Fatalf("Seal: %v", err)
	}
	t.Cleanup(func() { _ = recording.Close() })

	for submit := range 2 {
		input := bytes.Repeat([]byte{byte(submit*31 + 7)}, 4096)
		if err := slot.Write(input); err != nil {
			t.Fatalf("submit %d Write: %v", submit, err)
		}
		submission, err := recording.Submit()
		if err != nil {
			t.Fatalf("submit %d: %v", submit, err)
		}
		if err := submission.Wait(); err != nil {
			t.Fatalf("submit %d Wait: %v", submit, err)
		}
		if !bytes.Equal(output, input) {
			t.Fatalf("submit %d round trip differs", submit)
		}
		spans, err := submission.Timestamps(recording)
		if errors.Is(err, ErrTimestampsUnsupported) {
			t.Skip("device timestamps unsupported; degrade verified")
		}
		if err != nil {
			t.Fatalf("submit %d Timestamps: %v", submit, err)
		}
		if len(spans) != 1 || spans[0].Label != "round-trip" || spans[0].Duration < 0 {
			t.Fatalf("submit %d spans = %v, want one non-negative round-trip span", submit, spans)
		}
		t.Logf("submit %d GPU round-trip span: %v", submit, spans[0].Duration)
	}
}
