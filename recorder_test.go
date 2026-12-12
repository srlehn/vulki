package vulki

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"reflect"
	"slices"
	"testing"
	"unsafe"

	"github.com/srlehn/vulki/internal/testshaders"
	"github.com/srlehn/vulki/vk"
)

func TestRecorderBatchesUpdateAndDispatchesDirectVulkan(t *testing.T) {
	device, err := Open()
	if err != nil {
		t.Skipf("direct Vulkan device unavailable: %v", err)
	}
	defer device.Close()
	buffer, err := device.NewBuffer(64 * 4)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	defer buffer.Close()
	kernel, err := device.NewKernel(KernelOptions{
		WGSL:     testshaders.InPlaceDouble,
		Bindings: []BindingLayout{{Binding: 0, Access: BufferReadWrite}},
	})
	if err != nil {
		t.Fatalf("NewKernel: %v", err)
	}
	defer kernel.Close()
	bindings, err := kernel.NewBindings(BindBuffer(0, buffer))
	if err != nil {
		t.Fatalf("NewBindings: %v", err)
	}
	defer bindings.Close()
	recorder, err := device.NewRecorder()
	if err != nil {
		t.Fatalf("NewRecorder: %v", err)
	}
	defer recorder.Close()

	values := make([]float32, 64)
	for index := range values {
		values[index] = float32(index + 1)
	}
	if err := recorder.Update(buffer, 0, encodeFloat32s(values)); err != nil {
		t.Fatalf("Update: %v", err)
	}
	if err := recorder.Dispatch(kernel, bindings, Workgroups{X: 1, Y: 1, Z: 1}); err != nil {
		t.Fatalf("first Dispatch: %v", err)
	}
	if err := recorder.Barrier(buffer); err != nil {
		t.Fatalf("Barrier: %v", err)
	}
	if err := recorder.Dispatch(kernel, bindings, Workgroups{X: 1, Y: 1, Z: 1}); err != nil {
		t.Fatalf("second Dispatch: %v", err)
	}
	if err := bindings.Close(); err == nil {
		t.Fatal("binding set closed while retained by recorder")
	}
	if err := submitAndWait(recorder); err != nil {
		t.Fatalf("submit and wait: %v", err)
	}
	if err := submitAndWait(recorder); err == nil {
		t.Fatal("second submit and wait succeeded")
	}

	encoded := make([]byte, 64*4)
	if err := buffer.Download(encoded); err != nil {
		t.Fatalf("Download: %v", err)
	}
	results := decodeFloat32s(encoded)
	for index, result := range results {
		if want := values[index] * 4; result != want {
			t.Fatalf("result[%d] = %v, want %v", index, result, want)
		}
	}
}

func TestRecorderArbitraryUploadAndDownloadDirectVulkan(t *testing.T) {
	device, err := Open()
	if err != nil {
		t.Skipf("direct Vulkan device unavailable: %v", err)
	}
	defer device.Close()
	buffer, err := device.NewBuffer(70200)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	defer buffer.Close()
	recorder, err := device.NewRecorder()
	if err != nil {
		t.Fatalf("NewRecorder: %v", err)
	}
	defer recorder.Close()

	input := make([]byte, 70001)
	for index := range input {
		input[index] = byte(index*17 + 5)
	}
	patch := make([]byte, 127)
	for index := range patch {
		patch[index] = byte(index*29 + 11)
	}
	want := append(append(make([]byte, 0, len(input)+len(patch)), input...), patch...)
	if err := recorder.Upload(buffer, 3, input); err != nil {
		t.Fatalf("first Upload: %v", err)
	}
	if err := recorder.Upload(buffer, 3+uint64(len(input)), patch); err != nil {
		t.Fatalf("second Upload: %v", err)
	}
	clear(input)
	clear(patch)
	output := make([]byte, len(want))
	if err := recorder.Download(buffer, 3, output); err != nil {
		t.Fatalf("Download: %v", err)
	}
	if err := submitAndWait(recorder); err != nil {
		t.Fatalf("submit and wait: %v", err)
	}
	if !bytes.Equal(output, want) {
		t.Fatal("recorded arbitrary-size round trip differs")
	}
}

func TestRecorderUploadRegionsFeedDispatchDirectVulkan(t *testing.T) {
	device, err := Open()
	if err != nil {
		t.Skipf("direct Vulkan device unavailable: %v", err)
	}
	defer device.Close()
	buffer, err := device.NewBuffer(64 * 4)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	defer buffer.Close()
	kernel, err := device.NewKernel(KernelOptions{
		WGSL:     testshaders.InPlaceDouble,
		Bindings: []BindingLayout{{Binding: 0, Access: BufferReadWrite}},
	})
	if err != nil {
		t.Fatalf("NewKernel: %v", err)
	}
	defer kernel.Close()
	bindings, err := kernel.NewBindings(BindBuffer(0, buffer))
	if err != nil {
		t.Fatalf("NewBindings: %v", err)
	}
	defer bindings.Close()
	recorder, err := device.NewRecorder()
	if err != nil {
		t.Fatalf("NewRecorder: %v", err)
	}
	defer recorder.Close()

	values := make([]float32, 64)
	for index := range values {
		values[index] = float32(index + 1)
	}
	encoded := encodeFloat32s(values)
	// Two disjoint regions in one batch feed the dispatch that reads both, so a
	// barrier covering only one of them would show up as a stale half.
	if err := recorder.UploadRegions(
		UploadRegion{Buffer: buffer, Offset: 128, Data: encoded[128:]},
		UploadRegion{Buffer: buffer, Offset: 0, Data: encoded[:128]},
	); err != nil {
		t.Fatalf("UploadRegions: %v", err)
	}
	if err := recorder.Dispatch(kernel, bindings, Workgroups{X: 1, Y: 1, Z: 1}); err != nil {
		t.Fatalf("Dispatch: %v", err)
	}
	output := make([]byte, len(encoded))
	if err := recorder.Download(buffer, 0, output); err != nil {
		t.Fatalf("Download: %v", err)
	}
	if err := submitAndWait(recorder); err != nil {
		t.Fatalf("submit and wait: %v", err)
	}
	for index, got := range decodeFloat32s(output) {
		if got != values[index]*2 {
			t.Fatalf("value %d = %v, want %v", index, got, values[index]*2)
		}
	}
}

func TestRecorderFillAndCopyDirectVulkan(t *testing.T) {
	device, err := Open()
	if err != nil {
		t.Skipf("direct Vulkan device unavailable: %v", err)
	}
	defer device.Close()

	const size = 256
	source, err := device.NewBuffer(size)
	if err != nil {
		t.Fatalf("source NewBuffer: %v", err)
	}
	defer source.Close()
	destination, err := device.NewBuffer(size)
	if err != nil {
		t.Fatalf("destination NewBuffer: %v", err)
	}
	defer destination.Close()

	initial := make([]byte, size)
	for index := range initial {
		initial[index] = byte(index*7 + 3)
	}
	recorder, err := device.NewRecorder()
	if err != nil {
		t.Fatalf("NewRecorder: %v", err)
	}
	defer recorder.Close()
	if err := recorder.Upload(source, 0, initial); err != nil {
		t.Fatalf("Upload: %v", err)
	}
	// Clear a counter-sized window on the device, then copy the whole buffer.
	if err := recorder.Fill(source, 64, 32, 0xa1b2c3d4); err != nil {
		t.Fatalf("Fill: %v", err)
	}
	if err := recorder.Fill(destination, 0, size, 0xffffffff); err != nil {
		t.Fatalf("destination Fill: %v", err)
	}
	if err := recorder.Copy(destination, 8, source, 0, size-8); err != nil {
		t.Fatalf("Copy: %v", err)
	}
	filled := make([]byte, size)
	copied := make([]byte, size)
	if err := recorder.Download(source, 0, filled); err != nil {
		t.Fatalf("source Download: %v", err)
	}
	if err := recorder.Download(destination, 0, copied); err != nil {
		t.Fatalf("destination Download: %v", err)
	}
	if err := submitAndWait(recorder); err != nil {
		t.Fatalf("submit and wait: %v", err)
	}

	want := append([]byte(nil), initial...)
	for offset := 64; offset < 96; offset += 4 {
		binary.LittleEndian.PutUint32(want[offset:], 0xa1b2c3d4)
	}
	if !bytes.Equal(filled, want) {
		t.Fatal("recorded fill did not produce the expected buffer contents")
	}
	wantCopy := append([]byte{0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff}, want[:size-8]...)
	if !bytes.Equal(copied, wantCopy) {
		t.Fatal("recorded copy did not produce the expected buffer contents")
	}
}

func TestRecorderDispatchIndirectDirectVulkan(t *testing.T) {
	device, err := Open()
	if err != nil {
		t.Skipf("direct Vulkan device unavailable: %v", err)
	}
	defer device.Close()

	const elements = 128
	control, err := device.NewBuffer(4 * 4)
	if err != nil {
		t.Fatalf("control NewBuffer: %v", err)
	}
	defer control.Close()
	arguments, err := device.NewBuffer(DispatchIndirectCommandSize)
	if err != nil {
		t.Fatalf("arguments NewBuffer: %v", err)
	}
	defer arguments.Close()
	values, err := device.NewBuffer(elements * 4)
	if err != nil {
		t.Fatalf("values NewBuffer: %v", err)
	}
	defer values.Close()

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
	defer writer.Close()
	consumer, err := device.NewKernel(KernelOptions{
		WGSL:     testshaders.IndirectDouble,
		Bindings: []BindingLayout{{Binding: 0, Access: BufferReadWrite}},
	})
	if err != nil {
		t.Fatalf("consumer NewKernel: %v", err)
	}
	defer consumer.Close()
	writerBindings, err := writer.NewBindings(BindBuffer(0, control), BindBuffer(1, arguments))
	if err != nil {
		t.Fatalf("writer NewBindings: %v", err)
	}
	defer writerBindings.Close()
	consumerBindings, err := consumer.NewBindings(BindBuffer(0, values))
	if err != nil {
		t.Fatalf("consumer NewBindings: %v", err)
	}
	defer consumerBindings.Close()

	// The producing kernel sizes the dispatch from a device-side count of 64
	// elements, so exactly the first workgroup of 64 values must be doubled.
	initial := make([]float32, elements)
	for index := range initial {
		initial[index] = float32(index + 1)
	}
	recorder, err := device.NewRecorder()
	if err != nil {
		t.Fatalf("NewRecorder: %v", err)
	}
	defer recorder.Close()
	count := make([]byte, 16)
	binary.LittleEndian.PutUint32(count, 64)
	if err := recorder.Update(control, 0, count); err != nil {
		t.Fatalf("control Update: %v", err)
	}
	if err := recorder.Upload(values, 0, encodeFloat32s(initial)); err != nil {
		t.Fatalf("values Upload: %v", err)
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
	if err := submitAndWait(recorder); err != nil {
		t.Fatalf("submit and wait: %v", err)
	}

	for index, want := range []uint32{1, 1, 1} {
		if got := binary.LittleEndian.Uint32(recordedArguments[index*4:]); got != want {
			t.Fatalf("device-written group count %d = %d, want %d", index, got, want)
		}
	}
	decoded := decodeFloat32s(results)
	for index, got := range decoded {
		want := initial[index]
		if index < 64 {
			want *= 2
		}
		if got != want {
			t.Fatalf("value[%d] = %v, want %v", index, got, want)
		}
	}
}

func TestRecorderRejectsInvalidUpdatesBeforeBackend(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	buffer, err := device.NewBuffer(16)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	recorder := &Recorder{device: device, state: recorderRecording}
	tests := []struct {
		name   string
		offset uint64
		data   []byte
	}{
		{name: "offset alignment", offset: 2, data: make([]byte, 4)},
		{name: "size alignment", data: make([]byte, 3)},
		{name: "bounds", offset: 12, data: make([]byte, 8)},
		{name: "maximum", data: make([]byte, 65540)},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if err := recorder.Update(buffer, test.offset, test.data); err == nil {
				t.Fatal("invalid update succeeded")
			}
		})
	}
}

func TestRecorderRejectsInvalidTransfersBeforeBackend(t *testing.T) {
	first, _, firstCreates := fakeBufferDevice("")
	second, _, _ := fakeBufferDevice("")
	buffer, err := first.NewBuffer(16)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	other, err := second.NewBuffer(16)
	if err != nil {
		t.Fatalf("other NewBuffer: %v", err)
	}
	defer other.Close()
	recorder := &Recorder{device: first, state: recorderRecording}
	tests := []struct {
		name string
		call func() error
	}{
		{name: "nil upload", call: func() error { return recorder.Upload(nil, 0, []byte{1}) }},
		{name: "wrong owner upload", call: func() error { return recorder.Upload(other, 0, []byte{1}) }},
		{name: "upload bounds", call: func() error { return recorder.Upload(buffer, 15, []byte{1, 2}) }},
		{name: "nil download", call: func() error { return recorder.Download(nil, 0, make([]byte, 1)) }},
		{name: "wrong owner download", call: func() error { return recorder.Download(other, 0, make([]byte, 1)) }},
		{name: "download bounds", call: func() error { return recorder.Download(buffer, 17, nil) }},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if err := test.call(); err == nil {
				t.Fatal("invalid transfer succeeded")
			}
		})
	}
	if got := *firstCreates; got != 1 {
		t.Fatalf("invalid transfers created %d buffers, want only storage buffer", got)
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := recorder.Upload(buffer, 0, nil); err == nil {
		t.Fatal("upload to closed buffer succeeded")
	}
	if err := recorder.Download(buffer, 0, nil); err == nil {
		t.Fatal("download from closed buffer succeeded")
	}
}

func TestRecorderUploadCleansFailedTransferAllocation(t *testing.T) {
	tests := []struct {
		failure string
		want    []string
	}{
		{failure: "staging-create"},
		{failure: "staging-memory-type", want: []string{"destroy-buffer:2"}},
		{failure: "staging-allocate", want: []string{"destroy-buffer:2"}},
		{failure: "staging-bind", want: []string{"destroy-buffer:2", "free-memory:2"}},
	}
	for _, test := range tests {
		t.Run(test.failure, func(t *testing.T) {
			device, events, _ := fakeBufferDevice(test.failure)
			buffer, err := device.NewBuffer(16)
			if err != nil {
				t.Fatalf("NewBuffer: %v", err)
			}
			defer buffer.Close()
			recorder := &Recorder{device: device, state: recorderRecording}
			if err := recorder.Upload(buffer, 0, []byte{1}); err == nil {
				t.Fatal("Upload succeeded")
			}
			if !reflect.DeepEqual(*events, test.want) {
				t.Fatalf("cleanup = %v, want %v", *events, test.want)
			}
		})
	}
}

func TestRecorderAbortReleasesTransferAndBuffer(t *testing.T) {
	device, events, _ := fakeBufferDevice("")
	buffer, err := device.NewBuffer(16)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	mapped := make([]byte, 16)
	device.state.ops.mapMemory = func(*vk.DeviceFuncs, vk.Device, vk.DeviceMemory, uint64, uint64) (unsafe.Pointer, error) {
		return unsafe.Pointer(&mapped[0]), nil
	}
	device.state.ops.unmapMemory = func(*vk.DeviceFuncs, vk.Device, vk.DeviceMemory) {}
	device.state.ops.bufferBarriers = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineStageFlags, vk.PipelineStageFlags, []vk.BufferMemoryBarrier) {
	}
	device.state.ops.copyBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, vk.Buffer, []vk.BufferCopy) {}
	recorder := &Recorder{device: device, state: recorderRecording}
	if err := recorder.Upload(buffer, 0, []byte{1, 2, 3}); err != nil {
		t.Fatalf("Upload: %v", err)
	}
	if err := buffer.Close(); err == nil {
		t.Fatal("buffer closed while retained by recorder")
	}
	if err := recorder.Close(); err != nil {
		t.Fatalf("Abort: %v", err)
	}
	if got := idleTransferCountForTest(device); got != 1 {
		t.Fatalf("idle transfers after Abort = %d, want 1", got)
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("buffer Close after Abort: %v", err)
	}
	want := []string{"destroy-buffer:1", "free-memory:1"}
	if !reflect.DeepEqual(*events, want) {
		t.Fatalf("cleanup = %v, want %v", *events, want)
	}
	device.drainTransferPool(device.state)
	want = append(want, "destroy-buffer:2", "free-memory:2")
	if !reflect.DeepEqual(*events, want) {
		t.Fatalf("cleanup after pool drain = %v, want %v", *events, want)
	}
}

func TestRecorderUploadCleansMapFailure(t *testing.T) {
	device, events, _ := fakeBufferDevice("")
	buffer, err := device.NewBuffer(16)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	defer buffer.Close()
	device.state.ops.mapMemory = func(*vk.DeviceFuncs, vk.Device, vk.DeviceMemory, uint64, uint64) (unsafe.Pointer, error) {
		return nil, errors.New("injected map failure")
	}
	recorder := &Recorder{device: device, state: recorderRecording}
	if err := recorder.Upload(buffer, 0, []byte{1}); err == nil {
		t.Fatal("Upload succeeded")
	}
	want := []string{"destroy-buffer:2", "free-memory:2"}
	if !reflect.DeepEqual(*events, want) {
		t.Fatalf("cleanup = %v, want %v", *events, want)
	}
}

// uploadRegionRecording captures what one batched upload recorded.
type uploadRegionRecording struct {
	order    []string
	barriers [][]vk.BufferMemoryBarrier
	copies   []recordedBufferCopy
	staging  []byte
	mapped   int
}

type recordedBufferCopy struct {
	source      vk.Buffer
	destination vk.Buffer
	regions     []vk.BufferCopy
}

// captureUploadRegions redirects the transfer operations of device into the
// returned recording, backing the staging mapping with real memory so that the
// bytes handed to the driver can be compared.
func captureUploadRegions(device *Device, stagingSize int) *uploadRegionRecording {
	recording := &uploadRegionRecording{staging: make([]byte, stagingSize)}
	device.state.ops.mapMemory = func(
		_ *vk.DeviceFuncs, _ vk.Device, _ vk.DeviceMemory, offset, size uint64,
	) (unsafe.Pointer, error) {
		recording.mapped++
		if offset != 0 || size > uint64(len(recording.staging)) {
			return nil, fmt.Errorf("unexpected mapping offset %d size %d", offset, size)
		}
		return unsafe.Pointer(&recording.staging[0]), nil
	}
	device.state.ops.unmapMemory = func(*vk.DeviceFuncs, vk.Device, vk.DeviceMemory) {}
	device.state.ops.bufferBarriers = func(
		_ *vk.DeviceFuncs, _ vk.CommandBuffer,
		_, _ vk.PipelineStageFlags, barriers []vk.BufferMemoryBarrier,
	) {
		recording.order = append(recording.order, "barrier")
		recording.barriers = append(recording.barriers, slices.Clone(barriers))
	}
	device.state.ops.copyBuffer = func(
		_ *vk.DeviceFuncs, _ vk.CommandBuffer, source, destination vk.Buffer, regions []vk.BufferCopy,
	) {
		recording.order = append(recording.order, "copy")
		recording.copies = append(recording.copies, recordedBufferCopy{
			source: source, destination: destination, regions: slices.Clone(regions),
		})
	}
	return recording
}

// flushRecordedBarriers records the recorder's pending barrier run, as its
// next command or Seal would, so a test can inspect the trailing barriers.
func flushRecordedBarriers(recorder *Recorder) {
	recorder.mu.Lock()
	defer recorder.mu.Unlock()
	recorder.flushBarriers(recorder.device.state)
}

// coversRanges reports whether barriers name exactly the given buffer ranges.
func coversRanges(barriers []vk.BufferMemoryBarrier, want [][3]uint64) bool {
	if len(barriers) != len(want) {
		return false
	}
	for index, barrier := range barriers {
		got := [3]uint64{uint64(barrier.Buffer), barrier.Offset, barrier.Size}
		if got != want[index] {
			return false
		}
	}
	return true
}

func TestRecorderUploadRegionsRecordsOneCopyPerDestination(t *testing.T) {
	device, _, createCount := fakeBufferDevice("")
	buffer, err := device.NewBuffer(64)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	recording := captureUploadRegions(device, 64)
	recorder := &Recorder{device: device, state: recorderRecording}

	head := []byte{1, 2, 3, 4}
	tail := []byte{5, 6, 7, 8, 9}
	if err := recorder.UploadRegions(
		UploadRegion{Buffer: buffer, Offset: 0, Data: head},
		UploadRegion{Buffer: buffer, Offset: 40},
		UploadRegion{Buffer: buffer, Offset: 16, Data: tail},
	); err != nil {
		t.Fatalf("UploadRegions: %v", err)
	}
	if !reflect.DeepEqual(recording.order, []string{"barrier", "copy"}) {
		t.Fatalf("order before the next command = %v, want the post-barrier still pending", recording.order)
	}
	flushRecordedBarriers(recorder)

	if !reflect.DeepEqual(recording.order, []string{"barrier", "copy", "barrier"}) {
		t.Fatalf("recorded order = %v", recording.order)
	}
	if len(recording.copies) != 1 {
		t.Fatalf("copy commands = %d, want one for a single destination", len(recording.copies))
	}
	copied := recording.copies[0]
	if copied.destination != buffer.buffer {
		t.Fatalf("copy destination = %d, want the buffer %d", copied.destination, buffer.buffer)
	}
	want := []vk.BufferCopy{
		{SrcOffset: 0, DstOffset: 0, Size: 4},
		{SrcOffset: 4, DstOffset: 16, Size: 5},
	}
	if !reflect.DeepEqual(copied.regions, want) {
		t.Fatalf("copy regions = %v, want %v", copied.regions, want)
	}
	if !bytes.Equal(recording.staging[:9], []byte{1, 2, 3, 4, 5, 6, 7, 8, 9}) {
		t.Fatalf("staging bytes = %v, want the regions packed in argument order", recording.staging[:9])
	}
	if recording.mapped != 1 {
		t.Fatalf("mappings = %d, want one for the batch", recording.mapped)
	}
	if got := len(recorder.transfers); got != 1 {
		t.Fatalf("staging leases = %d, want one for the batch", got)
	}
	if got := *createCount; got != 2 {
		t.Fatalf("buffer creations = %d, want the storage buffer and one staging resource", got)
	}
	ranges := [][3]uint64{{uint64(buffer.buffer), 0, 4}, {uint64(buffer.buffer), 16, 5}}
	if !coversRanges(recording.barriers[0], ranges) {
		t.Fatalf("pre-copy barriers = %v, want one per region", recording.barriers[0])
	}
	if !coversRanges(recording.barriers[1], ranges) {
		t.Fatalf("post-copy barriers = %v, want one per region", recording.barriers[1])
	}
	if recording.barriers[0][0].DstAccessMask&vk.AccessTransferWriteBit == 0 ||
		recording.barriers[1][0].SrcAccessMask&vk.AccessTransferWriteBit == 0 {
		t.Fatal("batched upload barriers do not order the transfer write")
	}
	if len(recorder.resources) != 1 || recorder.resources[0].access != submissionWrite {
		t.Fatalf("submission resources = %v, want one write entry", recorder.resources)
	}
	if err := buffer.Close(); err == nil {
		t.Fatal("buffer closed while retained by the recorder")
	}
	if err := recorder.Close(); err != nil {
		t.Fatalf("Abort: %v", err)
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("buffer Close after Abort: %v", err)
	}
}

func TestRecorderUploadRegionsGroupsCopiesByDestination(t *testing.T) {
	device, _, createCount := fakeBufferDevice("")
	first, err := device.NewBuffer(64)
	if err != nil {
		t.Fatalf("first NewBuffer: %v", err)
	}
	second, err := device.NewBuffer(64)
	if err != nil {
		t.Fatalf("second NewBuffer: %v", err)
	}
	recording := captureUploadRegions(device, 64)
	recorder := &Recorder{device: device, state: recorderRecording}

	if err := recorder.UploadRegions(
		UploadRegion{Buffer: first, Offset: 0, Data: []byte{1, 2}},
		UploadRegion{Buffer: second, Offset: 8, Data: []byte{3, 4, 5}},
		UploadRegion{Buffer: first, Offset: 32, Data: []byte{6}},
	); err != nil {
		t.Fatalf("UploadRegions: %v", err)
	}
	flushRecordedBarriers(recorder)

	if !reflect.DeepEqual(recording.order, []string{"barrier", "copy", "copy", "barrier"}) {
		t.Fatalf("recorded order = %v, want one copy per destination between barriers", recording.order)
	}
	if got := len(recorder.transfers); got != 1 {
		t.Fatalf("staging leases = %d, want one for the batch", got)
	}
	if recording.mapped != 1 {
		t.Fatalf("mappings = %d, want one for the batch", recording.mapped)
	}
	if got := *createCount; got != 3 {
		t.Fatalf("buffer creations = %d, want two storage buffers and one staging resource", got)
	}
	if recording.copies[0].source != recording.copies[1].source {
		t.Fatal("destinations were fed from different staging buffers")
	}
	if recording.copies[0].destination != first.buffer || recording.copies[1].destination != second.buffer {
		t.Fatalf("copy destinations = %d and %d, want first-appearance order",
			recording.copies[0].destination, recording.copies[1].destination)
	}
	wantFirst := []vk.BufferCopy{
		{SrcOffset: 0, DstOffset: 0, Size: 2},
		{SrcOffset: 5, DstOffset: 32, Size: 1},
	}
	if !reflect.DeepEqual(recording.copies[0].regions, wantFirst) {
		t.Fatalf("first destination regions = %v, want %v", recording.copies[0].regions, wantFirst)
	}
	wantSecond := []vk.BufferCopy{{SrcOffset: 2, DstOffset: 8, Size: 3}}
	if !reflect.DeepEqual(recording.copies[1].regions, wantSecond) {
		t.Fatalf("second destination regions = %v, want %v", recording.copies[1].regions, wantSecond)
	}
	if !bytes.Equal(recording.staging[:6], []byte{1, 2, 3, 4, 5, 6}) {
		t.Fatalf("staging bytes = %v, want argument-order packing", recording.staging[:6])
	}
	ranges := [][3]uint64{
		{uint64(first.buffer), 0, 2},
		{uint64(first.buffer), 32, 1},
		{uint64(second.buffer), 8, 3},
	}
	if !coversRanges(recording.barriers[0], ranges) || !coversRanges(recording.barriers[1], ranges) {
		t.Fatalf("barriers = %v and %v, want every region on every destination",
			recording.barriers[0], recording.barriers[1])
	}
	if len(recorder.resources) != 2 {
		t.Fatalf("submission resources = %v, want one entry per destination", recorder.resources)
	}
	for _, resource := range recorder.resources {
		if resource.access != submissionWrite {
			t.Fatalf("destination access = %d, want a write", resource.access)
		}
	}
	if err := recorder.Close(); err != nil {
		t.Fatalf("Abort: %v", err)
	}
	if err := first.Close(); err != nil {
		t.Fatalf("first Close after Abort: %v", err)
	}
	if err := second.Close(); err != nil {
		t.Fatalf("second Close after Abort: %v", err)
	}
}

func TestRecorderUploadRegionsRejectsInvalidBatches(t *testing.T) {
	device, _, createCount := fakeBufferDevice("")
	other, _, _ := fakeBufferDevice("")
	buffer, err := device.NewBuffer(64)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	foreign, err := other.NewBuffer(64)
	if err != nil {
		t.Fatalf("foreign NewBuffer: %v", err)
	}
	defer foreign.Close()
	device.state.ops.mapMemory = func(
		*vk.DeviceFuncs, vk.Device, vk.DeviceMemory, uint64, uint64,
	) (unsafe.Pointer, error) {
		t.Fatal("rejected batch acquired staging")
		return nil, nil
	}
	device.state.ops.copyBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, vk.Buffer, []vk.BufferCopy) {
		t.Fatal("rejected batch reached the driver")
	}
	device.state.ops.bufferBarriers = func(
		*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineStageFlags, vk.PipelineStageFlags, []vk.BufferMemoryBarrier,
	) {
		t.Fatal("rejected batch recorded a barrier")
	}
	recorder := &Recorder{device: device, state: recorderRecording}
	tests := []struct {
		name    string
		regions []UploadRegion
	}{{
		name:    "nil buffer",
		regions: []UploadRegion{{Buffer: buffer, Data: []byte{1}}, {Data: []byte{2}}},
	}, {
		name:    "foreign buffer",
		regions: []UploadRegion{{Buffer: foreign, Data: []byte{1}}},
	}, {
		name:    "past the end",
		regions: []UploadRegion{{Buffer: buffer, Offset: 60, Data: make([]byte, 8)}},
	}, {
		name:    "empty region past the end",
		regions: []UploadRegion{{Buffer: buffer, Offset: 65}},
	}, {
		name: "identical ranges",
		regions: []UploadRegion{
			{Buffer: buffer, Offset: 8, Data: []byte{1, 2}},
			{Buffer: buffer, Offset: 8, Data: []byte{3, 4}},
		},
	}, {
		name: "partial overlap",
		regions: []UploadRegion{
			{Buffer: buffer, Offset: 0, Data: make([]byte, 10)},
			{Buffer: buffer, Offset: 8, Data: make([]byte, 4)},
		},
	}, {
		name: "partial overlap in reverse order",
		regions: []UploadRegion{
			{Buffer: buffer, Offset: 8, Data: make([]byte, 4)},
			{Buffer: buffer, Offset: 0, Data: make([]byte, 10)},
		},
	}}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if err := recorder.UploadRegions(test.regions...); err == nil {
				t.Fatal("invalid batch succeeded")
			}
		})
	}
	if got := *createCount; got != 1 {
		t.Fatalf("buffer creations = %d, want only the storage buffer", got)
	}
	if len(recorder.transfers) != 0 || len(recorder.buffers) != 0 {
		t.Fatalf("rejected batches left %d staging leases and %d buffer references",
			len(recorder.transfers), len(recorder.buffers))
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("Close after rejected batches: %v", err)
	}
}

func TestRecorderUploadRegionsIgnoresEmptyRegions(t *testing.T) {
	device, _, createCount := fakeBufferDevice("")
	buffer, err := device.NewBuffer(64)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	defer buffer.Close()
	recording := captureUploadRegions(device, 64)
	recorder := &Recorder{device: device, state: recorderRecording}

	if err := recorder.UploadRegions(); err != nil {
		t.Fatalf("empty batch: %v", err)
	}
	if err := recorder.UploadRegions(
		UploadRegion{Buffer: buffer, Offset: 0},
		UploadRegion{Buffer: buffer, Offset: 32, Data: []byte{}},
	); err != nil {
		t.Fatalf("all-empty batch: %v", err)
	}
	if len(recording.order) != 0 || len(recorder.transfers) != 0 {
		t.Fatalf("empty batches recorded %v and %d leases", recording.order, len(recorder.transfers))
	}
	if got := *createCount; got != 1 {
		t.Fatalf("buffer creations = %d, want no staging for empty batches", got)
	}

	if err := recorder.UploadRegions(
		UploadRegion{Buffer: buffer, Offset: 0},
		UploadRegion{Buffer: buffer, Offset: 4, Data: []byte{7, 8}},
		UploadRegion{Buffer: buffer, Offset: 16},
	); err != nil {
		t.Fatalf("mixed batch: %v", err)
	}
	flushRecordedBarriers(recorder)
	want := []vk.BufferCopy{{SrcOffset: 0, DstOffset: 4, Size: 2}}
	if len(recording.copies) != 1 || !reflect.DeepEqual(recording.copies[0].regions, want) {
		t.Fatalf("copy regions = %v, want only the non-empty region", recording.copies)
	}
	if len(recording.barriers[0]) != 1 || len(recording.barriers[1]) != 1 {
		t.Fatalf("barriers = %v, want one per recorded region", recording.barriers)
	}
	if err := recorder.Close(); err != nil {
		t.Fatalf("Abort: %v", err)
	}
}

func TestRecorderUploadRegionsReusesReservationAboveIdleBudget(t *testing.T) {
	device, events, createCount := fakeBufferDevice("")
	// One data slice used twice keeps the test allocation at half the batch.
	half := uint64(maxIdleTransferBytes/2) + 64
	total := 2 * half
	buffer, err := device.NewBuffer(total)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	if err := device.ReserveTransfer(TransferUpload, total); err != nil {
		t.Fatalf("ReserveTransfer: %v", err)
	}
	if got := *createCount; got != 2 {
		t.Fatalf("buffer creations after reserving = %d, want the storage buffer and the reservation", got)
	}
	device.state.ops.bufferBarriers = func(
		*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineStageFlags, vk.PipelineStageFlags, []vk.BufferMemoryBarrier,
	) {
	}
	device.state.ops.copyBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, vk.Buffer, []vk.BufferCopy) {}

	data := make([]byte, half)
	recorder := &Recorder{device: device, state: recorderRecording}
	if err := recorder.UploadRegions(
		UploadRegion{Buffer: buffer, Offset: 0, Data: data},
		UploadRegion{Buffer: buffer, Offset: half, Data: data},
	); err != nil {
		t.Fatalf("UploadRegions: %v", err)
	}
	if got := *createCount; got != 2 {
		t.Fatalf("buffer creations after the batch = %d, want the reservation reused", got)
	}
	if got := len(recorder.transfers); got != 1 {
		t.Fatalf("staging leases = %d, want one for the batch", got)
	}
	if err := recorder.Close(); err != nil {
		t.Fatalf("Abort: %v", err)
	}
	if len(*events) != 0 {
		t.Fatalf("cleanup events = %v, want the oversized reservation retained", *events)
	}

	// A later, smaller upload must best-fit into the still-held reservation
	// instead of allocating a second staging resource beside it.
	next := &Recorder{device: device, state: recorderRecording}
	if err := next.Upload(buffer, 0, data[:1024]); err != nil {
		t.Fatalf("later Upload: %v", err)
	}
	if got := *createCount; got != 2 {
		t.Fatalf("buffer creations after the smaller upload = %d, want the reservation reused", got)
	}
	if err := next.Close(); err != nil {
		t.Fatalf("later Abort: %v", err)
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	device.drainTransferPool(device.state)
}

func TestRecorderUploadRegionsCleansMapFailure(t *testing.T) {
	device, events, _ := fakeBufferDevice("")
	buffer, err := device.NewBuffer(64)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	defer buffer.Close()
	device.state.ops.mapMemory = func(
		*vk.DeviceFuncs, vk.Device, vk.DeviceMemory, uint64, uint64,
	) (unsafe.Pointer, error) {
		return nil, errors.New("injected map failure")
	}
	recorder := &Recorder{device: device, state: recorderRecording}
	if err := recorder.UploadRegions(
		UploadRegion{Buffer: buffer, Offset: 0, Data: []byte{1}},
		UploadRegion{Buffer: buffer, Offset: 8, Data: []byte{2}},
	); err == nil {
		t.Fatal("UploadRegions succeeded")
	}
	want := []string{"destroy-buffer:2", "free-memory:2"}
	if !reflect.DeepEqual(*events, want) {
		t.Fatalf("cleanup = %v, want %v", *events, want)
	}
	if len(recorder.transfers) != 0 || len(recorder.buffers) != 0 {
		t.Fatalf("failed batch left %d staging leases and %d buffer references",
			len(recorder.transfers), len(recorder.buffers))
	}
}

func TestRecorderInvalidationFailureDiscardsDownloadTransfer(t *testing.T) {
	invalidateErr := errors.New("injected invalidate failure")
	device, events, _ := fakeBufferDevice("")
	device.state.memory.MemoryTypes[1].PropertyFlags =
		vk.MemoryPropertyHostVisibleBit | vk.MemoryPropertyHostCachedBit
	device.state.nonCoherentAtomSize = 64
	buffer, err := device.NewBuffer(16)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	mapped := []byte{1, 2, 3, 4}
	destination := []byte{9, 9, 9, 9}
	unmapped := false
	device.state.ops.mapMemory = func(*vk.DeviceFuncs, vk.Device, vk.DeviceMemory, uint64, uint64) (unsafe.Pointer, error) {
		return unsafe.Pointer(&mapped[0]), nil
	}
	device.state.ops.unmapMemory = func(*vk.DeviceFuncs, vk.Device, vk.DeviceMemory) { unmapped = true }
	device.state.ops.invalidateMappedMemoryRanges = func(*vk.DeviceFuncs, vk.Device, []vk.MappedMemoryRange) error {
		return invalidateErr
	}
	device.state.ops.bufferBarriers = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineStageFlags, vk.PipelineStageFlags, []vk.BufferMemoryBarrier) {
	}
	device.state.ops.copyBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, vk.Buffer, []vk.BufferCopy) {}
	device.state.ops.endCommandBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer) error { return nil }
	device.state.ops.createFence = func(*vk.DeviceFuncs, vk.Device, *vk.FenceCreateInfo) (vk.Fence, error) {
		return 1, nil
	}
	device.state.ops.destroyFence = func(*vk.DeviceFuncs, vk.Device, vk.Fence) {}
	device.state.ops.queueSubmit = func(*vk.DeviceFuncs, vk.Queue, []vk.SubmitInfo, vk.Fence) error { return nil }
	device.state.ops.waitForFences = func(*vk.DeviceFuncs, vk.Device, []vk.Fence, bool, uint64) error { return nil }

	recorder := &Recorder{device: device, state: recorderRecording}
	if err := recorder.Download(buffer, 0, destination); err != nil {
		t.Fatalf("Download: %v", err)
	}
	err = submitAndWait(recorder)
	if !errors.Is(err, invalidateErr) {
		t.Fatalf("submit and wait error = %v, want invalidation failure", err)
	}
	if !unmapped {
		t.Fatal("download memory remained mapped after invalidation failure")
	}
	if !reflect.DeepEqual(destination, []byte{9, 9, 9, 9}) {
		t.Fatalf("destination changed after invalidation failure: %v", destination)
	}
	if got := idleTransferCountForTest(device); got != 0 {
		t.Fatalf("idle transfers after invalidation failure = %d, want 0", got)
	}
	want := []string{"destroy-buffer:2", "free-memory:2"}
	if !reflect.DeepEqual(*events, want) {
		t.Fatalf("cleanup = %v, want %v", *events, want)
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("buffer Close: %v", err)
	}
}

func TestRecorderMultipleUploadsHoldExclusiveTransferLeases(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	buffer, err := device.NewBuffer(16)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	mapped := make([]byte, 16)
	device.state.ops.mapMemory = func(*vk.DeviceFuncs, vk.Device, vk.DeviceMemory, uint64, uint64) (unsafe.Pointer, error) {
		return unsafe.Pointer(&mapped[0]), nil
	}
	device.state.ops.unmapMemory = func(*vk.DeviceFuncs, vk.Device, vk.DeviceMemory) {}
	device.state.ops.bufferBarriers = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineStageFlags, vk.PipelineStageFlags, []vk.BufferMemoryBarrier) {
	}
	device.state.ops.copyBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, vk.Buffer, []vk.BufferCopy) {}
	recorder := &Recorder{device: device, state: recorderRecording}
	if err := recorder.Upload(buffer, 0, []byte{1}); err != nil {
		t.Fatalf("first Upload: %v", err)
	}
	if err := recorder.Upload(buffer, 1, []byte{2}); err != nil {
		t.Fatalf("second Upload: %v", err)
	}
	if len(recorder.transfers) != 2 {
		t.Fatalf("recorder transfers = %d, want 2", len(recorder.transfers))
	}
	first := recorder.transfers[0].resource
	second := recorder.transfers[1].resource
	if first == second || first.buffer == second.buffer || first.memory == second.memory {
		t.Fatal("multiple uploads share an active transfer lease")
	}
	if err := recorder.Close(); err != nil {
		t.Fatalf("Abort: %v", err)
	}
	if got := idleTransferCountForTest(device); got != 2 {
		t.Fatalf("idle transfers after Abort = %d, want 2", got)
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("buffer Close: %v", err)
	}
	device.drainTransferPool(device.state)
}

func TestRecorderReusesTransfersAfterKnownCompletion(t *testing.T) {
	device, _, createCount := fakeBufferDevice("")
	buffer, err := device.NewBuffer(16)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	mapped := make([]byte, 16)
	device.state.ops.mapMemory = func(*vk.DeviceFuncs, vk.Device, vk.DeviceMemory, uint64, uint64) (unsafe.Pointer, error) {
		return unsafe.Pointer(&mapped[0]), nil
	}
	device.state.ops.unmapMemory = func(*vk.DeviceFuncs, vk.Device, vk.DeviceMemory) {}
	device.state.ops.bufferBarriers = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineStageFlags, vk.PipelineStageFlags, []vk.BufferMemoryBarrier) {
	}
	device.state.ops.copyBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, vk.Buffer, []vk.BufferCopy) {}
	device.state.ops.endCommandBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer) error { return nil }
	nextFence := vk.Fence(20)
	device.state.ops.createFence = func(*vk.DeviceFuncs, vk.Device, *vk.FenceCreateInfo) (vk.Fence, error) {
		nextFence++
		return nextFence, nil
	}
	device.state.ops.destroyFence = func(*vk.DeviceFuncs, vk.Device, vk.Fence) {}
	device.state.ops.queueSubmit = func(*vk.DeviceFuncs, vk.Queue, []vk.SubmitInfo, vk.Fence) error { return nil }
	device.state.ops.waitForFences = func(*vk.DeviceFuncs, vk.Device, []vk.Fence, bool, uint64) error { return nil }

	run := func() {
		t.Helper()
		recorder := &Recorder{device: device, state: recorderRecording}
		if err := recorder.Upload(buffer, 0, []byte{1, 2, 3, 4}); err != nil {
			t.Fatalf("Upload: %v", err)
		}
		destination := make([]byte, 4)
		if err := recorder.Download(buffer, 0, destination); err != nil {
			t.Fatalf("Download: %v", err)
		}
		if err := submitAndWait(recorder); err != nil {
			t.Fatalf("submit and wait: %v", err)
		}
	}

	run()
	if got := *createCount; got != 3 {
		t.Fatalf("creations after warmup = %d, want one storage and two transfer buffers", got)
	}
	run()
	if got := *createCount; got != 3 {
		t.Fatalf("warmed recorder created another transfer buffer: creations=%d", got)
	}
	if got := idleTransferCountForTest(device); got != 2 {
		t.Fatalf("idle transfers after repeated submission = %d, want 2", got)
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("buffer Close: %v", err)
	}
	device.drainTransferPool(device.state)
}

func TestRecorderSubmitFailureReturnsUnsubmittedTransfer(t *testing.T) {
	submitErr := errors.New("injected submit failure")
	device, _, _ := fakeBufferDevice("")
	buffer, err := device.NewBuffer(16)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	mapped := make([]byte, 16)
	device.state.ops.mapMemory = func(*vk.DeviceFuncs, vk.Device, vk.DeviceMemory, uint64, uint64) (unsafe.Pointer, error) {
		return unsafe.Pointer(&mapped[0]), nil
	}
	device.state.ops.unmapMemory = func(*vk.DeviceFuncs, vk.Device, vk.DeviceMemory) {}
	device.state.ops.bufferBarriers = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineStageFlags, vk.PipelineStageFlags, []vk.BufferMemoryBarrier) {
	}
	device.state.ops.copyBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, vk.Buffer, []vk.BufferCopy) {}
	device.state.ops.endCommandBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer) error { return nil }
	device.state.ops.createFence = func(*vk.DeviceFuncs, vk.Device, *vk.FenceCreateInfo) (vk.Fence, error) {
		return vk.Fence(12), nil
	}
	destroyedFences := 0
	device.state.ops.destroyFence = func(*vk.DeviceFuncs, vk.Device, vk.Fence) { destroyedFences++ }
	device.state.ops.queueSubmit = func(*vk.DeviceFuncs, vk.Queue, []vk.SubmitInfo, vk.Fence) error {
		return submitErr
	}

	recorder := &Recorder{device: device, state: recorderRecording}
	if err := recorder.Upload(buffer, 0, []byte{1}); err != nil {
		t.Fatalf("Upload: %v", err)
	}
	if err := submitAndWait(recorder); !errors.Is(err, submitErr) {
		t.Fatalf("submit and wait error = %v, want submit failure", err)
	}
	if recorder.state != recorderClosed {
		t.Fatalf("recorder state = %d, want aborted", recorder.state)
	}
	if destroyedFences != 1 {
		t.Fatalf("destroyed fences = %d, want 1", destroyedFences)
	}
	if got := idleTransferCountForTest(device); got != 1 {
		t.Fatalf("idle transfers after submit failure = %d, want 1", got)
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("buffer Close: %v", err)
	}
	device.drainTransferPool(device.state)
}

func TestRecorderWaitFailureRetainsResourcesUntilDeviceCleanup(t *testing.T) {
	waitErr := errors.New("injected wait failure")
	device, events, _ := fakeBufferDevice("")
	buffer, err := device.NewBuffer(16)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	mapped := make([]byte, 16)
	device.state.ops.mapMemory = func(*vk.DeviceFuncs, vk.Device, vk.DeviceMemory, uint64, uint64) (unsafe.Pointer, error) {
		return unsafe.Pointer(&mapped[0]), nil
	}
	device.state.ops.unmapMemory = func(*vk.DeviceFuncs, vk.Device, vk.DeviceMemory) {}
	device.state.ops.bufferBarriers = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineStageFlags, vk.PipelineStageFlags, []vk.BufferMemoryBarrier) {
	}
	device.state.ops.copyBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, vk.Buffer, []vk.BufferCopy) {}
	device.state.ops.endCommandBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer) error { return nil }
	device.state.ops.createFence = func(*vk.DeviceFuncs, vk.Device, *vk.FenceCreateInfo) (vk.Fence, error) {
		return vk.Fence(11), nil
	}
	destroyedFences := 0
	device.state.ops.destroyFence = func(*vk.DeviceFuncs, vk.Device, vk.Fence) { destroyedFences++ }
	device.state.ops.queueSubmit = func(*vk.DeviceFuncs, vk.Queue, []vk.SubmitInfo, vk.Fence) error { return nil }
	device.state.ops.waitForFences = func(*vk.DeviceFuncs, vk.Device, []vk.Fence, bool, uint64) error {
		return waitErr
	}
	destroyedPools := 0
	device.state.ops.destroyCommandPool = func(*vk.DeviceFuncs, vk.Device, vk.CommandPool) { destroyedPools++ }
	waitIdleCalls := 0
	destroyedDevices := 0
	device.state.deviceFns = &vk.DeviceFuncs{}
	device.state.hooks.deviceWaitIdle = func(*vk.DeviceFuncs, vk.Device) error {
		waitIdleCalls++
		return nil
	}
	device.state.hooks.destroyDevice = func(*vk.DeviceFuncs, vk.Device) { destroyedDevices++ }

	recorder := &Recorder{
		device:   device,
		commands: &commandResource{pool: vk.CommandPool(7), command: vk.CommandBuffer(9)},
		command:  vk.CommandBuffer(9),
		state:    recorderRecording,
	}
	recorder.childID, err = device.addChild(recorder)
	if err != nil {
		t.Fatalf("add recorder child: %v", err)
	}
	if err := recorder.Upload(buffer, 0, []byte{1, 2, 3}); err != nil {
		t.Fatalf("Upload: %v", err)
	}
	if err := submitAndWait(recorder); !errors.Is(err, waitErr) {
		t.Fatalf("submit and wait error = %v, want wait failure", err)
	}
	if recorder.state != recorderUnknown {
		t.Fatalf("recorder state = %d, want completion unknown", recorder.state)
	}
	if destroyedFences != 0 || destroyedPools != 0 || len(*events) != 0 {
		t.Fatalf("native resources released after uncertain wait: fences=%d pools=%d events=%v",
			destroyedFences, destroyedPools, *events)
	}
	if got := idleTransferCountForTest(device); got != 0 {
		t.Fatalf("idle transfers after uncertain wait = %d, want 0", got)
	}
	if err := buffer.Close(); err == nil {
		t.Fatal("buffer closed while uncertain submission retained it")
	}
	if err := recorder.Close(); err != nil {
		t.Fatalf("Recorder.Close after uncertain wait: %v", err)
	}
	if destroyedFences != 0 || destroyedPools != 0 || len(*events) != 0 {
		t.Fatal("Recorder.Close released resources with unknown completion")
	}

	if err := device.Close(); err != nil {
		t.Fatalf("Device.Close: %v", err)
	}
	if destroyedFences != 1 || destroyedPools != 1 {
		t.Fatalf("device cleanup counts: fences=%d pools=%d, want 1 each", destroyedFences, destroyedPools)
	}
	if waitIdleCalls != 1 || destroyedDevices != 1 {
		t.Fatalf("device lifecycle counts: waits=%d destroys=%d, want 1 each", waitIdleCalls, destroyedDevices)
	}
	want := []string{
		"destroy-buffer:2", "free-memory:2",
		"destroy-buffer:1", "free-memory:1",
	}
	if !reflect.DeepEqual(*events, want) {
		t.Fatalf("device cleanup events = %v, want %v", *events, want)
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("buffer Close after device cleanup: %v", err)
	}
}

func TestRecorderFillRecordsValueBetweenBarriers(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	buffer, err := device.NewBuffer(64)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	var order []string
	var barriers []vk.BufferMemoryBarrier
	device.state.ops.bufferBarriers = func(
		_ *vk.DeviceFuncs, _ vk.CommandBuffer,
		_, _ vk.PipelineStageFlags, recorded []vk.BufferMemoryBarrier,
	) {
		order = append(order, "barrier")
		barriers = append(barriers, recorded...)
	}
	var filledOffset, filledSize uint64
	var filledValue uint32
	device.state.ops.fillBuffer = func(
		_ *vk.DeviceFuncs, _ vk.CommandBuffer, handle vk.Buffer, offset, size uint64, value uint32,
	) error {
		order = append(order, "fill")
		if handle != buffer.buffer {
			t.Fatalf("filled buffer = %d, want %d", handle, buffer.buffer)
		}
		filledOffset, filledSize, filledValue = offset, size, value
		return nil
	}
	recorder := &Recorder{device: device, state: recorderRecording}

	if err := recorder.Fill(buffer, 8, 0, 5); err != nil {
		t.Fatalf("zero-size Fill: %v", err)
	}
	if len(order) != 0 {
		t.Fatalf("zero-size Fill recorded %v", order)
	}
	if err := recorder.Fill(buffer, 8, 16, 0xabcd1234); err != nil {
		t.Fatalf("Fill: %v", err)
	}
	flushRecordedBarriers(recorder)
	if !reflect.DeepEqual(order, []string{"barrier", "fill", "barrier"}) {
		t.Fatalf("recorded order = %v", order)
	}
	if filledOffset != 8 || filledSize != 16 || filledValue != 0xabcd1234 {
		t.Fatalf("fill arguments = offset %d size %d value %#x", filledOffset, filledSize, filledValue)
	}
	if len(barriers) != 2 {
		t.Fatalf("recorded barriers = %d, want 2", len(barriers))
	}
	if barriers[0].DstAccessMask&vk.AccessTransferWriteBit == 0 ||
		barriers[1].SrcAccessMask&vk.AccessTransferWriteBit == 0 {
		t.Fatalf("barrier access = pre dst %#x post src %#x", barriers[0].DstAccessMask, barriers[1].SrcAccessMask)
	}
	for index, barrier := range barriers {
		if barrier.Buffer != buffer.buffer || barrier.Offset != 8 || barrier.Size != 16 {
			t.Fatalf("barrier %d range = buffer %d offset %d size %d",
				index, barrier.Buffer, barrier.Offset, barrier.Size)
		}
	}
	if len(recorder.resources) != 1 || recorder.resources[0].access != submissionWrite {
		t.Fatalf("submission resources = %v, want one write", recorder.resources)
	}
	if err := buffer.Close(); err == nil {
		t.Fatal("filled buffer closed while retained by the recorder")
	}
	if err := recorder.Close(); err != nil {
		t.Fatalf("Abort: %v", err)
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("Close after Abort: %v", err)
	}
}

func TestRecorderCopyRecordsRegionBetweenBarriers(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	source, err := device.NewBuffer(64)
	if err != nil {
		t.Fatalf("source NewBuffer: %v", err)
	}
	destination, err := device.NewBuffer(64)
	if err != nil {
		t.Fatalf("destination NewBuffer: %v", err)
	}
	var order []string
	var barriers [][]vk.BufferMemoryBarrier
	device.state.ops.bufferBarriers = func(
		_ *vk.DeviceFuncs, _ vk.CommandBuffer,
		_, _ vk.PipelineStageFlags, recorded []vk.BufferMemoryBarrier,
	) {
		order = append(order, "barrier")
		// The recorder reuses its pending barrier storage after each flush.
		barriers = append(barriers, slices.Clone(recorded))
	}
	var regions []vk.BufferCopy
	var copySource, copyDestination vk.Buffer
	device.state.ops.copyBuffer = func(
		_ *vk.DeviceFuncs, _ vk.CommandBuffer, from, to vk.Buffer, recorded []vk.BufferCopy,
	) {
		order = append(order, "copy")
		copySource, copyDestination = from, to
		regions = append(regions, recorded...)
	}
	recorder := &Recorder{device: device, state: recorderRecording}

	if err := recorder.Copy(destination, 0, source, 0, 0); err != nil {
		t.Fatalf("zero-size Copy: %v", err)
	}
	if len(order) != 0 {
		t.Fatalf("zero-size Copy recorded %v", order)
	}
	if err := recorder.Copy(destination, 16, source, 4, 32); err != nil {
		t.Fatalf("Copy: %v", err)
	}
	flushRecordedBarriers(recorder)
	if !reflect.DeepEqual(order, []string{"barrier", "copy", "barrier"}) {
		t.Fatalf("recorded order = %v", order)
	}
	if copySource != source.buffer || copyDestination != destination.buffer {
		t.Fatalf("copy handles = source %d destination %d", copySource, copyDestination)
	}
	if len(regions) != 1 || regions[0] != (vk.BufferCopy{SrcOffset: 4, DstOffset: 16, Size: 32}) {
		t.Fatalf("copy regions = %v", regions)
	}
	if len(barriers[0]) != 2 {
		t.Fatalf("pre-copy barriers = %d, want one per buffer", len(barriers[0]))
	}
	if barriers[0][0].DstAccessMask&vk.AccessTransferReadBit == 0 ||
		barriers[0][1].DstAccessMask&vk.AccessTransferWriteBit == 0 {
		t.Fatalf("pre-copy access = source %#x destination %#x",
			barriers[0][0].DstAccessMask, barriers[0][1].DstAccessMask)
	}
	if barriers[1][0].Buffer != destination.buffer {
		t.Fatalf("post-copy barrier buffer = %d, want the destination", barriers[1][0].Buffer)
	}
	if len(recorder.resources) != 2 {
		t.Fatalf("submission resources = %v, want two entries", recorder.resources)
	}
	for _, resource := range recorder.resources {
		wantAccess := submissionRead
		if resource.buffer == destination {
			wantAccess = submissionWrite
		}
		if resource.access != wantAccess {
			t.Fatalf("buffer access = %d, want %d", resource.access, wantAccess)
		}
	}
	if err := source.Close(); err == nil {
		t.Fatal("source closed while retained by the recorder")
	}
	if err := destination.Close(); err == nil {
		t.Fatal("destination closed while retained by the recorder")
	}
	if err := recorder.Close(); err != nil {
		t.Fatalf("Abort: %v", err)
	}
	if err := source.Close(); err != nil {
		t.Fatalf("source Close after Abort: %v", err)
	}
	if err := destination.Close(); err != nil {
		t.Fatalf("destination Close after Abort: %v", err)
	}
}

func TestRecorderFillAndCopyRejectInvalidInput(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	other, _, _ := fakeBufferDevice("")
	buffer, err := device.NewBuffer(64)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	foreign, err := other.NewBuffer(64)
	if err != nil {
		t.Fatalf("foreign NewBuffer: %v", err)
	}
	device.state.ops.fillBuffer = func(
		*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, uint64, uint64, uint32,
	) error {
		t.Fatal("invalid fill reached the driver")
		return nil
	}
	device.state.ops.copyBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, vk.Buffer, []vk.BufferCopy) {
		t.Fatal("invalid copy reached the driver")
	}
	recorder := &Recorder{device: device, state: recorderRecording}
	tests := []struct {
		name string
		call func() error
	}{
		{name: "nil fill buffer", call: func() error { return recorder.Fill(nil, 0, 4, 0) }},
		{name: "foreign fill buffer", call: func() error { return recorder.Fill(foreign, 0, 4, 0) }},
		{name: "unaligned fill offset", call: func() error { return recorder.Fill(buffer, 2, 4, 0) }},
		{name: "unaligned fill size", call: func() error { return recorder.Fill(buffer, 0, 6, 0) }},
		{name: "fill past the end", call: func() error { return recorder.Fill(buffer, 48, 32, 0) }},
		{name: "nil copy destination", call: func() error { return recorder.Copy(nil, 0, buffer, 0, 4) }},
		{name: "nil copy source", call: func() error { return recorder.Copy(buffer, 0, nil, 0, 4) }},
		{name: "foreign copy source", call: func() error { return recorder.Copy(buffer, 0, foreign, 0, 4) }},
		{name: "copy past the end", call: func() error { return recorder.Copy(buffer, 48, buffer, 0, 32) }},
		{name: "overlapping copy", call: func() error { return recorder.Copy(buffer, 8, buffer, 0, 16) }},
		{name: "identical copy range", call: func() error { return recorder.Copy(buffer, 0, buffer, 0, 16) }},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if err := test.call(); err == nil {
				t.Fatal("invalid command succeeded")
			}
		})
	}
	if buffer.references != 0 {
		t.Fatalf("buffer references = %d, want 0", buffer.references)
	}

	// A disjoint copy inside one buffer is legal in Vulkan and must be accepted.
	device.state.ops.bufferBarriers = func(
		*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineStageFlags, vk.PipelineStageFlags, []vk.BufferMemoryBarrier,
	) {
	}
	device.state.ops.copyBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, vk.Buffer, []vk.BufferCopy) {}
	if err := recorder.Copy(buffer, 32, buffer, 0, 16); err != nil {
		t.Fatalf("disjoint same-buffer Copy: %v", err)
	}
	if len(recorder.resources) != 1 || recorder.resources[0].access != submissionWrite {
		t.Fatalf("same-buffer resources = %v, want one write", recorder.resources)
	}
	if err := recorder.Close(); err != nil {
		t.Fatalf("Abort: %v", err)
	}
}

func TestRecorderDispatchIndirectRecordsBarrierAndRetainsArguments(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	arguments, err := device.NewBuffer(64)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	var barriers []vk.BufferMemoryBarrier
	var sourceStage, destinationStage vk.PipelineStageFlags
	device.state.ops.bufferBarriers = func(
		_ *vk.DeviceFuncs, _ vk.CommandBuffer,
		source, destination vk.PipelineStageFlags, recorded []vk.BufferMemoryBarrier,
	) {
		sourceStage, destinationStage = source, destination
		barriers = append(barriers, recorded...)
	}
	var order []string
	var dispatchedBuffer vk.Buffer
	var dispatchedOffset uint64
	device.state.kernelOps = kernelOps{
		bindPipeline: func(*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineBindPoint, vk.Pipeline) {
			order = append(order, "bind-pipeline")
		},
		bindDescriptorSets: func(*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineBindPoint, vk.PipelineLayout, uint32, []vk.DescriptorSet) {
			order = append(order, "bind-sets")
		},
		dispatchIndirect: func(_ *vk.DeviceFuncs, _ vk.CommandBuffer, buffer vk.Buffer, offset uint64) error {
			order = append(order, "dispatch-indirect")
			dispatchedBuffer, dispatchedOffset = buffer, offset
			return nil
		},
	}
	kernel := &Kernel{device: device, layouts: map[uint32]BufferAccess{0: BufferReadWrite}, pipeline: 4, pipelineLayout: 3}
	bindings := &BindingSet{device: device, kernel: kernel, set: 6}
	recorder := &Recorder{device: device, state: recorderRecording}

	if err := recorder.DispatchIndirect(kernel, bindings, arguments, 4); err != nil {
		t.Fatalf("DispatchIndirect: %v", err)
	}
	if !reflect.DeepEqual(order, []string{"bind-pipeline", "bind-sets", "dispatch-indirect"}) {
		t.Fatalf("recorded order = %v", order)
	}
	if dispatchedBuffer != arguments.buffer || dispatchedOffset != 4 {
		t.Fatalf("dispatch arguments = buffer %d offset %d", dispatchedBuffer, dispatchedOffset)
	}
	if len(barriers) != 1 {
		t.Fatalf("recorded barriers = %d, want 1", len(barriers))
	}
	barrier := barriers[0]
	if barrier.DstAccessMask&vk.AccessIndirectCommandReadBit == 0 ||
		barrier.SrcAccessMask&vk.AccessShaderWriteBit == 0 {
		t.Fatalf("barrier access = src %#x dst %#x", barrier.SrcAccessMask, barrier.DstAccessMask)
	}
	if barrier.Buffer != arguments.buffer || barrier.Offset != 0 || barrier.Size != vk.WholeSize {
		t.Fatalf("barrier range = buffer %d offset %d size %d",
			barrier.Buffer, barrier.Offset, barrier.Size)
	}
	if destinationStage&vk.PipelineStageDrawIndirectBit == 0 || sourceStage&vk.PipelineStageComputeShaderBit == 0 {
		t.Fatalf("barrier stages = src %#x dst %#x", sourceStage, destinationStage)
	}
	if len(recorder.resources) != 1 || recorder.resources[0].buffer != arguments ||
		recorder.resources[0].access != submissionRead {
		t.Fatalf("submission resources = %v, want one read of the argument buffer", recorder.resources)
	}
	if err := arguments.Close(); err == nil {
		t.Fatal("argument buffer closed while retained by the recorder")
	}
	if err := recorder.Close(); err != nil {
		t.Fatalf("Abort: %v", err)
	}
	if err := arguments.Close(); err != nil {
		t.Fatalf("argument buffer Close after Abort: %v", err)
	}
}

// The argument barrier of an indirect dispatch covers the whole buffer and is
// recorded again only after a command that may have written that buffer. The
// test prepares one recording per command, dispatches indirectly twice, runs
// the command, and dispatches indirectly twice more.
func TestRecorderRepeatsArgumentBarrierOnlyAfterAWrite(t *testing.T) {
	fixture := newRecordingFixture(64)
	device := fixture.device
	device.state.ops.fillBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, uint64, uint64, uint32) error {
		return nil
	}
	device.state.ops.updateBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, uint64, []byte) error {
		return nil
	}
	var argumentBarriers []vk.BufferMemoryBarrier
	device.state.ops.bufferBarriers = func(
		_ *vk.DeviceFuncs, _ vk.CommandBuffer, source, destination vk.PipelineStageFlags, barriers []vk.BufferMemoryBarrier,
	) {
		for _, barrier := range barriers {
			if barrier.DstAccessMask&vk.AccessIndirectCommandReadBit == 0 {
				continue
			}
			argumentBarriers = append(argumentBarriers, barrier)
			if wantSource := vk.PipelineStageComputeShaderBit | vk.PipelineStageTransferBit; source&wantSource != wantSource ||
				destination&vk.PipelineStageDrawIndirectBit == 0 {
				t.Errorf("argument barrier stages = %#x -> %#x", source, destination)
			}
		}
	}
	var cleanup []string
	operations := fakeKernelOperations("", &cleanup)
	operations.bindPipeline = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineBindPoint, vk.Pipeline) {}
	operations.bindDescriptorSets = func(
		*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineBindPoint, vk.PipelineLayout, uint32, []vk.DescriptorSet,
	) {
	}
	operations.dispatch = func(*vk.DeviceFuncs, vk.CommandBuffer, uint32, uint32, uint32) {}
	operations.dispatchIndirect = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, uint64) error { return nil }
	device.state.kernelOps = operations

	newBuffer := func() *Buffer {
		buffer, err := device.NewBuffer(64)
		if err != nil {
			t.Fatalf("NewBuffer: %v", err)
		}
		return buffer
	}
	arguments, values, other := newBuffer(), newBuffer(), newBuffer()
	newBindings := func(access BufferAccess, buffer *Buffer) *BindingSet {
		kernel := &Kernel{device: device, descriptorLayout: 2, layouts: map[uint32]BufferAccess{0: access}}
		bindings, err := kernel.NewBindings(BindBuffer(0, buffer))
		if err != nil {
			t.Fatalf("NewBindings: %v", err)
		}
		return bindings
	}
	consumer := newBindings(BufferReadWrite, values)
	writer := newBindings(BufferReadWrite, arguments)
	reader := newBindings(BufferReadOnly, arguments)
	uniformReader := newBindings(BufferUniform, arguments)
	groups := Workgroups{X: 1, Y: 1, Z: 1}
	data := make([]byte, 8)

	tests := []struct {
		name     string
		reusable bool
		// prepare runs before the first indirect dispatch.
		prepare func(*Recorder) error
		command func(*Recorder) error
		writes  bool
	}{
		{name: "nothing", command: func(*Recorder) error { return nil }},
		{name: "update", writes: true, command: func(r *Recorder) error { return r.Update(arguments, 32, data) }},
		{name: "upload", writes: true, command: func(r *Recorder) error { return r.Upload(arguments, 32, data) }},
		{name: "upload regions", writes: true, command: func(r *Recorder) error {
			return r.UploadRegions(
				UploadRegion{Buffer: other, Data: data}, UploadRegion{Buffer: arguments, Offset: 32, Data: data},
			)
		}},
		{name: "upload slot", reusable: true, writes: true, command: func(r *Recorder) error {
			_, err := r.UploadSlot(arguments, 32, 8)
			return err
		}},
		{name: "fill", writes: true, command: func(r *Recorder) error { return r.Fill(arguments, 32, 8, 1) }},
		{name: "fill regions", writes: true, command: func(r *Recorder) error {
			return r.FillRegions(FillRegion{Buffer: other, Size: 8}, FillRegion{Buffer: arguments, Offset: 32, Size: 8})
		}},
		{name: "copy into", writes: true, command: func(r *Recorder) error { return r.Copy(arguments, 32, other, 0, 8) }},
		{name: "dispatch writing", writes: true, command: func(r *Recorder) error {
			return r.Dispatch(writer.kernel, writer, groups)
		}},
		{
			name: "dispatch writing through a set used before", writes: true,
			prepare: func(r *Recorder) error { return r.Dispatch(writer.kernel, writer, groups) },
			command: func(r *Recorder) error { return r.Dispatch(writer.kernel, writer, groups) },
		},
		{
			name: "indirect dispatch writing from other arguments", writes: true,
			prepare: func(r *Recorder) error { return r.DispatchIndirect(writer.kernel, writer, other, 0) },
			command: func(r *Recorder) error { return r.DispatchIndirect(writer.kernel, writer, other, 0) },
		},
		{name: "copy from", command: func(r *Recorder) error { return r.Copy(other, 0, arguments, 0, 8) }},
		{name: "download", command: func(r *Recorder) error { return r.Download(arguments, 0, make([]byte, 8)) }},
		{name: "dispatch reading", command: func(r *Recorder) error {
			return r.Dispatch(reader.kernel, reader, groups)
		}},
		{name: "dispatch reading a uniform", command: func(r *Recorder) error {
			return r.Dispatch(uniformReader.kernel, uniformReader, groups)
		}},
		{name: "barrier", command: func(r *Recorder) error { return r.Barrier(arguments, values) }},
		{name: "write of another buffer", command: func(r *Recorder) error { return r.Fill(other, 0, 8, 1) }},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			recorder, err := device.newRecorder(test.reusable)
			if err != nil {
				t.Fatalf("new recorder: %v", err)
			}
			if test.prepare != nil {
				if err := test.prepare(recorder); err != nil {
					t.Fatalf("prepare: %v", err)
				}
			}
			// requireBarrier dispatches indirectly and checks whether that
			// recorded the argument barrier.
			requireBarrier := func(when string, offset uint64, want bool) {
				t.Helper()
				argumentBarriers = nil
				if err := recorder.DispatchIndirect(consumer.kernel, consumer, arguments, offset); err != nil {
					t.Fatalf("%s: DispatchIndirect: %v", when, err)
				}
				if !want {
					if len(argumentBarriers) != 0 {
						t.Fatalf("%s: argument barriers = %+v, want none", when, argumentBarriers)
					}
					return
				}
				if len(argumentBarriers) != 1 {
					t.Fatalf("%s: argument barriers = %d, want 1", when, len(argumentBarriers))
				}
				barrier := argumentBarriers[0]
				if barrier.Buffer != arguments.buffer || barrier.Offset != 0 || barrier.Size != vk.WholeSize ||
					barrier.SrcAccessMask != vk.AccessShaderWriteBit|vk.AccessTransferWriteBit ||
					barrier.DstAccessMask != vk.AccessIndirectCommandReadBit {
					t.Fatalf("%s: argument barrier = %+v", when, barrier)
				}
			}
			requireBarrier("first dispatch of the recording", 0, true)
			requireBarrier("second dispatch at another offset", 16, false)
			if err := test.command(recorder); err != nil {
				t.Fatalf("command: %v", err)
			}
			requireBarrier("first dispatch after the command", 48, test.writes)
			requireBarrier("second dispatch after the command", 0, false)
			if err := recorder.Close(); err != nil {
				t.Fatalf("Recorder.Close: %v", err)
			}
		})
	}
}

// A kernel that writes the buffer holding its own arguments makes the next
// indirect dispatch from that buffer wait for it, also when its binding set
// is used over and over, and each argument buffer has its own barrier.
func TestRecorderArgumentBarriersAreTrackedPerBuffer(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	var barriered []vk.Buffer
	device.state.ops.bufferBarriers = func(
		_ *vk.DeviceFuncs, _ vk.CommandBuffer, _, _ vk.PipelineStageFlags, barriers []vk.BufferMemoryBarrier,
	) {
		for _, barrier := range barriers {
			barriered = append(barriered, barrier.Buffer)
		}
	}
	var cleanup []string
	operations := fakeKernelOperations("", &cleanup)
	operations.bindPipeline = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineBindPoint, vk.Pipeline) {}
	operations.bindDescriptorSets = func(
		*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineBindPoint, vk.PipelineLayout, uint32, []vk.DescriptorSet,
	) {
	}
	operations.dispatchIndirect = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, uint64) error { return nil }
	device.state.kernelOps = operations
	var buffers [3]*Buffer
	for index := range buffers {
		buffer, err := device.NewBuffer(64)
		if err != nil {
			t.Fatalf("NewBuffer: %v", err)
		}
		buffers[index] = buffer
	}
	first, second, values := buffers[0], buffers[1], buffers[2]
	kernel := &Kernel{device: device, descriptorLayout: 2, layouts: map[uint32]BufferAccess{0: BufferReadWrite}}
	writesValues, err := kernel.NewBindings(BindBuffer(0, values))
	if err != nil {
		t.Fatalf("NewBindings: %v", err)
	}
	writesFirst, err := kernel.NewBindings(BindBuffer(0, first))
	if err != nil {
		t.Fatalf("NewBindings: %v", err)
	}
	recorder := &Recorder{device: device, state: recorderRecording}
	for index, step := range []struct {
		bindings  *BindingSet
		arguments *Buffer
		want      []vk.Buffer
	}{
		{writesValues, first, []vk.Buffer{first.buffer}},
		{writesValues, second, []vk.Buffer{second.buffer}},
		{writesValues, first, nil},
		{writesValues, second, nil},
		// The set that writes first is new to the recording, so its retention
		// alone already counts as a write.
		{writesFirst, first, []vk.Buffer{first.buffer}},
		{writesFirst, first, []vk.Buffer{first.buffer}},
		{writesValues, first, []vk.Buffer{first.buffer}},
		{writesValues, first, nil},
		{writesValues, second, nil},
	} {
		barriered = nil
		if err := recorder.DispatchIndirect(kernel, step.bindings, step.arguments, 0); err != nil {
			t.Fatalf("step %d: DispatchIndirect: %v", index, err)
		}
		if !slices.Equal(barriered, step.want) {
			t.Fatalf("step %d: argument barriers on buffers %v, want %v", index, barriered, step.want)
		}
	}
	// The next recording starts without knowledge of earlier writes.
	next := &Recorder{device: device, state: recorderRecording}
	barriered = nil
	if err := next.DispatchIndirect(kernel, writesValues, second, 0); err != nil {
		t.Fatalf("DispatchIndirect in another recording: %v", err)
	}
	if !slices.Equal(barriered, []vk.Buffer{second.buffer}) {
		t.Fatalf("argument barriers of another recording = %v, want one on the buffer", barriered)
	}
	for _, recorder := range []*Recorder{recorder, next} {
		if err := recorder.Close(); err != nil {
			t.Fatalf("Recorder.Close: %v", err)
		}
	}
}

// One producer writes the counts of two stages that read them at different
// offsets with a single argument barrier, then a second producer rewrites the
// buffer and two more stages must run with the new counts.
func TestRecorderRewrittenIndirectArgumentsDirectVulkan(t *testing.T) {
	device := openRecordingTestDevice(t)
	const elements = 128
	newBuffer := func(size uint64) *Buffer {
		buffer, err := device.NewBuffer(size)
		if err != nil {
			t.Fatalf("NewBuffer: %v", err)
		}
		t.Cleanup(func() { _ = buffer.Close() })
		return buffer
	}
	newKernel := func(wgsl string, bindings ...BindingLayout) *Kernel {
		kernel, err := device.NewKernel(KernelOptions{WGSL: wgsl, Bindings: bindings})
		if err != nil {
			t.Fatalf("NewKernel: %v", err)
		}
		t.Cleanup(func() { _ = kernel.Close() })
		return kernel
	}
	newBindings := func(kernel *Kernel, buffers ...BufferBinding) *BindingSet {
		bindings, err := kernel.NewBindings(buffers...)
		if err != nil {
			t.Fatalf("NewBindings: %v", err)
		}
		t.Cleanup(func() { _ = bindings.Close() })
		return bindings
	}
	arguments := newBuffer(32)
	producer := newKernel(testshaders.IndirectArgumentPair,
		BindingLayout{Binding: 0, Access: BufferReadOnly}, BindingLayout{Binding: 1, Access: BufferReadWrite})
	var controls [2]*Buffer
	var producerBindings [2]*BindingSet
	for index := range controls {
		controls[index] = newBuffer(16)
		producerBindings[index] = newBindings(producer, BindBuffer(0, controls[index]), BindBuffer(1, arguments))
	}
	// Stages 0 and 1 read the counts of the first producer, 2 and 3 those of
	// the second.
	var consumers [4]*Kernel
	var consumerBindings [4]*BindingSet
	var values [4]*Buffer
	for stage := range consumers {
		consumers[stage] = newKernel(testshaders.IndirectDouble, BindingLayout{Binding: 0, Access: BufferReadWrite})
		values[stage] = newBuffer(elements * 4)
		consumerBindings[stage] = newBindings(consumers[stage], BindBuffer(0, values[stage]))
	}
	results := make([][]byte, len(values))
	for stage := range results {
		results[stage] = make([]byte, elements*4)
	}
	record := func(recorder *Recorder, writeControl func(producer int) error) *Recording {
		t.Helper()
		check := func(err error) {
			t.Helper()
			if err != nil {
				t.Fatalf("record: %v", err)
			}
		}
		for _, buffer := range values {
			check(recorder.Fill(buffer, 0, buffer.Size(), math.Float32bits(1)))
		}
		for producing, bindings := range producerBindings {
			check(writeControl(producing))
			if producing > 0 {
				// The rewrite must wait for the indirect reads of the old counts.
				check(recorder.Barrier(arguments))
			}
			check(recorder.Dispatch(producer, bindings, Workgroups{X: 1, Y: 1, Z: 1}))
			for slot := range 2 {
				stage := 2*producing + slot
				check(recorder.DispatchIndirect(consumers[stage], consumerBindings[stage], arguments, uint64(16*slot)))
			}
		}
		for stage, buffer := range values {
			check(recorder.Download(buffer, 0, results[stage]))
		}
		return sealForTest(t, recorder)
	}
	encodeControl := func(counts []uint32) []byte {
		data := make([]byte, 16)
		for index, count := range counts {
			binary.LittleEndian.PutUint32(data[4*index:], count)
		}
		return data
	}
	run := func(recording *Recording, counts [4]uint32) {
		t.Helper()
		submission, err := recording.Submit()
		if err != nil {
			t.Fatalf("Submit: %v", err)
		}
		if err := submission.Wait(); err != nil {
			t.Fatalf("Wait: %v", err)
		}
		for stage, count := range counts {
			for index, got := range decodeFloat32s(results[stage]) {
				want := float32(1)
				if uint32(index) < 64*count {
					want = 2
				}
				if got != want {
					t.Fatalf("counts %v: stage %d value[%d] = %v, want %v", counts, stage, index, got, want)
				}
			}
		}
	}

	inputs := [][4]uint32{{1, 2, 0, 1}, {0, 1, 2, 0}, {2, 0, 1, 2}}
	for _, counts := range inputs {
		recorder, err := device.NewRecorder()
		if err != nil {
			t.Fatalf("NewRecorder: %v", err)
		}
		run(record(recorder, func(producing int) error {
			return recorder.Upload(controls[producing], 0, encodeControl(counts[2*producing:2*producing+2]))
		}), counts)
	}

	recorder, err := device.NewReusableRecorder()
	if err != nil {
		t.Fatalf("NewReusableRecorder: %v", err)
	}
	var slots [2]*UploadSlot
	recording := record(recorder, func(producing int) (err error) {
		slots[producing], err = recorder.UploadSlot(controls[producing], 0, 16)
		return err
	})
	t.Cleanup(func() { _ = recording.Close() })
	for _, counts := range inputs {
		for producing, slot := range slots {
			if err := slot.Write(encodeControl(counts[2*producing : 2*producing+2])); err != nil {
				t.Fatalf("Write: %v", err)
			}
		}
		run(recording, counts)
	}
}

func TestRecorderDispatchIndirectRejectsInvalidArguments(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	other, _, _ := fakeBufferDevice("")
	arguments, err := device.NewBuffer(16)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	foreign, err := other.NewBuffer(16)
	if err != nil {
		t.Fatalf("foreign NewBuffer: %v", err)
	}
	device.state.kernelOps = kernelOps{
		dispatchIndirect: func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, uint64) error {
			t.Fatal("invalid indirect dispatch reached the driver")
			return nil
		},
	}
	kernel := &Kernel{device: device, layouts: map[uint32]BufferAccess{0: BufferReadWrite}}
	foreignKernel := &Kernel{device: other, layouts: map[uint32]BufferAccess{0: BufferReadWrite}}
	bindings := &BindingSet{device: device, kernel: kernel}
	recorder := &Recorder{device: device, state: recorderRecording}
	tests := []struct {
		name string
		call func() error
	}{
		{name: "nil kernel", call: func() error {
			return recorder.DispatchIndirect(nil, bindings, arguments, 0)
		}},
		{name: "foreign kernel", call: func() error {
			return recorder.DispatchIndirect(foreignKernel, bindings, arguments, 0)
		}},
		{name: "nil arguments", call: func() error {
			return recorder.DispatchIndirect(kernel, bindings, nil, 0)
		}},
		{name: "foreign arguments", call: func() error {
			return recorder.DispatchIndirect(kernel, bindings, foreign, 0)
		}},
		{name: "unaligned offset", call: func() error {
			return recorder.DispatchIndirect(kernel, bindings, arguments, 2)
		}},
		{name: "command past the end", call: func() error {
			return recorder.DispatchIndirect(kernel, bindings, arguments, 8)
		}},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if err := test.call(); err == nil {
				t.Fatal("invalid indirect dispatch succeeded")
			}
		})
	}
	if arguments.references != 0 {
		t.Fatalf("argument buffer references = %d, want 0", arguments.references)
	}

	bindings.closed = true
	if err := recorder.DispatchIndirect(kernel, bindings, arguments, 0); err == nil {
		t.Fatal("indirect dispatch with a closed binding set succeeded")
	}
}

func TestRecorderAbortStateIsIdempotent(t *testing.T) {
	destroyed := 0
	device, _, _ := fakeBufferDevice("")
	device.state.ops.destroyCommandPool = func(*vk.DeviceFuncs, vk.Device, vk.CommandPool) {
		destroyed++
	}
	recorder := &Recorder{
		device:   device,
		commands: &commandResource{pool: 1, command: 2},
		command:  2,
		state:    recorderRecording,
	}
	if err := recorder.Close(); err != nil {
		t.Fatalf("Abort: %v", err)
	}
	if err := recorder.Close(); err != nil {
		t.Fatalf("second Abort: %v", err)
	}
	if destroyed != 0 {
		t.Fatalf("command pool destructions = %d, want 0 while the aborted resource is idle", destroyed)
	}
	if commands, _ := idleCommandResourceCounts(device); commands != 1 {
		t.Fatalf("idle command resources = %d, want 1", commands)
	}
	if err := recorder.Barrier(); err == nil {
		t.Fatal("Barrier after Abort succeeded")
	}
	if err := recorder.Dispatch(nil, nil, Workgroups{X: 1, Y: 1, Z: 1}); err == nil {
		t.Fatal("Dispatch after Abort succeeded")
	}
	if err := submitAndWait(recorder); err == nil {
		t.Fatal("submit and wait after Close succeeded")
	}
	device.drainCommandResources(device.state)
	if destroyed != 1 {
		t.Fatalf("command pool destructions after drain = %d, want 1", destroyed)
	}
}

func TestRecorderSteadyStateCallsDoNotAllocate(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	configureFakeTransferOps(device, make([]byte, 64))
	device.state.ops.fillBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, uint64, uint64, uint32) error {
		return nil
	}
	var cleanup []string
	operations := fakeKernelOperations("", &cleanup)
	operations.bindPipeline = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineBindPoint, vk.Pipeline) {}
	operations.bindDescriptorSets = func(
		*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineBindPoint, vk.PipelineLayout, uint32, []vk.DescriptorSet,
	) {
	}
	operations.dispatch = func(*vk.DeviceFuncs, vk.CommandBuffer, uint32, uint32, uint32) {}
	operations.dispatchIndirect = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, uint64) error { return nil }
	device.state.kernelOps = operations
	newBuffer := func(size uint64) *Buffer {
		buffer, err := device.NewBuffer(size)
		if err != nil {
			t.Fatalf("NewBuffer: %v", err)
		}
		return buffer
	}
	values, arguments := newBuffer(64), newBuffer(DispatchIndirectCommandSize)
	source, destination := newBuffer(64), newBuffer(64)
	kernel := &Kernel{device: device, descriptorLayout: 2, layouts: map[uint32]BufferAccess{0: BufferReadWrite}}
	bindings, err := kernel.NewBindings(BindBuffer(0, values))
	if err != nil {
		t.Fatalf("NewBindings: %v", err)
	}
	recorder := &Recorder{device: device, state: recorderRecording}
	round := func() {
		if err := recorder.Fill(values, 0, 16, 0); err != nil {
			t.Fatalf("Fill: %v", err)
		}
		if err := recorder.Barrier(values); err != nil {
			t.Fatalf("Barrier: %v", err)
		}
		if err := recorder.Dispatch(kernel, bindings, Workgroups{X: 1, Y: 1, Z: 1}); err != nil {
			t.Fatalf("Dispatch: %v", err)
		}
		if err := recorder.DispatchIndirect(kernel, bindings, arguments, 0); err != nil {
			t.Fatalf("DispatchIndirect: %v", err)
		}
		if err := recorder.Copy(destination, 0, source, 0, 64); err != nil {
			t.Fatalf("Copy: %v", err)
		}
	}
	// The first round retains every object and sizes the pending barrier
	// storage; later rounds must only record.
	round()
	if allocations := testing.AllocsPerRun(100, round); allocations != 0 {
		t.Fatalf("steady-state round allocates %v times, want 0", allocations)
	}
	want := map[*Buffer]submissionAccess{
		values: submissionWrite, arguments: submissionRead,
		source: submissionRead, destination: submissionWrite,
	}
	if len(recorder.resources) != len(want) || len(recorder.buffers) != len(want) {
		t.Fatalf("tracked resources = %d and buffers = %d after repeated rounds, want %d each",
			len(recorder.resources), len(recorder.buffers), len(want))
	}
	for _, resource := range recorder.resources {
		if want[resource.buffer] != resource.access {
			t.Fatalf("buffer access = %d, want %d", resource.access, want[resource.buffer])
		}
	}
	if len(recorder.bindingSets) != 1 || bindings.recorders != 1 {
		t.Fatalf("binding set retained %d times with %d recorder references, want 1 each",
			len(recorder.bindingSets), bindings.recorders)
	}
	if err := recorder.Close(); err != nil {
		t.Fatalf("Recorder.Close: %v", err)
	}
	if err := bindings.Close(); err != nil {
		t.Fatalf("bindings Close: %v", err)
	}
	for _, buffer := range []*Buffer{values, arguments, source, destination} {
		if err := buffer.Close(); err != nil {
			t.Fatalf("buffer Close: %v", err)
		}
	}
}

// barrierCall is one recorded vkCmdPipelineBarrier.
type barrierCall struct {
	source, destination vk.PipelineStageFlags
	barriers            []vk.BufferMemoryBarrier
}

func TestRecorderCoalescesConsecutiveBarriers(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	other, _, _ := fakeBufferDevice("")
	foreign, err := other.NewBuffer(16)
	if err != nil {
		t.Fatalf("foreign NewBuffer: %v", err)
	}
	first, err := device.NewBuffer(64)
	if err != nil {
		t.Fatalf("first NewBuffer: %v", err)
	}
	second, err := device.NewBuffer(64)
	if err != nil {
		t.Fatalf("second NewBuffer: %v", err)
	}
	var order []string
	var calls []barrierCall
	device.state.ops.bufferBarriers = func(
		_ *vk.DeviceFuncs, _ vk.CommandBuffer,
		source, destination vk.PipelineStageFlags, barriers []vk.BufferMemoryBarrier,
	) {
		order = append(order, "barrier")
		calls = append(calls, barrierCall{source, destination, slices.Clone(barriers)})
	}
	device.state.ops.fillBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, uint64, uint64, uint32) error {
		order = append(order, "fill")
		return nil
	}
	device.state.ops.endCommandBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer) error {
		order = append(order, "end")
		return nil
	}
	configureTimestampFakes(device, 64, 1, &timestampFakes{})
	device.state.ops.writeTimestamp = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineStageFlags, vk.QueryPool, uint32) {
		order = append(order, "timestamp")
	}
	var cleanup []string
	operations := fakeKernelOperations("", &cleanup)
	operations.bindPipeline = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineBindPoint, vk.Pipeline) {
		order = append(order, "bind-pipeline")
	}
	operations.bindDescriptorSets = func(
		*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineBindPoint, vk.PipelineLayout, uint32, []vk.DescriptorSet,
	) {
		order = append(order, "bind-set")
	}
	operations.dispatchIndirect = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, uint64) error {
		order = append(order, "dispatch-indirect")
		return nil
	}
	device.state.kernelOps = operations
	kernel := &Kernel{device: device, descriptorLayout: 2, layouts: map[uint32]BufferAccess{0: BufferReadWrite}}
	bindings, err := kernel.NewBindings(BindBuffer(0, second))
	if err != nil {
		t.Fatalf("NewBindings: %v", err)
	}
	recorder := &Recorder{device: device, state: recorderRecording}

	if err := recorder.Barrier(first); err != nil {
		t.Fatalf("first Barrier: %v", err)
	}
	if err := recorder.Barrier(second); err != nil {
		t.Fatalf("second Barrier: %v", err)
	}
	// A rejected call queues nothing, not even its valid leading buffer.
	if err := recorder.Barrier(first, foreign); err == nil {
		t.Fatal("Barrier with a foreign buffer succeeded")
	}
	if len(order) != 0 {
		t.Fatalf("barriers recorded before the next command: %v", order)
	}
	if err := recorder.Fill(first, 0, 16, 7); err != nil {
		t.Fatalf("first Fill: %v", err)
	}
	if err := recorder.Fill(second, 0, 16, 9); err != nil {
		t.Fatalf("second Fill: %v", err)
	}
	if err := recorder.DispatchIndirect(kernel, bindings, first, 0); err != nil {
		t.Fatalf("DispatchIndirect: %v", err)
	}
	if err := recorder.Barrier(second); err != nil {
		t.Fatalf("third Barrier: %v", err)
	}
	if err := recorder.TimestampBegin("span"); err != nil {
		t.Fatalf("TimestampBegin: %v", err)
	}
	if err := recorder.TimestampEnd("span"); err != nil {
		t.Fatalf("TimestampEnd: %v", err)
	}
	if err := recorder.Barrier(first); err != nil {
		t.Fatalf("trailing Barrier: %v", err)
	}
	recording := sealForTest(t, recorder)

	wantOrder := []string{
		"barrier", "fill",
		"barrier", "fill",
		"barrier", "bind-pipeline", "bind-set", "dispatch-indirect",
		"barrier", "timestamp", "timestamp",
		"barrier", "end",
	}
	if !reflect.DeepEqual(order, wantOrder) {
		t.Fatalf("recorded order = %v, want %v", order, wantOrder)
	}
	computeTransfer := vk.PipelineStageComputeShaderBit | vk.PipelineStageTransferBit
	wantCalls := []struct {
		source, destination vk.PipelineStageFlags
		buffers             []vk.Buffer
	}{
		{computeTransfer, computeTransfer, []vk.Buffer{first.buffer, second.buffer, first.buffer}},
		{computeTransfer, computeTransfer, []vk.Buffer{first.buffer, second.buffer}},
		{computeTransfer, vk.PipelineStageComputeShaderBit | vk.PipelineStageDrawIndirectBit,
			[]vk.Buffer{second.buffer, first.buffer}},
		{vk.PipelineStageComputeShaderBit, vk.PipelineStageComputeShaderBit, []vk.Buffer{second.buffer}},
		{vk.PipelineStageComputeShaderBit, vk.PipelineStageComputeShaderBit, []vk.Buffer{first.buffer}},
	}
	if len(calls) != len(wantCalls) {
		t.Fatalf("barrier calls = %d, want %d", len(calls), len(wantCalls))
	}
	for index, want := range wantCalls {
		call := calls[index]
		buffers := make([]vk.Buffer, len(call.barriers))
		for position, barrier := range call.barriers {
			buffers[position] = barrier.Buffer
		}
		if call.source != want.source || call.destination != want.destination ||
			!reflect.DeepEqual(buffers, want.buffers) {
			t.Fatalf("barrier call %d = stages %#x -> %#x on %v, want %#x -> %#x on %v", index,
				call.source, call.destination, buffers, want.source, want.destination, want.buffers)
		}
	}
	// Each merged barrier keeps its own access masks: the fill post-barrier
	// still releases the transfer write and the next pre-barrier acquires it.
	if calls[1].barriers[0].SrcAccessMask&vk.AccessTransferWriteBit == 0 ||
		calls[1].barriers[1].DstAccessMask&vk.AccessTransferWriteBit == 0 {
		t.Fatalf("merged fill barriers lost their access masks: %+v", calls[1].barriers)
	}
	if calls[2].barriers[1].DstAccessMask != vk.AccessIndirectCommandReadBit {
		t.Fatalf("indirect argument barrier access = %#x, want indirect command read",
			calls[2].barriers[1].DstAccessMask)
	}
	if err := recording.Close(); err != nil {
		t.Fatalf("Recording.Close: %v", err)
	}
	if err := bindings.Close(); err != nil {
		t.Fatalf("bindings Close: %v", err)
	}
}

func TestRecorderSkipsRedundantBinds(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	configureFakeTransferOps(device, make([]byte, 64))
	device.state.ops.fillBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, uint64, uint64, uint32) error {
		return nil
	}
	var pipelines []vk.Pipeline
	type setBind struct {
		layout vk.PipelineLayout
		set    vk.DescriptorSet
	}
	var sets []setBind
	var cleanup []string
	operations := fakeKernelOperations("", &cleanup)
	nextSet := vk.DescriptorSet(60)
	operations.allocateDescriptorSets = func(*vk.DeviceFuncs, vk.Device, *vk.DescriptorSetAllocateInfo) ([]vk.DescriptorSet, error) {
		nextSet++
		return []vk.DescriptorSet{nextSet}, nil
	}
	operations.bindPipeline = func(_ *vk.DeviceFuncs, _ vk.CommandBuffer, _ vk.PipelineBindPoint, pipeline vk.Pipeline) {
		pipelines = append(pipelines, pipeline)
	}
	operations.bindDescriptorSets = func(
		_ *vk.DeviceFuncs, _ vk.CommandBuffer, _ vk.PipelineBindPoint, layout vk.PipelineLayout, _ uint32,
		bound []vk.DescriptorSet,
	) {
		sets = append(sets, setBind{layout: layout, set: bound[0]})
	}
	operations.dispatch = func(*vk.DeviceFuncs, vk.CommandBuffer, uint32, uint32, uint32) {}
	operations.dispatchIndirect = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, uint64) error { return nil }
	device.state.kernelOps = operations
	buffer, err := device.NewBuffer(64)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	layouts := map[uint32]BufferAccess{0: BufferReadWrite}
	first := &Kernel{device: device, descriptorLayout: 2, layouts: layouts, pipeline: 11, pipelineLayout: 21}
	second := &Kernel{device: device, descriptorLayout: 2, layouts: layouts, pipeline: 12, pipelineLayout: 22}
	newBindings := func(kernel *Kernel) *BindingSet {
		bindings, err := kernel.NewBindings(BindBuffer(0, buffer))
		if err != nil {
			t.Fatalf("NewBindings: %v", err)
		}
		return bindings
	}
	firstA, firstB, secondA := newBindings(first), newBindings(first), newBindings(second)
	recorder := &Recorder{device: device, state: recorderRecording}
	groups := Workgroups{X: 1, Y: 1, Z: 1}

	steps := []func() error{
		func() error { return recorder.Dispatch(first, firstA, groups) },
		func() error { return recorder.Dispatch(first, firstA, groups) },
		// Transfers and barriers between dispatches leave the binds current.
		func() error { return recorder.Fill(buffer, 0, 16, 0) },
		func() error { return recorder.Barrier(buffer) },
		func() error { return recorder.Dispatch(first, firstA, groups) },
		func() error { return recorder.Dispatch(first, firstB, groups) },
		func() error { return recorder.DispatchIndirect(first, firstB, buffer, 0) },
		func() error { return recorder.Dispatch(second, secondA, groups) },
		func() error { return recorder.Dispatch(first, firstA, groups) },
	}
	for index, step := range steps {
		if err := step(); err != nil {
			t.Fatalf("step %d: %v", index, err)
		}
	}
	if want := []vk.Pipeline{11, 12, 11}; !reflect.DeepEqual(pipelines, want) {
		t.Fatalf("pipeline binds = %v, want %v", pipelines, want)
	}
	wantSets := []setBind{
		{layout: 21, set: firstA.set},
		{layout: 21, set: firstB.set},
		{layout: 22, set: secondA.set},
		{layout: 21, set: firstA.set},
	}
	if !reflect.DeepEqual(sets, wantSets) {
		t.Fatalf("descriptor set binds = %v, want %v", sets, wantSets)
	}

	// A new command buffer starts without bind state.
	other := &Recorder{device: device, state: recorderRecording}
	if err := other.Dispatch(first, firstA, groups); err != nil {
		t.Fatalf("Dispatch in another recorder: %v", err)
	}
	if len(pipelines) != 4 || len(sets) != 5 {
		t.Fatalf("binds in a fresh recorder: pipelines=%d sets=%d, want 4 and 5", len(pipelines), len(sets))
	}
	for _, recorder := range []*Recorder{recorder, other} {
		if err := recorder.Close(); err != nil {
			t.Fatalf("Recorder.Close: %v", err)
		}
	}
	for _, bindings := range []*BindingSet{firstA, firstB, secondA} {
		if err := bindings.Close(); err != nil {
			t.Fatalf("bindings Close: %v", err)
		}
	}
}

// fillRecording captures the barrier and fill commands of a recorder.
type fillRecording struct {
	order    []string
	barriers [][]vk.BufferMemoryBarrier
	fills    []FillRegion
}

func captureFills(device *Device) *fillRecording {
	recording := &fillRecording{}
	device.state.ops.bufferBarriers = func(
		_ *vk.DeviceFuncs, _ vk.CommandBuffer, _, _ vk.PipelineStageFlags, barriers []vk.BufferMemoryBarrier,
	) {
		recording.order = append(recording.order, "barrier")
		recording.barriers = append(recording.barriers, slices.Clone(barriers))
	}
	device.state.ops.fillBuffer = func(
		_ *vk.DeviceFuncs, _ vk.CommandBuffer, handle vk.Buffer, offset, size uint64, value uint32,
	) error {
		recording.order = append(recording.order, "fill")
		recording.fills = append(recording.fills, FillRegion{Buffer: &Buffer{buffer: handle}, Offset: offset, Size: size, Value: value})
		return nil
	}
	return recording
}

func TestRecorderFillRegionsBatchesBarriers(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	first, err := device.NewBuffer(64)
	if err != nil {
		t.Fatalf("first NewBuffer: %v", err)
	}
	second, err := device.NewBuffer(64)
	if err != nil {
		t.Fatalf("second NewBuffer: %v", err)
	}
	recording := captureFills(device)
	recorder := &Recorder{device: device, state: recorderRecording}

	if err := recorder.FillRegions(); err != nil {
		t.Fatalf("empty batch: %v", err)
	}
	if err := recorder.FillRegions(FillRegion{Buffer: first, Offset: 8}); err != nil {
		t.Fatalf("all-empty batch: %v", err)
	}
	if len(recording.order) != 0 || len(recorder.buffers) != 0 {
		t.Fatalf("empty batches recorded %v and retained %d buffers", recording.order, len(recorder.buffers))
	}
	// Equal offsets in different buffers do not overlap.
	if err := recorder.FillRegions(
		FillRegion{Buffer: first, Offset: 16, Size: 8, Value: 1},
		FillRegion{Buffer: second, Offset: 16, Size: 16, Value: 2},
		FillRegion{Buffer: first, Offset: 40},
		FillRegion{Buffer: first, Offset: 0, Size: 16, Value: 3},
	); err != nil {
		t.Fatalf("FillRegions: %v", err)
	}
	flushRecordedBarriers(recorder)
	if want := []string{"barrier", "fill", "fill", "fill", "barrier"}; !reflect.DeepEqual(recording.order, want) {
		t.Fatalf("recorded order = %v, want %v", recording.order, want)
	}
	wantFills := [][4]uint64{
		{uint64(first.buffer), 16, 8, 1},
		{uint64(second.buffer), 16, 16, 2},
		{uint64(first.buffer), 0, 16, 3},
	}
	for index, fill := range recording.fills {
		got := [4]uint64{uint64(fill.Buffer.buffer), fill.Offset, fill.Size, uint64(fill.Value)}
		if got != wantFills[index] {
			t.Fatalf("fill %d = %v, want %v in argument order", index, got, wantFills[index])
		}
	}
	ranges := [][3]uint64{
		{uint64(first.buffer), 16, 8},
		{uint64(second.buffer), 16, 16},
		{uint64(first.buffer), 0, 16},
	}
	if !coversRanges(recording.barriers[0], ranges) || !coversRanges(recording.barriers[1], ranges) {
		t.Fatalf("barriers = %v, want every region before and after the fills", recording.barriers)
	}
	if recording.barriers[0][0].DstAccessMask&vk.AccessTransferWriteBit == 0 ||
		recording.barriers[1][0].SrcAccessMask&vk.AccessTransferWriteBit == 0 {
		t.Fatal("batched fill barriers do not order the transfer write")
	}
	for _, barrier := range recording.barriers[1] {
		if barrier.DstAccessMask&vk.AccessUniformReadBit == 0 {
			t.Fatalf("fill post-barrier omits uniform visibility: %+v", barrier)
		}
	}
	if len(recorder.resources) != 2 {
		t.Fatalf("submission resources = %v, want both buffers", recorder.resources)
	}
	for _, resource := range recorder.resources {
		if resource.access != submissionWrite {
			t.Fatalf("buffer access = %d, want a write", resource.access)
		}
	}

	// Back-to-back single fills pay one barrier between them that the batch
	// does not.
	recording.order = nil
	if err := recorder.Fill(first, 0, 16, 4); err != nil {
		t.Fatalf("first Fill: %v", err)
	}
	if err := recorder.Fill(second, 0, 16, 5); err != nil {
		t.Fatalf("second Fill: %v", err)
	}
	flushRecordedBarriers(recorder)
	if want := []string{"barrier", "fill", "barrier", "fill", "barrier"}; !reflect.DeepEqual(recording.order, want) {
		t.Fatalf("single fills recorded %v, want %v", recording.order, want)
	}
	if err := recorder.Close(); err != nil {
		t.Fatalf("Recorder.Close: %v", err)
	}
	if err := first.Close(); err != nil {
		t.Fatalf("first Close: %v", err)
	}
	if err := second.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
}

func TestRecorderFillRegionsRejectsInvalidBatches(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	other, _, _ := fakeBufferDevice("")
	buffer, err := device.NewBuffer(64)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	foreign, err := other.NewBuffer(64)
	if err != nil {
		t.Fatalf("foreign NewBuffer: %v", err)
	}
	defer foreign.Close()
	recording := captureFills(device)
	recorder := &Recorder{device: device, state: recorderRecording}
	tests := []struct {
		name    string
		regions []FillRegion
	}{
		{name: "nil buffer", regions: []FillRegion{{Buffer: buffer, Size: 4}, {Size: 4}}},
		{name: "empty region with nil buffer", regions: []FillRegion{{Buffer: buffer, Size: 4}, {}}},
		{name: "foreign buffer", regions: []FillRegion{{Buffer: foreign, Size: 4}}},
		{name: "misaligned offset", regions: []FillRegion{{Buffer: buffer, Offset: 2, Size: 4}}},
		{name: "misaligned size", regions: []FillRegion{{Buffer: buffer, Size: 6}}},
		{name: "past the end", regions: []FillRegion{{Buffer: buffer, Offset: 60, Size: 8}}},
		{name: "identical ranges", regions: []FillRegion{
			{Buffer: buffer, Offset: 8, Size: 8}, {Buffer: buffer, Offset: 8, Size: 8},
		}},
		{name: "partial overlap", regions: []FillRegion{
			{Buffer: buffer, Offset: 0, Size: 12}, {Buffer: buffer, Offset: 8, Size: 8},
		}},
		{name: "partial overlap in reverse order", regions: []FillRegion{
			{Buffer: buffer, Offset: 8, Size: 8}, {Buffer: buffer, Offset: 0, Size: 12},
		}},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if err := recorder.FillRegions(test.regions...); err == nil {
				t.Fatal("invalid batch succeeded")
			}
		})
	}
	flushRecordedBarriers(recorder)
	if len(recording.order) != 0 || len(recorder.buffers) != 0 || len(recorder.resources) != 0 {
		t.Fatalf("rejected batches recorded %v and retained %d buffers", recording.order, len(recorder.buffers))
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("Close after rejected batches: %v", err)
	}
}

func TestRecorderFillRegionsDirectVulkan(t *testing.T) {
	device, err := Open()
	if err != nil {
		t.Skipf("direct Vulkan device unavailable: %v", err)
	}
	defer device.Close()
	first, err := device.NewBuffer(256)
	if err != nil {
		t.Fatalf("first NewBuffer: %v", err)
	}
	defer first.Close()
	second, err := device.NewBuffer(64)
	if err != nil {
		t.Fatalf("second NewBuffer: %v", err)
	}
	defer second.Close()
	recorder, err := device.NewRecorder()
	if err != nil {
		t.Fatalf("NewRecorder: %v", err)
	}
	defer recorder.Close()
	if err := recorder.Fill(first, 0, 256, 0x11111111); err != nil {
		t.Fatalf("Fill: %v", err)
	}
	if err := recorder.FillRegions(
		FillRegion{Buffer: first, Offset: 192, Size: 64, Value: 0xcafef00d},
		FillRegion{Buffer: second, Offset: 0, Size: 64, Value: 0x01020304},
		FillRegion{Buffer: first, Offset: 16, Size: 32, Value: 0xdeadbeef},
	); err != nil {
		t.Fatalf("FillRegions: %v", err)
	}
	firstOutput := make([]byte, 256)
	secondOutput := make([]byte, 64)
	if err := recorder.Download(first, 0, firstOutput); err != nil {
		t.Fatalf("first Download: %v", err)
	}
	if err := recorder.Download(second, 0, secondOutput); err != nil {
		t.Fatalf("second Download: %v", err)
	}
	if err := submitAndWait(recorder); err != nil {
		t.Fatalf("submit and wait: %v", err)
	}
	for offset := 0; offset < 256; offset += 4 {
		want := uint32(0x11111111)
		switch {
		case offset >= 16 && offset < 48:
			want = 0xdeadbeef
		case offset >= 192:
			want = 0xcafef00d
		}
		if got := binary.LittleEndian.Uint32(firstOutput[offset:]); got != want {
			t.Fatalf("first buffer word at %d = %#x, want %#x", offset, got, want)
		}
	}
	for offset := 0; offset < 64; offset += 4 {
		if got := binary.LittleEndian.Uint32(secondOutput[offset:]); got != 0x01020304 {
			t.Fatalf("second buffer word at %d = %#x, want 0x01020304", offset, got)
		}
	}
}

func TestRecorderUpdateOrdersAfterOverlappingTransferWrite(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	buffer, err := device.NewBuffer(64)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	var order []string
	var calls []barrierCall
	device.state.ops.bufferBarriers = func(
		_ *vk.DeviceFuncs, _ vk.CommandBuffer,
		source, destination vk.PipelineStageFlags, barriers []vk.BufferMemoryBarrier,
	) {
		order = append(order, "barrier")
		calls = append(calls, barrierCall{source, destination, slices.Clone(barriers)})
	}
	device.state.ops.fillBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, uint64, uint64, uint32) error {
		order = append(order, "fill")
		return nil
	}
	device.state.ops.updateBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, uint64, []byte) error {
		order = append(order, "update")
		return nil
	}
	recorder := &Recorder{device: device, state: recorderRecording}
	if err := recorder.Fill(buffer, 0, 16, 7); err != nil {
		t.Fatalf("Fill: %v", err)
	}
	if err := recorder.Update(buffer, 8, make([]byte, 16)); err != nil {
		t.Fatalf("Update: %v", err)
	}
	if want := []string{"barrier", "fill", "barrier", "update"}; !reflect.DeepEqual(order, want) {
		t.Fatalf("recorded order = %v, want %v", order, want)
	}
	// The merged barrier between the two writes must order the fill's transfer
	// write before the update's transfer write on the overlapping bytes [8, 16)
	// through one buffer barrier, not through a chain of two.
	merged := calls[1]
	if merged.source&vk.PipelineStageTransferBit == 0 || merged.destination&vk.PipelineStageTransferBit == 0 {
		t.Fatalf("merged stages = %#x -> %#x, want transfer on both sides", merged.source, merged.destination)
	}
	covered := false
	for _, barrier := range merged.barriers {
		overlaps := barrier.Buffer == buffer.buffer && barrier.Offset < 16 && barrier.Offset+barrier.Size > 8
		if overlaps && barrier.SrcAccessMask&vk.AccessTransferWriteBit != 0 &&
			barrier.DstAccessMask&vk.AccessTransferWriteBit != 0 {
			covered = true
		}
	}
	if !covered {
		t.Fatalf("merged barriers %+v order no transfer write before the overlapping transfer write", merged.barriers)
	}
	if err := recorder.Close(); err != nil {
		t.Fatalf("Recorder.Close: %v", err)
	}
	if err := buffer.Close(); err != nil {
		t.Fatalf("buffer Close: %v", err)
	}
}

func TestRecorderDispatchAfterDownloadWaitsForTheCopy(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	buffer, err := device.NewBuffer(64)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	var order []string
	var calls []barrierCall
	device.state.ops.bufferBarriers = func(
		_ *vk.DeviceFuncs, _ vk.CommandBuffer,
		source, destination vk.PipelineStageFlags, barriers []vk.BufferMemoryBarrier,
	) {
		order = append(order, "barrier")
		calls = append(calls, barrierCall{source, destination, slices.Clone(barriers)})
	}
	device.state.ops.copyBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, vk.Buffer, []vk.BufferCopy) {
		order = append(order, "copy")
	}
	var cleanup []string
	operations := fakeKernelOperations("", &cleanup)
	operations.bindPipeline = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineBindPoint, vk.Pipeline) {}
	operations.bindDescriptorSets = func(
		*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineBindPoint, vk.PipelineLayout, uint32, []vk.DescriptorSet,
	) {
	}
	operations.dispatch = func(*vk.DeviceFuncs, vk.CommandBuffer, uint32, uint32, uint32) {
		order = append(order, "dispatch")
	}
	device.state.kernelOps = operations
	kernel := &Kernel{device: device, descriptorLayout: 2, layouts: map[uint32]BufferAccess{0: BufferReadWrite}}
	bindings, err := kernel.NewBindings(BindBuffer(0, buffer))
	if err != nil {
		t.Fatalf("NewBindings: %v", err)
	}
	recorder := &Recorder{device: device, state: recorderRecording}
	// No explicit Barrier in between: an explicit barrier would contribute the
	// compute stage through coalescing and hide a missing dependency.
	if err := recorder.Download(buffer, 0, make([]byte, 64)); err != nil {
		t.Fatalf("Download: %v", err)
	}
	if err := recorder.Dispatch(kernel, bindings, Workgroups{X: 1, Y: 1, Z: 1}); err != nil {
		t.Fatalf("Dispatch: %v", err)
	}
	if want := []string{"barrier", "copy", "barrier", "dispatch"}; !reflect.DeepEqual(order, want) {
		t.Fatalf("recorded order = %v, want %v", order, want)
	}
	trailing := calls[1]
	if trailing.source&vk.PipelineStageTransferBit == 0 || trailing.destination&vk.PipelineStageComputeShaderBit == 0 {
		t.Fatalf("barrier between the copy and the dispatch = %#x -> %#x, want transfer -> compute",
			trailing.source, trailing.destination)
	}
	if trailing.destination&vk.PipelineStageHostBit == 0 || trailing.barriers[0].DstAccessMask != vk.AccessHostReadBit {
		t.Fatalf("staging readback barrier lost its host read: stages %#x, barriers %+v",
			trailing.destination, trailing.barriers)
	}
	if err := recorder.Close(); err != nil {
		t.Fatalf("Recorder.Close: %v", err)
	}
	if err := bindings.Close(); err != nil {
		t.Fatalf("bindings Close: %v", err)
	}
	device.drainTransferPool(device.state)
}

func TestRecorderBarrierRollsBackNewReferences(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	recorder, err := device.NewRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer recorder.Close()
	retained, err := device.NewBuffer(16)
	if err != nil {
		t.Fatal(err)
	}
	fresh, err := device.NewBuffer(16)
	if err != nil {
		t.Fatal(err)
	}
	if err := recorder.Barrier(retained); err != nil {
		t.Fatal(err)
	}
	if err := recorder.Barrier(fresh, retained, fresh, nil); err == nil {
		t.Fatal("Barrier accepted a nil buffer")
	}
	if err := fresh.Close(); err != nil {
		t.Fatalf("rejected Barrier retained a fresh buffer: %v", err)
	}
	if len(recorder.buffers) != 1 || retained.references != 1 || len(recorder.pendingBarriers) != 1 {
		t.Fatal("rejected Barrier changed the earlier references or pending commands")
	}
	barrier := recorder.pendingBarriers[0]
	if barrier.SrcAccessMask&vk.AccessShaderWriteBit == 0 || barrier.DstAccessMask&vk.AccessUniformReadBit == 0 {
		t.Fatalf("compute barrier does not make shader writes visible to uniform reads: %+v", barrier)
	}
	if err := recorder.Close(); err != nil {
		t.Fatal(err)
	}
	if err := retained.Close(); err != nil {
		t.Fatal(err)
	}
}

// Every recorded write that a later dispatch can read through a uniform
// binding is followed by a barrier into the compute stage whose destination
// access includes uniform reads: the transfer writes of Update, Upload, Fill,
// FillRegions, and Copy, and the shader writes an explicit Barrier orders.
// Shader read access alone does not cover uniform reads.
func TestRecorderWritesBecomeVisibleToUniformReads(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	captureUploadRegions(device, 64)
	device.state.ops.updateBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, uint64, []byte) error {
		return nil
	}
	device.state.ops.fillBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, uint64, uint64, uint32) error {
		return nil
	}
	type barrierRun struct {
		destination vk.PipelineStageFlags
		barriers    []vk.BufferMemoryBarrier
	}
	var runs []barrierRun
	device.state.ops.bufferBarriers = func(
		_ *vk.DeviceFuncs, _ vk.CommandBuffer, _, destination vk.PipelineStageFlags, barriers []vk.BufferMemoryBarrier,
	) {
		runs = append(runs, barrierRun{destination: destination, barriers: slices.Clone(barriers)})
	}
	parameters, err := device.NewBuffer(16)
	if err != nil {
		t.Fatal(err)
	}
	defer parameters.Close()
	source, err := device.NewBuffer(16)
	if err != nil {
		t.Fatal(err)
	}
	defer source.Close()

	for _, test := range []struct {
		name   string
		record func(*Recorder) error
		write  vk.AccessFlags
	}{
		{"Update", func(r *Recorder) error { return r.Update(parameters, 0, make([]byte, 16)) }, vk.AccessTransferWriteBit},
		{"Upload", func(r *Recorder) error { return r.Upload(parameters, 0, make([]byte, 16)) }, vk.AccessTransferWriteBit},
		{"Fill", func(r *Recorder) error { return r.Fill(parameters, 0, 16, 1) }, vk.AccessTransferWriteBit},
		{"FillRegions", func(r *Recorder) error {
			return r.FillRegions(FillRegion{Buffer: parameters, Size: 16, Value: 1})
		}, vk.AccessTransferWriteBit},
		{"Copy", func(r *Recorder) error { return r.Copy(parameters, 0, source, 0, 16) }, vk.AccessTransferWriteBit},
		{"Barrier", func(r *Recorder) error { return r.Barrier(parameters) }, vk.AccessShaderWriteBit},
	} {
		runs = nil
		recorder, err := device.NewRecorder()
		if err != nil {
			t.Fatal(err)
		}
		if err := test.record(recorder); err != nil {
			t.Fatalf("%s: %v", test.name, err)
		}
		flushRecordedBarriers(recorder)
		covered := false
		for _, run := range runs {
			if run.destination&vk.PipelineStageComputeShaderBit == 0 {
				continue
			}
			for _, barrier := range run.barriers {
				if barrier.Buffer != parameters.buffer {
					continue
				}
				if barrier.SrcAccessMask&test.write == 0 || barrier.DstAccessMask&vk.AccessUniformReadBit == 0 {
					t.Fatalf("%s barrier into the compute stage = %+v, want source %#x and uniform-read destination",
						test.name, barrier, test.write)
				}
				covered = true
			}
		}
		if !covered {
			t.Fatalf("%s recorded no barrier into the compute stage for the written buffer", test.name)
		}
		if err := recorder.Close(); err != nil {
			t.Fatalf("%s Close: %v", test.name, err)
		}
	}
}
