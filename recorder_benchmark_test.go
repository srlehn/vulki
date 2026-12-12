package vulki

import (
	"errors"
	"fmt"
	"runtime"
	"testing"

	"github.com/srlehn/vulki/internal/testshaders"
	"github.com/srlehn/vulki/vk"
)

// BenchmarkRecorderCalls measures the host cost of recording per recorder
// call on a direct Vulkan device. Mixed records rounds shaped like a
// device-resident pipeline: a counter fill, explicit barriers, a dispatch, an
// indirect dispatch with another kernel, and a device copy. Direct records
// only direct dispatches that write their buffers through two binding sets
// used over and over, each followed by a barrier, so a cost added to the
// plain dispatch path cannot hide behind an indirect one. Recordings are
// sealed and closed without being submitted, so only recording is measured;
// the recorder lease, Seal, and Close are amortized over every call.
func BenchmarkRecorderCalls(b *testing.B) {
	device, err := Open()
	if err != nil {
		b.Skipf("direct Vulkan device unavailable: %v", err)
	}
	defer device.Close()
	newBuffer := func(size uint64) *Buffer {
		buffer, err := device.NewBuffer(size)
		if err != nil {
			b.Fatalf("NewBuffer: %v", err)
		}
		b.Cleanup(func() { _ = buffer.Close() })
		return buffer
	}
	values := newBuffer(64 * 4)
	indirectValues := newBuffer(128 * 4)
	counters := newBuffer(16)
	arguments := newBuffer(DispatchIndirectCommandSize)
	copySource := newBuffer(256)
	copyDestination := newBuffer(256)
	newKernel := func(wgsl string, buffer *Buffer) (*Kernel, *BindingSet) {
		kernel, err := device.NewKernel(KernelOptions{
			WGSL:     wgsl,
			Bindings: []BindingLayout{{Binding: 0, Access: BufferReadWrite}},
		})
		if err != nil {
			b.Fatalf("NewKernel: %v", err)
		}
		bindings, err := kernel.NewBindings(BindBuffer(0, buffer))
		if err != nil {
			b.Fatalf("NewBindings: %v", err)
		}
		b.Cleanup(func() {
			_ = bindings.Close()
			_ = kernel.Close()
		})
		return kernel, bindings
	}
	direct, directBindings := newKernel(testshaders.InPlaceDouble, values)
	indirect, indirectBindings := newKernel(testshaders.IndirectDouble, indirectValues)

	groups := Workgroups{X: 1, Y: 1, Z: 1}
	mixed := func(recorder *Recorder) error {
		return errors.Join(
			recorder.Fill(counters, 0, 16, 0),
			recorder.Barrier(counters),
			recorder.Dispatch(direct, directBindings, groups),
			recorder.Barrier(values),
			recorder.DispatchIndirect(indirect, indirectBindings, arguments, 0),
			recorder.Barrier(indirectValues),
			recorder.Copy(copyDestination, 0, copySource, 0, 256),
		)
	}
	directOnly := func(recorder *Recorder) error {
		return errors.Join(
			recorder.Dispatch(direct, directBindings, groups),
			recorder.Barrier(values),
			recorder.Dispatch(indirect, indirectBindings, groups),
			recorder.Barrier(indirectValues),
		)
	}

	const rounds = 100
	for _, arm := range []struct {
		name          string
		callsPerRound int
		round         func(*Recorder) error
	}{
		{name: "Mixed", callsPerRound: 7, round: mixed},
		{name: "Direct", callsPerRound: 4, round: directOnly},
	} {
		b.Run(arm.name, func(b *testing.B) {
			record := func() {
				recorder, err := device.NewRecorder()
				if err != nil {
					b.Fatalf("NewRecorder: %v", err)
				}
				for range rounds {
					if err := arm.round(recorder); err != nil {
						b.Fatalf("record: %v", err)
					}
				}
				recording, err := recorder.Seal()
				if err != nil {
					b.Fatalf("Seal: %v", err)
				}
				if err := recording.Close(); err != nil {
					b.Fatalf("Recording.Close: %v", err)
				}
			}
			// Warm the command resource pool so the loop measures steady state.
			record()

			var before, after runtime.MemStats
			runtime.ReadMemStats(&before)
			b.ResetTimer()
			for b.Loop() {
				record()
			}
			b.StopTimer()
			runtime.ReadMemStats(&after)
			calls := float64(b.N * rounds * arm.callsPerRound)
			b.ReportMetric(float64(b.Elapsed().Nanoseconds())/calls, "ns/call")
			b.ReportMetric(float64(after.Mallocs-before.Mallocs)/calls, "allocs/call")
		})
	}
}

// BenchmarkRecorderBookkeeping measures vulki's own per-call recording cost
// with injected no-op driver operations while a recording retains many
// buffers and binding sets, as a large device-resident graph does. The cost
// per call should not grow with the number of retained objects.
func BenchmarkRecorderBookkeeping(b *testing.B) {
	for _, retained := range []int{16, 1024} {
		b.Run(fmt.Sprintf("retained=%d", retained), func(b *testing.B) {
			device, _, _ := fakeBufferDevice("")
			device.state.ops.bufferBarriers = func(
				*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineStageFlags, vk.PipelineStageFlags, []vk.BufferMemoryBarrier,
			) {
			}
			var cleanup []string
			operations := fakeKernelOperations("", &cleanup)
			operations.bindPipeline = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineBindPoint, vk.Pipeline) {}
			operations.bindDescriptorSets = func(
				*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineBindPoint, vk.PipelineLayout, uint32, []vk.DescriptorSet,
			) {
			}
			operations.dispatch = func(*vk.DeviceFuncs, vk.CommandBuffer, uint32, uint32, uint32) {}
			device.state.kernelOps = operations
			const bindingsPerSet = 4
			kernel := &Kernel{device: device, descriptorLayout: 2, layouts: map[uint32]BufferAccess{
				0: BufferReadOnly, 1: BufferReadOnly, 2: BufferReadWrite, 3: BufferReadWrite,
			}}
			buffers := make([]*Buffer, retained)
			for index := range buffers {
				buffer, err := device.NewBuffer(64)
				if err != nil {
					b.Fatalf("NewBuffer: %v", err)
				}
				buffers[index] = buffer
			}
			sets := make([]*BindingSet, retained/bindingsPerSet)
			for index := range sets {
				base := index * bindingsPerSet
				set, err := kernel.NewBindings(
					BindBuffer(0, buffers[base]), BindBuffer(1, buffers[base+1]),
					BindBuffer(2, buffers[base+2]), BindBuffer(3, buffers[base+3]),
				)
				if err != nil {
					b.Fatalf("NewBindings: %v", err)
				}
				sets[index] = set
			}
			recorder := &Recorder{device: device, state: recorderRecording}
			groups := Workgroups{X: 1, Y: 1, Z: 1}
			for _, set := range sets {
				if err := recorder.Dispatch(kernel, set, groups); err != nil {
					b.Fatalf("Dispatch: %v", err)
				}
			}
			const callsPerLoop = 2 * 64
			b.ResetTimer()
			for b.Loop() {
				for index := range 64 {
					set := sets[index*len(sets)/64]
					if err := recorder.Dispatch(kernel, set, groups); err != nil {
						b.Fatalf("Dispatch: %v", err)
					}
					if err := recorder.Barrier(buffers[index*len(buffers)/64]); err != nil {
						b.Fatalf("Barrier: %v", err)
					}
				}
			}
			b.StopTimer()
			b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*callsPerLoop), "ns/call")
			_ = recorder.Close()
		})
	}
}
