package vulki

import (
	"math"
	"slices"
	"testing"
	"time"

	"github.com/srlehn/vulki/internal/testshaders"
)

// BenchmarkIndirectStages measures the device time of switched-off work: 64
// indirect dispatches whose arguments hold zero workgroups, with the barriers
// a recording needs between them. Recorder timestamps enclose only the
// stages, and each arm reports the median device time per stage.
//
//   - chain: one explicit barrier after every dispatch, as dependent stages
//     need.
//   - groups: one explicit barrier after every eight dispatches, as
//     independent stages recorded side by side need.
//   - rewrite: the chain, with a dispatch before every stage that writes the
//     arguments of that stage.
//   - empty: the timestamps alone, reported in total.
//
// One-shot recordings are recorded for every submission; reusable ones are
// replayed. Device timings depend on what ran before in the same process, so
// the arms take turns within every iteration. Compare runs of separate
// processes and only on a hardware adapter.
func BenchmarkIndirectStages(b *testing.B) {
	device, err := Open()
	if err != nil {
		b.Skipf("direct Vulkan device unavailable: %v", err)
	}
	b.Cleanup(func() { _ = device.Close() })
	if !device.state.timestampsSupported() {
		b.Skip("the compute queue has no usable timestamps")
	}

	const (
		stages        = 64
		lanes         = 8
		argumentsSize = 16
	)
	newBuffer := func(size uint64) *Buffer {
		buffer, err := device.NewBuffer(size)
		if err != nil {
			b.Fatalf("NewBuffer: %v", err)
		}
		return buffer
	}
	newKernel := func(wgsl string, buffers ...*Buffer) (*Kernel, *BindingSet) {
		options := KernelOptions{WGSL: wgsl}
		var bound []BufferBinding
		for index, buffer := range buffers {
			options.Bindings = append(options.Bindings, BindingLayout{Binding: uint32(index), Access: BufferReadWrite})
			bound = append(bound, BindBuffer(uint32(index), buffer))
		}
		kernel, err := device.NewKernel(options)
		if err != nil {
			b.Fatalf("NewKernel: %v", err)
		}
		bindings, err := kernel.NewBindings(bound...)
		if err != nil {
			b.Fatalf("NewBindings: %v", err)
		}
		return kernel, bindings
	}
	arguments := newBuffer(stages * argumentsSize)
	sequence := newBuffer(8)
	producer, producerBindings := newKernel(testshaders.IndirectArgumentSequence, sequence, arguments)
	var kernels [lanes]*Kernel
	var bindings [lanes]*BindingSet
	var values [lanes]*Buffer
	for lane := range lanes {
		values[lane] = newBuffer(128 * 4)
		kernels[lane], bindings[lane] = newKernel(testshaders.IndirectDouble, values[lane])
	}

	type arm struct {
		metric  string
		stages  int
		group   int
		rewrite bool
	}
	arms := []arm{
		{metric: "chain-ns/stage", stages: stages, group: 1},
		{metric: "groups-ns/stage", stages: stages, group: lanes},
		{metric: "rewrite-ns/stage", stages: stages, group: 1, rewrite: true},
		{metric: "empty-ns"},
	}
	// record records one arm with the given workgroup count, zero or one, for
	// every stage, and downloads the first value of every lane.
	record := func(b *testing.B, reusable bool, arm arm, workgroups uint32, downloads []byte) *Recording {
		b.Helper()
		check := func(err error) {
			if err != nil {
				b.Helper()
				b.Fatalf("record %s: %v", arm.metric, err)
			}
		}
		recorder, err := device.newRecorder(reusable)
		check(err)
		for _, buffer := range values {
			check(recorder.Fill(buffer, 0, buffer.Size(), math.Float32bits(1)))
		}
		if arm.rewrite {
			// The arguments start out with the other count, so a stage whose
			// producer did not run, or wrote another stage's arguments, runs
			// the wrong number of workgroups and measure fails.
			check(recorder.Fill(arguments, 0, arguments.Size(), 1-workgroups))
			check(recorder.Fill(sequence, 0, 4, workgroups))
			check(recorder.Fill(sequence, 4, 4, 0))
		} else {
			check(recorder.Fill(arguments, 0, arguments.Size(), workgroups))
		}
		check(recorder.TimestampBegin("stages"))
		for stage := range arm.stages {
			lane := stage % lanes
			if arm.rewrite {
				check(recorder.Dispatch(producer, producerBindings, Workgroups{X: 1, Y: 1, Z: 1}))
			}
			check(recorder.DispatchIndirect(kernels[lane], bindings[lane], arguments, uint64(stage*argumentsSize)))
			if (stage+1)%arm.group == 0 {
				check(recorder.Barrier(values[lane+1-arm.group : lane+1]...))
			}
			if arm.rewrite {
				// The next producer reads the index this stage's producer
				// advanced. The barrier joins the one above.
				check(recorder.Barrier(sequence))
			}
		}
		check(recorder.TimestampEnd("stages"))
		for lane, buffer := range values {
			check(recorder.Download(buffer, 0, downloads[4*lane:4*lane+4]))
		}
		return sealForTest(b, recorder)
	}
	// measure submits recording, waits, and checks that every lane's value was
	// doubled the expected number of times, which proves how many workgroups
	// the stages ran.
	measure := func(b *testing.B, recording *Recording, downloads []byte, doublings int) time.Duration {
		b.Helper()
		submission, err := recording.Submit()
		if err != nil {
			b.Fatalf("Submit: %v", err)
		}
		if err := submission.Wait(); err != nil {
			b.Fatalf("Wait: %v", err)
		}
		spans, err := submission.Timestamps(recording)
		if err != nil {
			b.Fatalf("Timestamps: %v", err)
		}
		for lane, got := range decodeFloat32s(downloads) {
			if want := float32(math.Ldexp(1, doublings)); got != want {
				b.Fatalf("lane %d value = %v, want %v", lane, got, want)
			}
		}
		return spans[0].Duration
	}

	for _, kind := range []struct {
		name     string
		reusable bool
	}{{name: "OneShot"}, {name: "Reusable", reusable: true}} {
		b.Run(kind.name, func(b *testing.B) {
			downloads := make([]byte, 4*lanes)
			recordings := make([]*Recording, len(arms))
			for index, arm := range arms {
				// With one workgroup per stage the same commands must do their
				// work, so a zero-workgroup run that leaves the values alone
				// is not merely a recording that never dispatches.
				enabled := record(b, kind.reusable, arm, 1, downloads)
				measure(b, enabled, downloads, arm.stages/lanes)
				if err := enabled.Close(); err != nil {
					b.Fatalf("Recording.Close: %v", err)
				}
				if kind.reusable {
					recordings[index] = record(b, true, arm, 0, downloads)
				}
			}
			durations := make([][]time.Duration, len(arms))
			for b.Loop() {
				for index, arm := range arms {
					recording := recordings[index]
					if !kind.reusable {
						recording = record(b, false, arm, 0, downloads)
					}
					durations[index] = append(durations[index], measure(b, recording, downloads, 0))
				}
			}
			for index, arm := range arms {
				slices.Sort(durations[index])
				median := durations[index][len(durations[index])/2]
				b.ReportMetric(float64(median.Nanoseconds())/float64(max(arm.stages, 1)), arm.metric)
				if recording := recordings[index]; recording != nil {
					if err := recording.Close(); err != nil {
						b.Fatalf("Recording.Close: %v", err)
					}
				}
			}
		})
	}
}
