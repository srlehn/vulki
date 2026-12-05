package vulki

import (
	"strconv"
	"testing"
)

// submissionBenchmarkSizes are the distinct buffer counts of the reservation
// and conflict-check benchmarks.
var submissionBenchmarkSizes = []int{8, 128, 4096}

// BenchmarkSubmissionReservation measures how Submit builds the reservation of
// a batch while it holds the batch's recording mutexes: claimRecordings
// followed by releaseClaims on synthetic sealed recordings. Case single is one
// recording reading every buffer. Case pair is one recording writing a
// quarter of the buffers followed by one reading all of them, so the shared
// buffers exercise the write-wins merge. The scheduler index of a large
// reservation is built later, when the reservation waits to be granted, and
// is not part of this benchmark.
func BenchmarkSubmissionReservation(b *testing.B) {
	cases := []struct {
		name      string
		recorders func([]*Buffer) []*Recorder
	}{
		{
			name: "single",
			recorders: func(buffers []*Buffer) []*Recorder {
				return []*Recorder{sealedSyntheticRecorder(1, buffers, submissionRead)}
			},
		},
		{
			name: "pair",
			recorders: func(buffers []*Buffer) []*Recorder {
				return []*Recorder{
					sealedSyntheticRecorder(1, buffers[:len(buffers)/4], submissionWrite),
					sealedSyntheticRecorder(2, buffers, submissionRead),
				}
			},
		},
	}
	for _, test := range cases {
		b.Run(test.name, func(b *testing.B) {
			for _, size := range submissionBenchmarkSizes {
				b.Run(strconv.Itoa(size), func(b *testing.B) {
					recorders := test.recorders(newSyntheticBuffers(size))
					b.ReportAllocs()
					for b.Loop() {
						reservation, err := claimRecordings(recorders, recorders)
						if err != nil {
							b.Fatalf("claimRecordings: %v", err)
						}
						releaseClaims(recorders, reservation)
					}
				})
			}
		})
	}
}

// BenchmarkSubmissionConflictCheck measures acquiring and releasing a
// reservation while one other is active: with one active reservation of N
// written buffers, it acquires and releases a reservation of N other written
// buffers, so every entry is compared and nothing waits. Each acquire
// includes building the candidate's index, for a list long enough to have
// one, before submissionMu is taken, and the conflict check under the lock.
func BenchmarkSubmissionConflictCheck(b *testing.B) {
	for _, size := range submissionBenchmarkSizes {
		b.Run(strconv.Itoa(size), func(b *testing.B) {
			buffers := newSyntheticBuffers(2 * size)
			device := &Device{}
			active, err := device.acquireSubmission(syntheticResources(buffers[:size], submissionWrite))
			if err != nil {
				b.Fatalf("acquire active reservation: %v", err)
			}
			defer device.releaseSubmission(active)
			candidate := syntheticResources(buffers[size:], submissionWrite)
			b.ReportAllocs()
			for b.Loop() {
				reservation, err := device.acquireSubmission(candidate)
				if err != nil {
					b.Fatalf("acquire disjoint reservation: %v", err)
				}
				device.releaseSubmission(reservation)
			}
		})
	}
}

func newSyntheticBuffers(count int) []*Buffer {
	buffers := make([]*Buffer, count)
	for index := range buffers {
		buffers[index] = &Buffer{}
	}
	return buffers
}

func syntheticResources(buffers []*Buffer, access submissionAccess) submissionResources {
	resources := make(submissionResources, len(buffers))
	for index, buffer := range buffers {
		resources[index] = submissionResource{buffer: buffer, access: access}
	}
	return resources
}

func sealedSyntheticRecorder(childID uint64, buffers []*Buffer, access submissionAccess) *Recorder {
	return &Recorder{
		childID:   childID,
		state:     recorderSealed,
		resources: syntheticResources(buffers, access),
	}
}

// BenchmarkSubmissionModes measures per-submission fixed cost for many small
// recorded batches: blocking per-batch submission, asynchronous pipelined
// submission, and one fused queue submission carrying every batch.
func BenchmarkSubmissionModes(b *testing.B) {
	device, err := Open()
	if err != nil {
		b.Skipf("direct Vulkan device unavailable: %v", err)
	}
	defer device.Close()

	const batchCount = 8
	const payloadSize = 256
	payload := make([]byte, payloadSize)
	for index := range payload {
		payload[index] = byte(index)
	}
	buffers := make([]*Buffer, batchCount)
	for index := range buffers {
		buffer, err := device.NewBuffer(payloadSize)
		if err != nil {
			b.Fatalf("NewBuffer: %v", err)
		}
		defer buffer.Close()
		buffers[index] = buffer
	}
	record := func(b *testing.B, buffer *Buffer) *Recording {
		b.Helper()
		recorder, err := device.NewRecorder()
		if err != nil {
			b.Fatalf("NewRecorder: %v", err)
		}
		if err := recorder.TimestampBegin("upload"); err != nil {
			b.Fatalf("TimestampBegin: %v", err)
		}
		if err := recorder.Upload(buffer, 0, payload); err != nil {
			b.Fatalf("Upload: %v", err)
		}
		if err := recorder.TimestampEnd("upload"); err != nil {
			b.Fatalf("TimestampEnd: %v", err)
		}
		recording, err := recorder.Seal()
		if err != nil {
			b.Fatalf("Seal: %v", err)
		}
		return recording
	}

	b.Run("BlockingPerBatch", func(b *testing.B) {
		for range b.N {
			for _, buffer := range buffers {
				submission, err := record(b, buffer).Submit()
				if err != nil {
					b.Fatalf("Submit: %v", err)
				}
				if err := submission.Wait(); err != nil {
					b.Fatalf("Wait: %v", err)
				}
			}
		}
	})
	b.Run("AsyncPipelined", func(b *testing.B) {
		submissions := make([]*Submission, 0, batchCount)
		for range b.N {
			submissions = submissions[:0]
			for _, buffer := range buffers {
				submission, err := record(b, buffer).Submit()
				if err != nil {
					b.Fatalf("Submit: %v", err)
				}
				submissions = append(submissions, submission)
			}
			for _, submission := range submissions {
				if err := submission.Wait(); err != nil {
					b.Fatalf("Wait: %v", err)
				}
			}
		}
	})
	b.Run("FusedSingleSubmit", func(b *testing.B) {
		recordings := make([]*Recording, batchCount)
		var gpuNanos float64
		for range b.N {
			for index, buffer := range buffers {
				recordings[index] = record(b, buffer)
			}
			submission, err := device.Submit(recordings...)
			if err != nil {
				b.Fatalf("Submit: %v", err)
			}
			if err := submission.Wait(); err != nil {
				b.Fatalf("Wait: %v", err)
			}
			for _, recording := range recordings {
				spans, err := submission.Timestamps(recording)
				if err != nil {
					continue
				}
				for _, span := range spans {
					gpuNanos += float64(span.Duration.Nanoseconds())
				}
			}
		}
		if gpuNanos > 0 {
			b.ReportMetric(gpuNanos/float64(b.N), "gpu-ns/op")
		}
	})
}
