package vulki

import (
	"fmt"
	"math"
	"time"

	"github.com/srlehn/vulki/vk"
)

// MaxTimestampSpans is the maximum number of flat timestamp spans one
// Recording can contain. Each span consumes two timestamp queries.
const MaxTimestampSpans = 64

const timestampQueryCount = 2 * MaxTimestampSpans

// TimestampSpan reports one labeled GPU timing span measured by a Recorder.
type TimestampSpan struct {
	// Label names the span as passed to TimestampBegin.
	Label string
	// Duration is the device-side time between the span's begin and end
	// timestamps.
	Duration time.Duration
}

// TimestampBegin records the start of a labeled GPU timing span. Spans are
// flat and sequential: the previous span must be ended first, and at most
// MaxTimestampSpans spans may be recorded per recording. Submission.Timestamps
// reports the measured spans once completion is observed. On a device without
// usable compute timestamps the span records nothing and
// Submission.Timestamps reports ErrTimestampsUnsupported; recording never
// fails for that reason.
func (r *Recorder) TimestampBegin(label string) error {
	if r == nil {
		return fmt.Errorf("vulki: recorder is closed")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if err := r.requireRecording(); err != nil {
		return err
	}
	if r.tsOpen {
		return fmt.Errorf("vulki: timestamp span %q is still open", r.tsLabels[len(r.tsLabels)-1])
	}
	if len(r.tsLabels) >= MaxTimestampSpans {
		return fmt.Errorf("vulki: at most %d timestamp spans per recording", MaxTimestampSpans)
	}
	state, err := r.device.beginOperation()
	if err != nil {
		return err
	}
	defer r.device.endOperation()
	if state.timestampsSupported() {
		// A timestamp is a command, so pending barriers keep their place
		// before it.
		r.flushBarriers(state)
		if r.tsPool == 0 {
			info := vk.QueryPoolCreateInfo{
				SType:      vk.StructureTypeQueryPoolCreateInfo,
				QueryType:  vk.QueryTypeTimestamp,
				QueryCount: timestampQueryCount,
			}
			pool, err := state.ops.createQueryPool(state.deviceFns, state.device, &info)
			if err != nil {
				return fmt.Errorf("vulki: create timestamp query pool: %w", err)
			}
			r.tsPool = pool
			state.ops.resetQueryPool(state.deviceFns, r.command, pool, 0, timestampQueryCount)
		}
		query := uint32(2 * len(r.tsLabels))
		state.ops.writeTimestamp(state.deviceFns, r.command, vk.PipelineStageTopOfPipeBit, r.tsPool, query)
	}
	r.tsLabels = append(r.tsLabels, label)
	r.tsOpen = true
	return nil
}

// TimestampEnd records the end of the currently open GPU timing span. The
// label must match the span's TimestampBegin label.
func (r *Recorder) TimestampEnd(label string) error {
	if r == nil {
		return fmt.Errorf("vulki: recorder is closed")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if err := r.requireRecording(); err != nil {
		return err
	}
	if !r.tsOpen {
		return fmt.Errorf("vulki: no open timestamp span to end")
	}
	current := r.tsLabels[len(r.tsLabels)-1]
	if current != label {
		return fmt.Errorf("vulki: timestamp span end %q does not match open span %q", label, current)
	}
	state, err := r.device.beginOperation()
	if err != nil {
		return err
	}
	defer r.device.endOperation()
	if state.timestampsSupported() && r.tsPool != 0 {
		r.flushBarriers(state)
		query := uint32(2*(len(r.tsLabels)-1) + 1)
		state.ops.writeTimestamp(state.deviceFns, r.command, vk.PipelineStageBottomOfPipeBit, r.tsPool, query)
	}
	r.tsOpen = false
	return nil
}

// readTimestampSpans reads the recorded timestamp queries after known queue
// completion and before the recorder's native resources are destroyed. The
// query pool reset is recorded in the command buffer ahead of the first
// write, so a reusable Recording yields fresh values on every submission.
func (r *Recorder) readTimestampSpans(state *deviceState) ([]TimestampSpan, error) {
	if len(r.tsLabels) == 0 {
		return nil, nil
	}
	if !state.timestampsSupported() || r.tsPool == 0 {
		return nil, ErrTimestampsUnsupported
	}
	raw := make([]uint64, 2*len(r.tsLabels))
	if err := state.ops.queryPoolResults(state.deviceFns, state.device, r.tsPool, 0, raw, 0); err != nil {
		return nil, fmt.Errorf("vulki: read timestamp queries: %w", err)
	}
	mask := uint64(math.MaxUint64)
	if bits := state.timestampValidBits; bits < 64 {
		mask = 1<<bits - 1
	}
	period := float64(state.timestampPeriod)
	spans := make([]TimestampSpan, len(r.tsLabels))
	for index, label := range r.tsLabels {
		delta := (raw[2*index+1] - raw[2*index]) & mask
		spans[index] = TimestampSpan{
			Label:    label,
			Duration: time.Duration(float64(delta) * period),
		}
	}
	return spans, nil
}
