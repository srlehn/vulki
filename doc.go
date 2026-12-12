// Package vulki provides explicit, cgo-free GPU compute resources.
//
// Open acquires a compute device. Resources created from a Device remember
// their owner and may be closed explicitly; closing the Device closes any
// remaining children in reverse creation order, recorders and submissions
// before every other child, because a recorder can retain buffers, kernels,
// and binding sets created after it. The current implementation
// uses Vulkan directly through the low-level vk package.
//
// Buffer uploads and downloads and DispatchAndWait block until the requested
// queue work completes. A Recorder records commands and Recorder.Seal turns
// them into a Recording; Recording.Submit and Device.Submit return a
// Submission whose Wait or Poll observes completion, and Device.Submit carries
// several recordings in one queue submission in argument order. A recording
// from NewRecorder is submitted once and releases itself on completion; one
// from NewReusableRecorder is submitted again and again, taking per-submission
// host data through upload slots. Recorded uploads copy their input
// immediately, while recorded download destinations become valid only once
// completion is observed. Recorder.DispatchIndirect reads its workgroup counts
// from a device buffer, and Recorder.Fill and Recorder.Copy write and move
// device memory as recorded commands, so a pipeline can stay on the device
// without host round trips between stages. Recorder timestamp spans measure
// labeled device-side time; Submission.Timestamps reports them once completion
// is observed, or an error matching ErrTimestampsUnsupported when the compute
// queue cannot write usable timestamps. Device serializes calls that access
// its Vulkan queue, while submissions using disjoint buffers or only shared
// read-only buffers may remain in flight concurrently. Overlapping writes
// retain submission order. A submit that conflicts with a submission in flight
// waits until Wait or Poll of that submission, or Recording.Close of its
// recording, observes its fence, not merely until the device finishes it; the
// earlier download destinations are valid only once that Wait returns or a
// Poll reports completion. Individual child resources and recorders must not
// be used concurrently with Close; Recorder also rejects commands after Seal
// or Close. If a submitted fence cannot establish completion, later
// submissions fail and Device.Close retains the uncertain resources through
// its device-idle cleanup. Refused submissions match ErrDeviceUnavailable and
// Device.Err reports the sticky cause; ErrOutOfDeviceMemory and ErrDeviceLost
// classify the underlying Vulkan failures for errors.Is.
//
// The public API is experimental. The direct Vulkan path is cgo-free and has
// runtime evidence on Linux. All other platforms are unsupported backlog work.
package vulki
