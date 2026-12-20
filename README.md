# vulki

[![Go Reference](https://pkg.go.dev/badge/github.com/srlehn/vulki.svg)](https://pkg.go.dev/github.com/srlehn/vulki)
[![MIT license](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DeepWiki](https://img.shields.io/badge/DeepWiki-srlehn%2Fvulki-blue.svg)](https://deepwiki.com/srlehn/vulki)
![experimental](https://img.shields.io/badge/status-experimental-orange.svg)

Vulki is a cgo-free compute library with a small owner-bound Go API, direct
Vulkan execution, WGSL shader compilation, and experimental image registration.

Vulki loads Vulkan through
[`purego`](https://github.com/ebitengine/purego), compiles WGSL to SPIR-V with
[`gogpu/naga`](https://github.com/gogpu/naga), and does not require cgo.

This module is **experimental**. APIs may change. The root compute package is
usable for development, while image-registration accuracy and portability are
still being validated.

When you find any errors please report them as issues.

## Requirements

- Go 1.26 or newer.
- A 64-bit target.
- A Vulkan 1.1 loader and compute-capable device for GPU acceleration.
- ImageMagick's `convert` command only for the registration CLI self-test.

Vulkan is optional for image registration. The automatic correlator prefers the
GPU and falls back to the CPU implementation when Vulkan is unavailable.
The GPU path stages each packed input once, keeps every intermediate on the
device, and includes both uploads and the 64-byte result readback in one Vulkan
queue submission.

The GPU path is tested on Linux and has run in an app on one iPhone.
macOS, browser support, and other platform work are backlog only and are not
currently supported.

Android support is new. `Open` loads the system's `libvulkan.so`. A build needs
`CGO_ENABLED=1` and the NDK's C compiler as `CC`, because purego does not
support Android without cgo. It has run only in the Android emulator, on its
SwiftShader Vulkan, where the demo and the tests pass except `TestHighpass` in
`registration`, whose tolerance is tighter than SwiftShader's cosine. It has not
run on a phone.

Windows support is new. On `windows/amd64` the test suite and the demo pass
under Wine on Linux, whose Vulkan forwards to the host's driver; they have not
yet run on Windows itself.

iOS support is new. It has run with MoltenVK 1.4.2 as a framework that the app
embeds and links; a static MoltenVK, or a framework the app does not link, has
not been tried. iOS has no Vulkan loader, so the app carries MoltenVK and `Open`
looks for it in this order:

1. in the images already loaded into the process: a MoltenVK framework the app
   links, or a static MoltenVK whose `vkGetInstanceProcAddr` the link kept and
   exported;
1. as `MoltenVK.framework` on the executable's run path;
1. as `MoltenVK.framework` in the `Frameworks` directory beside the executable.

An embedded framework has to be signed with the app. An iOS build needs
`CGO_ENABLED=1`, because purego does not support iOS without it.

## Install

Add a package to a Go module:

```sh
go get github.com/srlehn/vulki
```

Install the example commands:

```sh
go install github.com/srlehn/vulki/cmd/demo@latest
go install github.com/srlehn/vulki/cmd/correlate@latest
```

## Packages

- The root `vulki` package provides owner-bound devices, buffers, reusable WGSL
  kernels, binding sets, synchronous dispatch, and command recording without
  exposing Vulkan handles.
- `shader` compiles WGSL source to SPIR-V.
- `vk` contains the low-level Vulkan types, constants, loader, and function
  wrappers used by the direct implementation.
- `registration` contains an experimental FFT-based phase-correlation pipeline for
  estimating rotation, scale, and translation between images.

### Migration from the legacy packages

- Replace `compute.NewContext` with `vulki.Open` and let each root resource
  remember its creating device.
- Replace Vulkan buffer flags and typed buffers with `Device.NewBuffer` plus
  explicit byte encoders matching the WGSL layout.
- Replace permanently bound compute pipelines with `Device.NewKernel` and
  reusable `Kernel.NewBindings` sets.
- Replace `shader.Compile(source, nil)` with `shader.Compile(source)` or the
  package's functional options.
- Replace the `imgproc` import path with `registration`; use its single
  `NewCorrelator` constructor and functional options.

The smallest complete compute example is in
[`cmd/demo`](cmd/demo). Its core setup looks like this:

```go
device, err := vulki.Open()
if err != nil {
    return err
}
defer device.Close()

input, err := device.NewBuffer(size)
if err != nil {
    return err
}
defer input.Close()

output, err := device.NewBuffer(size)
if err != nil {
    return err
}
defer output.Close()

kernel, err := device.NewKernel(vulki.KernelOptions{
    WGSL: wgslSource,
    Bindings: []vulki.BindingLayout{
        {Binding: 0, Access: vulki.BufferReadOnly},
        {Binding: 1, Access: vulki.BufferReadWrite},
    },
})
if err != nil {
    return err
}
defer kernel.Close()
```

Bind concrete buffers with `Kernel.NewBindings`, upload raw bytes through the
buffer, and call `Device.DispatchAndWait`. `cmd/demo` is the complete checked
example of that blocking upload, dispatch, and download flow. Use a `Recorder`
to batch arbitrary recorded uploads and downloads, aligned inline updates,
explicit compute barriers, and multiple dispatches into one queue submission.
`Recorder.Seal` ends the recording and returns a `Recording`.
`Recording.Submit` returns a `Submission` handle with non-blocking `Poll` and
blocking `Wait`, so the next batch can be recorded and submitted while an
earlier one executes, and `Device.Submit` carries several recordings in one
fused queue submission in argument order. Recorded download destinations
become valid only once completion is observed. `Recording.Close` behaves the
same for every recording: it releases an unsubmitted one, waits for a
submission in flight, and returns nil once a one-shot recording has released
itself, so a deferred `Close` is always correct. Closing a recording in flight
leaves its download destinations untouched, unless a `Wait` or `Poll` on
another goroutine had already begun to read the recording back; that call then
still fills them. Nothing writes a destination after `Close` has returned, so
reuse it only then. `Recorder.TimestampBegin` and `Recorder.TimestampEnd`
record up to `MaxTimestampSpans` flat labeled GPU timing spans per recording,
and `Submission.Timestamps` reports nanoseconds per label once completion is
observed; devices without usable compute-queue timestamps record nothing and
report `ErrTimestampsUnsupported`.
`Recorder.DispatchIndirect` takes its
workgroup counts from a device buffer instead of the host, so a producing
kernel in the same submission can size the next stage without a readback; the
counts are three `uint32` values at a four-byte-aligned offset and are not
validated on the host. It orders only earlier writes of the argument buffer
before that read, and records the barrier again only after a command that may
have written the buffer, so independent stages that read their counts from one
buffer can run side by side. Any other conflict between two dispatches needs an
explicit `Recorder.Barrier`.
`Recorder.Fill` clears or sets a four-byte-aligned range
to a repeated 32-bit value and `Recorder.Copy` copies between two device
buffers, both without a host round trip. `Recorder.UploadRegions` writes
several disjoint destination ranges from one staging resource and one host
mapping, packed tightly in argument order, so a caller with scattered payloads
neither builds a carrier slice nor holds one staging resource per range;
regions naming the same buffer are recorded as a single copy command.
`Recorder.FillRegions` fills several disjoint ranges, each with its own value,
behind one barrier before and one after instead of a pair around every fill.
Consecutive barriers, explicit or implied by a command, are recorded as one
pipeline barrier, and a dispatch that reuses the previous kernel or binding
set skips the redundant bind. The
recorder features are exercised end to end by the direct-device tests in
`recorder_test.go` and `recording_test.go`.
Compatible submissions from separate goroutines may remain in flight together:
disjoint buffers and shared read-only buffers can overlap, while any
overlapping write remains ordered. A submit that shares a buffer with a
submission in flight, where either side writes it, waits until an observer of
the earlier submission, `Submission.Wait`, `Submission.Poll`, or
`Recording.Close` of the earlier recording, finds its fence signaled;
completion on the device alone does not end the wait. The wait also ends,
with an error, when a recording of the waiting batch is closed, when the
device becomes unavailable, or when the device closes. A goroutine that is
responsible for observing the earlier submission must therefore wait for it
before it submits a conflicting recording, or that submit can block
indefinitely. The conflict wait ends before the observer fills the earlier
download destinations and publishes its result, so the later submit can
return while the earlier `Poll` still reports false. The device has finished
the earlier work by then and the readback uses that recording's own staging,
but its destinations are valid only once its `Wait` returns or its `Poll`
reports true. Submitting a recording whose previous submission has not yet
published its completion fails at once instead of waiting, as does
submitting a recording that another `Submit` call is still handling, also
while that call is inside the driver. Closing a claimed recording cancels its
submit while the submit waits for a conflicting submission or for another call
to leave the queue. Once the submit has taken the queue it is committed, even
before it calls `vkQueueSubmit`, and `Close` waits for it and for the batch it
submits. Even with nothing else in flight, `Device.Submit` can spend a long
time inside the driver, so a caller that records its next recording meanwhile
can submit from another goroutine.

Recordings come in two kinds, chosen when recording begins.
`Device.NewRecorder` records a one-shot command buffer with the one-time-submit
usage; its recording is submitted once and releases itself on completion.
`Device.NewReusableRecorder` records a command buffer that is submitted again
and again without recording it again, one submission in flight at a time. The
choice matters for speed both ways. On an NVIDIA GeForce RTX 3060, 300 small
dispatches with barriers executed in about 450 µs of GPU time as a one-shot
buffer and about 1150 µs as a reusable one, while replay saved about 1.7 ms of
host recording per submission; llvmpipe showed no GPU difference. Every
submission of a reusable recording replays every recorded command.
`Recorder.UploadSlot` records an upload whose staging `UploadSlot.Write`
rewrites before each submission at exactly the recorded length, and recorded
downloads refill their fixed destinations on every completed submission. A
reusable recorder refuses `Upload` and `UploadRegions`, because a fixed upload
would be copied from host memory again on every submission: upload fixed data
once with a one-shot recording and `Copy` it inside the reusable one, use
`Update` for small constants, and use `Fill` or `Copy` for resets.
`Device.Submit` accepts both kinds together, so one-time setup can run ahead
of a reusable recording in its first submission only. While a recording
lives, the buffers and binding sets it references refuse `Close`, and its
staging stays leased to it until it is released. Two recordings that write a
shared buffer serialize like any other conflicting submissions, so
double-buffered frames overlap only with disjoint working buffers.

Command pools, command buffers, and submission fences are leased exclusively
from bounded device-owned idle pools. Recorders, blocking dispatches, uploads,
and downloads reuse them only after completion and required resets succeed;
failed or ambiguous submission resources are never returned to idle reuse.

Host-visible staging buffers come from a second device-owned pool that both
`Buffer` transfers and recorded transfers draw from. `Device.ReserveTransfer`
pre-creates one for a known size and direction, so a caller that knows its
geometry during setup can move buffer creation, memory allocation, and the
first touch of the mapping off the first transfer. Reserving again for a size
an idle reservation already covers does nothing, reserving while that
reservation is in flight creates another, and a reservation is retained until
the device closes instead of being evicted by the ordinary idle limits. There
is a bounded number of live reservations, and a request beyond it returns an
error rather than appearing to succeed. Recorded staging returns to the pool
only once its submission completes, so overlapping submissions cannot share one
reservation and a caller that keeps several of a size in flight needs that many
reservations of it.

`KernelOptions.RequireFullSubgroups` asks for fully populated subgroups, which
makes deriving a subgroup index from the local invocation index valid. It needs
a Vulkan 1.3 device supporting `computeFullSubgroups`, fails with an error
matching `ErrFullSubgroupsUnsupported` when the device cannot guarantee them so
a caller can fall back, and requires the kernel's x workgroup size to be a
multiple of `Limits.SubgroupSize`. `KernelOptions.RequiredSubgroupSize` pins
the subgroup size instead of deriving it in the shader, so a kernel can divide
its workgroup into a known number of subgroups. It takes a power of two within
`Limits.MinSubgroupSize` and `Limits.MaxSubgroupSize`, and reports
`ErrRequiredSubgroupSizeUnsupported` on a device that cannot pin one, which
`Limits.RequiredSubgroupSizeSupported` predicts. Vulkan also bounds a pinned
kernel's workgroup: it may hold at most the required size times
`Limits.MaxComputeWorkgroupSubgroups` invocations, and `NewKernel` refuses a
larger one with an error that names the workgroup size and the bound. That
limit is zero, meaning unknown, on a device that does not report subgroup size
control.

WGSL `override` declarations take their declared default values unless
`KernelOptions.Overrides` or `shader.WithOverrides` supplies values for
them, as WebGPU's pipeline constants do. A key is the override's `@id` as a
decimal string, or its name when it has no `@id`, and every override that an
entry point of the source uses needs a value or a default. All supplied values
must be finite and fit the declaration's type, even for unused overrides.
Integer conversion truncates toward zero. Boolean conversion maps zero to false
and other finite values to true. The values are substituted
before SPIR-V generation, so each set of values compiles to its own module and
compile cache entry, and no Vulkan specialization constant is involved. An
error about an individual key matches `shader.ErrOverrideNotFound`,
`shader.ErrOverrideMissingValue`, `shader.ErrOverrideValueNotFinite`, or
`shader.ErrOverrideValueOutOfRange` with `errors.Is` and names the key.
A substitution failure such as a resulting zero workgroup size is a
`*shader.CompileError` with stage `shader.CompileStageOverrides`, empty
`Key`, and nil `Err`. WGSL lets an override size a
`var<workgroup>` array but not a private or function-local one. vulki does not
check a host-supplied workgroup size or workgroup array against the device
limits, apart from the invocation bound for a pinned subgroup size and the
X-dimension alignment required for full subgroups.

Kernels that use subgroup builtins or operations must start with the
`enable subgroups;` directive, which Naga 0.22 enforces as WGSL requires.
`shader.Compile` inserts bounds checks: an out-of-bounds array, vector,
matrix, or buffer index is replaced with the last valid index, as WebGPU
requires, because vulki does not enable Vulkan's robust buffer access. Every
loop also carries a counter that eventually breaks out of it, so a driver
compiler cannot treat the loop as endless, which is undefined behavior.
Validation admits subgroup operations and rejects every other optional WGSL
feature, such as 16- and 64-bit scalar types, because vulki enables no Vulkan
device feature for them.

Use `BufferUniform` for a fixed-size `var<uniform>` parameter block. Uniform
bindings are read-only, and the bound buffer must not exceed
`Limits.MaxUniformBufferSize`; runtime-sized arrays remain storage-buffer
bindings. `Limits.MinUniformBufferOffsetAlignment` reports the device's native
uniform-buffer offset alignment.

`Device.Info` reports the selected adapter and its compute limits, including
device-local memory capacity, the subgroup size, its supported range, the
supported subgroup operation classes, and whether the device can guarantee
full subgroups, so a kernel can pick a workgroup size or choose between a
subgroup path and a fallback without building a kernel to find out. Subgroup
values are zero when the implementation does not report them, which means
unknown rather than unsupported.

Failures keep their Vulkan cause inspectable with `errors.Is`:
`ErrOutOfDeviceMemory` marks recoverable device memory exhaustion,
`ErrDeviceLost` marks a lost device, and `ErrDeviceUnavailable` marks a device
that refuses further submissions after a failed fence wait. `Device.Err`
reports that unavailable state and its cause.

### Pipeline cache

`Open` creates one application-managed Vulkan pipeline cache per device and
`NewKernel` persists it after each successful pipeline creation. This is
enabled by default so compiled pipelines can be reused by later processes and
by differently named executables. The default file is
`os.UserCacheDir()/vulki/pipeline-<pipelineCacheUUID>.bin`.

Set `VULKI_PIPELINE_CACHE=off` to disable both the in-memory cache and disk
persistence. Set `VULKI_PIPELINE_CACHE_PATH` to an exact file path to override
the default location. Cache files are device- and driver-specific opaque data;
Vulki validates their standard header before use. Missing, corrupt, mismatched,
unreadable, or unwritable files are ignored, so cache failures do not change
the result of `Open` or `NewKernel`.

On Android, `os.UserCacheDir()` reads `XDG_CACHE_HOME` and then `HOME`, and a
process there need not have either pointing at a directory it may write. An
Android app sets `VULKI_PIPELINE_CACHE_PATH` before `Open`, to a file in its
cache directory from `Context.getCacheDir()`; without it, the cache lasts only
as long as the device.

## Commands

Run the WGSL compute demo, which doubles 256 `float32` values and verifies the
readback:

```sh
go run ./cmd/demo
```

Estimate the transform between two PNG images:

```sh
go run ./cmd/correlate image-a.png image-b.png
```

The command uses `-backend auto` by default. Use `-backend vulkan` to require
Vulkan or `-backend cpu` to bypass Vulkan explicitly:

```sh
go run ./cmd/correlate -backend cpu image-a.png image-b.png
```

The two input images must have the same pixel dimensions. Inputs with different
dimensions are rejected until the higher-resolution-image semantics from the
reference algorithm are implemented explicitly.

Phase-correlation peaks are normalized to the theoretical `[0, 1]` range.
Matches at or below the paper's `0.03` validity threshold return
`registration.ErrLowConfidence` instead of a transform.

Run the randomized registration self-test for one PNG. Add `-save` to write a
stacked comparison image:

```sh
go run ./cmd/correlate -save image.png
```

The registration command is a research tool. Its reported transform should be
checked against known inputs before relying on it.

Library users get the same GPU-first behavior from
`registration.NewCorrelator(maxW, maxH)`. Pass
`registration.WithBackend(registration.BackendVulkan)` or
`registration.WithBackend(registration.BackendCPU)` to require a backend, or
use `registration.WithDevice(device)` to borrow an existing root device.
`Correlator.Backend` reports the implementation actually in use, and
`FallbackReason` explains an automatic CPU selection. `PhaseCorrelate` accepts
any `image.Image` implementation and converts non-RGBA inputs internally.

## Development

```sh
go test ./...
go vet ./...
```

CPU registration tests do not establish support for untested platforms. GPU
tests skip when no suitable Vulkan loader, driver, or device is available; a
skip is not GPU evidence.
When `spirv-val` is installed, the image-processing shader test also validates
every generated module against the Vulkan 1.1 SPIR-V rules.

Dependencies are vendored, so the test and build commands use the checked-in
dependency source by default.

## License

Vulki is available under the [MIT License](LICENSE).
