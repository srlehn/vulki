package vulki

import (
	"errors"
	"sync"
	"sync/atomic"
	"testing"
	"unsafe"

	"github.com/srlehn/vulki/vk"
)

// commandResourceCounts counts native command resource operations. The fakes
// update it under mu because concurrent submissions recycle resources from
// several goroutines; tests read it after synchronizing with those goroutines.
type commandResourceCounts struct {
	mu             sync.Mutex
	poolCreates    int
	poolDestroys   int
	bufferCreates  int
	fenceCreates   int
	fenceDestroys  int
	commandResets  int
	fenceResets    int
	poolCreateInfo []vk.CommandPoolCreateInfo
}

func configureCommandResourceTestOps(device *Device, counts *commandResourceCounts) {
	device.state.ops.createCommandPool = func(
		_ *vk.DeviceFuncs, _ vk.Device, info *vk.CommandPoolCreateInfo,
	) (vk.CommandPool, error) {
		counts.mu.Lock()
		defer counts.mu.Unlock()
		counts.poolCreates++
		counts.poolCreateInfo = append(counts.poolCreateInfo, *info)
		return vk.CommandPool(100 + counts.poolCreates), nil
	}
	device.state.ops.destroyCommandPool = func(*vk.DeviceFuncs, vk.Device, vk.CommandPool) {
		counts.mu.Lock()
		defer counts.mu.Unlock()
		counts.poolDestroys++
	}
	device.state.ops.allocateCommandBuffers = func(
		*vk.DeviceFuncs, vk.Device, *vk.CommandBufferAllocateInfo,
	) ([]vk.CommandBuffer, error) {
		counts.mu.Lock()
		defer counts.mu.Unlock()
		counts.bufferCreates++
		return []vk.CommandBuffer{vk.CommandBuffer(200 + counts.bufferCreates)}, nil
	}
	device.state.ops.beginCommandBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, *vk.CommandBufferBeginInfo) error {
		return nil
	}
	device.state.ops.endCommandBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer) error { return nil }
	device.state.ops.resetCommandBuffer = func(
		*vk.DeviceFuncs, vk.CommandBuffer, vk.CommandBufferResetFlags,
	) error {
		counts.mu.Lock()
		defer counts.mu.Unlock()
		counts.commandResets++
		return nil
	}
	device.state.ops.createFence = func(
		*vk.DeviceFuncs, vk.Device, *vk.FenceCreateInfo,
	) (vk.Fence, error) {
		counts.mu.Lock()
		defer counts.mu.Unlock()
		counts.fenceCreates++
		return vk.Fence(300 + counts.fenceCreates), nil
	}
	device.state.ops.destroyFence = func(*vk.DeviceFuncs, vk.Device, vk.Fence) {
		counts.mu.Lock()
		defer counts.mu.Unlock()
		counts.fenceDestroys++
	}
	device.state.ops.resetFences = func(*vk.DeviceFuncs, vk.Device, []vk.Fence) error {
		counts.mu.Lock()
		defer counts.mu.Unlock()
		counts.fenceResets++
		return nil
	}
	device.state.ops.queueSubmit = func(*vk.DeviceFuncs, vk.Queue, []vk.SubmitInfo, vk.Fence) error {
		return nil
	}
	device.state.ops.waitForFences = func(*vk.DeviceFuncs, vk.Device, []vk.Fence, bool, uint64) error {
		return nil
	}
}

func idleCommandResourceCounts(device *Device) (commands, fences int) {
	device.commandResourceMu.Lock()
	defer device.commandResourceMu.Unlock()
	return len(device.idleCommandResources), len(device.idleFenceResources)
}

func TestRepeatedRecorderSubmissionsReuseCommandResources(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	counts := &commandResourceCounts{}
	configureCommandResourceTestOps(device, counts)
	var submittedCommands []vk.CommandBuffer
	var submittedFences []vk.Fence
	device.state.ops.queueSubmit = func(
		_ *vk.DeviceFuncs, _ vk.Queue, submits []vk.SubmitInfo, fence vk.Fence,
	) error {
		submittedFences = append(submittedFences, fence)
		commands := unsafe.Slice(submits[0].PCommandBuffers, submits[0].CommandBufferCount)
		submittedCommands = append(submittedCommands, commands...)
		return nil
	}

	for range 2 {
		recorder, err := device.NewRecorder()
		if err != nil {
			t.Fatalf("NewRecorder: %v", err)
		}
		if err := submitAndWait(recorder); err != nil {
			t.Fatalf("submit and wait: %v", err)
		}
	}

	if counts.poolCreates != 1 || counts.bufferCreates != 1 || counts.fenceCreates != 1 {
		t.Fatalf("native creations: pools=%d buffers=%d fences=%d, want 1 each",
			counts.poolCreates, counts.bufferCreates, counts.fenceCreates)
	}
	if counts.commandResets != 2 || counts.fenceResets != 2 {
		t.Fatalf("native resets: commands=%d fences=%d, want 2 each",
			counts.commandResets, counts.fenceResets)
	}
	if len(submittedCommands) != 2 || submittedCommands[0] != submittedCommands[1] {
		t.Fatalf("submitted commands = %v, want the same command buffer twice", submittedCommands)
	}
	if len(submittedFences) != 2 || submittedFences[0] != submittedFences[1] {
		t.Fatalf("submitted fences = %v, want the same fence twice", submittedFences)
	}
	if len(counts.poolCreateInfo) != 1 ||
		counts.poolCreateInfo[0].Flags&vk.CommandPoolCreateResetCommandBufferBit == 0 {
		t.Fatalf("command pool create info = %+v, want reset-command-buffer flag", counts.poolCreateInfo)
	}
	if commands, fences := idleCommandResourceCounts(device); commands != 1 || fences != 1 {
		t.Fatalf("idle resources: commands=%d fences=%d, want 1 each", commands, fences)
	}
}

func TestFusedSubmissionRecyclesEveryCommandResource(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	counts := &commandResourceCounts{}
	configureCommandResourceTestOps(device, counts)

	for range 2 {
		first, err := device.NewRecorder()
		if err != nil {
			t.Fatalf("first NewRecorder: %v", err)
		}
		second, err := device.NewRecorder()
		if err != nil {
			t.Fatalf("second NewRecorder: %v", err)
		}
		submission, err := device.Submit(sealForTest(t, first), sealForTest(t, second))
		if err != nil {
			t.Fatalf("Submit: %v", err)
		}
		if err := submission.Wait(); err != nil {
			t.Fatalf("Wait: %v", err)
		}
	}
	if counts.poolCreates != 2 || counts.bufferCreates != 2 || counts.fenceCreates != 1 {
		t.Fatalf("fused creations: pools=%d buffers=%d fences=%d, want 2, 2, 1",
			counts.poolCreates, counts.bufferCreates, counts.fenceCreates)
	}
	if counts.commandResets != 4 || counts.fenceResets != 2 {
		t.Fatalf("fused resets: commands=%d fences=%d, want 4 and 2",
			counts.commandResets, counts.fenceResets)
	}
	if commands, fences := idleCommandResourceCounts(device); commands != 2 || fences != 1 {
		t.Fatalf("idle fused resources: commands=%d fences=%d, want 2 and 1", commands, fences)
	}
}

func TestSubmissionPollRecyclesCommandResources(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	counts := &commandResourceCounts{}
	configureCommandResourceTestOps(device, counts)
	var signaled atomic.Bool
	device.state.ops.waitForFences = func(
		_ *vk.DeviceFuncs, _ vk.Device, _ []vk.Fence, _ bool, timeout uint64,
	) error {
		if signaled.Load() {
			return nil
		}
		if timeout == 0 {
			return &vk.Error{Op: "vkWaitForFences", Result: vk.Timeout}
		}
		return nil
	}
	recorder, err := device.NewRecorder()
	if err != nil {
		t.Fatalf("NewRecorder: %v", err)
	}
	submission, err := sealAndSubmit(recorder)
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	if done, err := submission.Poll(); done || err != nil {
		t.Fatalf("pending Poll = %v, %v, want false, nil", done, err)
	}
	if commands, fences := idleCommandResourceCounts(device); commands != 0 || fences != 0 {
		t.Fatalf("pending submission exposed idle resources: commands=%d fences=%d", commands, fences)
	}
	signaled.Store(true)
	if done, err := submission.Poll(); !done || err != nil {
		t.Fatalf("completed Poll = %v, %v, want true, nil", done, err)
	}
	if commands, fences := idleCommandResourceCounts(device); commands != 1 || fences != 1 {
		t.Fatalf("completed submission idle resources: commands=%d fences=%d, want 1 each", commands, fences)
	}
}

func TestRepeatedBufferTransfersReuseCommandResources(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	counts := &commandResourceCounts{}
	configureCommandResourceTestOps(device, counts)
	mapped := make([]byte, 16)
	device.state.ops.mapMemory = func(*vk.DeviceFuncs, vk.Device, vk.DeviceMemory, uint64, uint64) (unsafe.Pointer, error) {
		return unsafe.Pointer(&mapped[0]), nil
	}
	device.state.ops.unmapMemory = func(*vk.DeviceFuncs, vk.Device, vk.DeviceMemory) {}
	device.state.ops.bufferBarriers = func(
		*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineStageFlags, vk.PipelineStageFlags, []vk.BufferMemoryBarrier,
	) {
	}
	device.state.ops.copyBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, vk.Buffer, []vk.BufferCopy) {}

	buffer, err := device.NewBuffer(16)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	for range 2 {
		if err := buffer.Upload([]byte{1, 2, 3, 4}); err != nil {
			t.Fatalf("Upload: %v", err)
		}
		if err := buffer.Download(make([]byte, 4)); err != nil {
			t.Fatalf("Download: %v", err)
		}
	}
	if counts.poolCreates != 1 || counts.bufferCreates != 1 || counts.fenceCreates != 1 {
		t.Fatalf("transfer creations: pools=%d buffers=%d fences=%d, want 1 each",
			counts.poolCreates, counts.bufferCreates, counts.fenceCreates)
	}
	if counts.commandResets != 4 || counts.fenceResets != 4 {
		t.Fatalf("transfer resets: commands=%d fences=%d, want 4 each",
			counts.commandResets, counts.fenceResets)
	}
}

func TestRecorderAndTransferShareCommandResourcePool(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	counts := &commandResourceCounts{}
	configureCommandResourceTestOps(device, counts)
	mapped := make([]byte, 16)
	device.state.ops.mapMemory = func(*vk.DeviceFuncs, vk.Device, vk.DeviceMemory, uint64, uint64) (unsafe.Pointer, error) {
		return unsafe.Pointer(&mapped[0]), nil
	}
	device.state.ops.unmapMemory = func(*vk.DeviceFuncs, vk.Device, vk.DeviceMemory) {}
	device.state.ops.bufferBarriers = func(
		*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineStageFlags, vk.PipelineStageFlags, []vk.BufferMemoryBarrier,
	) {
	}
	device.state.ops.copyBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.Buffer, vk.Buffer, []vk.BufferCopy) {}

	recorder, err := device.NewRecorder()
	if err != nil {
		t.Fatalf("NewRecorder: %v", err)
	}
	if err := submitAndWait(recorder); err != nil {
		t.Fatalf("submit and wait: %v", err)
	}
	buffer, err := device.NewBuffer(16)
	if err != nil {
		t.Fatalf("NewBuffer: %v", err)
	}
	if err := buffer.Upload([]byte{1, 2, 3, 4}); err != nil {
		t.Fatalf("Upload: %v", err)
	}
	if counts.poolCreates != 1 || counts.fenceCreates != 1 {
		t.Fatalf("recorder then transfer creations: pools=%d fences=%d, want 1 each",
			counts.poolCreates, counts.fenceCreates)
	}
}

func TestDispatchAndWaitReusesCommandResources(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	counts := &commandResourceCounts{}
	configureCommandResourceTestOps(device, counts)
	device.state.ops.bufferBarriers = func(
		*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineStageFlags, vk.PipelineStageFlags, []vk.BufferMemoryBarrier,
	) {
	}
	device.state.kernelOps.bindPipeline = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineBindPoint, vk.Pipeline) {}
	device.state.kernelOps.bindDescriptorSets = func(
		*vk.DeviceFuncs, vk.CommandBuffer, vk.PipelineBindPoint, vk.PipelineLayout, uint32, []vk.DescriptorSet,
	) {
	}
	device.state.kernelOps.dispatch = func(*vk.DeviceFuncs, vk.CommandBuffer, uint32, uint32, uint32) {}
	buffer := &Buffer{device: device}
	kernel := &Kernel{device: device, pipeline: 3, pipelineLayout: 4}
	bindings := &BindingSet{
		device:    device,
		kernel:    kernel,
		set:       5,
		handles:   []vk.Buffer{6},
		resources: submissionResources{{buffer: buffer, access: submissionRead}},
	}
	for range 2 {
		if err := device.DispatchAndWait(kernel, bindings, Workgroups{X: 1, Y: 1, Z: 1}); err != nil {
			t.Fatalf("DispatchAndWait: %v", err)
		}
	}
	if counts.poolCreates != 1 || counts.bufferCreates != 1 || counts.fenceCreates != 1 {
		t.Fatalf("dispatch creations: pools=%d buffers=%d fences=%d, want 1 each",
			counts.poolCreates, counts.bufferCreates, counts.fenceCreates)
	}
	if counts.commandResets != 2 || counts.fenceResets != 2 {
		t.Fatalf("dispatch resets: commands=%d fences=%d, want 2 each",
			counts.commandResets, counts.fenceResets)
	}
}

func TestConcurrentCommandResourceLeasesAreExclusive(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	var nextPool atomic.Uint64
	var nextCommand atomic.Uint64
	device.state.ops.createCommandPool = func(
		*vk.DeviceFuncs, vk.Device, *vk.CommandPoolCreateInfo,
	) (vk.CommandPool, error) {
		return vk.CommandPool(nextPool.Add(1)), nil
	}
	device.state.ops.allocateCommandBuffers = func(
		*vk.DeviceFuncs, vk.Device, *vk.CommandBufferAllocateInfo,
	) ([]vk.CommandBuffer, error) {
		return []vk.CommandBuffer{vk.CommandBuffer(nextCommand.Add(1))}, nil
	}
	device.state.ops.resetCommandBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.CommandBufferResetFlags) error {
		return nil
	}
	device.state.ops.destroyCommandPool = func(*vk.DeviceFuncs, vk.Device, vk.CommandPool) {}

	leased := make(chan *commandResource, 2)
	release := make(chan struct{})
	var workers sync.WaitGroup
	for range 2 {
		workers.Add(1)
		go func() {
			defer workers.Done()
			resource, err := device.acquireCommandResource(device.state)
			if err != nil {
				leased <- nil
				return
			}
			leased <- resource
			<-release
			_ = device.recycleCommandResource(device.state, resource)
		}()
	}
	first := <-leased
	second := <-leased
	if first == nil || second == nil {
		t.Fatal("concurrent command resource acquisition failed")
	}
	if first == second || first.pool == second.pool || first.command == second.command {
		t.Fatalf("concurrent leases shared resources: first=%+v second=%+v", first, second)
	}
	close(release)
	workers.Wait()
	if commands, _ := idleCommandResourceCounts(device); commands != 2 {
		t.Fatalf("idle commands after concurrent release = %d, want 2", commands)
	}
}

func TestRecorderAbortRecyclesCommandResource(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	counts := &commandResourceCounts{}
	configureCommandResourceTestOps(device, counts)
	recorder, err := device.NewRecorder()
	if err != nil {
		t.Fatalf("NewRecorder: %v", err)
	}
	firstCommand := recorder.command
	if err := recorder.Close(); err != nil {
		t.Fatalf("Abort: %v", err)
	}
	second, err := device.NewRecorder()
	if err != nil {
		t.Fatalf("second NewRecorder: %v", err)
	}
	if second.command != firstCommand {
		t.Fatalf("second command = %d, want recycled %d", second.command, firstCommand)
	}
	if err := second.Close(); err != nil {
		t.Fatalf("second Abort: %v", err)
	}
	if counts.poolCreates != 1 || counts.commandResets != 2 {
		t.Fatalf("abort lifecycle: pool creates=%d command resets=%d, want 1 and 2",
			counts.poolCreates, counts.commandResets)
	}
}

func TestRecorderAbortResetFailureDiscardsCommandResource(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	counts := &commandResourceCounts{}
	configureCommandResourceTestOps(device, counts)
	resetErr := errors.New("injected abort reset failure")
	device.state.ops.resetCommandBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.CommandBufferResetFlags) error {
		return resetErr
	}
	recorder, err := device.NewRecorder()
	if err != nil {
		t.Fatalf("NewRecorder: %v", err)
	}
	if err := recorder.Close(); !errors.Is(err, resetErr) {
		t.Fatalf("Abort error = %v, want reset failure", err)
	}
	if commands, _ := idleCommandResourceCounts(device); commands != 0 {
		t.Fatalf("idle commands after reset failure = %d, want 0", commands)
	}
	if counts.poolDestroys != 1 {
		t.Fatalf("destroyed command pools = %d, want 1", counts.poolDestroys)
	}
}

func TestCommandResourceFailuresNeverRecyclePoisonedBundle(t *testing.T) {
	t.Run("primary recording error survives reset failure", func(t *testing.T) {
		device, _, _ := fakeBufferDevice("")
		counts := &commandResourceCounts{}
		configureCommandResourceTestOps(device, counts)
		endErr := errors.New("injected end failure")
		resetErr := errors.New("injected cleanup reset failure")
		device.state.ops.endCommandBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer) error {
			return endErr
		}
		device.state.ops.resetCommandBuffer = func(
			*vk.DeviceFuncs, vk.CommandBuffer, vk.CommandBufferResetFlags,
		) error {
			return resetErr
		}
		recorder, err := device.NewRecorder()
		if err != nil {
			t.Fatalf("NewRecorder: %v", err)
		}
		if err := submitAndWait(recorder); !errors.Is(err, endErr) || !errors.Is(err, resetErr) {
			t.Fatalf("submit and wait error = %v, want both end and cleanup reset failures", err)
		}
		if commands, fences := idleCommandResourceCounts(device); commands != 0 || fences != 0 {
			t.Fatalf("idle resources after combined failure: commands=%d fences=%d", commands, fences)
		}
		if counts.poolDestroys != 1 {
			t.Fatalf("destroyed command pools = %d, want 1", counts.poolDestroys)
		}
	})

	t.Run("submit", func(t *testing.T) {
		device, _, _ := fakeBufferDevice("")
		counts := &commandResourceCounts{}
		configureCommandResourceTestOps(device, counts)
		submitErr := errors.New("injected submit failure")
		device.state.ops.queueSubmit = func(*vk.DeviceFuncs, vk.Queue, []vk.SubmitInfo, vk.Fence) error {
			return submitErr
		}
		recorder, err := device.NewRecorder()
		if err != nil {
			t.Fatalf("NewRecorder: %v", err)
		}
		if err := submitAndWait(recorder); !errors.Is(err, submitErr) {
			t.Fatalf("submit and wait error = %v, want submit failure", err)
		}
		if commands, fences := idleCommandResourceCounts(device); commands != 0 || fences != 0 {
			t.Fatalf("idle resources after submit failure: commands=%d fences=%d", commands, fences)
		}
		if counts.poolDestroys != 1 || counts.fenceDestroys != 1 {
			t.Fatalf("destroy counts: pools=%d fences=%d, want 1 each",
				counts.poolDestroys, counts.fenceDestroys)
		}
	})

	t.Run("wait", func(t *testing.T) {
		device, _, _ := fakeBufferDevice("")
		counts := &commandResourceCounts{}
		configureCommandResourceTestOps(device, counts)
		waitErr := errors.New("injected wait failure")
		device.state.ops.waitForFences = func(*vk.DeviceFuncs, vk.Device, []vk.Fence, bool, uint64) error {
			return waitErr
		}
		recorder, err := device.NewRecorder()
		if err != nil {
			t.Fatalf("NewRecorder: %v", err)
		}
		submission, err := sealAndSubmit(recorder)
		if err != nil {
			t.Fatalf("Submit: %v", err)
		}
		if err := submission.Wait(); !errors.Is(err, waitErr) {
			t.Fatalf("Wait error = %v, want wait failure", err)
		}
		if counts.poolDestroys != 0 || counts.fenceDestroys != 0 {
			t.Fatal("ambiguous wait destroyed resources before safe device-idle cleanup")
		}
		if err := submission.closeFromDevice(); err != nil {
			t.Fatalf("submission closeFromDevice: %v", err)
		}
		if err := recorder.closeFromDevice(); err != nil {
			t.Fatalf("recorder closeFromDevice: %v", err)
		}
		if counts.poolDestroys != 1 || counts.fenceDestroys != 1 {
			t.Fatalf("safe cleanup counts: pools=%d fences=%d, want 1 each",
				counts.poolDestroys, counts.fenceDestroys)
		}
	})

	t.Run("command reset", func(t *testing.T) {
		device, _, _ := fakeBufferDevice("")
		counts := &commandResourceCounts{}
		configureCommandResourceTestOps(device, counts)
		resetErr := errors.New("injected command reset failure")
		device.state.ops.resetCommandBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, vk.CommandBufferResetFlags) error {
			return resetErr
		}
		recorder, err := device.NewRecorder()
		if err != nil {
			t.Fatalf("NewRecorder: %v", err)
		}
		if err := submitAndWait(recorder); !errors.Is(err, resetErr) {
			t.Fatalf("submit and wait error = %v, want command reset failure", err)
		}
		if commands, fences := idleCommandResourceCounts(device); commands != 0 || fences != 1 {
			t.Fatalf("idle resources: commands=%d fences=%d, want 0 and 1", commands, fences)
		}
		if counts.poolDestroys != 1 {
			t.Fatalf("destroyed command pools = %d, want 1", counts.poolDestroys)
		}
	})

	t.Run("fence reset", func(t *testing.T) {
		device, _, _ := fakeBufferDevice("")
		counts := &commandResourceCounts{}
		configureCommandResourceTestOps(device, counts)
		resetErr := errors.New("injected fence reset failure")
		device.state.ops.resetFences = func(*vk.DeviceFuncs, vk.Device, []vk.Fence) error {
			return resetErr
		}
		recorder, err := device.NewRecorder()
		if err != nil {
			t.Fatalf("NewRecorder: %v", err)
		}
		if err := submitAndWait(recorder); !errors.Is(err, resetErr) {
			t.Fatalf("submit and wait error = %v, want fence reset failure", err)
		}
		if commands, fences := idleCommandResourceCounts(device); commands != 1 || fences != 0 {
			t.Fatalf("idle resources: commands=%d fences=%d, want 1 and 0", commands, fences)
		}
		if counts.fenceDestroys != 1 {
			t.Fatalf("destroyed fences = %d, want 1", counts.fenceDestroys)
		}
	})
}

func TestCommandResourcePartialCreationFailureCleansUp(t *testing.T) {
	t.Run("command pool", func(t *testing.T) {
		device, _, _ := fakeBufferDevice("")
		createErr := errors.New("injected pool failure")
		device.state.ops.createCommandPool = func(
			*vk.DeviceFuncs, vk.Device, *vk.CommandPoolCreateInfo,
		) (vk.CommandPool, error) {
			return 0, createErr
		}
		destroyed := 0
		device.state.ops.destroyCommandPool = func(*vk.DeviceFuncs, vk.Device, vk.CommandPool) { destroyed++ }
		if _, err := device.acquireCommandResource(device.state); !errors.Is(err, createErr) {
			t.Fatalf("acquire error = %v, want pool failure", err)
		}
		if destroyed != 0 {
			t.Fatalf("destroyed command pools = %d, want 0", destroyed)
		}
	})

	t.Run("command buffer", func(t *testing.T) {
		device, _, _ := fakeBufferDevice("")
		allocateErr := errors.New("injected command allocation failure")
		device.state.ops.createCommandPool = func(
			*vk.DeviceFuncs, vk.Device, *vk.CommandPoolCreateInfo,
		) (vk.CommandPool, error) {
			return 11, nil
		}
		device.state.ops.allocateCommandBuffers = func(
			*vk.DeviceFuncs, vk.Device, *vk.CommandBufferAllocateInfo,
		) ([]vk.CommandBuffer, error) {
			return nil, allocateErr
		}
		destroyed := 0
		device.state.ops.destroyCommandPool = func(*vk.DeviceFuncs, vk.Device, vk.CommandPool) { destroyed++ }
		if _, err := device.acquireCommandResource(device.state); !errors.Is(err, allocateErr) {
			t.Fatalf("acquire error = %v, want allocation failure", err)
		}
		if destroyed != 1 {
			t.Fatalf("destroyed command pools = %d, want 1", destroyed)
		}
	})

	t.Run("begin recording", func(t *testing.T) {
		device, _, _ := fakeBufferDevice("")
		counts := &commandResourceCounts{}
		configureCommandResourceTestOps(device, counts)
		beginErr := errors.New("injected begin failure")
		device.state.ops.beginCommandBuffer = func(*vk.DeviceFuncs, vk.CommandBuffer, *vk.CommandBufferBeginInfo) error {
			return beginErr
		}
		if _, err := device.NewRecorder(); !errors.Is(err, beginErr) {
			t.Fatalf("NewRecorder error = %v, want begin failure", err)
		}
		if counts.poolDestroys != 1 {
			t.Fatalf("destroyed command pools = %d, want 1", counts.poolDestroys)
		}
		if commands, _ := idleCommandResourceCounts(device); commands != 0 {
			t.Fatalf("idle commands after begin failure = %d, want 0", commands)
		}
	})

	t.Run("submission fence", func(t *testing.T) {
		device, _, _ := fakeBufferDevice("")
		counts := &commandResourceCounts{}
		configureCommandResourceTestOps(device, counts)
		fenceErr := errors.New("injected fence creation failure")
		device.state.ops.createFence = func(*vk.DeviceFuncs, vk.Device, *vk.FenceCreateInfo) (vk.Fence, error) {
			return 0, fenceErr
		}
		recorder, err := device.NewRecorder()
		if err != nil {
			t.Fatalf("NewRecorder: %v", err)
		}
		if err := submitAndWait(recorder); !errors.Is(err, fenceErr) {
			t.Fatalf("submit and wait error = %v, want fence failure", err)
		}
		if commands, fences := idleCommandResourceCounts(device); commands != 1 || fences != 0 {
			t.Fatalf("idle resources: commands=%d fences=%d, want 1 and 0", commands, fences)
		}
		if counts.poolDestroys != 0 || counts.fenceDestroys != 0 {
			t.Fatalf("destructions: pools=%d fences=%d, want 0", counts.poolDestroys, counts.fenceDestroys)
		}
	})
}

func TestCommandResourceIdlePoolIsBounded(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	counts := &commandResourceCounts{}
	configureCommandResourceTestOps(device, counts)
	resources := make([]*commandResource, maxIdleCommandResources+1)
	for index := range resources {
		var err error
		resources[index], err = device.acquireCommandResource(device.state)
		if err != nil {
			t.Fatalf("acquire %d: %v", index, err)
		}
	}
	for _, resource := range resources {
		if err := device.recycleCommandResource(device.state, resource); err != nil {
			t.Fatalf("recycle: %v", err)
		}
	}
	if commands, _ := idleCommandResourceCounts(device); commands != maxIdleCommandResources {
		t.Fatalf("idle command resources = %d, want %d", commands, maxIdleCommandResources)
	}
	if counts.poolDestroys != 1 {
		t.Fatalf("overflow command pool destructions = %d, want 1", counts.poolDestroys)
	}
	fences := make([]*fenceResource, maxIdleFenceResources+1)
	for index := range fences {
		var err error
		fences[index], err = device.acquireFenceResource(device.state)
		if err != nil {
			t.Fatalf("acquire fence %d: %v", index, err)
		}
	}
	for _, fence := range fences {
		device.releaseUnusedFenceResource(device.state, fence)
	}
	if _, idleFences := idleCommandResourceCounts(device); idleFences != maxIdleFenceResources {
		t.Fatalf("idle fence resources = %d, want %d", idleFences, maxIdleFenceResources)
	}
	if counts.fenceDestroys != 1 {
		t.Fatalf("overflow fence destructions = %d, want 1", counts.fenceDestroys)
	}
}

func TestDeviceCloseDestroysIdleCommandResourcesOnce(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	counts := &commandResourceCounts{}
	configureCommandResourceTestOps(device, counts)
	device.state.deviceFns = &vk.DeviceFuncs{}
	waits := 0
	device.state.hooks.deviceWaitIdle = func(*vk.DeviceFuncs, vk.Device) error {
		waits++
		return nil
	}
	destroyedDevices := 0
	device.state.hooks.destroyDevice = func(*vk.DeviceFuncs, vk.Device) { destroyedDevices++ }

	recorder, err := device.NewRecorder()
	if err != nil {
		t.Fatalf("NewRecorder: %v", err)
	}
	if err := submitAndWait(recorder); err != nil {
		t.Fatalf("submit and wait: %v", err)
	}
	if err := device.Close(); err != nil {
		t.Fatalf("Device.Close: %v", err)
	}
	if err := device.Close(); err != nil {
		t.Fatalf("second Device.Close: %v", err)
	}
	if counts.poolDestroys != 1 || counts.fenceDestroys != 1 {
		t.Fatalf("idle cleanup: pools=%d fences=%d, want 1 each",
			counts.poolDestroys, counts.fenceDestroys)
	}
	if waits != 1 || destroyedDevices != 1 {
		t.Fatalf("device cleanup: waits=%d destroys=%d, want 1 each", waits, destroyedDevices)
	}
}

func TestDeviceCloseDoesNotRecycleActiveCommandLease(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	counts := &commandResourceCounts{}
	configureCommandResourceTestOps(device, counts)
	device.state.deviceFns = &vk.DeviceFuncs{}
	var events []string
	device.state.ops.destroyCommandPool = func(*vk.DeviceFuncs, vk.Device, vk.CommandPool) {
		counts.poolDestroys++
		events = append(events, "command-pool")
	}
	device.state.hooks.deviceWaitIdle = func(*vk.DeviceFuncs, vk.Device) error {
		events = append(events, "wait-idle")
		return nil
	}
	device.state.hooks.destroyDevice = func(*vk.DeviceFuncs, vk.Device) {
		events = append(events, "device")
	}
	recorder, err := device.NewRecorder()
	if err != nil {
		t.Fatalf("NewRecorder: %v", err)
	}
	if err := device.Close(); err != nil {
		t.Fatalf("Device.Close: %v", err)
	}
	if recorder.commands != nil || recorder.command != 0 {
		t.Fatalf("recorder retained native handles after device close: %+v", recorder.commands)
	}
	if commands, fences := idleCommandResourceCounts(device); commands != 0 || fences != 0 {
		t.Fatalf("closed device retained idle resources: commands=%d fences=%d", commands, fences)
	}
	if counts.poolDestroys != 1 {
		t.Fatalf("destroyed command pools = %d, want 1", counts.poolDestroys)
	}
	want := []string{"wait-idle", "command-pool", "device"}
	if len(events) != len(want) {
		t.Fatalf("close events = %v, want %v", events, want)
	}
	for index := range want {
		if events[index] != want[index] {
			t.Fatalf("close events = %v, want %v", events, want)
		}
	}
}
