package vulki

import (
	"fmt"

	"github.com/srlehn/vulki/vk"
)

const (
	maxIdleCommandResources = 16
	maxIdleFenceResources   = 16
)

// commandResource is an exclusively leased command pool and its one primary
// command buffer. The pool is created resettable so the command buffer can be
// reused after completion has been observed.
type commandResource struct {
	pool    vk.CommandPool
	command vk.CommandBuffer
}

// fenceResource is leased to one queue submission. It is separate from a
// commandResource because a fused submission has several command buffers but
// one completion fence.
type fenceResource struct {
	fence vk.Fence
}

func (d *Device) acquireCommandResource(state *deviceState) (*commandResource, error) {
	if d == nil || state == nil {
		return nil, fmt.Errorf("vulki: invalid command resource request")
	}
	d.commandResourceMu.Lock()
	if count := len(d.idleCommandResources); count > 0 {
		resource := d.idleCommandResources[count-1]
		d.idleCommandResources[count-1] = nil
		d.idleCommandResources = d.idleCommandResources[:count-1]
		d.commandResourceMu.Unlock()
		return resource, nil
	}
	d.commandResourceMu.Unlock()

	info := vk.CommandPoolCreateInfo{
		SType:            vk.StructureTypeCommandPoolCreateInfo,
		Flags:            vk.CommandPoolCreateResetCommandBufferBit,
		QueueFamilyIndex: state.queueFamily,
	}
	pool, err := state.ops.createCommandPool(state.deviceFns, state.device, &info)
	if err != nil {
		return nil, fmt.Errorf("create command pool: %w", err)
	}
	resource := &commandResource{pool: pool}
	allocation := vk.CommandBufferAllocateInfo{
		SType:              vk.StructureTypeCommandBufferAllocateInfo,
		CommandPool:        pool,
		Level:              vk.CommandBufferLevelPrimary,
		CommandBufferCount: 1,
	}
	commands, err := state.ops.allocateCommandBuffers(state.deviceFns, state.device, &allocation)
	if err != nil {
		d.discardCommandResource(state, resource)
		return nil, fmt.Errorf("allocate command buffer: %w", err)
	}
	if len(commands) != 1 || commands[0] == 0 {
		d.discardCommandResource(state, resource)
		return nil, fmt.Errorf("allocate command buffer: Vulkan returned no command buffer")
	}
	resource.command = commands[0]
	return resource, nil
}

func (d *Device) recycleCommandResource(state *deviceState, resource *commandResource) error {
	if resource == nil {
		return nil
	}
	if err := state.ops.resetCommandBuffer(state.deviceFns, resource.command, 0); err != nil {
		d.discardCommandResource(state, resource)
		return fmt.Errorf("reset command buffer: %w", classifyDeviceError(err))
	}
	if !d.acceptsIdleResources() {
		d.discardCommandResource(state, resource)
		return nil
	}
	d.commandResourceMu.Lock()
	keep := len(d.idleCommandResources) < maxIdleCommandResources
	if keep {
		d.idleCommandResources = append(d.idleCommandResources, resource)
	}
	d.commandResourceMu.Unlock()
	if !keep {
		d.discardCommandResource(state, resource)
	}
	return nil
}

func (d *Device) discardCommandResource(state *deviceState, resource *commandResource) {
	if state == nil || resource == nil {
		return
	}
	if resource.pool != 0 {
		state.ops.destroyCommandPool(state.deviceFns, state.device, resource.pool)
	}
	resource.pool = 0
	resource.command = 0
}

func (d *Device) acquireFenceResource(state *deviceState) (*fenceResource, error) {
	if d == nil || state == nil {
		return nil, fmt.Errorf("vulki: invalid fence resource request")
	}
	d.commandResourceMu.Lock()
	if count := len(d.idleFenceResources); count > 0 {
		resource := d.idleFenceResources[count-1]
		d.idleFenceResources[count-1] = nil
		d.idleFenceResources = d.idleFenceResources[:count-1]
		d.commandResourceMu.Unlock()
		return resource, nil
	}
	d.commandResourceMu.Unlock()

	info := vk.FenceCreateInfo{SType: vk.StructureTypeFenceCreateInfo}
	fence, err := state.ops.createFence(state.deviceFns, state.device, &info)
	if err != nil {
		return nil, fmt.Errorf("create fence: %w", err)
	}
	if fence == 0 {
		return nil, fmt.Errorf("create fence: Vulkan returned a null fence")
	}
	return &fenceResource{fence: fence}, nil
}

func (d *Device) recycleFenceResource(state *deviceState, resource *fenceResource) error {
	if resource == nil {
		return nil
	}
	if err := state.ops.resetFences(state.deviceFns, state.device, []vk.Fence{resource.fence}); err != nil {
		d.discardFenceResource(state, resource)
		return fmt.Errorf("reset submission fence: %w", classifyDeviceError(err))
	}
	d.releaseUnusedFenceResource(state, resource)
	return nil
}

func (d *Device) releaseUnusedFenceResource(state *deviceState, resource *fenceResource) {
	if resource == nil {
		return
	}
	if !d.acceptsIdleResources() {
		d.discardFenceResource(state, resource)
		return
	}
	d.commandResourceMu.Lock()
	keep := len(d.idleFenceResources) < maxIdleFenceResources
	if keep {
		d.idleFenceResources = append(d.idleFenceResources, resource)
	}
	d.commandResourceMu.Unlock()
	if !keep {
		d.discardFenceResource(state, resource)
	}
}

func (d *Device) discardFenceResource(state *deviceState, resource *fenceResource) {
	if state == nil || resource == nil {
		return
	}
	if resource.fence != 0 {
		state.ops.destroyFence(state.deviceFns, state.device, resource.fence)
	}
	resource.fence = 0
}

func (d *Device) drainCommandResources(state *deviceState) {
	if d == nil || state == nil {
		return
	}
	d.commandResourceMu.Lock()
	commands := d.idleCommandResources
	fences := d.idleFenceResources
	d.idleCommandResources = nil
	d.idleFenceResources = nil
	d.commandResourceMu.Unlock()
	for index := len(fences) - 1; index >= 0; index-- {
		d.discardFenceResource(state, fences[index])
	}
	for index := len(commands) - 1; index >= 0; index-- {
		d.discardCommandResource(state, commands[index])
	}
}

func (d *Device) acceptsIdleResources() bool {
	if d == nil {
		return false
	}
	d.mu.Lock()
	accepts := d.state != nil && !d.closing && !d.closed
	d.mu.Unlock()
	return accepts
}
