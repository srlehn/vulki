package vulki

import (
	"errors"
	"sync"
	"testing"
	"unsafe"

	"github.com/srlehn/vulki/vk"
)

func TestTransferPoolLeasesExclusivelyAndReusesBestFit(t *testing.T) {
	device, _, createCount := fakeBufferDevice("")
	state := device.state

	small, err := device.acquireTransfer(state, TransferUpload, 64)
	if err != nil {
		t.Fatalf("acquire small transfer: %v", err)
	}
	large, err := device.acquireTransfer(state, TransferUpload, 128)
	if err != nil {
		t.Fatalf("acquire large transfer: %v", err)
	}
	if small.buffer == large.buffer || small.memory == large.memory {
		t.Fatal("simultaneous leases share native resources")
	}
	device.releaseTransfer(state, large)
	device.releaseTransfer(state, small)

	first, err := device.acquireTransfer(state, TransferUpload, 32)
	if err != nil {
		t.Fatalf("reacquire first transfer: %v", err)
	}
	if first != small {
		t.Fatalf("best-fit lease = %p, want small resource %p", first, small)
	}
	second, err := device.acquireTransfer(state, TransferUpload, 32)
	if err != nil {
		t.Fatalf("reacquire second transfer: %v", err)
	}
	if second != large {
		t.Fatalf("second lease = %p, want remaining resource %p", second, large)
	}
	if got := *createCount; got != 2 {
		t.Fatalf("transfer buffer creations = %d, want 2", got)
	}

	device.releaseTransfer(state, first)
	device.releaseTransfer(state, second)
	device.drainTransferPool(state)
	for _, resource := range []*transferResource{small, large} {
		if resource.buffer != 0 || resource.memory != 0 || resource.capacity != 0 ||
			resource.allocationSize != 0 || resource.properties != 0 || resource.direction.valid() {
			t.Fatalf("discarded resource retained metadata: %#v", resource)
		}
	}
}

func TestTransferPoolDoesNotReuseUndersizedResource(t *testing.T) {
	device, _, createCount := fakeBufferDevice("")
	state := device.state

	small, err := device.acquireTransfer(state, TransferUpload, 16)
	if err != nil {
		t.Fatalf("acquire small transfer: %v", err)
	}
	device.releaseTransfer(state, small)
	larger, err := device.acquireTransfer(state, TransferUpload, 32)
	if err != nil {
		t.Fatalf("acquire larger transfer: %v", err)
	}
	if larger == small {
		t.Fatal("undersized resource was reused")
	}
	if got := *createCount; got != 2 {
		t.Fatalf("transfer buffer creations = %d, want 2", got)
	}

	device.releaseTransfer(state, larger)
	device.drainTransferPool(state)
}

func TestTransferPoolDoesNotReuseAcrossDirections(t *testing.T) {
	device, _, createCount := fakeBufferDevice("")
	state := device.state

	upload, err := device.acquireTransfer(state, TransferUpload, 64)
	if err != nil {
		t.Fatalf("acquire upload transfer: %v", err)
	}
	device.releaseTransfer(state, upload)
	download, err := device.acquireTransfer(state, TransferDownload, 64)
	if err != nil {
		t.Fatalf("acquire download transfer: %v", err)
	}
	if download == upload || download.buffer == upload.buffer || download.memory == upload.memory {
		t.Fatal("download reused an upload transfer resource")
	}
	if got := *createCount; got != 2 {
		t.Fatalf("transfer buffer creations = %d, want 2", got)
	}
	device.releaseTransfer(state, download)

	reusedUpload, err := device.acquireTransfer(state, TransferUpload, 32)
	if err != nil {
		t.Fatalf("reacquire upload transfer: %v", err)
	}
	reusedDownload, err := device.acquireTransfer(state, TransferDownload, 32)
	if err != nil {
		t.Fatalf("reacquire download transfer: %v", err)
	}
	if reusedUpload != upload || reusedDownload != download {
		t.Fatalf("directional reuse = upload %p download %p, want %p and %p",
			reusedUpload, reusedDownload, upload, download)
	}

	device.releaseTransfer(state, reusedUpload)
	device.releaseTransfer(state, reusedDownload)
	device.drainTransferPool(state)
}

func TestTransferPoolBoundsIdleRetention(t *testing.T) {
	device, events, _ := fakeBufferDevice("")
	state := device.state
	resources := make([]*transferResource, maxIdleTransferResources+1)
	for index := range resources {
		var err error
		direction := TransferDirection(index % int(transferDirectionCount))
		resources[index], err = device.acquireTransfer(state, direction, 1)
		if err != nil {
			t.Fatalf("acquire transfer %d: %v", index, err)
		}
	}
	for _, resource := range resources {
		device.releaseTransfer(state, resource)
	}
	if got := idleTransferCountForTest(device); got != maxIdleTransferResources {
		t.Fatalf("idle transfers = %d, want %d", got, maxIdleTransferResources)
	}
	if got := device.idleTransferBytes; got != maxIdleTransferResources {
		t.Fatalf("idle transfer bytes = %d, want %d", got, maxIdleTransferResources)
	}
	if got := len(*events); got != 2 {
		t.Fatalf("overflow cleanup events = %v, want one buffer and memory pair", *events)
	}

	device.drainTransferPool(state)
	if got := len(*events); got != 2*(maxIdleTransferResources+1) {
		t.Fatalf("total cleanup event count = %d, want %d", got, 2*(maxIdleTransferResources+1))
	}
}

func TestTransferPoolRejectsResourceAboveByteBudget(t *testing.T) {
	device, events, _ := fakeBufferDevice("")
	state := device.state
	resource, err := device.acquireTransfer(state, TransferUpload, maxIdleTransferBytes+1)
	if err != nil {
		t.Fatalf("acquire oversized transfer: %v", err)
	}
	device.releaseTransfer(state, resource)
	if idleTransferCountForTest(device) != 0 || device.idleTransferBytes != 0 {
		t.Fatal("oversized transfer was retained")
	}
	if got := len(*events); got != 2 {
		t.Fatalf("cleanup events = %v, want one buffer and memory pair", *events)
	}
}

func TestTransferPoolAppliesByteBudgetAcrossDirections(t *testing.T) {
	device, events, _ := fakeBufferDevice("")
	state := device.state
	halfBudget := uint64(maxIdleTransferBytes / 2)
	upload, err := device.acquireTransfer(state, TransferUpload, halfBudget)
	if err != nil {
		t.Fatalf("acquire upload transfer: %v", err)
	}
	download, err := device.acquireTransfer(state, TransferDownload, halfBudget)
	if err != nil {
		t.Fatalf("acquire download transfer: %v", err)
	}
	overflow, err := device.acquireTransfer(state, TransferUpload, 1)
	if err != nil {
		t.Fatalf("acquire overflow transfer: %v", err)
	}
	device.releaseTransfer(state, upload)
	device.releaseTransfer(state, download)
	if got := device.idleTransferBytes; got != maxIdleTransferBytes {
		t.Fatalf("idle transfer bytes = %d, want %d", got, maxIdleTransferBytes)
	}

	device.releaseTransfer(state, overflow)
	if got := idleTransferCountForTest(device); got != 2 {
		t.Fatalf("idle transfers = %d, want the two budget-filling resources", got)
	}
	if got := len(*events); got != 2 {
		t.Fatalf("overflow cleanup events = %v, want one buffer and memory pair", *events)
	}
	device.drainTransferPool(state)
}

func TestTransferPoolConcurrentLeasesRemainExclusive(t *testing.T) {
	const resourceCount = 16
	device := &Device{}
	state := &deviceState{}
	for index := range resourceCount {
		device.idleTransfers[TransferUpload] = append(
			device.idleTransfers[TransferUpload],
			&transferResource{
				buffer:         vk.Buffer(index + 1),
				memory:         vk.DeviceMemory(index + 1),
				capacity:       1,
				allocationSize: 1,
				direction:      TransferUpload,
			},
		)
		device.idleTransferBytes++
	}

	leases := make(chan *transferResource, resourceCount)
	start := make(chan struct{})
	var wait sync.WaitGroup
	for range resourceCount {
		wait.Add(1)
		go func() {
			defer wait.Done()
			<-start
			resource, err := device.acquireTransfer(state, TransferUpload, 1)
			if err != nil {
				t.Errorf("acquire transfer: %v", err)
				return
			}
			leases <- resource
		}()
	}
	close(start)
	wait.Wait()
	close(leases)

	seen := make(map[*transferResource]bool, resourceCount)
	for resource := range leases {
		if seen[resource] {
			t.Fatalf("resource %p was leased concurrently more than once", resource)
		}
		seen[resource] = true
	}
	if len(seen) != resourceCount {
		t.Fatalf("leased resources = %d, want %d", len(seen), resourceCount)
	}
	if got := idleTransferCountForTest(device); got != 0 {
		t.Fatalf("idle transfers during exclusive leases = %d, want 0", got)
	}

	for resource := range seen {
		device.releaseTransfer(state, resource)
	}
	if got := idleTransferCountForTest(device); got != resourceCount {
		t.Fatalf("idle transfers after release = %d, want %d", got, resourceCount)
	}
}

func TestDeviceCloseDrainsTransferPool(t *testing.T) {
	device, events, _ := fakeBufferDevice("")
	device.state.hooks.destroyDevice = func(*vk.DeviceFuncs, vk.Device) {
		*events = append(*events, "destroy-device")
	}
	resource, err := device.acquireTransfer(device.state, TransferUpload, 64)
	if err != nil {
		t.Fatalf("acquire transfer: %v", err)
	}
	device.releaseTransfer(device.state, resource)
	if err := device.Close(); err != nil {
		t.Fatalf("Device.Close: %v", err)
	}
	want := []string{"destroy-buffer:1", "free-memory:1", "destroy-device"}
	if len(*events) != len(want) {
		t.Fatalf("close events = %v, want %v", *events, want)
	}
	for index := range want {
		if (*events)[index] != want[index] {
			t.Fatalf("close events = %v, want %v", *events, want)
		}
	}
}

func TestReserveTransferServesTheNextAcquisition(t *testing.T) {
	device, _, createCount := fakeBufferDevice("")
	state := device.state

	if err := device.ReserveTransfer(TransferUpload, 64); err != nil {
		t.Fatalf("ReserveTransfer: %v", err)
	}
	if got := *createCount; got != 1 {
		t.Fatalf("buffer creations after reserving = %d, want 1", got)
	}
	if got := len(device.idleTransfers[TransferUpload]); got != 1 {
		t.Fatalf("idle upload resources = %d, want the reservation", got)
	}
	reserved := device.idleTransfers[TransferUpload][0]
	if !reserved.reserved {
		t.Fatal("ReserveTransfer pooled an unreserved resource")
	}
	if got := idleTransferCountForTest(device); got != 0 {
		t.Fatalf("ordinary idle count = %d, want the reservation excluded", got)
	}
	if got := device.idleTransferBytes; got != 0 {
		t.Fatalf("ordinary idle bytes = %d, want the reservation excluded", got)
	}

	acquired, err := device.acquireTransfer(state, TransferUpload, 64)
	if err != nil {
		t.Fatalf("acquire reserved transfer: %v", err)
	}
	if acquired != reserved {
		t.Fatalf("acquired transfer = %p, want the reservation %p", acquired, reserved)
	}
	if got := *createCount; got != 1 {
		t.Fatalf("buffer creations after acquiring = %d, want no new resource", got)
	}

	device.releaseTransfer(state, acquired)
	if got := len(device.idleTransfers[TransferUpload]); got != 1 {
		t.Fatalf("idle upload resources after release = %d, want the reservation", got)
	}
	device.drainTransferPool(state)
}

func TestReserveTransferIsIdempotentUntilTheReservationIsInFlight(t *testing.T) {
	device, _, createCount := fakeBufferDevice("")
	state := device.state

	for _, size := range []uint64{64, 64, 32} {
		if err := device.ReserveTransfer(TransferUpload, size); err != nil {
			t.Fatalf("ReserveTransfer(%d): %v", size, err)
		}
	}
	if got := *createCount; got != 1 {
		t.Fatalf("buffer creations = %d, want one resource for fitting reservations", got)
	}
	if err := device.ReserveTransfer(TransferDownload, 64); err != nil {
		t.Fatalf("ReserveTransfer download: %v", err)
	}
	if got := *createCount; got != 2 {
		t.Fatalf("buffer creations = %d, want a separate download reservation", got)
	}
	if err := device.ReserveTransfer(TransferUpload, 4096); err != nil {
		t.Fatalf("ReserveTransfer larger: %v", err)
	}
	if got := *createCount; got != 3 {
		t.Fatalf("buffer creations = %d, want a resource for the larger size", got)
	}

	leased, err := device.acquireTransfer(state, TransferUpload, 64)
	if err != nil {
		t.Fatalf("acquire reserved transfer: %v", err)
	}
	if err := device.ReserveTransfer(TransferUpload, 64); err != nil {
		t.Fatalf("ReserveTransfer while in flight: %v", err)
	}
	if got := *createCount; got != 3 {
		t.Fatalf("buffer creations = %d, want the idle larger reservation to serve 64", got)
	}
	if err := device.ReserveTransfer(TransferUpload, 8192); err != nil {
		t.Fatalf("ReserveTransfer beyond every idle capacity: %v", err)
	}
	if got := *createCount; got != 4 {
		t.Fatalf("buffer creations = %d, want a new resource", got)
	}

	device.releaseTransfer(state, leased)
	device.drainTransferPool(state)
}

func TestReserveTransferBypassesIdleBoundsWithoutDisplacingOrdinaryPooling(t *testing.T) {
	device, events, _ := fakeBufferDevice("")
	state := device.state
	halfBudget := uint64(maxIdleTransferBytes / 2)
	upload, err := device.acquireTransfer(state, TransferUpload, halfBudget)
	if err != nil {
		t.Fatalf("acquire upload transfer: %v", err)
	}
	download, err := device.acquireTransfer(state, TransferDownload, halfBudget)
	if err != nil {
		t.Fatalf("acquire download transfer: %v", err)
	}
	device.releaseTransfer(state, upload)
	device.releaseTransfer(state, download)
	if got := device.idleTransferBytes; got != maxIdleTransferBytes {
		t.Fatalf("idle transfer bytes = %d, want the budget filled", got)
	}

	if err := device.ReserveTransfer(TransferUpload, 1); err != nil {
		t.Fatalf("ReserveTransfer with a full ordinary budget: %v", err)
	}
	if len(*events) != 0 {
		t.Fatalf("reservation cleanup events = %v, want the reservation retained", *events)
	}
	if got := device.idleTransferBytes; got != maxIdleTransferBytes {
		t.Fatalf("idle transfer bytes = %d, want the reservation excluded", got)
	}
	if got := idleTransferCountForTest(device); got != 2 {
		t.Fatalf("ordinary idle count = %d, want the two budget-filling resources", got)
	}

	reserved, err := device.acquireTransfer(state, TransferUpload, 1)
	if err != nil {
		t.Fatalf("acquire reserved transfer: %v", err)
	}
	if !reserved.reserved {
		t.Fatal("best-fit acquisition did not select the reservation")
	}
	device.releaseTransfer(state, reserved)
	if len(*events) != 0 {
		t.Fatalf("cleanup events = %v, want the reservation retained again", *events)
	}
	device.drainTransferPool(state)
}

func TestReserveTransferRetainsResourceAboveIdleByteBudget(t *testing.T) {
	device, events, _ := fakeBufferDevice("")
	state := device.state
	size := uint64(maxIdleTransferBytes) + 1
	if err := device.ReserveTransfer(TransferUpload, size); err != nil {
		t.Fatalf("ReserveTransfer: %v", err)
	}
	reserved, err := device.acquireTransfer(state, TransferUpload, size)
	if err != nil {
		t.Fatalf("acquire reserved transfer: %v", err)
	}
	if !reserved.reserved {
		t.Fatal("oversized acquisition did not select the reservation")
	}
	device.releaseTransfer(state, reserved)
	if len(*events) != 0 {
		t.Fatalf("cleanup events = %v, want the oversized reservation retained", *events)
	}

	device.drainTransferPool(state)
	if got := len(*events); got != 2 {
		t.Fatalf("drain events = %v, want one buffer and memory pair", *events)
	}
}

func TestReserveTransferBoundsLiveReservations(t *testing.T) {
	device, _, createCount := fakeBufferDevice("")
	state := device.state
	leases := make([]*transferResource, 0, maxReservedTransferResources)
	for index := range maxReservedTransferResources {
		if err := device.ReserveTransfer(TransferUpload, 64); err != nil {
			t.Fatalf("ReserveTransfer %d: %v", index, err)
		}
		leased, err := device.acquireTransfer(state, TransferUpload, 64)
		if err != nil {
			t.Fatalf("acquire reservation %d: %v", index, err)
		}
		leases = append(leases, leased)
	}
	if got := *createCount; got != maxReservedTransferResources {
		t.Fatalf("buffer creations = %d, want %d", got, maxReservedTransferResources)
	}
	if err := device.ReserveTransfer(TransferUpload, 64); err == nil {
		t.Fatal("ReserveTransfer beyond the reservation limit succeeded")
	}
	if got := *createCount; got != maxReservedTransferResources {
		t.Fatalf("buffer creations after the rejection = %d, want no new resource", got)
	}

	for _, lease := range leases {
		device.releaseTransfer(state, lease)
	}
	if err := device.ReserveTransfer(TransferUpload, 64); err != nil {
		t.Fatalf("ReserveTransfer with idle reservations: %v", err)
	}
	if got := *createCount; got != maxReservedTransferResources {
		t.Fatalf("buffer creations = %d, want the idle reservation to serve the request", got)
	}

	device.drainTransferPool(state)
	if err := device.ReserveTransfer(TransferUpload, 64); err != nil {
		t.Fatalf("ReserveTransfer after draining: %v", err)
	}
	device.drainTransferPool(state)
}

func TestReserveTransferRejectsInvalidRequests(t *testing.T) {
	device, events, createCount := fakeBufferDevice("")
	device.state.hooks.destroyDevice = func(*vk.DeviceFuncs, vk.Device) {}

	if err := device.ReserveTransfer(transferDirectionCount, 64); err == nil {
		t.Fatal("ReserveTransfer accepted an invalid direction")
	}
	if err := device.ReserveTransfer(TransferUpload, 0); err == nil {
		t.Fatal("ReserveTransfer accepted a zero size")
	}
	var closed *Device
	if err := closed.ReserveTransfer(TransferUpload, 64); err == nil {
		t.Fatal("ReserveTransfer accepted a nil device")
	}
	if err := device.Close(); err != nil {
		t.Fatalf("Device.Close: %v", err)
	}
	if err := device.ReserveTransfer(TransferUpload, 64); err == nil {
		t.Fatal("ReserveTransfer accepted a closed device")
	}
	if got := *createCount; got != 0 {
		t.Fatalf("buffer creations = %d, want none", got)
	}
	if len(*events) != 0 {
		t.Fatalf("cleanup events = %v, want none", *events)
	}
}

func TestReserveTransferCleansFailedCreationAndFreesTheSlot(t *testing.T) {
	device, events, _ := fakeBufferDevice("")
	state := device.state

	createBuffer := state.ops.createBuffer
	state.ops.createBuffer = func(*vk.DeviceFuncs, vk.Device, *vk.BufferCreateInfo) (vk.Buffer, error) {
		return 0, errors.New("injected reservation failure")
	}
	if err := device.ReserveTransfer(TransferUpload, 64); err == nil {
		t.Fatal("ReserveTransfer succeeded with a failing buffer creation")
	}
	state.ops.createBuffer = createBuffer

	mapMemory := state.ops.mapMemory
	state.ops.mapMemory = func(*vk.DeviceFuncs, vk.Device, vk.DeviceMemory, uint64, uint64) (unsafe.Pointer, error) {
		return nil, errors.New("injected mapping failure")
	}
	if err := device.ReserveTransfer(TransferUpload, 64); err == nil {
		t.Fatal("ReserveTransfer succeeded with a failing mapping")
	}
	state.ops.mapMemory = mapMemory
	want := []string{"destroy-buffer:1", "free-memory:1"}
	if len(*events) != len(want) {
		t.Fatalf("cleanup events = %v, want %v", *events, want)
	}
	if len(device.idleTransfers[TransferUpload]) != 0 {
		t.Fatal("a failed reservation was pooled")
	}
	if got := device.reservedTransfers; got != 0 {
		t.Fatalf("live reservations = %d, want the failed slots released", got)
	}

	if err := device.ReserveTransfer(TransferUpload, 64); err != nil {
		t.Fatalf("ReserveTransfer after the failures: %v", err)
	}
	device.drainTransferPool(state)
}

func TestReserveTransferPrewarmsTheHostMapping(t *testing.T) {
	device, _, _ := fakeBufferDevice("")
	state := device.state
	mapMemory := state.ops.mapMemory
	var mappedSize uint64
	var mapCalls, unmapCalls int
	state.ops.mapMemory = func(
		functions *vk.DeviceFuncs,
		handle vk.Device,
		memory vk.DeviceMemory,
		offset, size uint64,
	) (unsafe.Pointer, error) {
		mapCalls++
		mappedSize = size
		return mapMemory(functions, handle, memory, offset, size)
	}
	state.ops.unmapMemory = func(*vk.DeviceFuncs, vk.Device, vk.DeviceMemory) { unmapCalls++ }

	if err := device.ReserveTransfer(TransferUpload, 4096); err != nil {
		t.Fatalf("ReserveTransfer: %v", err)
	}
	if mapCalls != 1 || unmapCalls != 1 {
		t.Fatalf("mapping calls = %d map and %d unmap, want one of each", mapCalls, unmapCalls)
	}
	if mappedSize != 4096 {
		t.Fatalf("mapped size = %d, want the whole allocation", mappedSize)
	}
	device.drainTransferPool(state)
}

func TestDeviceCloseDestroysReservedTransfers(t *testing.T) {
	device, events, _ := fakeBufferDevice("")
	device.state.hooks.destroyDevice = func(*vk.DeviceFuncs, vk.Device) {
		*events = append(*events, "destroy-device")
	}
	if err := device.ReserveTransfer(TransferDownload, 64); err != nil {
		t.Fatalf("ReserveTransfer: %v", err)
	}
	if err := device.Close(); err != nil {
		t.Fatalf("Device.Close: %v", err)
	}
	want := []string{"destroy-buffer:1", "free-memory:1", "destroy-device"}
	if len(*events) != len(want) {
		t.Fatalf("close events = %v, want %v", *events, want)
	}
	for index := range want {
		if (*events)[index] != want[index] {
			t.Fatalf("close events = %v, want %v", *events, want)
		}
	}
	if got := device.reservedTransfers; got != 0 {
		t.Fatalf("live reservations after close = %d, want 0", got)
	}
}

func idleTransferCountForTest(device *Device) int {
	device.transferMu.Lock()
	defer device.transferMu.Unlock()
	return device.idleTransferCountLocked()
}
