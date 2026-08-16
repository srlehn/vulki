package vulki

import "fmt"

const (
	maxIdleTransferResources = 16
	maxIdleTransferBytes     = 64 * 1024 * 1024
	// maxReservedTransferResources bounds how many staging resources
	// ReserveTransfer may keep alive at once. Reservations bypass the idle
	// retention limits, so they need a limit of their own.
	maxReservedTransferResources = 16
)

// ReserveTransfer pre-creates a pooled staging resource for transfers of up to
// size bytes in the given direction, so the first transfer of that size pays
// only the copy instead of also paying buffer creation, memory allocation, and
// the first touch of the host-visible mapping.
//
// A reservation is idempotent: it does nothing when the pool already holds an
// unused reservation of sufficient capacity for that direction. A reservation
// that a transfer is currently using is not unused, so reserving again while
// the first reservation is in flight creates a second resource, up to a
// bounded number of live reservations.
//
// Reserved resources are exempt from the ordinary idle retention limits, so a
// reservation is never silently discarded and never evicts ordinary pooling.
// They are destroyed when the device closes. Reserving beyond the reservation
// limit returns an error instead of appearing to succeed.
//
// Both Buffer transfers and recorded transfers draw from this pool, so a
// reservation serves whichever of them asks for a fitting size first.
//
// A reservation serves one transfer at a time. Recorded staging returns to the
// pool only when its submission completes, so submissions that overlap cannot
// share one reservation: while the first holds it, the second takes another
// idle resource of sufficient capacity or creates one, and a created resource
// above the ordinary idle bounds is destroyed after use instead of pooled. A
// caller that keeps several submissions of a size in flight needs that many
// reservations of it.
func (d *Device) ReserveTransfer(direction TransferDirection, size uint64) error {
	if d == nil {
		return fmt.Errorf("vulki: device is closed")
	}
	if !direction.valid() {
		return fmt.Errorf("vulki: invalid transfer direction %d", uint8(direction))
	}
	if size == 0 {
		return fmt.Errorf("vulki: transfer reservation size must be greater than zero")
	}
	state, err := d.beginOperation()
	if err != nil {
		return err
	}
	defer d.endOperation()

	d.transferMu.Lock()
	for _, resource := range d.idleTransfers[direction] {
		// Only an idle reservation satisfies a reservation. An ordinary idle
		// resource of sufficient capacity may be evicted later, which would
		// leave the caller paying creation cost it believed it had avoided.
		if resource != nil && resource.reserved && resource.capacity >= size {
			d.transferMu.Unlock()
			return nil
		}
	}
	if d.reservedTransfers >= maxReservedTransferResources {
		d.transferMu.Unlock()
		return fmt.Errorf(
			"vulki: reserve %s transfer of %d bytes: %d reservations are already live",
			direction,
			size,
			maxReservedTransferResources,
		)
	}
	d.reservedTransfers++
	d.transferMu.Unlock()

	resource, err := createTransferResource(state, direction, size)
	if err == nil {
		err = prewarmTransferMemory(state, resource)
		if err != nil {
			discardTransferResource(state, resource)
			err = fmt.Errorf("vulki: reserve %s transfer: %w", direction, err)
		}
	}
	if err != nil {
		d.transferMu.Lock()
		d.reservedTransfers--
		d.transferMu.Unlock()
		return err
	}
	resource.reserved = true

	d.transferMu.Lock()
	d.idleTransfers[direction] = append(d.idleTransfers[direction], resource)
	d.transferMu.Unlock()
	return nil
}

func (d *Device) acquireTransfer(state *deviceState, direction TransferDirection, size uint64) (*transferResource, error) {
	if d == nil || state == nil || !direction.valid() || size == 0 {
		return nil, fmt.Errorf("vulki: invalid transfer resource request")
	}

	d.transferMu.Lock()
	idle := d.idleTransfers[direction]
	best := -1
	for index, resource := range idle {
		if resource == nil || resource.capacity < size {
			continue
		}
		if best < 0 || resource.capacity < idle[best].capacity {
			best = index
		}
	}
	if best >= 0 {
		resource := idle[best]
		last := len(idle) - 1
		idle[best] = idle[last]
		idle[last] = nil
		d.idleTransfers[direction] = idle[:last]
		if !resource.reserved {
			d.idleTransferBytes -= resource.retainedSize()
		}
		d.transferMu.Unlock()
		return resource, nil
	}
	d.transferMu.Unlock()

	return createTransferResource(state, direction, size)
}

func (d *Device) releaseTransfer(state *deviceState, resource *transferResource) {
	if resource == nil {
		return
	}
	if d == nil {
		discardTransferResource(state, resource)
		return
	}

	d.transferMu.Lock()
	retainedSize := resource.retainedSize()
	keep := resource.direction.valid() &&
		(resource.reserved ||
			(d.idleTransferCountLocked() < maxIdleTransferResources &&
				retainedSize <= maxIdleTransferBytes &&
				d.idleTransferBytes <= maxIdleTransferBytes-retainedSize))
	if keep {
		d.idleTransfers[resource.direction] = append(d.idleTransfers[resource.direction], resource)
		if !resource.reserved {
			d.idleTransferBytes += retainedSize
		}
	}
	d.transferMu.Unlock()
	if !keep {
		discardTransferResource(state, resource)
	}
}

// discardTransfer destroys a resource that must not be reused. A discarded
// reservation frees its slot, because the reservation no longer exists.
func (d *Device) discardTransfer(state *deviceState, resource *transferResource) {
	if resource == nil {
		return
	}
	if resource.reserved && d != nil {
		d.transferMu.Lock()
		if d.reservedTransfers > 0 {
			d.reservedTransfers--
		}
		d.transferMu.Unlock()
	}
	discardTransferResource(state, resource)
}

func (d *Device) drainTransferPool(state *deviceState) {
	if d == nil || state == nil {
		return
	}
	d.transferMu.Lock()
	resources := make([]*transferResource, 0, d.idleTransferCountLocked())
	for direction := TransferUpload; direction < transferDirectionCount; direction++ {
		resources = append(resources, d.idleTransfers[direction]...)
		d.idleTransfers[direction] = nil
	}
	d.idleTransferBytes = 0
	d.reservedTransfers = 0
	d.transferMu.Unlock()
	for index := len(resources) - 1; index >= 0; index-- {
		discardTransferResource(state, resources[index])
	}
}

func discardTransferResource(state *deviceState, resource *transferResource) {
	if state == nil || resource == nil {
		return
	}
	if resource.buffer != 0 {
		state.ops.destroyBuffer(state.deviceFns, state.device, resource.buffer)
	}
	if resource.memory != 0 {
		state.ops.freeMemory(state.deviceFns, state.device, resource.memory)
	}
	resource.buffer = 0
	resource.memory = 0
	resource.capacity = 0
	resource.allocationSize = 0
	resource.properties = 0
	resource.direction = transferDirectionCount
	resource.reserved = false
}

// idleTransferCountLocked counts the idle resources that the ordinary
// retention bounds govern. Reservations are excluded because they are retained
// unconditionally and must not consume the ordinary budget.
func (d *Device) idleTransferCountLocked() int {
	count := 0
	for direction := TransferUpload; direction < transferDirectionCount; direction++ {
		for _, resource := range d.idleTransfers[direction] {
			if resource != nil && !resource.reserved {
				count++
			}
		}
	}
	return count
}
