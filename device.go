package vulki

import (
	"bytes"
	"errors"
	"fmt"
	"slices"
	"sync"
	"syscall"
	"unsafe"

	"github.com/srlehn/vulki/vk"
)

// Device owns a logical compute device and the resources created from it.
// Its zero value is closed and safe to close again.
type Device struct {
	mu                          sync.Mutex
	cond                        *sync.Cond
	queueMu                     sync.Mutex
	submissionMu                sync.Mutex
	transferMu                  sync.Mutex
	commandResourceMu           sync.Mutex
	submissionCond              *sync.Cond
	state                       *deviceState
	info                        DeviceInfo
	children                    []childRecord
	pendingSubmissions          []scheduledReservation
	activeSubmissions           []scheduledReservation
	unknownTransientSubmissions []*transientSubmission
	submissionErr               error
	submissionClosing           bool
	idleTransfers               [transferDirectionCount][]*transferResource
	idleCommandResources        []*commandResource
	idleFenceResources          []*fenceResource
	nextChild                   uint64
	idleTransferBytes           uint64
	reservedTransfers           int
	closing                     bool
	closed                      bool
	closeDone                   chan struct{}
	closeErr                    error
	active                      int
}

// DeviceType identifies the broad class of a physical compute device.
// Values match Vulkan's VkPhysicalDeviceType constants.
type DeviceType uint32

const (
	// DeviceTypeOther identifies a device that does not fit another class.
	DeviceTypeOther DeviceType = 0
	// DeviceTypeIntegratedGPU identifies an integrated GPU.
	DeviceTypeIntegratedGPU DeviceType = 1
	// DeviceTypeDiscreteGPU identifies a discrete GPU.
	DeviceTypeDiscreteGPU DeviceType = 2
	// DeviceTypeVirtualGPU identifies a virtual GPU.
	DeviceTypeVirtualGPU DeviceType = 3
	// DeviceTypeCPU identifies a CPU Vulkan implementation.
	DeviceTypeCPU DeviceType = 4
)

// DeviceInfo is an immutable snapshot of the selected compute device.
type DeviceInfo struct {
	// Implementation names the active native compute implementation.
	Implementation string
	// AdapterName is the native physical-device name.
	AdapterName string
	// DeviceType identifies the broad class of the physical device.
	DeviceType DeviceType
	// APIVersion is the Vulkan API version reported by the adapter.
	APIVersion uint32
	// DriverVersion is the implementation-defined native driver version.
	DriverVersion uint32
	// VendorID is the PCI vendor identifier when the implementation reports one.
	VendorID uint32
	// DeviceID is the implementation-defined physical-device identifier.
	DeviceID uint32
	// DeviceLocalMemoryBytes is the total size in bytes of the physical
	// device's device-local memory heaps. It reports capacity, not current
	// availability.
	DeviceLocalMemoryBytes uint64
	// Limits contains the portable compute limits used by Vulki.
	Limits Limits
}

// Limits contains the portable compute limits used by Vulki.
type Limits struct {
	// MaxStorageBufferSize is the maximum storage-buffer range in bytes.
	MaxStorageBufferSize uint64
	// MaxUniformBufferSize is the maximum uniform-buffer range in bytes.
	MaxUniformBufferSize uint64
	// MinUniformBufferOffsetAlignment is the required byte alignment for a
	// uniform-buffer descriptor offset.
	MinUniformBufferOffsetAlignment uint64
	// MaxComputeWorkGroupCount is the maximum dispatch count per dimension.
	MaxComputeWorkGroupCount [3]uint32
	// MaxComputeWorkGroupInvocations is the maximum invocations in one workgroup.
	MaxComputeWorkGroupInvocations uint32
	// MaxComputeWorkGroupSize is the maximum workgroup size per dimension.
	MaxComputeWorkGroupSize [3]uint32
	// SubgroupSize is the number of invocations in one subgroup. It is zero
	// when the implementation does not report subgroup properties, which means
	// unknown rather than unsupported.
	SubgroupSize uint32
	// MinSubgroupSize and MaxSubgroupSize bound the subgroup sizes a compute
	// pipeline may run with. Implementations without subgroup size control
	// report SubgroupSize for both. They are zero exactly when SubgroupSize is.
	MinSubgroupSize uint32
	MaxSubgroupSize uint32
	// MaxComputeWorkgroupSubgroups is the maximum number of subgroups in one
	// compute workgroup when KernelOptions.RequiredSubgroupSize pins the
	// subgroup size, so a pinned kernel's workgroup may have at most
	// RequiredSubgroupSize times this many invocations. It is the physical
	// device's report and stays set when RequiredSubgroupSizeSupported is
	// false. It is zero when the device does not report subgroup size control,
	// which happens below Vulkan 1.3, without the query, or with an unusable
	// report; zero means unknown, not unlimited.
	MaxComputeWorkgroupSubgroups uint32
	// SubgroupOperations reports the subgroup operation classes the device
	// supports. It is zero when subgroup properties are unknown.
	SubgroupOperations SubgroupFeatures
	// FullSubgroupsSupported reports whether KernelOptions.RequireFullSubgroups
	// can succeed on this device, so a host can probe the capability without
	// building a kernel. It is false below Vulkan 1.3 and whenever the feature
	// query is unavailable.
	FullSubgroupsSupported bool
	// RequiredSubgroupSizeSupported reports whether
	// KernelOptions.RequiredSubgroupSize can succeed on this device. It is
	// false below Vulkan 1.3, whenever the feature query is unavailable, and
	// when the device does not accept a required size for compute.
	RequiredSubgroupSizeSupported bool
}

// SubgroupFeatures is a set of subgroup operation classes. Its values match
// Vulkan's VkSubgroupFeatureFlagBits, so a device may also report bits for
// extension classes that have no constant here.
type SubgroupFeatures uint32

const (
	// SubgroupBasic covers subgroup barriers, elect, and the built-in subgroup
	// size and invocation identifiers.
	SubgroupBasic SubgroupFeatures = 0x00000001
	// SubgroupVote covers all, any, and all-equal.
	SubgroupVote SubgroupFeatures = 0x00000002
	// SubgroupArithmetic covers reductions and inclusive or exclusive scans.
	SubgroupArithmetic SubgroupFeatures = 0x00000004
	// SubgroupBallot covers ballots and broadcasts.
	SubgroupBallot SubgroupFeatures = 0x00000008
	// SubgroupShuffle covers shuffle and shuffle-xor.
	SubgroupShuffle SubgroupFeatures = 0x00000010
	// SubgroupShuffleRelative covers shuffle-up and shuffle-down.
	SubgroupShuffleRelative SubgroupFeatures = 0x00000020
	// SubgroupClustered covers clustered reductions.
	SubgroupClustered SubgroupFeatures = 0x00000040
	// SubgroupQuad covers quad broadcast and swap.
	SubgroupQuad SubgroupFeatures = 0x00000080
)

type deviceState struct {
	hooks               openHooks
	loader              *vk.Loader
	instanceFns         *vk.InstanceFuncs
	deviceFns           *vk.DeviceFuncs
	instance            vk.Instance
	physical            vk.PhysicalDevice
	device              vk.Device
	queue               vk.Queue
	queueFamily         uint32
	memory              vk.PhysicalDeviceMemoryProperties
	nonCoherentAtomSize uint64
	timestampPeriod     float32
	timestampValidBits  uint32
	fullSubgroups       bool
	subgroupSizeControl bool
	subgroupSizeStages  vk.ShaderStageFlags
	pipelineCache       *pipelineCacheState
	ops                 deviceOps
	kernelOps           kernelOps
}

// requiredSubgroupSizeSupported reports whether a compute pipeline may pin its
// subgroup size on this device. It needs the enabled subgroupSizeControl
// feature and a device that lists compute among the stages accepting a
// required size.
func (state *deviceState) requiredSubgroupSizeSupported() bool {
	return state != nil && state.subgroupSizeControl &&
		state.subgroupSizeStages&vk.ShaderStageComputeBit != 0
}

// timestampsSupported reports whether the selected compute queue can write
// usable timestamp queries.
func (state *deviceState) timestampsSupported() bool {
	return state != nil && state.timestampValidBits != 0 && state.timestampPeriod > 0
}

type deviceChild interface {
	closeFromDevice() error
}

type childRecord struct {
	id    uint64
	child deviceChild
}

type openHooks struct {
	openLoader         func() (*vk.Loader, error)
	closeLoader        func(*vk.Loader)
	loadGlobal         func(*vk.Loader) (*vk.GlobalFuncs, error)
	instanceVersion    func(*vk.GlobalFuncs) uint32
	createInstance     func(*vk.GlobalFuncs, *vk.InstanceCreateInfo) (vk.Instance, error)
	loadInstance       func(*vk.Loader, vk.Instance) (*vk.InstanceFuncs, error)
	destroyInstance    func(*vk.InstanceFuncs, vk.Instance)
	enumerateDevices   func(*vk.InstanceFuncs, vk.Instance) ([]vk.PhysicalDevice, error)
	queueFamilies      func(*vk.InstanceFuncs, vk.PhysicalDevice) []vk.QueueFamilyProperties
	deviceProperties   func(*vk.InstanceFuncs, vk.PhysicalDevice) vk.PhysicalDeviceProperties
	memoryProperties   func(*vk.InstanceFuncs, vk.PhysicalDevice) vk.PhysicalDeviceMemoryProperties
	subgroupProperties func(
		*vk.InstanceFuncs, vk.PhysicalDevice,
	) (vk.PhysicalDeviceSubgroupProperties, bool)
	subgroupSizeControl func(
		*vk.InstanceFuncs, vk.PhysicalDevice,
	) (vk.PhysicalDeviceSubgroupSizeControlProperties, bool)
	subgroupSizeControlFeatures func(
		*vk.InstanceFuncs, vk.PhysicalDevice,
	) (vk.PhysicalDeviceSubgroupSizeControlFeatures, bool)
	deviceExtensions func(
		*vk.InstanceFuncs, vk.PhysicalDevice,
	) ([]vk.ExtensionProperties, error)
	createDevice   func(*vk.InstanceFuncs, vk.PhysicalDevice, *vk.DeviceCreateInfo) (vk.Device, error)
	loadDevice     func(*vk.InstanceFuncs, vk.Device) (*vk.DeviceFuncs, error)
	destroyDevice  func(*vk.DeviceFuncs, vk.Device)
	deviceWaitIdle func(*vk.DeviceFuncs, vk.Device) error
	getDeviceQueue func(*vk.DeviceFuncs, vk.Device, uint32, uint32) vk.Queue
}

var directVulkanHooks = openHooks{
	openLoader:  vk.Open,
	closeLoader: func(loader *vk.Loader) { loader.Close() },
	loadGlobal:  vk.LoadGlobalFuncs,
	createInstance: func(functions *vk.GlobalFuncs, info *vk.InstanceCreateInfo) (vk.Instance, error) {
		return functions.CreateInstance(info)
	},
	loadInstance: vk.LoadInstanceFuncs,
	destroyInstance: func(functions *vk.InstanceFuncs, instance vk.Instance) {
		if functions != nil {
			functions.DestroyInstance(instance)
		}
	},
	enumerateDevices: func(functions *vk.InstanceFuncs, instance vk.Instance) ([]vk.PhysicalDevice, error) {
		return functions.EnumeratePhysicalDevices(instance)
	},
	queueFamilies: func(functions *vk.InstanceFuncs, device vk.PhysicalDevice) []vk.QueueFamilyProperties {
		return functions.GetPhysicalDeviceQueueFamilyProperties(device)
	},
	deviceProperties: func(functions *vk.InstanceFuncs, device vk.PhysicalDevice) vk.PhysicalDeviceProperties {
		return functions.GetPhysicalDeviceProperties(device)
	},
	memoryProperties: func(functions *vk.InstanceFuncs, device vk.PhysicalDevice) vk.PhysicalDeviceMemoryProperties {
		return functions.GetPhysicalDeviceMemoryProperties(device)
	},
	instanceVersion: func(functions *vk.GlobalFuncs) uint32 {
		return functions.InstanceVersion()
	},
	subgroupProperties: func(
		functions *vk.InstanceFuncs, device vk.PhysicalDevice,
	) (vk.PhysicalDeviceSubgroupProperties, bool) {
		return functions.GetPhysicalDeviceSubgroupProperties(device)
	},
	subgroupSizeControl: func(
		functions *vk.InstanceFuncs, device vk.PhysicalDevice,
	) (vk.PhysicalDeviceSubgroupSizeControlProperties, bool) {
		return functions.GetPhysicalDeviceSubgroupSizeControlProperties(device)
	},
	subgroupSizeControlFeatures: func(
		functions *vk.InstanceFuncs, device vk.PhysicalDevice,
	) (vk.PhysicalDeviceSubgroupSizeControlFeatures, bool) {
		return functions.GetPhysicalDeviceSubgroupSizeControlFeatures(device)
	},
	deviceExtensions: func(
		functions *vk.InstanceFuncs, device vk.PhysicalDevice,
	) ([]vk.ExtensionProperties, error) {
		return functions.EnumerateDeviceExtensionProperties(device)
	},
	createDevice: func(functions *vk.InstanceFuncs, physical vk.PhysicalDevice, info *vk.DeviceCreateInfo) (vk.Device, error) {
		return functions.CreateDevice(physical, info)
	},
	loadDevice: vk.LoadDeviceFuncs,
	destroyDevice: func(functions *vk.DeviceFuncs, device vk.Device) {
		if functions != nil {
			functions.DestroyDevice(device)
		}
	},
	deviceWaitIdle: func(functions *vk.DeviceFuncs, device vk.Device) error {
		return functions.DeviceWaitIdle(device)
	},
	getDeviceQueue: func(functions *vk.DeviceFuncs, device vk.Device, family, index uint32) vk.Queue {
		return functions.GetDeviceQueue(device, family, index)
	},
}

// Open acquires the first Vulkan physical device with a compute queue and
// creates one logical compute device. The caller must close the returned
// Device.
func Open() (*Device, error) {
	return openWithHooksAndPipelineCache(directVulkanHooks, openDefaultPipelineCache)
}

func openWithHooks(hooks openHooks) (_ *Device, err error) {
	return openWithHooksAndPipelineCache(hooks, nil)
}

func openWithHooksAndPipelineCache(
	hooks openHooks,
	cacheFactory pipelineCacheFactory,
) (_ *Device, err error) {
	state := &deviceState{hooks: hooks, ops: directDeviceOps, kernelOps: directKernelOps}
	complete := false
	defer func() {
		if !complete {
			state.release()
		}
	}()

	state.loader, err = hooks.openLoader()
	if err != nil {
		return nil, fmt.Errorf("vulki: open Vulkan loader: %w", err)
	}

	global, err := hooks.loadGlobal(state.loader)
	if err != nil {
		return nil, fmt.Errorf("vulki: load global Vulkan functions: %w", err)
	}

	appName, err := syscall.BytePtrFromString("vulki")
	if err != nil {
		return nil, fmt.Errorf("vulki: encode application name: %w", err)
	}
	engineName, err := syscall.BytePtrFromString("vulki")
	if err != nil {
		return nil, fmt.Errorf("vulki: encode engine name: %w", err)
	}
	// Physical-device-level queries are gated by the instance API version as
	// well as the device one, so request the highest version the loader
	// supports up to the newest one Vulki uses.
	instanceVersion := vk.MakeAPIVersion(1, 3, 0)
	if hooks.instanceVersion != nil {
		instanceVersion = min(instanceVersion, hooks.instanceVersion(global))
	}
	appInfo := vk.ApplicationInfo{
		SType:              vk.StructureTypeApplicationInfo,
		PApplicationName:   appName,
		ApplicationVersion: 1,
		PEngineName:        engineName,
		EngineVersion:      1,
		APIVersion:         instanceVersion,
	}
	instanceInfo := vk.InstanceCreateInfo{
		SType:            vk.StructureTypeInstanceCreateInfo,
		PApplicationInfo: &appInfo,
	}
	state.instance, err = hooks.createInstance(global, &instanceInfo)
	if err != nil {
		return nil, fmt.Errorf("vulki: create Vulkan instance: %w", err)
	}

	state.instanceFns, err = hooks.loadInstance(state.loader, state.instance)
	if err != nil {
		return nil, fmt.Errorf("vulki: load instance Vulkan functions: %w", err)
	}

	physicalDevices, err := hooks.enumerateDevices(state.instanceFns, state.instance)
	if err != nil {
		return nil, fmt.Errorf("vulki: enumerate physical devices: %w", err)
	}
	if len(physicalDevices) == 0 {
		return nil, fmt.Errorf("vulki: no Vulkan physical devices found")
	}

	found := false
	for _, physical := range physicalDevices {
		families := hooks.queueFamilies(state.instanceFns, physical)
		for index, family := range families {
			if family.QueueFlags&vk.QueueComputeBit == 0 || family.QueueCount == 0 {
				continue
			}
			state.physical = physical
			state.queueFamily = uint32(index)
			state.timestampValidBits = family.TimestampValidBits
			found = true
			break
		}
		if found {
			break
		}
	}
	if !found {
		return nil, fmt.Errorf("vulki: no physical device with a compute queue found")
	}

	properties := hooks.deviceProperties(state.instanceFns, state.physical)
	// A physical-device-level query needs the feature in both the instance and
	// the device version, so gate on the lower of the two.
	version := min(instanceVersion, properties.APIVersion)

	priority := float32(1)
	queueInfo := vk.DeviceQueueCreateInfo{
		SType:            vk.StructureTypeDeviceQueueCreateInfo,
		QueueFamilyIndex: state.queueFamily,
		QueueCount:       1,
		PQueuePriorities: &priority,
	}
	deviceInfo := vk.DeviceCreateInfo{
		SType:                vk.StructureTypeDeviceCreateInfo,
		QueueCreateInfoCount: 1,
		PQueueCreateInfos:    &queueInfo,
	}
	// The Vulkan 1.3 subgroup size control features must be enabled at device
	// creation: computeFullSubgroups before a pipeline may require full
	// subgroups, and subgroupSizeControl before it may pin a subgroup size.
	// They are requested independently, so a device supporting only one of them
	// still opens. The chained structure stays alive through the create call by
	// way of deviceInfo.
	requestedFeatures := vk.PhysicalDeviceSubgroupSizeControlFeatures{
		SType: vk.StructureTypePhysicalDeviceSubgroupSizeControlFeatures,
	}
	if hooks.subgroupSizeControlFeatures != nil && version >= vk.MakeAPIVersion(1, 3, 0) {
		if features, ok := hooks.subgroupSizeControlFeatures(state.instanceFns, state.physical); ok {
			if features.ComputeFullSubgroups != 0 {
				requestedFeatures.ComputeFullSubgroups = 1
				state.fullSubgroups = true
			}
			if features.SubgroupSizeControl != 0 {
				requestedFeatures.SubgroupSizeControl = 1
				state.subgroupSizeControl = true
			}
			if state.fullSubgroups || state.subgroupSizeControl {
				deviceInfo.PNext = unsafe.Pointer(&requestedFeatures)
			}
		}
	}
	// Vulkan requires VK_KHR_portability_subset to be enabled on every device
	// that lists it. Vulki uses nothing such a device may leave out.
	if hooks.deviceExtensions != nil {
		extensions, err := hooks.deviceExtensions(state.instanceFns, state.physical)
		if err != nil {
			return nil, fmt.Errorf("vulki: enumerate device extensions: %w", err)
		}
		if listsExtension(extensions, vk.KHRPortabilitySubsetExtensionName) {
			name, err := syscall.BytePtrFromString(vk.KHRPortabilitySubsetExtensionName)
			if err != nil {
				return nil, fmt.Errorf("vulki: encode device extension name: %w", err)
			}
			deviceInfo.EnabledExtensionCount = 1
			deviceInfo.PPEnabledExtensionNames = &name
		}
	}
	state.device, err = hooks.createDevice(state.instanceFns, state.physical, &deviceInfo)
	if err != nil {
		return nil, fmt.Errorf("vulki: create logical device: %w", err)
	}

	state.deviceFns, err = hooks.loadDevice(state.instanceFns, state.device)
	if err != nil {
		return nil, fmt.Errorf("vulki: load device Vulkan functions: %w", err)
	}
	state.queue = hooks.getDeviceQueue(state.deviceFns, state.device, state.queueFamily, 0)
	if state.queue == 0 {
		return nil, fmt.Errorf("vulki: Vulkan returned a null compute queue")
	}
	state.memory = hooks.memoryProperties(state.instanceFns, state.physical)
	state.nonCoherentAtomSize = properties.Limits.NonCoherentAtomSize
	state.timestampPeriod = properties.Limits.TimestampPeriod
	if cacheFactory != nil {
		state.pipelineCache = cacheFactory(state.deviceFns, state.device, properties)
	}

	subgroups := readSubgroupInfo(hooks, state.instanceFns, state.physical, version)
	state.subgroupSizeStages = subgroups.sizeStages
	subgroups.fullSubgroups = state.fullSubgroups
	subgroups.requiredSize = state.requiredSubgroupSizeSupported()

	device := &Device{
		state:     state,
		info:      deviceInfoSnapshot(properties, state.memory, subgroups),
		closeDone: make(chan struct{}),
	}
	device.cond = sync.NewCond(&device.mu)
	complete = true
	return device, nil
}

// Info returns a copy of the immutable device information captured by Open.
func (d *Device) Info() DeviceInfo {
	if d == nil {
		return DeviceInfo{}
	}
	d.mu.Lock()
	if d.cond == nil {
		d.cond = sync.NewCond(&d.mu)
	}
	defer d.mu.Unlock()
	return d.info
}

// Closed reports whether the Device is nil, closing, or closed.
func (d *Device) Closed() bool {
	if d == nil {
		return true
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.state == nil || d.closing || d.closed
}

// Err reports why the Device no longer accepts queue submissions. It returns
// nil while submissions are available. After a submitted fence wait fails,
// Err returns an error matching ErrDeviceUnavailable that wraps the original
// causes, so errors.Is can detect a wrapped ErrDeviceLost. Err does not
// report lifecycle state; use Closed for that.
func (d *Device) Err() error {
	if d == nil {
		return nil
	}
	d.submissionMu.Lock()
	defer d.submissionMu.Unlock()
	if d.submissionErr == nil {
		return nil
	}
	return d.submissionUnavailableErrorLocked()
}

// Close waits for active queue work, closes remaining child resources in
// reverse creation order, recorders and submissions before every other child,
// and releases the native device. Cleanup continues
// after a wait or child error. Repeated calls after cleanup return nil.
func (d *Device) Close() error {
	if d == nil {
		return nil
	}

	d.mu.Lock()
	if d.closeDone == nil {
		d.closeDone = make(chan struct{})
	}
	if d.closed {
		d.mu.Unlock()
		return nil
	}
	if d.closing {
		done := d.closeDone
		d.mu.Unlock()
		<-done
		d.mu.Lock()
		err := d.closeErr
		d.mu.Unlock()
		return err
	}
	d.closing = true
	d.rejectSubmissionWaiters()
	for d.active > 0 {
		d.cond.Wait()
	}
	children := append([]childRecord(nil), d.children...)
	state := d.state
	d.mu.Unlock()

	d.queueMu.Lock()
	var closeErrors []error
	if state != nil {
		if err := state.waitIdle(); err != nil {
			closeErrors = append(closeErrors, err)
		}
		d.cleanupUnknownTransientSubmissions(state)
	}
	// A recorder can reference buffers and binding sets created after it.
	// Release submission and recording resources before their dependencies.
	for _, recordingChildren := range []bool{true, false} {
		for index := len(children) - 1; index >= 0; index-- {
			child := children[index].child
			isRecordingChild := false
			switch child.(type) {
			case *Recorder, *Submission:
				isRecordingChild = true
			}
			if isRecordingChild != recordingChildren {
				continue
			}
			if err := child.closeFromDevice(); err != nil {
				closeErrors = append(closeErrors, err)
			}
		}
	}
	if state != nil {
		d.drainCommandResources(state)
		d.drainTransferPool(state)
		state.release()
	}
	d.queueMu.Unlock()
	closeErr := errors.Join(closeErrors...)

	d.mu.Lock()
	d.state = nil
	d.children = nil
	d.closeErr = closeErr
	d.closing = false
	d.closed = true
	close(d.closeDone)
	d.mu.Unlock()
	return closeErr
}

func (d *Device) beginOperation() (*deviceState, error) {
	if d == nil {
		return nil, fmt.Errorf("vulki: device is closed")
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.cond == nil {
		d.cond = sync.NewCond(&d.mu)
	}
	if d.state == nil || d.closing || d.closed {
		return nil, fmt.Errorf("vulki: device is closed")
	}
	d.active++
	return d.state, nil
}

func (d *Device) endOperation() {
	if d == nil {
		return
	}
	d.mu.Lock()
	if d.active > 0 {
		d.active--
	}
	if d.active == 0 && d.cond != nil {
		d.cond.Broadcast()
	}
	d.mu.Unlock()
}

func (d *Device) addChild(child deviceChild) (uint64, error) {
	if d == nil || child == nil {
		return 0, fmt.Errorf("vulki: invalid device child")
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.state == nil || d.closing || d.closed {
		return 0, fmt.Errorf("vulki: device is closed")
	}
	d.nextChild++
	id := d.nextChild
	d.children = append(d.children, childRecord{id: id, child: child})
	return id, nil
}

func (d *Device) removeChild(id uint64) {
	if d == nil || id == 0 {
		return
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	for index := range d.children {
		if d.children[index].id != id {
			continue
		}
		copy(d.children[index:], d.children[index+1:])
		d.children[len(d.children)-1] = childRecord{}
		d.children = d.children[:len(d.children)-1]
		return
	}
}

func (state *deviceState) waitIdle() error {
	if state == nil || state.device == 0 || state.deviceFns == nil {
		return nil
	}
	if err := state.hooks.deviceWaitIdle(state.deviceFns, state.device); err != nil {
		return fmt.Errorf("vulki: wait for device idle: %w", err)
	}
	return nil
}

func (state *deviceState) release() {
	if state == nil {
		return
	}
	if state.device != 0 {
		state.pipelineCache.close(state.deviceFns, state.device)
		state.pipelineCache = nil
		state.hooks.destroyDevice(state.deviceFns, state.device)
		state.device = 0
		state.deviceFns = nil
	}
	if state.instance != 0 {
		state.hooks.destroyInstance(state.instanceFns, state.instance)
		state.instance = 0
		state.instanceFns = nil
	}
	if state.loader != nil {
		state.hooks.closeLoader(state.loader)
		state.loader = nil
	}
}

// subgroupInfo holds the subgroup capabilities reported for a physical device.
// A zero size means the implementation did not report them.
type subgroupInfo struct {
	size       uint32
	minSize    uint32
	maxSize    uint32
	operations SubgroupFeatures
	// maxWorkgroupSubgroups bounds the subgroups in one workgroup whose
	// pipeline pins the subgroup size. Zero means not reported.
	maxWorkgroupSubgroups uint32
	// sizeStages lists the shader stages that accept a required subgroup size.
	sizeStages vk.ShaderStageFlags
	// fullSubgroups and requiredSize report the enabled device capabilities
	// rather than the physical-device report, so they answer what a kernel may
	// actually request.
	fullSubgroups bool
	requiredSize  bool
}

// readSubgroupInfo queries subgroup capabilities for physical. The version
// argument is the lower of the instance and physical-device Vulkan versions,
// because a physical-device-level query needs both. Subgroup properties are
// core in Vulkan 1.1 and subgroup size control in Vulkan 1.3; anything older
// reports nothing rather than failing.
func readSubgroupInfo(
	hooks openHooks,
	functions *vk.InstanceFuncs,
	physical vk.PhysicalDevice,
	version uint32,
) subgroupInfo {
	var info subgroupInfo
	if hooks.subgroupProperties == nil || version < vk.MakeAPIVersion(1, 1, 0) {
		return info
	}
	properties, ok := hooks.subgroupProperties(functions, physical)
	if !ok || properties.SubgroupSize == 0 {
		return info
	}
	info.size = properties.SubgroupSize
	info.minSize, info.maxSize = info.size, info.size
	info.operations = SubgroupFeatures(properties.SupportedOperations)
	if hooks.subgroupSizeControl == nil || version < vk.MakeAPIVersion(1, 3, 0) {
		return info
	}
	sizeControl, ok := hooks.subgroupSizeControl(functions, physical)
	if !ok || sizeControl.MinSubgroupSize == 0 || sizeControl.MaxSubgroupSize < sizeControl.MinSubgroupSize {
		return info
	}
	info.minSize, info.maxSize = sizeControl.MinSubgroupSize, sizeControl.MaxSubgroupSize
	info.maxWorkgroupSubgroups = sizeControl.MaxComputeWorkgroupSubgroups
	info.sizeStages = sizeControl.RequiredSubgroupSizeStages
	return info
}

// listsExtension reports whether extensions contains the one called name.
func listsExtension(extensions []vk.ExtensionProperties, name string) bool {
	return slices.ContainsFunc(extensions, func(extension vk.ExtensionProperties) bool {
		return cString(extension.ExtensionName[:]) == name
	})
}

// cString returns the text of a fixed-size C string field up to its NUL.
func cString(field []byte) string {
	text, _, _ := bytes.Cut(field, []byte{0})
	return string(text)
}

func deviceInfoSnapshot(
	properties vk.PhysicalDeviceProperties,
	memory vk.PhysicalDeviceMemoryProperties,
	subgroups subgroupInfo,
) DeviceInfo {
	return DeviceInfo{
		Implementation:         "Vulkan",
		AdapterName:            cString(properties.DeviceName[:]),
		DeviceType:             DeviceType(properties.DeviceType),
		APIVersion:             properties.APIVersion,
		DriverVersion:          properties.DriverVersion,
		VendorID:               properties.VendorID,
		DeviceID:               properties.DeviceID,
		DeviceLocalMemoryBytes: deviceLocalMemoryBytes(memory),
		Limits: Limits{
			MaxStorageBufferSize:            uint64(properties.Limits.MaxStorageBufferRange),
			MaxUniformBufferSize:            uint64(properties.Limits.MaxUniformBufferRange),
			MinUniformBufferOffsetAlignment: properties.Limits.MinUniformBufferOffsetAlignment,
			MaxComputeWorkGroupCount:        properties.Limits.MaxComputeWorkGroupCount,
			MaxComputeWorkGroupInvocations:  properties.Limits.MaxComputeWorkGroupInvocations,
			MaxComputeWorkGroupSize:         properties.Limits.MaxComputeWorkGroupSize,
			SubgroupSize:                    subgroups.size,
			MinSubgroupSize:                 subgroups.minSize,
			MaxSubgroupSize:                 subgroups.maxSize,
			MaxComputeWorkgroupSubgroups:    subgroups.maxWorkgroupSubgroups,
			SubgroupOperations:              subgroups.operations,
			FullSubgroupsSupported:          subgroups.fullSubgroups,
			RequiredSubgroupSizeSupported:   subgroups.requiredSize,
		},
	}
}

func deviceLocalMemoryBytes(memory vk.PhysicalDeviceMemoryProperties) uint64 {
	count := min(memory.MemoryHeapCount, uint32(len(memory.MemoryHeaps)))
	var total uint64
	for index := range count {
		heap := memory.MemoryHeaps[index]
		if heap.Flags&vk.MemoryHeapDeviceLocalBit != 0 {
			total += heap.Size
		}
	}
	return total
}
