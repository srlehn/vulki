package vulki

import (
	"errors"
	"reflect"
	"runtime"
	"strings"
	"testing"
	"unsafe"

	"github.com/srlehn/vulki/vk"
)

func TestOpenCleansPartialState(t *testing.T) {
	tests := []struct {
		failure string
		want    []string
	}{
		{failure: "open"},
		{failure: "global", want: []string{"loader"}},
		{failure: "instance-create", want: []string{"loader"}},
		{failure: "instance-load", want: []string{"instance", "loader"}},
		{failure: "enumerate", want: []string{"instance", "loader"}},
		{failure: "no-devices", want: []string{"instance", "loader"}},
		{failure: "no-queue", want: []string{"instance", "loader"}},
		{failure: "extensions", want: []string{"instance", "loader"}},
		{failure: "device-create", want: []string{"instance", "loader"}},
		{failure: "device-load", want: []string{"device", "instance", "loader"}},
		{failure: "null-queue", want: []string{"device", "instance", "loader"}},
	}

	for _, test := range tests {
		t.Run(test.failure, func(t *testing.T) {
			var cleanup []string
			device, err := openWithHooks(fakeOpenHooks(test.failure, nil, &cleanup))
			if err == nil {
				if device != nil {
					_ = device.Close()
				}
				t.Fatal("Open succeeded")
			}
			if device != nil {
				t.Fatalf("device = %#v, want nil", device)
			}
			if !reflect.DeepEqual(cleanup, test.want) {
				t.Fatalf("cleanup = %v, want %v", cleanup, test.want)
			}
		})
	}
}

func TestDeviceCloseContinuesAfterWaitError(t *testing.T) {
	waitErr := errors.New("wait failed")
	var cleanup []string
	device, err := openWithHooks(fakeOpenHooks("", waitErr, &cleanup))
	if err != nil {
		t.Fatalf("Open: %v", err)
	}

	err = device.Close()
	if !errors.Is(err, waitErr) {
		t.Fatalf("Close error = %v, want wait error", err)
	}
	want := []string{"wait", "device", "instance", "loader"}
	if !reflect.DeepEqual(cleanup, want) {
		t.Fatalf("cleanup = %v, want %v", cleanup, want)
	}
	if err := device.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	if !reflect.DeepEqual(cleanup, want) {
		t.Fatalf("second Close repeated cleanup: %v", cleanup)
	}
}

func TestDeviceClosedReportsLifecycle(t *testing.T) {
	if !(*Device)(nil).Closed() {
		t.Fatal("nil Device reported open")
	}
	if !new(Device).Closed() {
		t.Fatal("zero Device reported open")
	}
	var cleanup []string
	device, err := openWithHooks(fakeOpenHooks("", nil, &cleanup))
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	if device.Closed() {
		t.Fatal("open Device reported closed")
	}
	if err := device.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if !device.Closed() {
		t.Fatal("closed Device reported open")
	}
}

func TestDeviceClosesChildrenInReverseCreationOrder(t *testing.T) {
	var cleanup []string
	device, err := openWithHooks(fakeOpenHooks("", nil, &cleanup))
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	for _, name := range []string{"first", "second", "third"} {
		if _, err := device.addChild(&fakeChild{name: name, events: &cleanup}); err != nil {
			t.Fatalf("add child %s: %v", name, err)
		}
	}

	if err := device.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	want := []string{
		"wait",
		"child:third",
		"child:second",
		"child:first",
		"device",
		"instance",
		"loader",
	}
	if !reflect.DeepEqual(cleanup, want) {
		t.Fatalf("cleanup = %v, want %v", cleanup, want)
	}
	if _, err := device.addChild(&fakeChild{}); err == nil {
		t.Fatal("adding child to closed device succeeded")
	}
}

func TestDeviceCloseReportsChildErrorAfterCleanup(t *testing.T) {
	childErr := errors.New("child close failed")
	var cleanup []string
	device, err := openWithHooks(fakeOpenHooks("", nil, &cleanup))
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	if _, err := device.addChild(&fakeChild{name: "bad", events: &cleanup, err: childErr}); err != nil {
		t.Fatalf("add child: %v", err)
	}
	if _, err := device.addChild(&fakeChild{name: "good", events: &cleanup}); err != nil {
		t.Fatalf("add child: %v", err)
	}

	err = device.Close()
	if !errors.Is(err, childErr) {
		t.Fatalf("Close error = %v, want child error", err)
	}
	want := []string{"wait", "child:good", "child:bad", "device", "instance", "loader"}
	if !reflect.DeepEqual(cleanup, want) {
		t.Fatalf("cleanup = %v, want %v", cleanup, want)
	}
}

func TestDeviceInfoIsSnapshot(t *testing.T) {
	var cleanup []string
	device, err := openWithHooks(fakeOpenHooks("", nil, &cleanup))
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer device.Close()

	info := device.Info()
	if info.Implementation != "Vulkan" || info.AdapterName != "Fake GPU" {
		t.Fatalf("Info = %#v", info)
	}
	if info.DeviceType != DeviceTypeDiscreteGPU {
		t.Fatalf("Info device type = %d, want %d", info.DeviceType, DeviceTypeDiscreteGPU)
	}
	if info.VendorID != 0x1234 || info.DeviceID != 0x5678 {
		t.Fatalf("Info IDs = %#v", info)
	}
	if info.Limits.MaxStorageBufferSize != 4096 || info.Limits.MaxComputeWorkGroupCount != [3]uint32{7, 8, 9} {
		t.Fatalf("Info limits = %#v", info.Limits)
	}
	if device.state.nonCoherentAtomSize != 64 {
		t.Fatalf("internal noncoherent atom size = %d, want 64", device.state.nonCoherentAtomSize)
	}

	info.AdapterName = "changed"
	if got := device.Info().AdapterName; got != "Fake GPU" {
		t.Fatalf("mutating snapshot changed device info to %q", got)
	}
}

func TestDeviceInfoPreservesPhysicalDeviceType(t *testing.T) {
	tests := []struct {
		name   string
		native vk.PhysicalDeviceType
		want   DeviceType
	}{
		{name: "other", native: vk.PhysicalDeviceTypeOther, want: DeviceTypeOther},
		{name: "integrated GPU", native: vk.PhysicalDeviceTypeIntegratedGPU, want: DeviceTypeIntegratedGPU},
		{name: "discrete GPU", native: vk.PhysicalDeviceTypeDiscreteGPU, want: DeviceTypeDiscreteGPU},
		{name: "virtual GPU", native: vk.PhysicalDeviceTypeVirtualGPU, want: DeviceTypeVirtualGPU},
		{name: "CPU", native: vk.PhysicalDeviceTypeCPU, want: DeviceTypeCPU},
		{name: "future value", native: vk.PhysicalDeviceType(99), want: DeviceType(99)},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			info := deviceInfoSnapshot(
				vk.PhysicalDeviceProperties{DeviceType: test.native},
				vk.PhysicalDeviceMemoryProperties{},
				subgroupInfo{},
			)
			if info.DeviceType != test.want {
				t.Fatalf("DeviceType = %d, want %d", info.DeviceType, test.want)
			}
		})
	}
}

func TestDeviceInfoSumsDeviceLocalHeaps(t *testing.T) {
	memory := vk.PhysicalDeviceMemoryProperties{
		MemoryHeapCount: 3,
		MemoryHeaps: [vk.MaxMemoryHeaps]vk.MemoryHeap{
			{Size: 8 << 30, Flags: vk.MemoryHeapDeviceLocalBit},
			{Size: 16 << 30},
			{Size: 4 << 30, Flags: vk.MemoryHeapDeviceLocalBit},
			{Size: 1 << 30, Flags: vk.MemoryHeapDeviceLocalBit},
		},
	}
	info := deviceInfoSnapshot(vk.PhysicalDeviceProperties{}, memory, subgroupInfo{})
	if want := uint64(12 << 30); info.DeviceLocalMemoryBytes != want {
		t.Fatalf("DeviceLocalMemoryBytes = %d, want %d", info.DeviceLocalMemoryBytes, want)
	}

	memory.MemoryHeapCount = vk.MaxMemoryHeaps + 5
	info = deviceInfoSnapshot(vk.PhysicalDeviceProperties{}, memory, subgroupInfo{})
	if want := uint64(13 << 30); info.DeviceLocalMemoryBytes != want {
		t.Fatalf("clamped DeviceLocalMemoryBytes = %d, want %d", info.DeviceLocalMemoryBytes, want)
	}
}

func TestDeviceInfoReportsUniformBufferLimits(t *testing.T) {
	properties := vk.PhysicalDeviceProperties{Limits: vk.PhysicalDeviceLimits{
		MaxUniformBufferRange:           65536,
		MinUniformBufferOffsetAlignment: 256,
	}}
	limits := deviceInfoSnapshot(properties, vk.PhysicalDeviceMemoryProperties{}, subgroupInfo{}).Limits
	if limits.MaxUniformBufferSize != 65536 {
		t.Fatalf("MaxUniformBufferSize = %d, want 65536", limits.MaxUniformBufferSize)
	}
	if limits.MinUniformBufferOffsetAlignment != 256 {
		t.Fatalf("MinUniformBufferOffsetAlignment = %d, want 256", limits.MinUniformBufferOffsetAlignment)
	}
}

func TestReadSubgroupInfoGatesOnVulkanVersion(t *testing.T) {
	subgroupCalls := 0
	sizeControlCalls := 0
	hooks := openHooks{
		subgroupProperties: func(*vk.InstanceFuncs, vk.PhysicalDevice) (vk.PhysicalDeviceSubgroupProperties, bool) {
			subgroupCalls++
			return vk.PhysicalDeviceSubgroupProperties{
				SubgroupSize:        32,
				SupportedStages:     vk.ShaderStageComputeBit,
				SupportedOperations: vk.SubgroupFeatureBasicBit | vk.SubgroupFeatureBallotBit,
			}, true
		},
		subgroupSizeControl: func(*vk.InstanceFuncs, vk.PhysicalDevice) (vk.PhysicalDeviceSubgroupSizeControlProperties, bool) {
			sizeControlCalls++
			return vk.PhysicalDeviceSubgroupSizeControlProperties{
				MinSubgroupSize: 8, MaxSubgroupSize: 64, MaxComputeWorkgroupSubgroups: 4,
			}, true
		},
	}

	if got := readSubgroupInfo(openHooks{}, nil, 1, vk.MakeAPIVersion(1, 3, 0)); got != (subgroupInfo{}) {
		t.Fatalf("info without query hooks = %+v, want zero", got)
	}
	if got := readSubgroupInfo(hooks, nil, 1, vk.MakeAPIVersion(1, 0, 0)); got != (subgroupInfo{}) {
		t.Fatalf("Vulkan 1.0 info = %+v, want zero", got)
	}
	if subgroupCalls != 0 || sizeControlCalls != 0 {
		t.Fatalf("queries below Vulkan 1.1 = subgroup %d size control %d", subgroupCalls, sizeControlCalls)
	}

	want := subgroupInfo{size: 32, minSize: 32, maxSize: 32, operations: SubgroupBasic | SubgroupBallot}
	if got := readSubgroupInfo(hooks, nil, 1, vk.MakeAPIVersion(1, 1, 0)); got != want {
		t.Fatalf("Vulkan 1.1 info = %+v, want %+v", got, want)
	}
	if sizeControlCalls != 0 {
		t.Fatalf("size control queried %d times below Vulkan 1.3", sizeControlCalls)
	}

	want = subgroupInfo{
		size: 32, minSize: 8, maxSize: 64, operations: SubgroupBasic | SubgroupBallot,
		maxWorkgroupSubgroups: 4,
	}
	if got := readSubgroupInfo(hooks, nil, 1, vk.MakeAPIVersion(1, 3, 0)); got != want {
		t.Fatalf("Vulkan 1.3 info = %+v, want %+v", got, want)
	}
	if sizeControlCalls != 1 {
		t.Fatalf("size control queries = %d, want 1", sizeControlCalls)
	}
}

func TestReadSubgroupInfoIgnoresUnusableReports(t *testing.T) {
	unreported := openHooks{
		subgroupProperties: func(*vk.InstanceFuncs, vk.PhysicalDevice) (vk.PhysicalDeviceSubgroupProperties, bool) {
			return vk.PhysicalDeviceSubgroupProperties{}, false
		},
	}
	if got := readSubgroupInfo(unreported, nil, 1, vk.MakeAPIVersion(1, 3, 0)); got != (subgroupInfo{}) {
		t.Fatalf("unreported info = %+v, want zero", got)
	}

	sizeless := openHooks{
		subgroupProperties: func(*vk.InstanceFuncs, vk.PhysicalDevice) (vk.PhysicalDeviceSubgroupProperties, bool) {
			return vk.PhysicalDeviceSubgroupProperties{SubgroupSize: 0}, true
		},
	}
	if got := readSubgroupInfo(sizeless, nil, 1, vk.MakeAPIVersion(1, 3, 0)); got != (subgroupInfo{}) {
		t.Fatalf("zero-size info = %+v, want zero", got)
	}

	// A size-control report that is absent or unusable leaves every value from
	// it unset, the workgroup subgroup bound included.
	want := subgroupInfo{size: 16, minSize: 16, maxSize: 16}
	sizeControlReports := []struct {
		name     string
		report   vk.PhysicalDeviceSubgroupSizeControlProperties
		reported bool
	}{
		{
			name: "query unavailable", reported: false,
			report: vk.PhysicalDeviceSubgroupSizeControlProperties{
				MinSubgroupSize: 8, MaxSubgroupSize: 32, MaxComputeWorkgroupSubgroups: 4,
			},
		},
		{
			name: "zero minimum", reported: true,
			report: vk.PhysicalDeviceSubgroupSizeControlProperties{
				MinSubgroupSize: 0, MaxSubgroupSize: 32, MaxComputeWorkgroupSubgroups: 4,
			},
		},
		{
			name: "maximum below minimum", reported: true,
			report: vk.PhysicalDeviceSubgroupSizeControlProperties{
				MinSubgroupSize: 32, MaxSubgroupSize: 16, MaxComputeWorkgroupSubgroups: 4,
			},
		},
	}
	for _, test := range sizeControlReports {
		hooks := openHooks{
			subgroupProperties: func(*vk.InstanceFuncs, vk.PhysicalDevice) (vk.PhysicalDeviceSubgroupProperties, bool) {
				return vk.PhysicalDeviceSubgroupProperties{SubgroupSize: 16}, true
			},
			subgroupSizeControl: func(*vk.InstanceFuncs, vk.PhysicalDevice) (vk.PhysicalDeviceSubgroupSizeControlProperties, bool) {
				return test.report, test.reported
			},
		}
		if got := readSubgroupInfo(hooks, nil, 1, vk.MakeAPIVersion(1, 3, 0)); got != want {
			t.Fatalf("%s: info = %+v, want %+v", test.name, got, want)
		}
	}
}

func TestOpenChainsFullSubgroupFeatureWhenSupported(t *testing.T) {
	tests := []struct {
		name            string
		instanceVersion uint32
		deviceVersion   uint32
		queryReports    bool
		featureSet      bool
		sizeControlOnly bool
		wantQueries     int
		wantChained     bool
	}{
		{
			name: "supported", instanceVersion: vk.MakeAPIVersion(1, 3, 0),
			deviceVersion: vk.MakeAPIVersion(1, 3, 277), queryReports: true, featureSet: true,
			wantQueries: 1, wantChained: true,
		},
		{
			name: "size control only", instanceVersion: vk.MakeAPIVersion(1, 3, 0),
			deviceVersion: vk.MakeAPIVersion(1, 3, 0), queryReports: true, sizeControlOnly: true,
			wantQueries: 1, wantChained: true,
		},
		{
			name: "feature absent", instanceVersion: vk.MakeAPIVersion(1, 3, 0),
			deviceVersion: vk.MakeAPIVersion(1, 3, 0), queryReports: true,
			wantQueries: 1,
		},
		{
			name: "query unavailable", instanceVersion: vk.MakeAPIVersion(1, 3, 0),
			deviceVersion: vk.MakeAPIVersion(1, 3, 0), featureSet: true,
			wantQueries: 1,
		},
		{
			name: "device below Vulkan 1.3", instanceVersion: vk.MakeAPIVersion(1, 3, 0),
			deviceVersion: vk.MakeAPIVersion(1, 1, 0), queryReports: true, featureSet: true,
		},
		{
			name: "instance below Vulkan 1.3", instanceVersion: vk.MakeAPIVersion(1, 1, 0),
			deviceVersion: vk.MakeAPIVersion(1, 3, 0), queryReports: true, featureSet: true,
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			var cleanup []string
			hooks := fakeOpenHooks("", nil, &cleanup)
			queries := 0
			var requestedVersion uint32
			var chained *vk.PhysicalDeviceSubgroupSizeControlFeatures
			hooks.instanceVersion = func(*vk.GlobalFuncs) uint32 { return test.instanceVersion }
			hooks.createInstance = func(_ *vk.GlobalFuncs, info *vk.InstanceCreateInfo) (vk.Instance, error) {
				requestedVersion = info.PApplicationInfo.APIVersion
				return vk.Instance(11), nil
			}
			properties := hooks.deviceProperties
			hooks.deviceProperties = func(
				functions *vk.InstanceFuncs, physical vk.PhysicalDevice,
			) vk.PhysicalDeviceProperties {
				reported := properties(functions, physical)
				reported.APIVersion = test.deviceVersion
				return reported
			}
			hooks.subgroupSizeControlFeatures = func(
				*vk.InstanceFuncs, vk.PhysicalDevice,
			) (vk.PhysicalDeviceSubgroupSizeControlFeatures, bool) {
				queries++
				features := vk.PhysicalDeviceSubgroupSizeControlFeatures{}
				if test.featureSet {
					features.SubgroupSizeControl = 1
					features.ComputeFullSubgroups = 1
				}
				if test.sizeControlOnly {
					features.SubgroupSizeControl = 1
				}
				return features, test.queryReports
			}
			hooks.createDevice = func(
				_ *vk.InstanceFuncs, _ vk.PhysicalDevice, info *vk.DeviceCreateInfo,
			) (vk.Device, error) {
				if info.PNext != nil {
					chained = (*vk.PhysicalDeviceSubgroupSizeControlFeatures)(info.PNext)
				}
				return vk.Device(31), nil
			}

			device, err := openWithHooks(hooks)
			if err != nil {
				t.Fatalf("Open: %v", err)
			}
			defer device.Close()
			if requestedVersion != test.instanceVersion {
				t.Fatalf("requested instance version = %#x, want %#x", requestedVersion, test.instanceVersion)
			}
			if queries != test.wantQueries {
				t.Fatalf("feature queries = %d, want %d", queries, test.wantQueries)
			}
			if !test.wantChained {
				if chained != nil {
					t.Fatalf("device creation chained %+v, want no feature structure", *chained)
				}
				if device.state.fullSubgroups {
					t.Fatal("device reported full subgroups without enabling the feature")
				}
				return
			}
			if chained == nil {
				t.Fatal("device creation chained no feature structure")
			}
			if chained.SType != vk.StructureTypePhysicalDeviceSubgroupSizeControlFeatures {
				t.Fatalf("chained sType = %d", chained.SType)
			}
			// Each feature is requested only when the device reports it, so a
			// device supporting one of the two still opens with that one.
			wantFullSubgroups := test.featureSet
			wantSizeControl := test.featureSet || test.sizeControlOnly
			if got := chained.ComputeFullSubgroups != 0; got != wantFullSubgroups {
				t.Fatalf("chained computeFullSubgroups = %v, want %v", got, wantFullSubgroups)
			}
			if got := chained.SubgroupSizeControl != 0; got != wantSizeControl {
				t.Fatalf("chained subgroupSizeControl = %v, want %v", got, wantSizeControl)
			}
			if device.state.fullSubgroups != wantFullSubgroups {
				t.Fatalf("device full subgroup support = %v, want %v",
					device.state.fullSubgroups, wantFullSubgroups)
			}
			if device.state.subgroupSizeControl != wantSizeControl {
				t.Fatalf("device size control support = %v, want %v",
					device.state.subgroupSizeControl, wantSizeControl)
			}
		})
	}
}

func TestOpenEnablesPortabilitySubsetWhenListed(t *testing.T) {
	extension := func(name string) vk.ExtensionProperties {
		var properties vk.ExtensionProperties
		copy(properties.ExtensionName[:], name)
		return properties
	}
	tests := []struct {
		name   string
		listed []vk.ExtensionProperties
		want   []string
	}{
		{name: "no extensions"},
		{
			name:   "not listed",
			listed: []vk.ExtensionProperties{extension("VK_KHR_swapchain"), extension("VK_KHR_portability_subset2")},
		},
		{
			name:   "listed among others",
			listed: []vk.ExtensionProperties{extension("VK_KHR_swapchain"), extension("VK_KHR_portability_subset")},
			want:   []string{"VK_KHR_portability_subset"},
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			var cleanup, enabled []string
			hooks := fakeOpenHooks("", nil, &cleanup)
			hooks.deviceExtensions = func(
				_ *vk.InstanceFuncs, physical vk.PhysicalDevice,
			) ([]vk.ExtensionProperties, error) {
				if physical != 21 {
					t.Fatalf("extensions queried on device %d, want the selected device 21", physical)
				}
				return test.listed, nil
			}
			hooks.createDevice = func(
				_ *vk.InstanceFuncs, _ vk.PhysicalDevice, info *vk.DeviceCreateInfo,
			) (vk.Device, error) {
				if (info.PPEnabledExtensionNames == nil) != (info.EnabledExtensionCount == 0) {
					t.Fatalf("extension count %d disagrees with its name pointer", info.EnabledExtensionCount)
				}
				for _, name := range unsafe.Slice(info.PPEnabledExtensionNames, info.EnabledExtensionCount) {
					enabled = append(enabled, cString(unsafe.Slice(name, len(vk.KHRPortabilitySubsetExtensionName)+1)))
				}
				return vk.Device(31), nil
			}

			device, err := openWithHooks(hooks)
			if err != nil {
				t.Fatalf("Open: %v", err)
			}
			defer device.Close()
			if !reflect.DeepEqual(enabled, test.want) {
				t.Fatalf("enabled extensions = %q, want %q", enabled, test.want)
			}
		})
	}
}

func TestDeviceExtensionEnumerationDirectVulkan(t *testing.T) {
	device, err := Open()
	if err != nil {
		t.Skipf("direct Vulkan device unavailable: %v", err)
	}
	defer device.Close()

	extensions, err := device.state.instanceFns.EnumerateDeviceExtensionProperties(device.state.physical)
	if err != nil {
		t.Fatalf("enumerate device extensions: %v", err)
	}
	// A wrong element size would cut the names after the first one.
	for index, extension := range extensions {
		name := cString(extension.ExtensionName[:])
		if !strings.HasPrefix(name, "VK_") || extension.SpecVersion == 0 {
			t.Fatalf("extension %d of %d = %q version %d", index, len(extensions), name, extension.SpecVersion)
		}
	}
	t.Logf("adapter %q lists %d extensions, portability subset %v", device.Info().AdapterName,
		len(extensions), listsExtension(extensions, vk.KHRPortabilitySubsetExtensionName))
}

func TestDeviceReportsSubgroupCapabilitiesInLimits(t *testing.T) {
	tests := []struct {
		name              string
		deviceVersion     uint32
		queryReports      bool
		fullSubgroups     bool
		sizeControl       bool
		sizeStages        vk.ShaderStageFlags
		wantFullSubgroups bool
		wantRequiredSize  bool
		// wantWorkgroupSubgroups is the physical device's report, kept even
		// when a pinned size is unsupported.
		wantWorkgroupSubgroups uint32
	}{
		{
			name: "both features", deviceVersion: vk.MakeAPIVersion(1, 3, 0), queryReports: true,
			fullSubgroups: true, sizeControl: true, sizeStages: vk.ShaderStageComputeBit,
			wantFullSubgroups: true, wantRequiredSize: true, wantWorkgroupSubgroups: 4,
		},
		{
			name: "full subgroups only", deviceVersion: vk.MakeAPIVersion(1, 3, 0), queryReports: true,
			fullSubgroups: true, sizeStages: vk.ShaderStageComputeBit,
			wantFullSubgroups: true, wantWorkgroupSubgroups: 4,
		},
		{
			name: "size control without the compute stage", deviceVersion: vk.MakeAPIVersion(1, 3, 0),
			queryReports: true, sizeControl: true, wantWorkgroupSubgroups: 4,
		},
		{
			name: "below Vulkan 1.3", deviceVersion: vk.MakeAPIVersion(1, 1, 0), queryReports: true,
			fullSubgroups: true, sizeControl: true, sizeStages: vk.ShaderStageComputeBit,
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			var cleanup []string
			hooks := fakeOpenHooks("", nil, &cleanup)
			hooks.instanceVersion = func(*vk.GlobalFuncs) uint32 { return vk.MakeAPIVersion(1, 3, 0) }
			properties := hooks.deviceProperties
			hooks.deviceProperties = func(
				functions *vk.InstanceFuncs, physical vk.PhysicalDevice,
			) vk.PhysicalDeviceProperties {
				reported := properties(functions, physical)
				reported.APIVersion = test.deviceVersion
				return reported
			}
			hooks.subgroupProperties = func(
				*vk.InstanceFuncs, vk.PhysicalDevice,
			) (vk.PhysicalDeviceSubgroupProperties, bool) {
				return vk.PhysicalDeviceSubgroupProperties{SubgroupSize: 16}, true
			}
			hooks.subgroupSizeControl = func(
				*vk.InstanceFuncs, vk.PhysicalDevice,
			) (vk.PhysicalDeviceSubgroupSizeControlProperties, bool) {
				return vk.PhysicalDeviceSubgroupSizeControlProperties{
					MinSubgroupSize:              4,
					MaxSubgroupSize:              32,
					MaxComputeWorkgroupSubgroups: 4,
					RequiredSubgroupSizeStages:   test.sizeStages,
				}, true
			}
			hooks.subgroupSizeControlFeatures = func(
				*vk.InstanceFuncs, vk.PhysicalDevice,
			) (vk.PhysicalDeviceSubgroupSizeControlFeatures, bool) {
				features := vk.PhysicalDeviceSubgroupSizeControlFeatures{}
				if test.fullSubgroups {
					features.ComputeFullSubgroups = 1
				}
				if test.sizeControl {
					features.SubgroupSizeControl = 1
				}
				return features, test.queryReports
			}

			device, err := openWithHooks(hooks)
			if err != nil {
				t.Fatalf("Open: %v", err)
			}
			defer device.Close()
			limits := device.Info().Limits
			if limits.FullSubgroupsSupported != test.wantFullSubgroups {
				t.Fatalf("FullSubgroupsSupported = %v, want %v",
					limits.FullSubgroupsSupported, test.wantFullSubgroups)
			}
			if limits.RequiredSubgroupSizeSupported != test.wantRequiredSize {
				t.Fatalf("RequiredSubgroupSizeSupported = %v, want %v",
					limits.RequiredSubgroupSizeSupported, test.wantRequiredSize)
			}
			if limits.MaxComputeWorkgroupSubgroups != test.wantWorkgroupSubgroups {
				t.Fatalf("MaxComputeWorkgroupSubgroups = %d, want %d",
					limits.MaxComputeWorkgroupSubgroups, test.wantWorkgroupSubgroups)
			}
			if limits.FullSubgroupsSupported != device.state.fullSubgroups {
				t.Fatal("reported full subgroup support disagrees with the enabled feature")
			}
		})
	}
}

func TestDeviceReportsSubgroupLimitsDirectVulkan(t *testing.T) {
	device, err := Open()
	if err != nil {
		t.Skipf("direct Vulkan device unavailable: %v", err)
	}
	defer device.Close()

	limits := device.Info().Limits
	if limits.SubgroupSize == 0 {
		// Zero means unknown, the documented fallback for an implementation
		// below Vulkan 1.1 or without vkGetPhysicalDeviceProperties2.
		if limits.MinSubgroupSize != 0 || limits.MaxSubgroupSize != 0 || limits.SubgroupOperations != 0 {
			t.Fatalf("unknown subgroup size reported sizes %d to %d and operations %#x",
				limits.MinSubgroupSize, limits.MaxSubgroupSize, limits.SubgroupOperations)
		}
		t.Skipf("device %q reports no subgroup properties", device.Info().AdapterName)
	}
	if limits.SubgroupSize&(limits.SubgroupSize-1) != 0 {
		t.Fatalf("subgroup size = %d, want a power of two", limits.SubgroupSize)
	}
	if limits.MinSubgroupSize == 0 || limits.MinSubgroupSize > limits.SubgroupSize ||
		limits.MaxSubgroupSize < limits.SubgroupSize {
		t.Fatalf("subgroup sizes = min %d default %d max %d",
			limits.MinSubgroupSize, limits.SubgroupSize, limits.MaxSubgroupSize)
	}
	if limits.SubgroupOperations&SubgroupBasic == 0 {
		t.Fatalf("subgroup operations = %#x, want at least basic support", limits.SubgroupOperations)
	}

	// Subgroup size control is a physical-device query that needs Vulkan 1.3 in
	// both the instance and the device, as Open requests it. Where both have
	// it, Limits must report the bound of a direct query, and the bound is at
	// least one subgroup.
	global, err := vk.LoadGlobalFuncs(device.state.loader)
	if err != nil {
		t.Fatalf("load global Vulkan functions: %v", err)
	}
	version := min(global.InstanceVersion(), device.Info().APIVersion)
	if version >= vk.MakeAPIVersion(1, 3, 0) {
		sizeControl, ok := device.state.instanceFns.GetPhysicalDeviceSubgroupSizeControlProperties(device.state.physical)
		if !ok {
			t.Fatal("Vulkan 1.3 device reported no subgroup size control properties")
		}
		if sizeControl.MaxComputeWorkgroupSubgroups == 0 {
			t.Fatal("direct query reported maxComputeWorkgroupSubgroups 0")
		}
		if limits.MaxComputeWorkgroupSubgroups != sizeControl.MaxComputeWorkgroupSubgroups {
			t.Fatalf("MaxComputeWorkgroupSubgroups = %d, direct query reports %d",
				limits.MaxComputeWorkgroupSubgroups, sizeControl.MaxComputeWorkgroupSubgroups)
		}
	} else if limits.MaxComputeWorkgroupSubgroups != 0 {
		t.Fatalf("MaxComputeWorkgroupSubgroups = %d below Vulkan 1.3, want 0", limits.MaxComputeWorkgroupSubgroups)
	}
	t.Logf("adapter %q Vulkan %d.%d subgroup size %d (%d to %d) operations %#x"+
		" full subgroups %v required size %v max workgroup subgroups %d",
		device.Info().AdapterName,
		vk.APIVersionMajor(device.Info().APIVersion), vk.APIVersionMinor(device.Info().APIVersion),
		limits.SubgroupSize, limits.MinSubgroupSize, limits.MaxSubgroupSize, limits.SubgroupOperations,
		limits.FullSubgroupsSupported, limits.RequiredSubgroupSizeSupported,
		limits.MaxComputeWorkgroupSubgroups)
}

func TestZeroDeviceIsClosedAndSafe(t *testing.T) {
	var device Device
	if err := device.Close(); err != nil {
		t.Fatalf("zero Device.Close: %v", err)
	}
	if err := device.Close(); err != nil {
		t.Fatalf("second zero Device.Close: %v", err)
	}
	if info := (*Device)(nil).Info(); info != (DeviceInfo{}) {
		t.Fatalf("nil Device.Info = %#v", info)
	}
}

func TestDeviceCloseWaitsForActiveOperation(t *testing.T) {
	var cleanup []string
	device, err := openWithHooks(fakeOpenHooks("", nil, &cleanup))
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	if _, err := device.beginOperation(); err != nil {
		t.Fatalf("begin operation: %v", err)
	}

	closed := make(chan error, 1)
	go func() {
		closed <- device.Close()
	}()
	for {
		device.mu.Lock()
		closing := device.closing
		device.mu.Unlock()
		if closing {
			break
		}
		runtime.Gosched()
	}
	select {
	case err := <-closed:
		t.Fatalf("Close returned during active operation: %v", err)
	default:
	}

	device.endOperation()
	if err := <-closed; err != nil {
		t.Fatalf("Close: %v", err)
	}
	want := []string{"wait", "device", "instance", "loader"}
	if !reflect.DeepEqual(cleanup, want) {
		t.Fatalf("cleanup = %v, want %v", cleanup, want)
	}
}

func TestOpenDirectVulkan(t *testing.T) {
	device, err := Open()
	if err != nil {
		t.Skipf("direct Vulkan device unavailable: %v", err)
	}
	info := device.Info()
	if info.Implementation != "Vulkan" || info.AdapterName == "" {
		_ = device.Close()
		t.Fatalf("Info = %#v", info)
	}
	if err := device.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
}

type fakeChild struct {
	name   string
	events *[]string
	err    error
}

func (child *fakeChild) closeFromDevice() error {
	if child.events != nil {
		*child.events = append(*child.events, "child:"+child.name)
	}
	return child.err
}

func fakeOpenHooks(failure string, waitErr error, cleanup *[]string) openHooks {
	failureErr := errors.New("injected " + failure + " failure")
	return openHooks{
		openLoader: func() (*vk.Loader, error) {
			if failure == "open" {
				return nil, failureErr
			}
			return &vk.Loader{}, nil
		},
		closeLoader: func(*vk.Loader) {
			*cleanup = append(*cleanup, "loader")
		},
		loadGlobal: func(*vk.Loader) (*vk.GlobalFuncs, error) {
			if failure == "global" {
				return nil, failureErr
			}
			return &vk.GlobalFuncs{}, nil
		},
		createInstance: func(*vk.GlobalFuncs, *vk.InstanceCreateInfo) (vk.Instance, error) {
			if failure == "instance-create" {
				return 0, failureErr
			}
			return vk.Instance(11), nil
		},
		loadInstance: func(*vk.Loader, vk.Instance) (*vk.InstanceFuncs, error) {
			if failure == "instance-load" {
				return &vk.InstanceFuncs{}, failureErr
			}
			return &vk.InstanceFuncs{}, nil
		},
		destroyInstance: func(*vk.InstanceFuncs, vk.Instance) {
			*cleanup = append(*cleanup, "instance")
		},
		enumerateDevices: func(*vk.InstanceFuncs, vk.Instance) ([]vk.PhysicalDevice, error) {
			if failure == "enumerate" {
				return nil, failureErr
			}
			if failure == "no-devices" {
				return nil, nil
			}
			return []vk.PhysicalDevice{21}, nil
		},
		queueFamilies: func(*vk.InstanceFuncs, vk.PhysicalDevice) []vk.QueueFamilyProperties {
			if failure == "no-queue" {
				return []vk.QueueFamilyProperties{{QueueCount: 1}}
			}
			return []vk.QueueFamilyProperties{{QueueFlags: vk.QueueComputeBit, QueueCount: 1}}
		},
		deviceProperties: func(*vk.InstanceFuncs, vk.PhysicalDevice) vk.PhysicalDeviceProperties {
			properties := vk.PhysicalDeviceProperties{
				APIVersion:    1,
				DriverVersion: 2,
				VendorID:      0x1234,
				DeviceID:      0x5678,
				DeviceType:    vk.PhysicalDeviceTypeDiscreteGPU,
				Limits: vk.PhysicalDeviceLimits{
					MaxStorageBufferRange:          4096,
					MaxComputeWorkGroupCount:       [3]uint32{7, 8, 9},
					MaxComputeWorkGroupInvocations: 10,
					MaxComputeWorkGroupSize:        [3]uint32{11, 12, 13},
					NonCoherentAtomSize:            64,
				},
			}
			copy(properties.DeviceName[:], "Fake GPU")
			return properties
		},
		memoryProperties: func(*vk.InstanceFuncs, vk.PhysicalDevice) vk.PhysicalDeviceMemoryProperties {
			return vk.PhysicalDeviceMemoryProperties{}
		},
		deviceExtensions: func(*vk.InstanceFuncs, vk.PhysicalDevice) ([]vk.ExtensionProperties, error) {
			if failure == "extensions" {
				return nil, failureErr
			}
			return nil, nil
		},
		createDevice: func(*vk.InstanceFuncs, vk.PhysicalDevice, *vk.DeviceCreateInfo) (vk.Device, error) {
			if failure == "device-create" {
				return 0, failureErr
			}
			return vk.Device(31), nil
		},
		loadDevice: func(*vk.InstanceFuncs, vk.Device) (*vk.DeviceFuncs, error) {
			if failure == "device-load" {
				return &vk.DeviceFuncs{}, failureErr
			}
			return &vk.DeviceFuncs{}, nil
		},
		destroyDevice: func(*vk.DeviceFuncs, vk.Device) {
			*cleanup = append(*cleanup, "device")
		},
		deviceWaitIdle: func(*vk.DeviceFuncs, vk.Device) error {
			*cleanup = append(*cleanup, "wait")
			return waitErr
		},
		getDeviceQueue: func(*vk.DeviceFuncs, vk.Device, uint32, uint32) vk.Queue {
			if failure == "null-queue" {
				return 0
			}
			return vk.Queue(41)
		},
	}
}
