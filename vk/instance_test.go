package vk

import (
	"errors"
	"strings"
	"testing"
	"unsafe"
)

func TestEnumeratePhysicalDevicesRetriesIncomplete(t *testing.T) {
	call := 0
	functions := &InstanceFuncs{
		enumeratePhysicalDevices: func(_ Instance, count *uint32, devices *PhysicalDevice) Result {
			call++
			switch call {
			case 1:
				*count = 1
				return Success
			case 2:
				*count = 1
				return Incomplete
			case 3:
				*count = 2
				return Success
			case 4:
				*count = 2
				result := unsafe.Slice(devices, 2)
				result[0] = PhysicalDevice(11)
				result[1] = PhysicalDevice(22)
				return Success
			default:
				t.Fatalf("unexpected enumeration call %d", call)
				return ErrorUnknown
			}
		},
	}

	devices, err := functions.EnumeratePhysicalDevices(Instance(1))
	if err != nil {
		t.Fatalf("EnumeratePhysicalDevices: %v", err)
	}
	if call != 4 {
		t.Fatalf("enumeration calls = %d, want 4", call)
	}
	if len(devices) != 2 || devices[0] != 11 || devices[1] != 22 {
		t.Fatalf("devices = %v, want [11 22]", devices)
	}
}

func TestDeviceFunctionReturnsStructuredResult(t *testing.T) {
	functions := &DeviceFuncs{
		deviceWaitIdle: func(Device) Result {
			return ErrorDeviceLost
		},
	}

	err := functions.DeviceWaitIdle(Device(1))
	var vkErr *Error
	if !errors.As(err, &vkErr) {
		t.Fatalf("DeviceWaitIdle error = %v, want *Error", err)
	}
	if vkErr.Op != "vkDeviceWaitIdle" || vkErr.Result != ErrorDeviceLost {
		t.Fatalf("DeviceWaitIdle error = %#v", vkErr)
	}
}

func TestCreateDeviceRejectsNilInfo(t *testing.T) {
	functions := &InstanceFuncs{}
	_, err := functions.CreateDevice(PhysicalDevice(1), nil)
	if err == nil || !strings.Contains(err.Error(), "vkCreateDevice") {
		t.Fatalf("CreateDevice error = %v, want operation context", err)
	}
}

func TestEnumeratePhysicalDevicesRejectsInvalidState(t *testing.T) {
	if _, err := (*InstanceFuncs)(nil).EnumeratePhysicalDevices(Instance(1)); err == nil {
		t.Fatal("nil InstanceFuncs enumeration succeeded")
	}
	functions := &InstanceFuncs{enumeratePhysicalDevices: func(Instance, *uint32, *PhysicalDevice) Result {
		return Success
	}}
	if _, err := functions.EnumeratePhysicalDevices(0); err == nil {
		t.Fatal("null instance enumeration succeeded")
	}
}

func TestEnumerateDeviceExtensionPropertiesRetriesIncomplete(t *testing.T) {
	call := 0
	functions := &InstanceFuncs{
		enumerateDeviceExtensionProps: func(
			device PhysicalDevice, layer *byte, count *uint32, extensions *ExtensionProperties,
		) Result {
			if device != PhysicalDevice(1) || layer != nil {
				t.Fatalf("device = %d with layer %v, want device 1 without a layer", device, layer != nil)
			}
			call++
			switch call {
			case 1:
				*count = 1
				return Success
			case 2:
				*count = 1
				return Incomplete
			case 3:
				*count = 3
				return Success
			case 4:
				// A driver may report fewer extensions than it announced.
				*count = 2
				result := unsafe.Slice(extensions, 2)
				copy(result[0].ExtensionName[:], "VK_first")
				copy(result[1].ExtensionName[:], "VK_second")
				result[1].SpecVersion = 7
				return Success
			default:
				t.Fatalf("unexpected enumeration call %d", call)
				return ErrorUnknown
			}
		},
	}

	extensions, err := functions.EnumerateDeviceExtensionProperties(PhysicalDevice(1))
	if err != nil {
		t.Fatalf("EnumerateDeviceExtensionProperties: %v", err)
	}
	if call != 4 || len(extensions) != 2 {
		t.Fatalf("got %d extensions after %d calls, want 2 after 4", len(extensions), call)
	}
	if !strings.HasPrefix(string(extensions[1].ExtensionName[:]), "VK_second\x00") || extensions[1].SpecVersion != 7 {
		t.Fatalf("second extension = %q version %d", extensions[1].ExtensionName[:9], extensions[1].SpecVersion)
	}
}

func TestEnumerateDeviceExtensionPropertiesReportsFailure(t *testing.T) {
	if _, err := (*InstanceFuncs)(nil).EnumerateDeviceExtensionProperties(PhysicalDevice(1)); err == nil {
		t.Fatal("nil InstanceFuncs enumeration succeeded")
	}
	functions := &InstanceFuncs{enumerateDeviceExtensionProps: func(
		PhysicalDevice, *byte, *uint32, *ExtensionProperties,
	) Result {
		return ErrorOutOfHostMemory
	}}
	if _, err := functions.EnumerateDeviceExtensionProperties(0); err == nil {
		t.Fatal("null physical device enumeration succeeded")
	}
	_, err := functions.EnumerateDeviceExtensionProperties(PhysicalDevice(1))
	var vkErr *Error
	if !errors.As(err, &vkErr) || vkErr.Op != "vkEnumerateDeviceExtensionProperties" ||
		vkErr.Result != ErrorOutOfHostMemory {
		t.Fatalf("enumeration error = %v, want the failed call and its result", err)
	}
}

func TestQueueFamilyEnumerationClampsInvalidDriverCount(t *testing.T) {
	functions := &InstanceFuncs{
		getPhysicalDeviceQueueFamilyProps: func(_ PhysicalDevice, count *uint32, properties *QueueFamilyProperties) {
			if properties == nil {
				*count = 1
				return
			}
			*properties = QueueFamilyProperties{QueueCount: 4}
			*count = 2
		},
	}

	properties := functions.GetPhysicalDeviceQueueFamilyProperties(PhysicalDevice(1))
	if len(properties) != 1 || properties[0].QueueCount != 4 {
		t.Fatalf("properties = %v, want one clamped result", properties)
	}
}

func TestSubgroupPropertyQueriesChainThroughProperties2(t *testing.T) {
	missing := &InstanceFuncs{}
	if _, ok := missing.GetPhysicalDeviceSubgroupProperties(PhysicalDevice(1)); ok {
		t.Fatal("subgroup query without vkGetPhysicalDeviceProperties2 reported success")
	}
	if _, ok := missing.GetPhysicalDeviceSubgroupSizeControlProperties(PhysicalDevice(1)); ok {
		t.Fatal("size control query without vkGetPhysicalDeviceProperties2 reported success")
	}

	functions := &InstanceFuncs{getPhysicalDeviceProperties2: func(device PhysicalDevice, properties *PhysicalDeviceProperties2) {
		if device != PhysicalDevice(1) {
			t.Fatalf("physical device = %d, want 1", device)
		}
		if properties.SType != StructureTypePhysicalDeviceProperties2 {
			t.Fatalf("properties sType = %d", properties.SType)
		}
		if properties.PNext == nil {
			t.Fatal("properties chain is empty")
		}
		switch header := (*PhysicalDeviceSubgroupProperties)(properties.PNext); header.SType {
		case StructureTypePhysicalDeviceSubgroupProperties:
			header.SubgroupSize = 32
			header.SupportedStages = ShaderStageComputeBit
			header.SupportedOperations = SubgroupFeatureBasicBit | SubgroupFeatureBallotBit
		case StructureTypePhysicalDeviceSubgroupSizeControlProperties:
			sizeControl := (*PhysicalDeviceSubgroupSizeControlProperties)(properties.PNext)
			sizeControl.MinSubgroupSize = 8
			sizeControl.MaxSubgroupSize = 64
		default:
			t.Fatalf("chained sType = %d", header.SType)
		}
	}}

	subgroup, ok := functions.GetPhysicalDeviceSubgroupProperties(PhysicalDevice(1))
	if !ok {
		t.Fatal("subgroup query failed")
	}
	if subgroup.SubgroupSize != 32 || subgroup.SupportedStages != ShaderStageComputeBit {
		t.Fatalf("subgroup properties = size %d stages %#x", subgroup.SubgroupSize, subgroup.SupportedStages)
	}
	if subgroup.SupportedOperations&SubgroupFeatureBallotBit == 0 {
		t.Fatalf("supported operations = %#x, want the ballot bit", subgroup.SupportedOperations)
	}
	sizeControl, ok := functions.GetPhysicalDeviceSubgroupSizeControlProperties(PhysicalDevice(1))
	if !ok {
		t.Fatal("size control query failed")
	}
	if sizeControl.MinSubgroupSize != 8 || sizeControl.MaxSubgroupSize != 64 {
		t.Fatalf("size control = min %d max %d", sizeControl.MinSubgroupSize, sizeControl.MaxSubgroupSize)
	}
}

func TestSubgroupSizeControlFeatureQueryChainsThroughFeatures2(t *testing.T) {
	if _, ok := (&InstanceFuncs{}).GetPhysicalDeviceSubgroupSizeControlFeatures(PhysicalDevice(1)); ok {
		t.Fatal("feature query without vkGetPhysicalDeviceFeatures2 reported success")
	}
	functions := &InstanceFuncs{getPhysicalDeviceFeatures2: func(_ PhysicalDevice, features *PhysicalDeviceFeatures2) {
		if features.SType != StructureTypePhysicalDeviceFeatures2 || features.PNext == nil {
			t.Fatalf("features2 = sType %d chained %v", features.SType, features.PNext != nil)
		}
		sizeControl := (*PhysicalDeviceSubgroupSizeControlFeatures)(features.PNext)
		if sizeControl.SType != StructureTypePhysicalDeviceSubgroupSizeControlFeatures {
			t.Fatalf("chained sType = %d", sizeControl.SType)
		}
		sizeControl.SubgroupSizeControl = 1
		sizeControl.ComputeFullSubgroups = 1
	}}
	features, ok := functions.GetPhysicalDeviceSubgroupSizeControlFeatures(PhysicalDevice(1))
	if !ok {
		t.Fatal("feature query failed")
	}
	if features.SubgroupSizeControl == 0 || features.ComputeFullSubgroups == 0 {
		t.Fatalf("features = size control %d full subgroups %d",
			features.SubgroupSizeControl, features.ComputeFullSubgroups)
	}
}

func TestPipelineShaderStageFullSubgroupsFlagValue(t *testing.T) {
	if got, want := PipelineShaderStageCreateRequireFullSubgroupsBit,
		PipelineShaderStageCreateFlags(0x00000002); got != want {
		t.Fatalf("PipelineShaderStageCreateRequireFullSubgroupsBit = %#x, want %#x", uint32(got), uint32(want))
	}
}

func TestInstanceVersionFallsBackToVulkan10(t *testing.T) {
	var missing *GlobalFuncs
	if got, want := missing.InstanceVersion(), MakeAPIVersion(1, 0, 0); got != want {
		t.Fatalf("nil table version = %#x, want %#x", got, want)
	}
	failing := &GlobalFuncs{enumerateInstanceVersion: func(version *uint32) Result {
		*version = MakeAPIVersion(1, 3, 0)
		return ErrorOutOfHostMemory
	}}
	if got, want := failing.InstanceVersion(), MakeAPIVersion(1, 0, 0); got != want {
		t.Fatalf("failed query version = %#x, want %#x", got, want)
	}
	reporting := &GlobalFuncs{enumerateInstanceVersion: func(version *uint32) Result {
		*version = MakeAPIVersion(1, 3, 277)
		return Success
	}}
	version := reporting.InstanceVersion()
	if APIVersionMajor(version) != 1 || APIVersionMinor(version) != 3 {
		t.Fatalf("reported version = %d.%d, want 1.3", APIVersionMajor(version), APIVersionMinor(version))
	}
}

func TestLoadInstanceFuncsFailureOwnershipMatrix(t *testing.T) {
	for failureIndex := 0; ; failureIndex++ {
		lookupIndex := 0
		destroyed := false
		loader := &Loader{getProc: func(Instance, *byte) uintptr {
			current := lookupIndex
			lookupIndex++
			if current == failureIndex {
				return 0
			}
			return 1
		}}

		functions, err := loadInstanceFuncs(loader, Instance(1), func(target any, _ uintptr) {
			if destroy, ok := target.(*func(Instance, uintptr)); ok {
				*destroy = func(Instance, uintptr) { destroyed = true }
			}
		})
		if functions != nil {
			functions.DestroyInstance(Instance(1))
			if !destroyed {
				t.Fatalf("failure at resolution index %d returned an unusable cleanup table", failureIndex)
			}
		}
		if err == nil {
			if functions == nil {
				t.Fatal("successful load returned nil functions")
			}
			if lookupIndex != failureIndex+optionalInstanceFunctions {
				t.Fatalf("resolved %d functions after %d failure cases", lookupIndex, failureIndex)
			}
			break
		}
		if failureIndex == 0 && functions != nil {
			t.Fatal("missing vkDestroyInstance returned a cleanup table")
		}
		if failureIndex > 0 && functions == nil {
			t.Fatalf("failure at resolution index %d returned no cleanup table", failureIndex)
		}
	}
}
