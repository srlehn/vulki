package vk

import (
	"errors"
	"strings"
	"testing"
)

func TestMemoryPropertyHostCachedBitValue(t *testing.T) {
	if got, want := MemoryPropertyHostCachedBit, MemoryPropertyFlags(0x00000008); got != want {
		t.Fatalf("MemoryPropertyHostCachedBit = %#x, want %#x", uint32(got), uint32(want))
	}
}

func TestMemoryHeapDeviceLocalBitValue(t *testing.T) {
	if got, want := MemoryHeapDeviceLocalBit, uint32(0x00000001); got != want {
		t.Fatalf("MemoryHeapDeviceLocalBit = %#x, want %#x", got, want)
	}
}

func TestIndirectDispatchFlagValues(t *testing.T) {
	if got, want := BufferUsageIndirectBufferBit, BufferUsageFlags(0x00000100); got != want {
		t.Fatalf("BufferUsageIndirectBufferBit = %#x, want %#x", uint32(got), uint32(want))
	}
	if got, want := AccessIndirectCommandReadBit, AccessFlags(0x00000001); got != want {
		t.Fatalf("AccessIndirectCommandReadBit = %#x, want %#x", uint32(got), uint32(want))
	}
	if got, want := PipelineStageDrawIndirectBit, PipelineStageFlags(0x00000002); got != want {
		t.Fatalf("PipelineStageDrawIndirectBit = %#x, want %#x", uint32(got), uint32(want))
	}
}

func TestUniformBufferFlagValues(t *testing.T) {
	if got, want := BufferUsageUniformBufferBit, BufferUsageFlags(0x00000010); got != want {
		t.Fatalf("BufferUsageUniformBufferBit = %#x, want %#x", uint32(got), uint32(want))
	}
	if got, want := DescriptorTypeUniformBuffer, DescriptorType(6); got != want {
		t.Fatalf("DescriptorTypeUniformBuffer = %d, want %d", got, want)
	}
}

func TestCommandPoolResetFlagValue(t *testing.T) {
	if got, want := CommandPoolCreateResetCommandBufferBit, uint32(0x00000002); got != want {
		t.Fatalf("CommandPoolCreateResetCommandBufferBit = %#x, want %#x", got, want)
	}
}

func TestSubgroupStructureTypeValues(t *testing.T) {
	// A wrong sType is silently ignored by the driver, which then leaves the
	// chained structure zeroed, so pin the values from the Vulkan headers.
	tests := []struct {
		name string
		got  StructureType
		want StructureType
	}{
		{name: "PhysicalDeviceFeatures2", got: StructureTypePhysicalDeviceFeatures2, want: 1000059000},
		{name: "PhysicalDeviceProperties2", got: StructureTypePhysicalDeviceProperties2, want: 1000059001},
		{name: "PhysicalDeviceSubgroupProperties", got: StructureTypePhysicalDeviceSubgroupProperties, want: 1000094000},
		{
			name: "PhysicalDeviceSubgroupSizeControlProperties",
			got:  StructureTypePhysicalDeviceSubgroupSizeControlProperties, want: 1000225000,
		},
		{
			name: "PhysicalDeviceSubgroupSizeControlFeatures",
			got:  StructureTypePhysicalDeviceSubgroupSizeControlFeatures, want: 1000225002,
		},
	}
	for _, test := range tests {
		if test.got != test.want {
			t.Errorf("StructureType%s = %d, want %d", test.name, test.got, test.want)
		}
	}
}

func TestResultString(t *testing.T) {
	if got, want := ErrorDeviceLost.String(), "VK_ERROR_DEVICE_LOST"; got != want {
		t.Fatalf("ErrorDeviceLost.String() = %q, want %q", got, want)
	}
	if got, want := Result(-999).String(), "VkResult(-999)"; got != want {
		t.Fatalf("unknown Result.String() = %q, want %q", got, want)
	}
}

func TestStatusErrorDoesNotCallTimeoutFailure(t *testing.T) {
	err := resultError("vkWaitForFences", Timeout)
	if strings.Contains(err.Error(), "failed") {
		t.Fatalf("timeout error = %q, must not call a status a failure", err)
	}
	var vkErr *Error
	if !errors.As(err, &vkErr) || vkErr.Result != Timeout {
		t.Fatalf("timeout error = %v, want inspectable Timeout", err)
	}
}

func TestErrorPreservesResult(t *testing.T) {
	err := resultError("vkQueueSubmit", ErrorDeviceLost)
	var vkErr *Error
	if !errors.As(err, &vkErr) {
		t.Fatalf("error = %v, want *Error", err)
	}
	if vkErr.Op != "vkQueueSubmit" {
		t.Fatalf("operation = %q, want vkQueueSubmit", vkErr.Op)
	}
	if vkErr.Result != ErrorDeviceLost {
		t.Fatalf("result = %v, want %v", vkErr.Result, ErrorDeviceLost)
	}
}
