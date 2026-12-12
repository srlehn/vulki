package vulki

import (
	"encoding/binary"
	"testing"

	"github.com/srlehn/vulki/internal/testshaders"
	"github.com/srlehn/vulki/shader"
)

func TestSPIRVWorkgroupSize(t *testing.T) {
	tests := []struct {
		name       string
		wgsl       string
		entryPoint string
		want       [3]uint32
		wantFound  bool
	}{
		{name: "single entry point", wgsl: testshaders.DoubleKernel, entryPoint: "main", want: [3]uint32{64, 1, 1}, wantFound: true},
		// naga substitutes an override before code generation and emits the
		// resulting size as literal LocalSize operands, not as LocalSizeId.
		{name: "override default", wgsl: testshaders.OverrideWorkgroup, entryPoint: "main", want: [3]uint32{8, 1, 1}, wantFound: true},
		{name: "two dimensions", wgsl: testshaders.PinnedWorkgroups, entryPoint: "size16x8", want: [3]uint32{16, 8, 1}, wantFound: true},
		{name: "first of several", wgsl: testshaders.PinnedWorkgroups, entryPoint: "size64", want: [3]uint32{64, 1, 1}, wantFound: true},
		{name: "middle of several", wgsl: testshaders.PinnedWorkgroups, entryPoint: "size256", want: [3]uint32{256, 1, 1}, wantFound: true},
		{name: "last of several", wgsl: testshaders.PinnedWorkgroups, entryPoint: "size1024", want: [3]uint32{1024, 1, 1}, wantFound: true},
		{name: "missing entry point", wgsl: testshaders.PinnedWorkgroups, entryPoint: "size2048"},
		{name: "entry point name prefix", wgsl: testshaders.PinnedWorkgroups, entryPoint: "size"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			module, err := shader.Compile(test.wgsl)
			if err != nil {
				t.Fatalf("Compile: %v", err)
			}
			got, found := spirvWorkgroupSize(module, test.entryPoint)
			if found != test.wantFound || got != test.want {
				t.Fatalf("spirvWorkgroupSize(%q) = %v, %v, want %v, %v",
					test.entryPoint, got, found, test.want, test.wantFound)
			}
		})
	}
}

// Every compute shader vulki's tests compile states its workgroup size as
// LocalSize operands, so the pinned workgroup check never skips them.
func TestSPIRVWorkgroupSizeCoversTestShaders(t *testing.T) {
	sources := map[string]string{
		"DoubleKernel":             testshaders.DoubleKernel,
		"DoubleU32":                testshaders.DoubleU32,
		"EmptyCompute":             testshaders.EmptyCompute,
		"FullSubgroupLane":         testshaders.FullSubgroupLane,
		"InPlaceDouble":            testshaders.InPlaceDouble,
		"IndirectArgumentPair":     testshaders.IndirectArgumentPair,
		"IndirectArguments":        testshaders.IndirectArguments,
		"IndirectArgumentSequence": testshaders.IndirectArgumentSequence,
		"IndirectDouble":           testshaders.IndirectDouble,
		"OutOfBoundsIndex":         testshaders.OutOfBoundsIndex,
		"OverrideWorkgroup":        testshaders.OverrideWorkgroup,
		"OversizedWorkgroup":       testshaders.OversizedWorkgroup,
		"SubgroupOperations":       testshaders.SubgroupOperations,
		"SubgroupSizeReport":       testshaders.SubgroupSizeReport,
		"SumLoop":                  testshaders.SumLoop,
		"UniformParameter":         testshaders.UniformParameter,
	}
	for name, source := range sources {
		module, err := shader.Compile(source)
		if err != nil {
			t.Fatalf("%s: Compile: %v", name, err)
		}
		size, found := spirvWorkgroupSize(module, "main")
		if !found || size[0] == 0 || size[1] == 0 || size[2] == 0 {
			t.Fatalf("%s: workgroup size = %v, %v, want a found nonzero size", name, size, found)
		}
	}
}

func TestSPIRVWorkgroupSizeRejectsUnreadableModules(t *testing.T) {
	const (
		opExecutionModeID        = 331
		executionModeLocalSizeID = 38
	)
	instruction := func(opcode uint32, operands ...uint32) []uint32 {
		return append([]uint32{uint32(len(operands)+1)<<16 | opcode}, operands...)
	}
	encode := func(words ...[]uint32) []byte {
		var module []byte
		for _, group := range words {
			for _, word := range group {
				module = binary.LittleEndian.AppendUint32(module, word)
			}
		}
		return module
	}
	header := []uint32{spirvMagic, 0x00010300, 0, 16, 0}
	// "main" with its terminator in the following word.
	name := []uint32{0x6e69616d, 0}
	entry := instruction(spirvOpEntryPoint, append([]uint32{spirvExecutionModelGLCompute, 7}, name...)...)
	localSize := instruction(spirvOpExecutionMode, 7, spirvExecutionModeLocalSize, 32, 2, 1)

	valid := encode(header, entry, localSize)
	if got, found := spirvWorkgroupSize(valid, "main"); !found || got != [3]uint32{32, 2, 1} {
		t.Fatalf("hand-built module = %v, %v, want [32 2 1], true", got, found)
	}
	// A mode listed before its entry point still belongs to it.
	if got, found := spirvWorkgroupSize(encode(header, localSize, entry), "main"); !found || got != [3]uint32{32, 2, 1} {
		t.Fatalf("mode before entry point = %v, %v, want [32 2 1], true", got, found)
	}

	vertex := instruction(spirvOpEntryPoint, append([]uint32{0, 7}, name...)...)
	unterminated := instruction(spirvOpEntryPoint, spirvExecutionModelGLCompute, 7, 0x6e69616d)
	badMagic := append([]uint32{0x03022307}, header[1:]...)
	unreadable := map[string][]byte{
		"empty":                nil,
		"header only":          encode(header),
		"partial word":         append(encode(header, entry, localSize), 0),
		"wrong magic":          encode(badMagic, entry, localSize),
		"zero word count":      encode(header, []uint32{spirvOpEntryPoint}, entry, localSize),
		"overlong count":       encode(header, entry, []uint32{9<<16 | spirvOpExecutionMode, 7, spirvExecutionModeLocalSize}),
		"LocalSizeId only":     encode(header, entry, instruction(opExecutionModeID, 7, executionModeLocalSizeID, 1, 2, 3)),
		"vertex entry point":   encode(header, vertex, localSize),
		"no execution mode":    encode(header, entry),
		"mode for another id":  encode(header, entry, instruction(spirvOpExecutionMode, 8, spirvExecutionModeLocalSize, 32, 2, 1)),
		"after first function": encode(header, entry, instruction(spirvOpFunction, 1, 7, 0, 2), localSize),
	}
	for name, module := range unreadable {
		if got, found := spirvWorkgroupSize(module, "main"); found {
			t.Fatalf("%s: workgroup size = %v, want not found", name, got)
		}
	}
	// Without a terminator the name runs to the end of the instruction.
	if got, found := spirvWorkgroupSize(encode(header, unterminated, localSize), "main"); !found || got != [3]uint32{32, 2, 1} {
		t.Fatalf("unterminated name = %v, %v, want [32 2 1], true", got, found)
	}
}
