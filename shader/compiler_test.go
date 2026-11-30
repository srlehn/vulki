package shader

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"slices"
	"sync"
	"testing"

	"github.com/srlehn/vulki/internal/testshaders"
)

func TestCompileDefaultsToSPIRV13(t *testing.T) {
	module, err := Compile(testshaders.EmptyCompute)
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	if got, want := spirvVersionWord(t, module), uint32(0x00010300); got != want {
		t.Fatalf("SPIR-V version word = %#08x, want %#08x", got, want)
	}
}

func TestCompileOptions(t *testing.T) {
	module, err := Compile(testshaders.EmptyCompute, WithSPIRVVersion(SPIRV1_0), WithDebugInfo)
	if err != nil {
		t.Fatalf("Compile with options: %v", err)
	}
	if got, want := spirvVersionWord(t, module), uint32(0x00010000); got != want {
		t.Fatalf("SPIR-V version word = %#08x, want %#08x", got, want)
	}
}

func TestCompileBooleanOptions(t *testing.T) {
	config := defaultCompileConfig()
	if err := WithDebugInfo(&config); err != nil {
		t.Fatalf("WithDebugInfo: %v", err)
	}
	if err := WithoutValidation(&config); err != nil {
		t.Fatalf("WithoutValidation: %v", err)
	}
	if !config.debug {
		t.Fatal("WithDebugInfo did not enable debug information")
	}
	if !config.skipValidation {
		t.Fatal("WithoutValidation did not disable validation")
	}
}

// Compile admits subgroup operations and rejects every optional feature that
// needs a Vulkan device feature vulki does not enable, such as 64-bit floats
// or 16-bit storage, instead of producing a module no pipeline can use.
func TestCompileKeepsItsValidationPolicy(t *testing.T) {
	t.Cleanup(resetModuleCache)
	resetModuleCache()
	if _, err := Compile(testshaders.SubgroupOperations); err != nil {
		t.Fatalf("Compile of subgroup operations: %v", err)
	}
	for name, source := range map[string]string{"f64 storage": testshaders.Float64Storage, "i16 storage": testshaders.Int16Storage} {
		_, err := Compile(source)
		var compileErr *CompileError
		if !errors.As(err, &compileErr) || compileErr.Stage != CompileStageCompiler {
			t.Fatalf("Compile of %s error = %v, want a compiler rejection", name, err)
		}
	}
}

func TestCompileRejectsInvalidOption(t *testing.T) {
	_, err := Compile(testshaders.EmptyCompute, WithSPIRVVersion(SPIRVVersion(99)))
	var compileErr *CompileError
	if !errors.As(err, &compileErr) {
		t.Fatalf("Compile error = %v, want *CompileError", err)
	}
	if compileErr.Stage != CompileStageOptions {
		t.Fatalf("Compile stage = %q, want %q", compileErr.Stage, CompileStageOptions)
	}
}

func TestCompileRejectsNilOption(t *testing.T) {
	_, err := Compile(testshaders.EmptyCompute, nil)
	var compileErr *CompileError
	if !errors.As(err, &compileErr) {
		t.Fatalf("Compile error = %v, want *CompileError", err)
	}
	if compileErr.Stage != CompileStageOptions {
		t.Fatalf("Compile stage = %q, want %q", compileErr.Stage, CompileStageOptions)
	}
}

func TestCompileReturnsOwnedCompilerError(t *testing.T) {
	_, err := Compile("not wgsl")
	var compileErr *CompileError
	if !errors.As(err, &compileErr) {
		t.Fatalf("Compile error = %v, want *CompileError", err)
	}
	if compileErr.Stage != CompileStageCompiler {
		t.Fatalf("Compile stage = %q, want %q", compileErr.Stage, CompileStageCompiler)
	}
}

func TestCompileReturnsCachedModuleWithoutRecompiling(t *testing.T) {
	t.Cleanup(resetModuleCache)
	resetModuleCache()
	// The source is not valid WGSL, so a successful result proves the seeded
	// cache entry was returned without invoking the compiler.
	source := "cache probe: not wgsl"
	key := moduleCacheKey{source: source, config: defaultCompileConfig()}
	marker := []byte{1, 2, 3, 4}
	storeCachedModule(key, marker)

	module, err := Compile(source)
	if err != nil {
		t.Fatalf("Compile with seeded cache: %v", err)
	}
	if !bytes.Equal(module, marker) {
		t.Fatalf("cached module = %v, want %v", module, marker)
	}
	module[0] = 99
	again, err := Compile(source)
	if err != nil {
		t.Fatalf("Compile after mutating cached result: %v", err)
	}
	if !bytes.Equal(again, marker) {
		t.Fatalf("mutating a returned module changed the cache: %v", again)
	}
}

func TestCompileIsolatesCachedBytes(t *testing.T) {
	t.Cleanup(resetModuleCache)
	resetModuleCache()
	first, err := Compile(testshaders.EmptyCompute)
	if err != nil {
		t.Fatalf("first Compile: %v", err)
	}
	pristine := slices.Clone(first)
	first[0]++
	second, err := Compile(testshaders.EmptyCompute)
	if err != nil {
		t.Fatalf("second Compile: %v", err)
	}
	if !bytes.Equal(second, pristine) {
		t.Fatal("mutating the freshly compiled module changed the cache")
	}
}

func TestCompileCachesPerResolvedOptions(t *testing.T) {
	t.Cleanup(resetModuleCache)
	resetModuleCache()
	defaultModule, err := Compile(testshaders.EmptyCompute)
	if err != nil {
		t.Fatalf("Compile with defaults: %v", err)
	}
	oldModule, err := Compile(testshaders.EmptyCompute, WithSPIRVVersion(SPIRV1_0))
	if err != nil {
		t.Fatalf("Compile with SPIR-V 1.0: %v", err)
	}
	if got, want := spirvVersionWord(t, defaultModule), uint32(0x00010300); got != want {
		t.Fatalf("default version word = %#08x, want %#08x", got, want)
	}
	if got, want := spirvVersionWord(t, oldModule), uint32(0x00010000); got != want {
		t.Fatalf("SPIR-V 1.0 version word = %#08x, want %#08x", got, want)
	}
	if got := cachedModuleCount(); got != 2 {
		t.Fatalf("cached modules = %d, want 2", got)
	}
}

func TestModuleCacheStaysBounded(t *testing.T) {
	t.Cleanup(resetModuleCache)
	resetModuleCache()
	for index := 0; index < maxCachedModules+8; index++ {
		key := moduleCacheKey{
			source: fmt.Sprintf("synthetic source %d", index),
			config: defaultCompileConfig(),
		}
		storeCachedModule(key, []byte{byte(index)})
	}
	if got := cachedModuleCount(); got > maxCachedModules {
		t.Fatalf("cached modules = %d, want at most %d", got, maxCachedModules)
	}

	resetModuleCache()
	keys := make([]moduleCacheKey, maxCachedModules)
	for index := range keys {
		keys[index] = moduleCacheKey{
			source: fmt.Sprintf("bounded source %d", index),
			config: defaultCompileConfig(),
		}
		storeCachedModule(keys[index], []byte{1})
	}
	storeCachedModule(keys[0], []byte{2})
	if got := cachedModuleCount(); got != maxCachedModules {
		t.Fatalf("cached modules after key update = %d, want %d", got, maxCachedModules)
	}
	updated, ok := loadCachedModule(keys[0])
	if !ok || !bytes.Equal(updated, []byte{2}) {
		t.Fatalf("updated cache entry = %v, %t, want [2], true", updated, ok)
	}
}

func TestCompileConcurrentSharedSource(t *testing.T) {
	t.Cleanup(resetModuleCache)
	resetModuleCache()
	reference, err := Compile(testshaders.EmptyCompute)
	if err != nil {
		t.Fatalf("reference Compile: %v", err)
	}
	failures := make(chan error, 8)
	var group sync.WaitGroup
	for index := 0; index < cap(failures); index++ {
		group.Add(1)
		go func() {
			defer group.Done()
			module, err := Compile(testshaders.EmptyCompute)
			if err != nil {
				failures <- err
				return
			}
			if !bytes.Equal(module, reference) {
				failures <- fmt.Errorf("concurrent module differs from reference")
			}
		}()
	}
	group.Wait()
	close(failures)
	for err := range failures {
		t.Fatal(err)
	}
}

func resetModuleCache() {
	moduleCacheMu.Lock()
	moduleCache = nil
	moduleCacheMu.Unlock()
}

func cachedModuleCount() int {
	moduleCacheMu.Lock()
	defer moduleCacheMu.Unlock()
	return len(moduleCache)
}

func spirvVersionWord(t *testing.T, module []byte) uint32 {
	t.Helper()
	if len(module) < 8 {
		t.Fatalf("SPIR-V module has %d bytes, want at least 8", len(module))
	}
	return binary.LittleEndian.Uint32(module[4:8])
}

// An override compiles with its declared default, here as the workgroup size,
// because vulki supplies no pipeline value for it.
func TestCompileAppliesOverrideDefaults(t *testing.T) {
	t.Cleanup(resetModuleCache)
	resetModuleCache()
	module, err := Compile(testshaders.OverrideWorkgroup)
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	size, ok := spirvLocalSize(t, module)
	if !ok {
		t.Fatal("module declares no LocalSize execution mode")
	}
	if size != [3]uint32{8, 1, 1} {
		t.Fatalf("LocalSize = %v, want the override default [8 1 1]", size)
	}
}

// Compile keeps the compiler's Restrict policy, which bounds a runtime buffer
// index by its unsigned minimum with the last valid index.
func TestCompileRestrictsBufferIndices(t *testing.T) {
	t.Cleanup(resetModuleCache)
	resetModuleCache()
	module, err := Compile(testshaders.OutOfBoundsIndex)
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	const (
		opExtInst = 12
		glslUMin  = 38
	)
	for _, instruction := range spirvInstructions(t, module) {
		if instruction[0]&0xffff == opExtInst && len(instruction) >= 5 && instruction[4] == glslUMin {
			return
		}
	}
	t.Fatal("module has no UMin bounding the buffer index")
}

// Compile keeps the compiler's loop bounding: every loop gets a vec2<u32>
// counter whose all-zero test is the only OpAll in a source without all().
func TestCompileBoundsLoops(t *testing.T) {
	t.Cleanup(resetModuleCache)
	resetModuleCache()
	module, err := Compile(testshaders.SumLoop)
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	const opAll = 155
	for _, instruction := range spirvInstructions(t, module) {
		if instruction[0]&0xffff == opAll {
			return
		}
	}
	t.Fatal("module has no loop counter test")
}

// spirvInstructions splits a module after its five-word header into
// instructions, each starting with its word count and opcode word.
func spirvInstructions(t *testing.T, module []byte) [][]uint32 {
	t.Helper()
	if len(module) < 20 || len(module)%4 != 0 {
		t.Fatalf("SPIR-V module has %d bytes", len(module))
	}
	words := make([]uint32, len(module)/4)
	for index := range words {
		words[index] = binary.LittleEndian.Uint32(module[4*index:])
	}
	var instructions [][]uint32
	for index := 5; index < len(words); {
		count := int(words[index] >> 16)
		if count == 0 || index+count > len(words) {
			t.Fatalf("malformed SPIR-V instruction at word %d", index)
		}
		instructions = append(instructions, words[index:index+count])
		index += count
	}
	return instructions
}

// spirvLocalSize returns the operands of the module's LocalSize execution
// mode.
func spirvLocalSize(t *testing.T, module []byte) ([3]uint32, bool) {
	t.Helper()
	const (
		opExecutionMode = 16
		localSizeMode   = 17
	)
	for _, instruction := range spirvInstructions(t, module) {
		if instruction[0]&0xffff == opExecutionMode && len(instruction) >= 6 && instruction[2] == localSizeMode {
			return [3]uint32(instruction[3:6]), true
		}
	}
	return [3]uint32{}, false
}
