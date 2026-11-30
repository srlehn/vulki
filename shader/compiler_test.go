package shader

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"slices"
	"sync"
	"testing"
)

const testWGSL = `
@compute @workgroup_size(1)
fn main() {}
`

func TestCompileDefaultsToSPIRV13(t *testing.T) {
	module, err := Compile(testWGSL)
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	if got, want := spirvVersionWord(t, module), uint32(0x00010300); got != want {
		t.Fatalf("SPIR-V version word = %#08x, want %#08x", got, want)
	}
}

func TestCompileOptions(t *testing.T) {
	module, err := Compile(testWGSL, WithSPIRVVersion(SPIRV1_0), WithDebugInfo)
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

// subgroupWGSL uses the subgroup features consumer kernels rely on: the size
// and invocation builtins, a ballot, an arithmetic reduction, and a barrier.
const subgroupWGSL = `
enable subgroups;

@group(0) @binding(0) var<storage, read_write> values: array<u32>;

@compute @workgroup_size(64)
fn main(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(subgroup_size) size: u32,
    @builtin(subgroup_invocation_id) lane: u32,
) {
    let ballot = subgroupBallot(values[id.x] != 0u);
    subgroupBarrier();
    values[id.x] = subgroupAdd(values[id.x]) + ballot.x + size + lane;
}
`

const float64WGSL = `
@group(0) @binding(0) var<storage, read_write> values: array<f64>;

@compute @workgroup_size(1)
fn main() {
    values[0] = values[0] * 2.0lf;
}
`

const int16WGSL = `
enable wgpu_int16;

@group(0) @binding(0) var<storage, read_write> values: array<i16>;

@compute @workgroup_size(1)
fn main() {
    values[0] = values[0] + i16(1);
}
`

// Compile admits subgroup operations and rejects every optional feature that
// needs a Vulkan device feature vulki does not enable, such as 64-bit floats
// or 16-bit storage, instead of producing a module no pipeline can use.
func TestCompileKeepsItsValidationPolicy(t *testing.T) {
	t.Cleanup(resetModuleCache)
	resetModuleCache()
	if _, err := Compile(subgroupWGSL); err != nil {
		t.Fatalf("Compile of subgroup operations: %v", err)
	}
	for name, source := range map[string]string{"f64 storage": float64WGSL, "i16 storage": int16WGSL} {
		_, err := Compile(source)
		var compileErr *CompileError
		if !errors.As(err, &compileErr) || compileErr.Stage != CompileStageCompiler {
			t.Fatalf("Compile of %s error = %v, want a compiler rejection", name, err)
		}
	}
}

func TestCompileRejectsInvalidOption(t *testing.T) {
	_, err := Compile(testWGSL, WithSPIRVVersion(SPIRVVersion(99)))
	var compileErr *CompileError
	if !errors.As(err, &compileErr) {
		t.Fatalf("Compile error = %v, want *CompileError", err)
	}
	if compileErr.Stage != CompileStageOptions {
		t.Fatalf("Compile stage = %q, want %q", compileErr.Stage, CompileStageOptions)
	}
}

func TestCompileRejectsNilOption(t *testing.T) {
	_, err := Compile(testWGSL, nil)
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
	first, err := Compile(testWGSL)
	if err != nil {
		t.Fatalf("first Compile: %v", err)
	}
	pristine := slices.Clone(first)
	first[0]++
	second, err := Compile(testWGSL)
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
	defaultModule, err := Compile(testWGSL)
	if err != nil {
		t.Fatalf("Compile with defaults: %v", err)
	}
	oldModule, err := Compile(testWGSL, WithSPIRVVersion(SPIRV1_0))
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
	reference, err := Compile(testWGSL)
	if err != nil {
		t.Fatalf("reference Compile: %v", err)
	}
	failures := make(chan error, 8)
	var group sync.WaitGroup
	for index := 0; index < cap(failures); index++ {
		group.Add(1)
		go func() {
			defer group.Done()
			module, err := Compile(testWGSL)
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

const overrideWorkgroupWGSL = `
override S: u32 = 8u;

@group(0) @binding(0) var<storage, read_write> values: array<u32>;

@compute @workgroup_size(S)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    values[id.x] = S;
}
`

// An override compiles with its declared default, here as the workgroup size,
// because vulki supplies no pipeline value for it.
func TestCompileAppliesOverrideDefaults(t *testing.T) {
	t.Cleanup(resetModuleCache)
	resetModuleCache()
	module, err := Compile(overrideWorkgroupWGSL)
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

// spirvLocalSize returns the operands of the module's LocalSize execution
// mode, walking the instruction stream after the five-word header.
func spirvLocalSize(t *testing.T, module []byte) ([3]uint32, bool) {
	t.Helper()
	const (
		opExecutionMode = 16
		localSizeMode   = 17
	)
	word := func(index int) uint32 { return binary.LittleEndian.Uint32(module[4*index:]) }
	for index := 5; 4*index+4 <= len(module); {
		instruction := word(index)
		count, opcode := int(instruction>>16), instruction&0xffff
		if count == 0 || 4*(index+count) > len(module) {
			t.Fatalf("malformed SPIR-V instruction at word %d", index)
		}
		if opcode == opExecutionMode && count >= 6 && word(index+2) == localSizeMode {
			return [3]uint32{word(index + 3), word(index + 4), word(index + 5)}, true
		}
		index += count
	}
	return [3]uint32{}, false
}
