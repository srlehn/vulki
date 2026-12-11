package shader

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os/exec"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/gogpu/naga"
	"github.com/gogpu/naga/ir"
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

// spirvConstantArrayLengths returns the lengths of the module's array types
// whose length is an integer constant.
func spirvConstantArrayLengths(t *testing.T, module []byte) []uint32 {
	t.Helper()
	const (
		opTypeArray = 28
		opConstant  = 43
	)
	instructions := spirvInstructions(t, module)
	constants := map[uint32]uint32{}
	for _, instruction := range instructions {
		if instruction[0]&0xffff == opConstant && len(instruction) == 4 {
			constants[instruction[2]] = instruction[3]
		}
	}
	var lengths []uint32
	for _, instruction := range instructions {
		if instruction[0]&0xffff == opTypeArray && len(instruction) == 4 {
			if length, ok := constants[instruction[3]]; ok {
				lengths = append(lengths, length)
			}
		}
	}
	return lengths
}

// spirvHasConstant reports whether the module declares a 32-bit OpConstant
// with value.
func spirvHasConstant(t *testing.T, module []byte, value uint32) bool {
	t.Helper()
	const opConstant = 43
	for _, instruction := range spirvInstructions(t, module) {
		if instruction[0]&0xffff == opConstant && len(instruction) == 4 && instruction[3] == value {
			return true
		}
	}
	return false
}

func TestCompileWithOverridesSetsWorkgroupSize(t *testing.T) {
	t.Cleanup(resetModuleCache)
	resetModuleCache()
	module, err := Compile(testshaders.OverrideWorkgroup, WithOverrides(map[string]float64{"S": 16}))
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	if size, ok := spirvLocalSize(t, module); !ok || size != [3]uint32{16, 1, 1} {
		t.Fatalf("LocalSize = %v, %v, want [16 1 1]", size, ok)
	}
	defaults, err := Compile(testshaders.OverrideWorkgroup)
	if err != nil {
		t.Fatalf("Compile with defaults: %v", err)
	}
	if size, ok := spirvLocalSize(t, defaults); !ok || size != [3]uint32{8, 1, 1} {
		t.Fatalf("default LocalSize = %v, %v, want [8 1 1]", size, ok)
	}
}

// One source compiled with two value sets gives two modules, and the cache
// returns each again without adding an entry.
func TestCompileWithOverridesCachesPerValueSet(t *testing.T) {
	t.Cleanup(resetModuleCache)
	resetModuleCache()
	sixteen, err := Compile(testshaders.OverrideWorkgroup, WithOverrides(map[string]float64{"S": 16}))
	if err != nil {
		t.Fatalf("Compile S=16: %v", err)
	}
	thirtyTwo, err := Compile(testshaders.OverrideWorkgroup, WithOverrides(map[string]float64{"S": 32}))
	if err != nil {
		t.Fatalf("Compile S=32: %v", err)
	}
	if bytes.Equal(sixteen, thirtyTwo) {
		t.Fatal("two values compiled to the same module")
	}
	if got := cachedModuleCount(); got != 2 {
		t.Fatalf("cached modules = %d, want 2", got)
	}
	for value, want := range map[float64][]byte{16: sixteen, 32: thirtyTwo} {
		again, err := Compile(testshaders.OverrideWorkgroup, WithOverrides(map[string]float64{"S": value}))
		if err != nil {
			t.Fatalf("Compile S=%v again: %v", value, err)
		}
		if !bytes.Equal(again, want) {
			t.Fatalf("S=%v compiled again to different bytes", value)
		}
	}
	if got := cachedModuleCount(); got != 2 {
		t.Fatalf("cached modules after recompiling = %d, want 2", got)
	}
}

func TestWithOverridesCopiesValues(t *testing.T) {
	t.Cleanup(resetModuleCache)
	resetModuleCache()
	values := map[string]float64{"S": 16}
	option := WithOverrides(values)
	values["S"] = 32
	module, err := Compile(testshaders.OverrideWorkgroup, option)
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	if size, ok := spirvLocalSize(t, module); !ok || size != [3]uint32{16, 1, 1} {
		t.Fatalf("LocalSize = %v, %v, want the value at option creation [16 1 1]", size, ok)
	}
}

// Two equal maps built in different insertion orders compile once. With one
// key any encoding is canonical, so eight keys make Go's randomized map
// iteration order differ between the two.
func TestCompileWithOverridesEncodingIsCanonical(t *testing.T) {
	t.Cleanup(resetModuleCache)
	resetModuleCache()
	keys := []string{"a", "b", "c", "d", "e", "f", "g", "7"}
	forward := map[string]float64{}
	for index, key := range keys {
		forward[key] = float64(10 + index)
	}
	backward := map[string]float64{}
	for index := len(keys) - 1; index >= 0; index-- {
		backward[keys[index]] = float64(10 + index)
	}
	if encodeOverrides(forward) != encodeOverrides(backward) {
		t.Fatal("equal maps encode differently")
	}
	first, err := Compile(testshaders.OverrideSet, WithOverrides(forward))
	if err != nil {
		t.Fatalf("Compile forward: %v", err)
	}
	second, err := Compile(testshaders.OverrideSet, WithOverrides(backward))
	if err != nil {
		t.Fatalf("Compile backward: %v", err)
	}
	if !bytes.Equal(first, second) {
		t.Fatal("equal maps compiled to different bytes")
	}
	if got := cachedModuleCount(); got != 1 {
		t.Fatalf("cached modules = %d, want 1", got)
	}
}

// The cache is looked up before the compiler sees the keys, so no key that
// contains separator-like characters may reach another set's cached module.
func TestCompileWithOverridesKeysCannotAlias(t *testing.T) {
	t.Cleanup(resetModuleCache)
	resetModuleCache()
	if _, err := Compile(testshaders.OverrideSet, WithOverrides(map[string]float64{"a": 1, "b": 2})); err != nil {
		t.Fatalf("Compile a=1 b=2: %v", err)
	}
	_, err := Compile(testshaders.OverrideSet, WithOverrides(map[string]float64{"a=1;b": 2}))
	var compileErr *CompileError
	if !errors.As(err, &compileErr) || !errors.Is(err, ErrOverrideNotFound) || compileErr.Key != "a=1;b" {
		t.Fatalf("aliasing key error = %v, want ErrOverrideNotFound for key \"a=1;b\"", err)
	}
	for _, sets := range [][2]map[string]float64{
		{{"a": 1, "b": 2}, {"a=1;b": 2}},
		{{"ab": 1}, {"a": 1, "b": 1}},
		{{"": 0}, nil},
		{{"a": 0}, {"a": math.Copysign(0, -1)}},
	} {
		if encodeOverrides(sets[0]) == encodeOverrides(sets[1]) {
			t.Fatalf("%v and %v encode alike", sets[0], sets[1])
		}
	}
}

// An override without a default sizes a workgroup array; the array type gets
// the supplied length.
func TestCompileWithOverridesSizesWorkgroupArray(t *testing.T) {
	t.Cleanup(resetModuleCache)
	resetModuleCache()
	for _, length := range []uint32{37, 64} {
		module, err := Compile(testshaders.OverrideArray, WithOverrides(map[string]float64{"N": float64(length)}))
		if err != nil {
			t.Fatalf("Compile N=%d: %v", length, err)
		}
		if lengths := spirvConstantArrayLengths(t, module); !slices.Contains(lengths, length) {
			t.Fatalf("N=%d: array lengths = %v, want one of %d", length, lengths, length)
		}
	}
}

func TestCompileWithOverridesSetsIDOverride(t *testing.T) {
	t.Cleanup(resetModuleCache)
	resetModuleCache()
	defaults, err := Compile(testshaders.OverrideSet)
	if err != nil {
		t.Fatalf("Compile with defaults: %v", err)
	}
	if spirvHasConstant(t, defaults, 80) {
		t.Fatal("default module already holds the constant 80")
	}
	module, err := Compile(testshaders.OverrideSet, WithOverrides(map[string]float64{"7": 80}))
	if err != nil {
		t.Fatalf("Compile with key \"7\": %v", err)
	}
	if !spirvHasConstant(t, module, 80) {
		t.Fatal("key \"7\" did not set the @id(7) override to 80")
	}
	_, err = Compile(testshaders.OverrideSet, WithOverrides(map[string]float64{"h": 80}))
	var compileErr *CompileError
	if !errors.As(err, &compileErr) || !errors.Is(err, ErrOverrideNotFound) || compileErr.Key != "h" {
		t.Fatalf("name of an @id override error = %v, want ErrOverrideNotFound for key \"h\"", err)
	}
}

func TestCompileWithOverridesReportsErrors(t *testing.T) {
	t.Cleanup(resetModuleCache)
	tests := []struct {
		name    string
		options []Option
		key     string
		want    error
	}{
		{name: "no overrides", key: "N", want: ErrOverrideMissingValue},
		{name: "empty overrides", options: []Option{WithOverrides(map[string]float64{})}, key: "N", want: ErrOverrideMissingValue},
		{name: "other key only", options: []Option{WithOverrides(map[string]float64{"BIAS": 1})}, key: "N", want: ErrOverrideMissingValue},
		{name: "unknown key", options: []Option{WithOverrides(map[string]float64{"N": 37, "M": 1})}, key: "M", want: ErrOverrideNotFound},
		{name: "negative", options: []Option{WithOverrides(map[string]float64{"N": -1})}, key: "N", want: ErrOverrideValueOutOfRange},
		{name: "above u32", options: []Option{WithOverrides(map[string]float64{"N": 4294967296})}, key: "N", want: ErrOverrideValueOutOfRange},
		{name: "NaN", options: []Option{WithOverrides(map[string]float64{"N": math.NaN()})}, key: "N", want: ErrOverrideValueNotFinite},
		{name: "infinity", options: []Option{WithOverrides(map[string]float64{"N": math.Inf(1)})}, key: "N", want: ErrOverrideValueNotFinite},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			resetModuleCache()
			_, err := Compile(testshaders.OverrideArray, test.options...)
			var compileErr *CompileError
			if !errors.As(err, &compileErr) {
				t.Fatalf("Compile error = %v, want *CompileError", err)
			}
			if compileErr.Stage != CompileStageOverrides || compileErr.Key != test.key || !errors.Is(err, test.want) {
				t.Fatalf("Compile error = stage %q key %q err %v, want stage %q key %q err %v",
					compileErr.Stage, compileErr.Key, compileErr.Err, CompileStageOverrides, test.key, test.want)
			}
			if !strings.Contains(err.Error(), fmt.Sprintf("%q", test.key)) {
				t.Fatalf("message %q does not name the key %q", err, test.key)
			}
			if got := cachedModuleCount(); got != 0 {
				t.Fatalf("failed compilation cached %d modules", got)
			}
		})
	}

	// A failure that concerns no single key belongs to the overrides stage
	// too, without a key or an error to match, whether the value comes from
	// WithOverrides or from the declaration's default.
	for name, compile := range map[string]func() ([]byte, error){
		"supplied": func() ([]byte, error) {
			return Compile(testshaders.OverrideWorkgroup, WithOverrides(map[string]float64{"S": 0}))
		},
		"default": func() ([]byte, error) { return Compile(testshaders.OverrideZeroWorkgroup) },
	} {
		_, err := compile()
		var compileErr *CompileError
		if !errors.As(err, &compileErr) || compileErr.Stage != CompileStageOverrides ||
			compileErr.Key != "" || compileErr.Err != nil || !strings.Contains(compileErr.Message, "workgroup_size") {
			t.Fatalf("%s zero workgroup size error = %#v, want a keyless overrides failure", name, compileErr)
		}
	}
}

// A fractional value for an integer override is truncated toward zero
// before the range check, as WebGPU converts pipeline constants.
func TestCompileWithOverridesTruncatesFractionalIntegers(t *testing.T) {
	t.Cleanup(resetModuleCache)
	resetModuleCache()
	compile := func(value float64) []byte {
		t.Helper()
		module, err := Compile(testshaders.OverrideWorkgroup, WithOverrides(map[string]float64{"S": value}))
		if err != nil {
			t.Fatalf("Compile S=%v: %v", value, err)
		}
		return module
	}
	if !bytes.Equal(compile(16.75), compile(16)) {
		t.Fatal("S=16.75 differs from S=16")
	}
	_, err := Compile(testshaders.OverrideArray, WithOverrides(map[string]float64{"N": 37, "BIAS": -0.5}))
	if err != nil {
		t.Fatalf("BIAS=-0.5: %v", err)
	}
	_, err = Compile(testshaders.OverrideArray, WithOverrides(map[string]float64{"N": 37, "BIAS": -1.5}))
	if !errors.Is(err, ErrOverrideValueOutOfRange) {
		t.Fatalf("BIAS=-1.5 error = %v, want ErrOverrideValueOutOfRange", err)
	}
}

// The overrides path repeats naga.CompileWithOptions with override values
// added. Without values both must produce the same bytes and compiler
// messages for every test shader and for a syntax error, so the paths cannot
// drift apart. The stage may differ: a failure while substituting defaults
// is an overrides-stage error on this path.
func TestCompileWithOverridesMatchesDefaultPath(t *testing.T) {
	entries, err := testshaders.Files.ReadDir(".")
	if err != nil {
		t.Fatalf("read test shaders: %v", err)
	}
	sources := map[string]string{"syntax error": "not wgsl"}
	for _, entry := range entries {
		source, err := testshaders.Files.ReadFile(entry.Name())
		if err != nil {
			t.Fatalf("read %s: %v", entry.Name(), err)
		}
		sources[entry.Name()] = string(source)
	}
	for _, config := range []compileConfig{
		defaultCompileConfig(),
		{version: SPIRV1_0, debug: true},
		{version: SPIRV1_3, skipValidation: true},
	} {
		for name, source := range sources {
			options := config.nagaOptions()
			want, wantErr := naga.CompileWithOptions(source, options)
			got, gotErr := compileWithOverrides(source, options, nil)
			switch {
			case wantErr == nil && gotErr == nil:
				if !bytes.Equal(got, want) {
					t.Fatalf("%s with %+v: overrides path bytes differ", name, config)
				}
			case wantErr != nil && gotErr != nil:
				var compileErr *CompileError
				if !errors.As(gotErr, &compileErr) {
					t.Fatalf("%s with %+v: overrides path error %v, want *CompileError", name, config, gotErr)
				}
				if got, want := compileErr.Message, compilerError(wantErr).Message; got != want {
					t.Fatalf("%s with %+v: overrides path message %q, want %q", name, config, got, want)
				}
			default:
				t.Fatalf("%s with %+v: default path error %v, overrides path error %v", name, config, wantErr, gotErr)
			}
		}
	}
}

func TestCompileWithOverridesPassesSPIRVValidation(t *testing.T) {
	validator, err := exec.LookPath("spirv-val")
	if err != nil {
		t.Skip("spirv-val is not installed")
	}
	t.Cleanup(resetModuleCache)
	resetModuleCache()
	cases := []struct {
		name      string
		source    string
		overrides map[string]float64
	}{
		{name: "workgroup array", source: testshaders.OverrideArray, overrides: map[string]float64{"N": 37, "BIAS": 2}},
		{name: "workgroup size", source: testshaders.OverrideWorkgroup, overrides: map[string]float64{"S": 16}},
		{name: "every override and an id", source: testshaders.OverrideSet,
			overrides: map[string]float64{"a": 11, "b": 12, "c": 13, "d": 14, "e": 15, "f": 16, "g": 17, "7": 18}},
	}
	for _, test := range cases {
		module, err := Compile(test.source, WithOverrides(test.overrides))
		if err != nil {
			t.Fatalf("%s: Compile: %v", test.name, err)
		}
		command := exec.Command(validator, "--target-env", "vulkan1.1", "-")
		command.Stdin = bytes.NewReader(module)
		if output, err := command.CombinedOutput(); err != nil {
			t.Fatalf("%s: spirv-val: %v\n%s", test.name, err, output)
		}
	}
}

func TestCompileWithOverridesConcurrently(t *testing.T) {
	t.Cleanup(resetModuleCache)
	resetModuleCache()
	const workers = 16
	modules := make([][]byte, workers)
	failures := make([]error, workers)
	var group sync.WaitGroup
	for index := range workers {
		group.Add(1)
		go func() {
			defer group.Done()
			size := float64(index%8 + 1)
			modules[index], failures[index] = Compile(testshaders.OverrideWorkgroup,
				WithOverrides(map[string]float64{"S": size}))
		}()
	}
	group.Wait()
	for index := range workers {
		if failures[index] != nil {
			t.Fatalf("worker %d: %v", index, failures[index])
		}
		want := uint32(index%8 + 1)
		if size, ok := spirvLocalSize(t, modules[index]); !ok || size != [3]uint32{want, 1, 1} {
			t.Fatalf("worker %d: LocalSize = %v, %v, want [%d 1 1]", index, size, ok, want)
		}
	}
}

func TestCompileValidatesUsedAndUnusedOverrideValues(t *testing.T) {
	for _, test := range []struct {
		key   string
		value float64
		want  error
	}{
		{"ENABLED", math.NaN(), ErrOverrideValueNotFinite},
		{"ENABLED", math.Inf(1), ErrOverrideValueNotFinite},
		{"42", math.NaN(), ErrOverrideValueNotFinite},
		{"42", -1, ErrOverrideValueOutOfRange},
		{"42", -0.5, nil},
	} {
		_, err := Compile(testshaders.OverrideValidation, WithOverrides(map[string]float64{test.key: test.value}))
		if test.want == nil {
			if err != nil {
				t.Fatalf("%s=%v: %v", test.key, test.value, err)
			}
			continue
		}
		var compileErr *CompileError
		if !errors.Is(err, test.want) || !errors.As(err, &compileErr) ||
			compileErr.Stage != CompileStageOverrides || compileErr.Key != test.key {
			t.Fatalf("%s=%v: %v, want %v for the supplied key", test.key, test.value, err, test.want)
		}
	}

	compileBool := func(value float64) []byte {
		t.Helper()
		module, err := Compile(testshaders.OverrideValidation, WithOverrides(map[string]float64{"ENABLED": value}))
		if err != nil {
			t.Fatal(err)
		}
		return module
	}
	if !bytes.Equal(compileBool(-2), compileBool(1)) || bytes.Equal(compileBool(0), compileBool(1)) {
		t.Fatal("boolean override conversion did not distinguish zero from finite nonzero values")
	}
}

// The bounds are those of the compiler's own conversion: integers truncate
// before the range check, and floats overflow from halfway between the
// largest finite value and the next power of two.
func TestOverrideValueFitsConversionBounds(t *testing.T) {
	i32 := ir.ScalarType{Kind: ir.ScalarSint, Width: 4}
	u32 := ir.ScalarType{Kind: ir.ScalarUint, Width: 4}
	i16 := ir.ScalarType{Kind: ir.ScalarSint, Width: 2}
	u16 := ir.ScalarType{Kind: ir.ScalarUint, Width: 2}
	f16 := ir.ScalarType{Kind: ir.ScalarFloat, Width: 2}
	f32 := ir.ScalarType{Kind: ir.ScalarFloat, Width: 4}
	f64 := ir.ScalarType{Kind: ir.ScalarFloat, Width: 8}
	boolean := ir.ScalarType{Kind: ir.ScalarBool, Width: 1}
	for _, test := range []struct {
		scalar ir.ScalarType
		value  float64
		fits   bool
	}{
		{i32, math.MinInt32, true},
		{i32, math.MinInt32 - 0.5, true},
		{i32, math.MinInt32 - 1, false},
		{i32, math.MaxInt32 + 0.5, true},
		{i32, math.MaxInt32 + 1, false},
		{u32, -0.5, true},
		{u32, -1, false},
		{u32, math.MaxUint32 + 0.5, true},
		{u32, math.MaxUint32 + 1, false},
		{i16, math.MinInt16, true},
		{i16, math.MaxInt16 + 1, false},
		{u16, math.MaxUint16, true},
		{u16, math.MaxUint16 + 1, false},
		{f16, 65519, true},
		{f16, -65520, false},
		{f32, math.MaxFloat32, true},
		{f32, math.Nextafter(0x1.ffffffp127, 0), true},
		{f32, -0x1.ffffffp127, false},
		{f64, math.MaxFloat64, true},
		{boolean, -2, true},
		{ir.ScalarType{Kind: ir.ScalarSint, Width: 8}, 0, false},
	} {
		if got := overrideValueFits(test.value, test.scalar); got != test.fits {
			t.Errorf("overrideValueFits(%v, %+v) = %v, want %v", test.value, test.scalar, got, test.fits)
		}
	}
}
