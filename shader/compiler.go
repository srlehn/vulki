package shader

import (
	"encoding/binary"
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"
	"strconv"
	"sync"

	"github.com/gogpu/naga"
	"github.com/gogpu/naga/ir"
	"github.com/gogpu/naga/spirv"
	"github.com/gogpu/naga/valid"
	"github.com/gogpu/naga/wgsl"
)

// maxCachedModules bounds the process-wide compilation cache so dynamically
// generated shader sources cannot grow it without limit.
const maxCachedModules = 64

type moduleCacheKey struct {
	source string
	config compileConfig
}

var (
	moduleCacheMu sync.Mutex
	moduleCache   map[moduleCacheKey][]byte
)

func loadCachedModule(key moduleCacheKey) ([]byte, bool) {
	moduleCacheMu.Lock()
	defer moduleCacheMu.Unlock()
	module, ok := moduleCache[key]
	if !ok {
		return nil, false
	}
	return slices.Clone(module), true
}

func storeCachedModule(key moduleCacheKey, module []byte) {
	moduleCacheMu.Lock()
	defer moduleCacheMu.Unlock()
	if moduleCache == nil {
		moduleCache = make(map[moduleCacheKey][]byte)
	}
	if _, exists := moduleCache[key]; !exists && len(moduleCache) >= maxCachedModules {
		for evicted := range moduleCache {
			delete(moduleCache, evicted)
			break
		}
	}
	moduleCache[key] = slices.Clone(module)
}

// SPIRVVersion identifies a supported SPIR-V output version.
type SPIRVVersion uint8

const (
	// SPIRV1_0 targets SPIR-V 1.0.
	SPIRV1_0 SPIRVVersion = iota
	// SPIRV1_3 targets SPIR-V 1.3 and is the default.
	SPIRV1_3
)

// CompileStage identifies the stage that rejected shader compilation.
type CompileStage string

const (
	// CompileStageOptions validates Compile options before invoking the compiler.
	CompileStageOptions CompileStage = "options"
	// CompileStageCompiler parses, validates, and generates the shader module.
	CompileStageCompiler CompileStage = "compiler"
	// CompileStageOverrides substitutes the values of WGSL override
	// declarations, from WithOverrides or their defaults.
	CompileStageOverrides CompileStage = "overrides"
)

// Errors of CompileStageOverrides, matched with errors.Is. A CompileError
// carrying one of them names the override key in its Key field and its
// message.
var (
	// ErrOverrideNotFound reports a WithOverrides key that names no override
	// of the shader.
	ErrOverrideNotFound = errors.New("no override in the shader has this key")
	// ErrOverrideMissingValue reports an override that an entry point uses
	// with neither a default nor a value from WithOverrides.
	ErrOverrideMissingValue = errors.New("override has neither a default nor a value")
	// ErrOverrideValueNotFinite reports NaN or an infinity supplied for an
	// override of any type, a boolean override included.
	ErrOverrideValueNotFinite = errors.New("override value is not finite")
	// ErrOverrideValueOutOfRange reports a value that does not fit the
	// override's type.
	ErrOverrideValueOutOfRange = errors.New("override value does not fit the override's type")
)

// CompileError reports a WGSL compilation failure without exposing the
// underlying compiler implementation's error types.
type CompileError struct {
	Stage   CompileStage
	Message string
	// Key is the WithOverrides key, or the override's identifier, that a
	// CompileStageOverrides failure concerns. It is empty when the failure
	// concerns no single key.
	Key string
	// Err is one of the ErrOverride* errors, or nil. Unwrap returns it.
	Err error
}

func (e *CompileError) Error() string {
	if e == nil {
		return "shader: compile failed"
	}
	return fmt.Sprintf("shader: %s: %s", e.Stage, e.Message)
}

// Unwrap returns Err, so errors.Is matches the ErrOverride* errors.
func (e *CompileError) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.Err
}

// compileConfig holds the resolved options. It is comparable, so it keys the
// module cache directly.
type compileConfig struct {
	version        SPIRVVersion
	debug          bool
	skipValidation bool
	// overrides is the canonical encoding of the WithOverrides values, empty
	// when there are none. See encodeOverrides.
	overrides string
}

func defaultCompileConfig() compileConfig {
	return compileConfig{version: SPIRV1_3}
}

// allowedCapabilities are the optional WGSL features the validator admits:
// subgroup operations and subgroup barriers, whose device support callers
// check through Limits.SubgroupOperations. Every other optional feature, 16-
// and 64-bit scalar types included, needs a Vulkan device feature that vulki
// does not enable, so a shader using one is rejected at compile time instead
// of producing an invalid pipeline. Naming the features rather than excluding
// some keeps a later compiler release from admitting new ones unnoticed.
const allowedCapabilities = valid.CapSubgroup | valid.CapSubgroupBarrier

// nagaOptions maps config onto the compiler options. Beyond the version and
// debug choices it keeps the compiler's safety defaults. An out-of-bounds
// array, vector, matrix, or buffer index is replaced with the last valid one,
// because vulki does not enable Vulkan's robust buffer access and an
// unchecked out-of-bounds access is undefined behavior. Every loop carries a
// counter that eventually breaks out of it, because an endless loop is
// undefined behavior too: a driver compiler may delete such a loop and the
// bounds checks around it. The validator admits only allowedCapabilities.
// Integer division helpers, workgroup memory zeroing, and ray-query
// initialization tracking keep the compiler defaults as well.
func (config compileConfig) nagaOptions() naga.CompileOptions {
	options := naga.DefaultOptions()
	switch config.version {
	case SPIRV1_0:
		options.SPIRV.Version = spirv.Version1_0
	default:
		options.SPIRV.Version = spirv.Version1_3
	}
	options.SPIRV.Debug = config.debug
	options.Capabilities = allowedCapabilities
	options.SkipValidation = config.skipValidation
	return options
}

// Option configures WGSL to SPIR-V compilation.
type Option func(*compileConfig) error

// WithSPIRVVersion selects the generated SPIR-V version.
func WithSPIRVVersion(version SPIRVVersion) Option {
	return func(config *compileConfig) error {
		switch version {
		case SPIRV1_0, SPIRV1_3:
			config.version = version
		default:
			return fmt.Errorf("unsupported SPIR-V version %d", version)
		}
		return nil
	}
}

// WithDebugInfo includes source names and line information in the generated
// SPIR-V module.
var WithDebugInfo = withDebugInfo()

// WithoutValidation disables intermediate-representation validation before
// SPIR-V generation. Validation is enabled by default and should normally
// remain enabled.
var WithoutValidation = withoutValidation()

func withDebugInfo() Option {
	return func(config *compileConfig) error {
		config.debug = true
		return nil
	}
}

func withoutValidation() Option {
	return func(config *compileConfig) error {
		config.skipValidation = true
		return nil
	}
}

// WithOverrides supplies values for the shader's WGSL override declarations,
// as WebGPU's pipeline constants do. A key is the override's @id as a
// decimal string, or its name when it has no @id. A value must be finite and
// fit the override's type. For an integer override, a fractional value is
// truncated toward zero before the range check, so 1.5 sets a u32 override to
// 1 and -0.5 sets it to 0. Boolean overrides convert zero to false and other
// finite values to true. These rules also apply to unused declarations.
// Every override that an entry point of the source
// uses needs a value here or a default in the WGSL. The values are
// substituted before SPIR-V generation, so each set of values compiles to its
// own module; no Vulkan specialization constant is involved.
//
// Errors about an individual key use CompileStageOverrides, name the key and
// match ErrOverrideNotFound, ErrOverrideMissingValue, ErrOverrideValueNotFinite,
// or ErrOverrideValueOutOfRange with errors.Is. A failure during substitution
// such as a resulting zero workgroup size uses the same stage with empty Key
// and nil Err.
//
// WithOverrides copies the values, so a later change to the map does not
// affect the option, and the option may be reused and shared between
// goroutines. A nil or empty map supplies no values. When several
// WithOverrides options are given, the last one wins.
func WithOverrides(overrides map[string]float64) Option {
	encoded := encodeOverrides(overrides)
	return func(config *compileConfig) error {
		config.overrides = encoded
		return nil
	}
}

// encodeOverrides returns a canonical, exact encoding of overrides for the
// module cache key: the keys in sorted order, each preceded by its length and
// followed by the IEEE 754 bits of its value. The length prefix keeps a key
// that contains separator-like bytes from aliasing another set of keys, and
// the bits keep values that print alike apart. An empty map encodes as "".
func encodeOverrides(overrides map[string]float64) string {
	if len(overrides) == 0 {
		return ""
	}
	var encoded []byte
	for _, key := range slices.Sorted(maps.Keys(overrides)) {
		encoded = binary.AppendUvarint(encoded, uint64(len(key)))
		encoded = append(encoded, key...)
		encoded = binary.LittleEndian.AppendUint64(encoded, math.Float64bits(overrides[key]))
	}
	return string(encoded)
}

// decodeOverrides reverses encodeOverrides.
func decodeOverrides(encoded string) (naga.PipelineConstants, error) {
	overrides := naga.PipelineConstants{}
	for data := []byte(encoded); len(data) > 0; {
		length, read := binary.Uvarint(data)
		if read <= 0 || length > uint64(len(data)-read) || uint64(len(data)-read)-length < 8 {
			return nil, fmt.Errorf("malformed override encoding")
		}
		data = data[read:]
		key := string(data[:length])
		overrides[key] = math.Float64frombits(binary.LittleEndian.Uint64(data[length:]))
		data = data[length+8:]
	}
	return overrides, nil
}

// Compile compiles WGSL source code to SPIR-V. With no options it targets
// SPIR-V 1.3, includes no debug information, validates the shader, and
// gives every WGSL override its declared default.
//
// Successful compilations are cached process-wide, keyed by the source and
// the resolved options, override values included. Every call returns a
// module the caller owns, so modifying a returned module cannot affect later
// compilations.
func Compile(wgslSource string, options ...Option) ([]byte, error) {
	config := defaultCompileConfig()
	for i, option := range options {
		if option == nil {
			return nil, &CompileError{
				Stage:   CompileStageOptions,
				Message: fmt.Sprintf("option %d is nil", i),
			}
		}
		if err := option(&config); err != nil {
			return nil, &CompileError{
				Stage:   CompileStageOptions,
				Message: err.Error(),
			}
		}
	}

	key := moduleCacheKey{source: wgslSource, config: config}
	if module, ok := loadCachedModule(key); ok {
		return module, nil
	}
	// Compilation without values takes the same path, so a failure while
	// substituting defaults reports the same stage as with supplied values.
	overrides, err := decodeOverrides(config.overrides)
	if err != nil {
		return nil, &CompileError{Stage: CompileStageOptions, Message: err.Error()}
	}
	module, err := compileWithOverrides(wgslSource, config.nagaOptions(), overrides)
	if err != nil {
		return nil, err
	}
	storeCachedModule(key, module)
	return module, nil
}

// compileWithOverrides runs the steps of naga.CompileWithOptions, which
// substitutes only the override defaults, with caller-supplied override
// values, which the compiler calls pipeline constants; with none it
// substitutes the defaults as that function does. It keeps that function's
// error wrapping, so messages match the compiler's own, and returns every
// failure as a *CompileError.
func compileWithOverrides(source string, options naga.CompileOptions, overrides naga.PipelineConstants) ([]byte, error) {
	module, _, err := wgsl.Parse(source, wgsl.ParseOptions{})
	if err != nil {
		var parseErr *wgsl.ParseError
		if errors.As(err, &parseErr) {
			if location, ok := parseErr.Location(source); ok {
				return nil, compilerError(fmt.Errorf("wgsl:%d:%d: %w", location.Line, location.Column, err))
			}
		}
		return nil, compilerError(fmt.Errorf("wgsl: %w", err))
	}
	var info valid.ModuleInfo
	if !options.SkipValidation {
		info, err = valid.Validate(module, valid.Options{Capabilities: options.Capabilities})
		if err != nil {
			return nil, compilerError(fmt.Errorf("validation failed: %w", err))
		}
	}
	if err := validateOverrideValues(module, overrides); err != nil {
		return nil, err
	}
	module, _, err = naga.ProcessOverrides(module, info, naga.OverrideOptions{Constants: overrides})
	if err != nil {
		var keyErr *naga.PipelineConstantError
		if errors.As(err, &keyErr) {
			return nil, overrideError(keyErr)
		}
		// A failure that concerns no single key, such as a workgroup size
		// that is not positive after substitution.
		return nil, &CompileError{Stage: CompileStageOverrides, Message: "pipeline constants: " + err.Error()}
	}
	spirvModule, _, err := spirv.Compile(module, options.SPIRV)
	if err != nil {
		return nil, compilerError(fmt.Errorf("SPIR-V generation error: %w", err))
	}
	return spirvModule, nil
}

// validateOverrideValues checks every supplied value against its declaration
// before substitution, which converts a boolean value without checking that it
// is finite and drops declarations no entry point uses before converting their
// values. The checks are those substitution applies to the values it converts.
func validateOverrideValues(module *ir.Module, overrides naga.PipelineConstants) *CompileError {
	if len(overrides) == 0 {
		return nil
	}
	types := make(map[string]ir.ScalarType, len(module.Overrides))
	for _, decl := range module.Overrides {
		key, named := ir.NamePresence(decl.Name, decl.NamePresent)
		if decl.ID != nil {
			key, named = strconv.FormatUint(uint64(*decl.ID), 10), true
		}
		if named {
			scalar, _ := module.Types[decl.Ty].Inner.(ir.ScalarType)
			types[key] = scalar
		}
	}
	for _, key := range slices.Sorted(maps.Keys(overrides)) {
		scalar, ok := types[key]
		value := overrides[key]
		var cause error
		switch {
		case !ok:
			cause = ErrOverrideNotFound
		case math.IsNaN(value) || math.IsInf(value, 0):
			cause = ErrOverrideValueNotFinite
		case !overrideValueFits(value, scalar):
			cause = ErrOverrideValueOutOfRange
		default:
			continue
		}
		return overrideKeyError(key, cause)
	}
	return nil
}

// Magnitudes from which rounding to nearest, ties to even, overflows to
// infinity: halfway between the largest finite value and the next power of
// two. A Go conversion cannot decide this, because its result for a value
// out of range is implementation-dependent.
const (
	overrideF16Overflow = 65520
	overrideF32Overflow = 0x1.ffffffp127
)

// overrideValueFits reports whether a finite value fits an override of type
// scalar once converted: integers truncate toward zero, floats round to
// nearest, and booleans accept every value.
func overrideValueFits(value float64, scalar ir.ScalarType) bool {
	switch scalar.Kind {
	case ir.ScalarBool:
		return true
	case ir.ScalarSint, ir.ScalarUint:
		if scalar.Width != 2 && scalar.Width != 4 {
			return false
		}
		bits := int(scalar.Width) * 8
		low, high := 0.0, math.Ldexp(1, bits)
		if scalar.Kind == ir.ScalarSint {
			low, high = -math.Ldexp(1, bits-1), math.Ldexp(1, bits-1)
		}
		value = math.Trunc(value)
		return value >= low && value < high
	case ir.ScalarFloat:
		switch scalar.Width {
		case 2:
			return math.Abs(value) < overrideF16Overflow
		case 4:
			return math.Abs(value) < overrideF32Overflow
		case 8:
			return true
		}
	}
	return false
}

func overrideKeyError(key string, cause error) *CompileError {
	return &CompileError{
		Stage: CompileStageOverrides, Key: key, Err: cause,
		Message: fmt.Sprintf("%q: %v", key, cause),
	}
}

// compilerError classifies a compiler failure. An error about one override
// key is a CompileStageOverrides error, also when only the defaults were
// substituted; anything else is a CompileStageCompiler error with the
// compiler's message.
func compilerError(err error) *CompileError {
	var keyErr *naga.PipelineConstantError
	if errors.As(err, &keyErr) {
		return overrideError(keyErr)
	}
	return &CompileError{Stage: CompileStageCompiler, Message: err.Error()}
}

// overrideError maps the compiler's error about one override key onto the
// package's own errors, so their identity does not depend on the compiler.
// The compiler's messages for a non-finite or out-of-range value omit the
// key, so the message names it in every case.
func overrideError(err *naga.PipelineConstantError) *CompileError {
	result := &CompileError{Stage: CompileStageOverrides, Key: err.Key}
	for _, mapping := range []struct{ compiler, own error }{
		{naga.ErrOverrideNotFound, ErrOverrideNotFound},
		{naga.ErrOverrideMissingValue, ErrOverrideMissingValue},
		{naga.ErrOverrideValueNotFinite, ErrOverrideValueNotFinite},
		{naga.ErrOverrideValueOutOfRange, ErrOverrideValueOutOfRange},
	} {
		if errors.Is(err.Err, mapping.compiler) {
			return overrideKeyError(err.Key, mapping.own)
		}
	}
	result.Message = fmt.Sprintf("%q: %v", err.Key, err)
	return result
}
