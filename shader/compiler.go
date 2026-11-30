package shader

import (
	"fmt"
	"slices"
	"sync"

	"github.com/gogpu/naga"
	"github.com/gogpu/naga/backend"
	"github.com/gogpu/naga/spirv"
	"github.com/gogpu/naga/valid"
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
)

// CompileError reports a WGSL compilation failure without exposing the
// underlying compiler implementation's error types.
type CompileError struct {
	Stage   CompileStage
	Message string
}

func (e *CompileError) Error() string {
	if e == nil {
		return "shader: compile failed"
	}
	return fmt.Sprintf("shader: %s: %s", e.Stage, e.Message)
}

// compileConfig holds the resolved options. It is comparable, so it keys the
// module cache directly.
type compileConfig struct {
	version        SPIRVVersion
	debug          bool
	skipValidation bool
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
// debug choices it fixes the code generation policy Compile has always used:
// no inserted index or buffer bounds checks and no inserted loop counters, so
// kernels keep the instructions their source spells out; the validator admits
// only allowedCapabilities. Integer division helpers and workgroup memory
// zeroing keep the compiler defaults, which match the earlier output.
func (config compileConfig) nagaOptions() naga.CompileOptions {
	options := naga.DefaultOptions()
	switch config.version {
	case SPIRV1_0:
		options.SPIRV.Version = spirv.Version1_0
	default:
		options.SPIRV.Version = spirv.Version1_3
	}
	options.SPIRV.Debug = config.debug
	options.SPIRV.SkipLoopBounding = true
	options.SPIRV.SkipRayQueryInitTracking = true
	options.SPIRV.BoundsCheckPolicies = backend.BoundsCheckPolicies{
		Index:        backend.BoundsCheckUnchecked,
		Buffer:       backend.BoundsCheckUnchecked,
		ImageLoad:    backend.BoundsCheckUnchecked,
		BindingArray: backend.BoundsCheckUnchecked,
	}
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

// Compile compiles WGSL source code to SPIR-V. With no options it targets
// SPIR-V 1.3, includes no debug information, and validates the shader.
//
// Successful compilations are cached process-wide, keyed by the source and
// the resolved options. Every call returns a module the caller owns, so
// modifying a returned module cannot affect later compilations.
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
	module, err := naga.CompileWithOptions(wgslSource, config.nagaOptions())
	if err != nil {
		return nil, &CompileError{
			Stage:   CompileStageCompiler,
			Message: err.Error(),
		}
	}
	storeCachedModule(key, module)
	return module, nil
}
