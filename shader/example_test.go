package shader_test

import (
	"errors"

	"github.com/srlehn/vulki/internal/testshaders"
	"github.com/srlehn/vulki/shader"
)

func ExampleCompile() {
	_, _ = shader.Compile(testshaders.EmptyCompute)
}

func ExampleCompile_options() {
	_, _ = shader.Compile(
		testshaders.EmptyCompute,
		shader.WithSPIRVVersion(shader.SPIRV1_0),
		shader.WithDebugInfo,
	)
}

func ExampleCompileError() {
	_, err := shader.Compile("not WGSL")
	var compileError *shader.CompileError
	if errors.As(err, &compileError) {
		_ = compileError.Stage
		_ = compileError.Message
	}
}

func ExampleWithOverrides() {
	// The WGSL declares `override S: u32 = 8u;` and `@workgroup_size(S)`.
	_, err := shader.Compile(
		testshaders.OverrideWorkgroup,
		shader.WithOverrides(map[string]float64{"S": 64}),
	)
	if errors.Is(err, shader.ErrOverrideNotFound) {
		var compileError *shader.CompileError
		_ = errors.As(err, &compileError)
		_ = compileError.Key
	}
}
