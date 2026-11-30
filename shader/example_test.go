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
