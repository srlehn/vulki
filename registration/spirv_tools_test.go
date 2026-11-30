package registration

import (
	"bytes"
	"os/exec"
	"testing"

	"github.com/srlehn/vulki/registration/internal/shaders"
	"github.com/srlehn/vulki/shader"
)

func TestShadersPassSPIRVValidation(t *testing.T) {
	validator, err := exec.LookPath("spirv-val")
	if err != nil {
		t.Skip("spirv-val is not installed")
	}

	sources := map[string]string{
		"bilinear_warp_gray": shaders.BilinearWarpGray,
		"crosspower":         shaders.CrossPower,
		"fft_bitrev":         shaders.FFTBitrev,
		"fft_butterfly":      shaders.FFTButterfly,
		"fftshift":           shaders.FFTShift,
		"grayscale_pad":      shaders.GrayscalePad,
		"grayscale":          shaders.Grayscale,
		"hann":               shaders.Hann,
		"highpass":           shaders.Highpass,
		"logpolar":           shaders.LogPolar,
		"magnitude":          shaders.Magnitude,
		"peak_finalize":      shaders.PeakFinalize,
		"peak_find":          shaders.PeakFind,
		"peak_reduce":        shaders.PeakReduce,
	}

	for name, source := range sources {
		t.Run(name, func(t *testing.T) {
			spirv, err := shader.Compile(source)
			if err != nil {
				t.Fatalf("compile WGSL: %v", err)
			}
			cmd := exec.Command(validator, "--target-env", "vulkan1.1", "-")
			cmd.Stdin = bytes.NewReader(spirv)
			if output, err := cmd.CombinedOutput(); err != nil {
				t.Fatalf("spirv-val: %v\n%s", err, output)
			}
		})
	}
}
