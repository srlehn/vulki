// Package shaders holds the WGSL sources of the registration pipeline, one
// file per shader, so editors can highlight and check them.
package shaders

import _ "embed"

// BilinearWarpGray inverse-rotates and scales RGBA source pixels into complex
// grayscale, reading the transform from the GPU result buffer.
//
//go:embed bilinear_warp_gray.wgsl
var BilinearWarpGray string

// CrossPower computes A * conj(B), optionally normalized by magnitude.
//
//go:embed crosspower.wgsl
var CrossPower string

// FFTBitrev applies the in-place bit-reversal permutation of each FFT line.
//
//go:embed fft_bitrev.wgsl
var FFTBitrev string

// FFTButterfly runs one in-place Cooley-Tukey butterfly stage.
//
//go:embed fft_butterfly.wgsl
var FFTButterfly string

// FFTShift swaps the quadrants of a 2D float buffer in place.
//
//go:embed fftshift.wgsl
var FFTShift string

// Grayscale converts packed RGBA pixels to f32 grayscale. Only the SPIR-V
// validation test compiles it.
//
//go:embed grayscale.wgsl
var Grayscale string

// GrayscalePad converts packed RGBA pixels to complex grayscale with a
// centered square crop and zero padding to a power of two.
//
//go:embed grayscale_pad.wgsl
var GrayscalePad string

// Hann applies a separable 2D Hann window in place. Only the SPIR-V validation
// test compiles it.
//
//go:embed hann.wgsl
var Hann string

// Highpass applies the Reddy and Chatterji highpass emphasis filter to a
// centered magnitude spectrum.
//
//go:embed highpass.wgsl
var Highpass string

// LogPolar remaps a magnitude spectrum to log-polar coordinates with bilinear
// sampling.
//
//go:embed logpolar.wgsl
var LogPolar string

// Magnitude computes log(1 + |z|) of a complex array.
//
//go:embed magnitude.wgsl
var Magnitude string

// PeakFinalize refines and converts the peak selected by PeakFind and
// PeakReduce.
//
//go:embed peak_finalize.wgsl
var PeakFinalize string

// PeakFind reduces each workgroup's part of a complex correlation surface to
// its largest magnitude.
//
//go:embed peak_find.wgsl
var PeakFind string

// PeakReduce reduces the per-workgroup maxima of PeakFind to one peak.
//
//go:embed peak_reduce.wgsl
var PeakReduce string
