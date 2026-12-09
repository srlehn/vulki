package vulki

import (
	"bytes"
	"encoding/binary"
)

// SPIR-V values needed to find a compute entry point's workgroup size.
const (
	spirvMagic                   = 0x07230203
	spirvHeaderWords             = 5
	spirvOpEntryPoint            = 15
	spirvOpExecutionMode         = 16
	spirvOpFunction              = 54
	spirvExecutionModelGLCompute = 5
	spirvExecutionModeLocalSize  = 17
)

// spirvWorkgroupSize returns the LocalSize execution mode operands of the
// GLCompute entry point named entryPoint in a little-endian SPIR-V module. It
// reports false when the module is malformed, has no such entry point, or
// states the size another way, such as LocalSizeId, so a caller can skip a
// check that needs the size instead of failing on it. Entry points and
// execution modes precede every function in a valid module, so the scan ends
// at the first function.
func spirvWorkgroupSize(module []byte, entryPoint string) ([3]uint32, bool) {
	if len(module)%4 != 0 || len(module) < 4*spirvHeaderWords {
		return [3]uint32{}, false
	}
	word := func(index int) uint32 {
		return binary.LittleEndian.Uint32(module[4*index:])
	}
	if word(0) != spirvMagic {
		return [3]uint32{}, false
	}

	type localSize struct {
		id   uint32
		size [3]uint32
	}
	var (
		entryID    uint32
		entryFound bool
		sizes      []localSize
	)
	total := len(module) / 4
	for index := spirvHeaderWords; index < total; {
		count := int(word(index) >> 16)
		opcode := word(index) & 0xffff
		if count == 0 || index+count > total {
			return [3]uint32{}, false
		}
		switch opcode {
		case spirvOpEntryPoint:
			if count >= 4 && !entryFound && word(index+1) == spirvExecutionModelGLCompute &&
				spirvLiteralString(module[4*(index+3):4*(index+count)]) == entryPoint {
				entryID = word(index + 2)
				entryFound = true
			}
		case spirvOpExecutionMode:
			if count >= 6 && word(index+2) == spirvExecutionModeLocalSize {
				sizes = append(sizes, localSize{
					id:   word(index + 1),
					size: [3]uint32{word(index + 3), word(index + 4), word(index + 5)},
				})
			}
		case spirvOpFunction:
			index = total
			continue
		}
		index += count
	}
	if !entryFound {
		return [3]uint32{}, false
	}
	for _, mode := range sizes {
		if mode.id == entryID {
			return mode.size, true
		}
	}
	return [3]uint32{}, false
}

// spirvLiteralString returns the nul-terminated string at the start of words,
// or all of them when no terminator follows.
func spirvLiteralString(words []byte) string {
	if end := bytes.IndexByte(words, 0); end >= 0 {
		words = words[:end]
	}
	return string(words)
}
