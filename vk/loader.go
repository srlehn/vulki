package vk

import (
	"errors"
	"fmt"
	"runtime"
	"strconv"
	"syscall"

	"github.com/ebitengine/purego"
)

// Loader holds the Vulkan library handle and vkGetInstanceProcAddr. The handle
// is zero when the function came from an image the process had already loaded.
type Loader struct {
	lib     uintptr
	getProc func(instance Instance, pName *byte) uintptr
}

// processImages names, in place of a library, the images already loaded into
// the process.
const processImages = ""

// dynamicLinker holds the dynamic-linking calls that finding Vulkan needs. open
// receives openMode, and symbol receives processHandle to search the images
// already loaded into the process. The system's linker, systemLinker, is
// defined per platform.
type dynamicLinker struct {
	open   func(path string, mode int) (uintptr, error)
	symbol func(handle uintptr, name string) (uintptr, error)
	close  func(handle uintptr) error
}

// Open finds Vulkan and resolves vkGetInstanceProcAddr.
//
// On iOS, which has no Vulkan loader, the function comes from the MoltenVK that
// the app carries. Open first looks in the images already loaded into the
// process, which covers a framework the app links and a static library whose
// symbol the link kept and exported. It then loads an embedded
// MoltenVK.framework through the run path, and last from the Frameworks
// directory beside the executable. Everywhere else it loads the system's Vulkan
// loader by its bare name. On Windows that is vulkan-1.dll, searched for in the
// System32 directory only, and on Android it is libvulkan.so. An error names
// every place that was tried.
func Open() (*Loader, error) {
	if strconv.IntSize != 64 {
		return nil, fmt.Errorf("vk: only 64-bit targets are supported")
	}

	lib, sym, err := findVulkan(vulkanLibraries(runtime.GOOS), systemLinker)
	if err != nil {
		return nil, err
	}

	var getProc func(instance Instance, pName *byte) uintptr
	purego.RegisterFunc(&getProc, sym)

	return &Loader{lib: lib, getProc: getProc}, nil
}

// GetInstanceProcAddr resolves a Vulkan function by name.
func (l *Loader) GetInstanceProcAddr(instance Instance, name string) uintptr {
	if l == nil || l.getProc == nil || name == "" {
		return 0
	}
	cname, err := syscall.BytePtrFromString(name)
	if err != nil {
		return 0
	}
	return l.getProc(instance, cname)
}

// Close releases the library handle.
func (l *Loader) Close() {
	if l != nil && l.lib != 0 {
		_ = systemLinker.close(l.lib)
		l.lib = 0
	}
}

// findVulkan returns vkGetInstanceProcAddr from the first library that has it,
// with the library's handle, which is zero for processImages. Its error joins
// the failures of all libraries.
func findVulkan(libraries []string, linker dynamicLinker) (lib, sym uintptr, err error) {
	const entryPoint = "vkGetInstanceProcAddr"
	var failures []error
	for _, name := range libraries {
		if name == processImages {
			sym, err := linker.symbol(processHandle, entryPoint)
			if err == nil {
				return 0, sym, nil
			}
			failures = append(failures, fmt.Errorf("vk: failed to find %s in the running process: %w", entryPoint, err))
			continue
		}
		lib, err := linker.open(name, openMode)
		if err != nil {
			failures = append(failures, fmt.Errorf("vk: failed to load %s: %w", name, err))
			continue
		}
		sym, err := linker.symbol(lib, entryPoint)
		if err == nil {
			return lib, sym, nil
		}
		_ = linker.close(lib)
		failures = append(failures, fmt.Errorf("vk: failed to find %s in %s: %w", entryPoint, name, err))
	}
	return 0, 0, errors.Join(failures...)
}

// vulkanLibraries lists where Open looks for Vulkan on goos, in order.
func vulkanLibraries(goos string) []string {
	switch goos {
	case "windows":
		return []string{"vulkan-1.dll"}
	case "darwin":
		return []string{"libvulkan.1.dylib"}
	case "android":
		// Android's loader is a public NDK library without a versioned name.
		return []string{"libvulkan.so"}
	case "ios":
		// The process comes first because a MoltenVK that the app links is
		// loaded before Open runs, under whatever name the app gave it.
		return []string{
			processImages,
			"@rpath/MoltenVK.framework/MoltenVK",
			"@executable_path/Frameworks/MoltenVK.framework/MoltenVK",
		}
	default:
		return []string{"libvulkan.so.1"}
	}
}
