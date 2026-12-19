package vk

import (
	"errors"

	"golang.org/x/sys/windows"
)

// openMode is the LoadLibraryEx flag set of the open call. It restricts the
// search for a bare library name to the System32 directory, where the Vulkan
// loader is installed, so that a vulkan-1.dll in the application directory,
// the working directory or a PATH directory is never loaded in its place.
const openMode int = windows.LOAD_LIBRARY_SEARCH_SYSTEM32

// processHandle stands for every image already loaded into the process.
// Windows has no handle under which one lookup searches them all, so a lookup
// under it fails. Open lists processImages only on iOS.
const processHandle uintptr = 0

var systemLinker = dynamicLinker{open: loadLibrary, symbol: getProcAddress, close: freeLibrary}

// loadLibrary loads the library at path through LoadLibraryEx with the flags
// in mode.
func loadLibrary(path string, mode int) (uintptr, error) {
	handle, err := windows.LoadLibraryEx(path, 0, uintptr(mode))
	return uintptr(handle), err
}

// getProcAddress looks name up in the library with handle.
func getProcAddress(handle uintptr, name string) (uintptr, error) {
	if handle == processHandle {
		return 0, errors.New("no handle searches every image loaded on Windows")
	}
	return windows.GetProcAddress(windows.Handle(handle), name)
}

// freeLibrary releases a handle from loadLibrary.
func freeLibrary(handle uintptr) error {
	return windows.FreeLibrary(windows.Handle(handle))
}
