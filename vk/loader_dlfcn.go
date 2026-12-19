//go:build !windows

package vk

import "github.com/ebitengine/purego"

// openMode resolves every symbol of a library as it loads and makes them
// available to the libraries loaded after it.
const openMode int = purego.RTLD_NOW | purego.RTLD_GLOBAL

// processHandle makes a symbol lookup search every image already loaded into
// the process.
const processHandle uintptr = purego.RTLD_DEFAULT

var systemLinker = dynamicLinker{open: purego.Dlopen, symbol: purego.Dlsym, close: purego.Dlclose}
