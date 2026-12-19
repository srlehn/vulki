package vk

import (
	"errors"
	"fmt"
	"reflect"
	"strings"
	"testing"
)

func TestLoaderInvalidLookupReturnsZero(t *testing.T) {
	if got := (*Loader)(nil).GetInstanceProcAddr(0, "vkCreateInstance"); got != 0 {
		t.Fatalf("nil loader lookup = %d, want 0", got)
	}

	called := false
	loader := &Loader{getProc: func(Instance, *byte) uintptr {
		called = true
		return 1
	}}
	if got := loader.GetInstanceProcAddr(0, ""); got != 0 {
		t.Fatalf("empty name lookup = %d, want 0", got)
	}
	if got := loader.GetInstanceProcAddr(0, "vkBad\x00Name"); got != 0 {
		t.Fatalf("embedded-NUL lookup = %d, want 0", got)
	}
	if called {
		t.Fatal("invalid lookup called vkGetInstanceProcAddr")
	}
}

func TestNilLoaderCloseIsSafe(t *testing.T) {
	(*Loader)(nil).Close()
}

func TestOpenResolvesVulkanAndClosesOnce(t *testing.T) {
	loader, err := Open()
	if err != nil {
		t.Skipf("Vulkan is not available: %v", err)
	}
	if loader.GetInstanceProcAddr(0, "vkCreateInstance") == 0 {
		loader.Close()
		t.Fatal("vkGetInstanceProcAddr did not resolve vkCreateInstance")
	}
	loader.Close()
	loader.Close()
	if loader.lib != 0 {
		t.Fatalf("library handle after Close = %#x, want 0", loader.lib)
	}
}

// fakeLinker is a process in which loading the libraries in loadable succeeds,
// and looking up vkGetInstanceProcAddr succeeds in those that exporting lists.
type fakeLinker struct {
	loadable  map[string]uintptr
	exporting map[uintptr]uintptr
	calls     []string
}

func (f *fakeLinker) linker() dynamicLinker {
	return dynamicLinker{
		open: func(path string, mode int) (uintptr, error) {
			f.calls = append(f.calls, "open "+path)
			if mode != openMode {
				return 0, fmt.Errorf("mode = %#x", mode)
			}
			if handle, ok := f.loadable[path]; ok {
				return handle, nil
			}
			return 0, errors.New("image not found")
		},
		symbol: func(handle uintptr, name string) (uintptr, error) {
			f.calls = append(f.calls, fmt.Sprintf("symbol %s in %d", name, handle))
			if address, ok := f.exporting[handle]; ok {
				return address, nil
			}
			return 0, errors.New("symbol not found")
		},
		close: func(handle uintptr) error {
			f.calls = append(f.calls, fmt.Sprintf("close %d", handle))
			return nil
		},
	}
}

func TestFindVulkanOnIOSTriesEveryFormInOrder(t *testing.T) {
	const (
		runPath    = "@rpath/MoltenVK.framework/MoltenVK"
		executable = "@executable_path/Frameworks/MoltenVK.framework/MoltenVK"
	)
	inProcess := fmt.Sprintf("symbol vkGetInstanceProcAddr in %d", processHandle)
	tests := []struct {
		name      string
		loadable  map[string]uintptr
		exporting map[uintptr]uintptr
		wantLib   uintptr
		wantSym   uintptr
		wantCalls []string
	}{
		{
			name:     "already in the process",
			loadable: map[string]uintptr{runPath: 11, executable: 12},
			exporting: map[uintptr]uintptr{
				processHandle: 100, 11: 111, 12: 112,
			},
			wantSym:   100,
			wantCalls: []string{inProcess},
		},
		{
			name:      "framework on the run path",
			loadable:  map[string]uintptr{runPath: 11, executable: 12},
			exporting: map[uintptr]uintptr{11: 111, 12: 112},
			wantLib:   11, wantSym: 111,
			wantCalls: []string{inProcess, "open " + runPath, "symbol vkGetInstanceProcAddr in 11"},
		},
		{
			name:      "framework beside the executable",
			loadable:  map[string]uintptr{executable: 12},
			exporting: map[uintptr]uintptr{12: 112},
			wantLib:   12, wantSym: 112,
			wantCalls: []string{
				inProcess, "open " + runPath, "open " + executable, "symbol vkGetInstanceProcAddr in 12",
			},
		},
		{
			name:      "library without the symbol is closed",
			loadable:  map[string]uintptr{runPath: 11, executable: 12},
			exporting: map[uintptr]uintptr{12: 112},
			wantLib:   12, wantSym: 112,
			wantCalls: []string{
				inProcess, "open " + runPath, "symbol vkGetInstanceProcAddr in 11", "close 11",
				"open " + executable, "symbol vkGetInstanceProcAddr in 12",
			},
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			fake := &fakeLinker{loadable: test.loadable, exporting: test.exporting}
			lib, sym, err := findVulkan(vulkanLibraries("ios"), fake.linker())
			if err != nil {
				t.Fatalf("findVulkan: %v", err)
			}
			if lib != test.wantLib || sym != test.wantSym {
				t.Fatalf("found library %d symbol %d, want %d and %d", lib, sym, test.wantLib, test.wantSym)
			}
			if !reflect.DeepEqual(fake.calls, test.wantCalls) {
				t.Fatalf("calls = %q, want %q", fake.calls, test.wantCalls)
			}
		})
	}
}

func TestFindVulkanErrorNamesEveryPlaceTried(t *testing.T) {
	fake := &fakeLinker{loadable: map[string]uintptr{"@rpath/MoltenVK.framework/MoltenVK": 11}}
	_, _, err := findVulkan(vulkanLibraries("ios"), fake.linker())
	if err == nil {
		t.Fatal("findVulkan succeeded without a Vulkan library")
	}
	for _, want := range []string{
		"failed to find vkGetInstanceProcAddr in the running process: symbol not found",
		"failed to find vkGetInstanceProcAddr in @rpath/MoltenVK.framework/MoltenVK: symbol not found",
		"failed to load @executable_path/Frameworks/MoltenVK.framework/MoltenVK: image not found",
	} {
		if !strings.Contains(err.Error(), want) {
			t.Fatalf("error %q does not contain %q", err, want)
		}
	}
}

func TestVulkanLibrariesOutsideIOSNameTheSystemLoader(t *testing.T) {
	for goos, want := range map[string]string{
		"linux":   "libvulkan.so.1",
		"android": "libvulkan.so.1",
		"freebsd": "libvulkan.so.1",
		"darwin":  "libvulkan.1.dylib",
		"windows": "vulkan-1.dll",
	} {
		if got := vulkanLibraries(goos); !reflect.DeepEqual(got, []string{want}) {
			t.Errorf("libraries on %s = %q, want only %q", goos, got, want)
		}
	}
}
