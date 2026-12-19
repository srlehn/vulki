package vk

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"golang.org/x/sys/windows"
)

// countingLinker is the system linker with its close calls counted and their
// errors kept.
func countingLinker(closed *[]error) dynamicLinker {
	linker := systemLinker
	linker.close = func(handle uintptr) error {
		err := systemLinker.close(handle)
		*closed = append(*closed, err)
		return err
	}
	return linker
}

func TestFindVulkanOnWindowsReportsAMissingLibrary(t *testing.T) {
	const missing = "vulki-missing-library.dll"
	var closed []error
	_, _, err := findVulkan([]string{missing}, countingLinker(&closed))
	if err == nil {
		t.Fatalf("findVulkan loaded %s", missing)
	}
	if want := "failed to load " + missing; !strings.Contains(err.Error(), want) {
		t.Fatalf("error %q does not contain %q", err, want)
	}
	if len(closed) != 0 {
		t.Fatalf("closed %d libraries, want none", len(closed))
	}
}

func TestFindVulkanOnWindowsClosesALibraryWithoutTheEntryPoint(t *testing.T) {
	// Every Windows process has kernel32.dll loaded, and it exports no Vulkan
	// function.
	const library = "kernel32.dll"
	var closed []error
	_, _, err := findVulkan([]string{library}, countingLinker(&closed))
	if err == nil {
		t.Fatalf("findVulkan found vkGetInstanceProcAddr in %s", library)
	}
	if want := "failed to find vkGetInstanceProcAddr in " + library; !strings.Contains(err.Error(), want) {
		t.Fatalf("error %q does not contain %q", err, want)
	}
	if len(closed) != 1 || closed[0] != nil {
		t.Fatalf("close results = %v, want one successful close", closed)
	}
}

func TestFindVulkanOnWindowsIgnoresALibraryInTheWorkingDirectory(t *testing.T) {
	system, err := windows.GetSystemDirectory()
	if err != nil {
		t.Fatalf("system directory: %v", err)
	}
	library, err := os.ReadFile(filepath.Join(system, "version.dll"))
	if err != nil {
		t.Fatalf("read a system library to plant: %v", err)
	}
	const planted = "vulki-planted-library.dll"
	directory := t.TempDir()
	if err := os.WriteFile(filepath.Join(directory, planted), library, 0o600); err != nil {
		t.Fatalf("plant library: %v", err)
	}
	t.Chdir(directory)

	handle, err := windows.LoadLibraryEx(planted, 0, 0)
	if err != nil {
		t.Fatalf("the standard search order did not load the planted library: %v", err)
	}
	if err := windows.FreeLibrary(handle); err != nil {
		t.Fatalf("release the planted library: %v", err)
	}

	var closed []error
	_, _, err = findVulkan([]string{planted}, countingLinker(&closed))
	if err == nil {
		t.Fatal("findVulkan found vkGetInstanceProcAddr in the planted library")
	}
	if want := "failed to load " + planted; !strings.Contains(err.Error(), want) {
		t.Fatalf("error %q does not contain %q", err, want)
	}
	if len(closed) != 0 {
		t.Fatalf("closed %d libraries, want none", len(closed))
	}
}

func TestFindVulkanOnWindowsHasNoProcessWideLookup(t *testing.T) {
	_, _, err := findVulkan([]string{processImages}, systemLinker)
	if err == nil {
		t.Fatal("findVulkan found vkGetInstanceProcAddr across the process")
	}
	if want := "failed to find vkGetInstanceProcAddr in the running process"; !strings.Contains(err.Error(), want) {
		t.Fatalf("error %q does not contain %q", err, want)
	}
}
