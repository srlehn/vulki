package vulki_test

import (
	"encoding/binary"

	"github.com/srlehn/vulki"
	"github.com/srlehn/vulki/internal/testshaders"
)

func ExampleDevice_DispatchAndWait() {
	device, err := vulki.Open()
	if err != nil {
		return
	}
	defer device.Close()

	buffer, err := device.NewBuffer(4)
	if err != nil {
		return
	}
	defer buffer.Close()
	input := make([]byte, 4)
	binary.LittleEndian.PutUint32(input, 21)
	if err := buffer.Upload(input); err != nil {
		return
	}

	kernel, err := device.NewKernel(vulki.KernelOptions{
		WGSL: testshaders.DoubleU32,
		Bindings: []vulki.BindingLayout{
			{Binding: 0, Access: vulki.BufferReadWrite},
		},
	})
	if err != nil {
		return
	}
	defer kernel.Close()
	bindings, err := kernel.NewBindings(vulki.BindBuffer(0, buffer))
	if err != nil {
		return
	}
	defer bindings.Close()

	_ = device.DispatchAndWait(kernel, bindings, vulki.Workgroups{X: 1, Y: 1, Z: 1})
}

func ExampleRecorder() {
	device, err := vulki.Open()
	if err != nil {
		return
	}
	defer device.Close()
	buffer, err := device.NewBuffer(4)
	if err != nil {
		return
	}
	defer buffer.Close()
	kernel, err := device.NewKernel(vulki.KernelOptions{
		WGSL: testshaders.DoubleU32,
		Bindings: []vulki.BindingLayout{
			{Binding: 0, Access: vulki.BufferReadWrite},
		},
	})
	if err != nil {
		return
	}
	defer kernel.Close()
	bindings, err := kernel.NewBindings(vulki.BindBuffer(0, buffer))
	if err != nil {
		return
	}
	defer bindings.Close()
	recorder, err := device.NewRecorder()
	if err != nil {
		return
	}
	defer recorder.Close()

	input := make([]byte, 4)
	binary.LittleEndian.PutUint32(input, 21)
	if err := recorder.Update(buffer, 0, input); err != nil {
		return
	}
	if err := recorder.Dispatch(kernel, bindings, vulki.Workgroups{X: 1, Y: 1, Z: 1}); err != nil {
		return
	}
	if err := recorder.Barrier(buffer); err != nil {
		return
	}
	if err := recorder.Dispatch(kernel, bindings, vulki.Workgroups{X: 1, Y: 1, Z: 1}); err != nil {
		return
	}
	recording, err := recorder.Seal()
	if err != nil {
		return
	}
	defer recording.Close()
	submission, err := recording.Submit()
	if err != nil {
		return
	}
	_ = submission.Wait()
}
