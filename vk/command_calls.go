package vk

import (
	"runtime"
	"unsafe"

	"github.com/ebitengine/purego"
)

// The command-recording entry points below run tens of thousands of times for
// one recorded compute graph, so they are bound to hand-written closures that
// call purego.SyscallN directly instead of the reflective wrapper that
// purego.RegisterFunc builds around every call. Every argument is an integer,
// a handle, or a pointer and so occupies one register-sized slot. Pointers are
// converted in the SyscallN argument list, which go:uintptrescapes keeps
// valid for the call, and runtime.KeepAlive pins the referenced memory until
// the driver returns.

// The closures pass 64-bit handles and VkDeviceSize values as uintptr, which is
// exact only on 64-bit targets. Open refuses every other target before any
// device function is loaded, so the package still builds there and callers can
// select a fallback at run time.

func bindCmdBindPipeline(addr uintptr) func(CommandBuffer, PipelineBindPoint, Pipeline) {
	return func(cb CommandBuffer, bindPoint PipelineBindPoint, pipeline Pipeline) {
		purego.SyscallN(addr, uintptr(cb), uintptr(bindPoint), uintptr(pipeline))
	}
}

func bindCmdBindDescriptorSets(
	addr uintptr,
) func(CommandBuffer, PipelineBindPoint, PipelineLayout, uint32, uint32, *DescriptorSet, uint32, uintptr) {
	return func(
		cb CommandBuffer, bindPoint PipelineBindPoint, layout PipelineLayout,
		firstSet, setCount uint32, pSets *DescriptorSet, dynOffsetCount uint32, pDynOffsets uintptr,
	) {
		purego.SyscallN(addr,
			uintptr(cb), uintptr(bindPoint), uintptr(layout),
			uintptr(firstSet), uintptr(setCount), uintptr(unsafe.Pointer(pSets)),
			uintptr(dynOffsetCount), pDynOffsets,
		)
		runtime.KeepAlive(pSets)
	}
}

func bindCmdDispatch(addr uintptr) func(CommandBuffer, uint32, uint32, uint32) {
	return func(cb CommandBuffer, groupCountX, groupCountY, groupCountZ uint32) {
		purego.SyscallN(addr, uintptr(cb), uintptr(groupCountX), uintptr(groupCountY), uintptr(groupCountZ))
	}
}

func bindCmdDispatchIndirect(addr uintptr) func(CommandBuffer, Buffer, uint64) {
	return func(cb CommandBuffer, buffer Buffer, offset uint64) {
		purego.SyscallN(addr, uintptr(cb), uintptr(buffer), uintptr(offset))
	}
}

func bindCmdFillBuffer(addr uintptr) func(CommandBuffer, Buffer, uint64, uint64, uint32) {
	return func(cb CommandBuffer, dst Buffer, dstOffset, size uint64, data uint32) {
		purego.SyscallN(addr, uintptr(cb), uintptr(dst), uintptr(dstOffset), uintptr(size), uintptr(data))
	}
}

func bindCmdCopyBuffer(addr uintptr) func(CommandBuffer, Buffer, Buffer, uint32, *BufferCopy) {
	return func(cb CommandBuffer, src, dst Buffer, regionCount uint32, pRegions *BufferCopy) {
		purego.SyscallN(addr,
			uintptr(cb), uintptr(src), uintptr(dst),
			uintptr(regionCount), uintptr(unsafe.Pointer(pRegions)),
		)
		runtime.KeepAlive(pRegions)
	}
}

func bindCmdPipelineBarrier(
	addr uintptr,
) func(
	CommandBuffer, PipelineStageFlags, PipelineStageFlags, uint32,
	uint32, *MemoryBarrier, uint32, *BufferMemoryBarrier, uint32, uintptr,
) {
	return func(
		cb CommandBuffer, srcStage, dstStage PipelineStageFlags, dependencyFlags uint32,
		memBarrierCount uint32, pMemBarriers *MemoryBarrier,
		bufBarrierCount uint32, pBufBarriers *BufferMemoryBarrier,
		imgBarrierCount uint32, pImgBarriers uintptr,
	) {
		purego.SyscallN(addr,
			uintptr(cb), uintptr(srcStage), uintptr(dstStage), uintptr(dependencyFlags),
			uintptr(memBarrierCount), uintptr(unsafe.Pointer(pMemBarriers)),
			uintptr(bufBarrierCount), uintptr(unsafe.Pointer(pBufBarriers)),
			uintptr(imgBarrierCount), pImgBarriers,
		)
		runtime.KeepAlive(pMemBarriers)
		runtime.KeepAlive(pBufBarriers)
	}
}

func bindCmdUpdateBuffer(addr uintptr) func(CommandBuffer, Buffer, uint64, uint64, unsafe.Pointer) {
	return func(cb CommandBuffer, dst Buffer, offset, dataSize uint64, pData unsafe.Pointer) {
		purego.SyscallN(addr, uintptr(cb), uintptr(dst), uintptr(offset), uintptr(dataSize), uintptr(pData))
		runtime.KeepAlive(pData)
	}
}

func bindCmdResetQueryPool(addr uintptr) func(CommandBuffer, QueryPool, uint32, uint32) {
	return func(cb CommandBuffer, queryPool QueryPool, firstQuery, queryCount uint32) {
		purego.SyscallN(addr, uintptr(cb), uintptr(queryPool), uintptr(firstQuery), uintptr(queryCount))
	}
}

func bindCmdWriteTimestamp(addr uintptr) func(CommandBuffer, PipelineStageFlags, QueryPool, uint32) {
	return func(cb CommandBuffer, pipelineStage PipelineStageFlags, queryPool QueryPool, query uint32) {
		purego.SyscallN(addr, uintptr(cb), uintptr(pipelineStage), uintptr(queryPool), uintptr(query))
	}
}
