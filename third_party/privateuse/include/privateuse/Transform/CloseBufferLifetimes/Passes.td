#ifndef PRIVATEUSE_TRANSFORM_CLOSEBUFFERLIFETIMES_PASSES_TD
#define PRIVATEUSE_TRANSFORM_CLOSEBUFFERLIFETIMES_PASSES_TD

include "mlir/Pass/PassBase.td"

def CloseBufferLifetimes : Pass<"privateuse-close-buffer-lifetimes", "mlir::ModuleOp"> {
  let summary = "Free every buffer whose lifetime has ended";
  let description = [{
    Walks the aliases of each `memref.alloc` -- views, selects, rotating buffers and
    whatever else hands the same memory on -- and puts a `memref.dealloc` right after
    the last operation that can touch it. A buffer that leaves the block of its
    allocation is left alone: there is no place outside that block where freeing it
    would dominate its uses.

    The fences of a rotating buffer count as touches, so its slots are only freed
    once `pipeline.wait_all` has drained them.

    A buffer a loop hands to its next iteration has nowhere to be freed, so the loop
    is rewritten to rotate a pair of buffers instead: when the body fills that buffer
    before it reads it, and nothing outside the loop reads the buffer the loop starts
    from, the one an iteration writes and the one it was handed swap roles on every
    trip. The second buffer is allocated ahead of the loop and carried as an extra
    iteration argument, which closes the lifetime of both.
  }];
  let dependentDialects = ["::mlir::memref::MemRefDialect", "::mlir::scf::SCFDialect"];
  let constructor = "mlir::triton::createCloseBufferLifetimesPass()";
}

#endif
