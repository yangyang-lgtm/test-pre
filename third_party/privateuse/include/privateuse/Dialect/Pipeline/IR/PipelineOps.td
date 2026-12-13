#ifndef PIPELINE_OPS_TD
#define PIPELINE_OPS_TD

include "privateuse/Dialect/Pipeline/IR/PipelineDialect.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===----------------------------------------------------------------------===//
// Resource layer
//===----------------------------------------------------------------------===//

def Pipeline_AllocOp : Pipeline_Op<"alloc", [MemoryEffects<[MemAlloc]>]> {
  let summary = "Allocate a rotating buffer of `depth` slots";

  let description = [{
    Allocates `depth` copies of the slot memref named in the result type, each
    aligned to `alignment`. The copies are interchangeable: which one a
    transfer writes and which one compute reads is decided entirely by the
    tile index handed to `pipeline.slot`.

    Example: %m = pipeline.alloc {alignment = 64 : i64}
                      : !pipeline.mbuf<memref<256xf32, 128>, 2>
  }];
  let arguments = (ins I64Attr:$alignment);
  let results = (outs Pipeline_MBuf:$result);
  let assemblyFormat = "attr-dict `:` qualified(type($result))";
}

def Pipeline_SlotsOp : Pipeline_Op<"slots", [Pure]> {
  let summary = "Name the concrete slot memrefs of a rotating buffer";

  let description = [{
    The form a buffer takes once its slots have been allocated as plain
    memrefs: the result is the same `!pipeline.mbuf` value `pipeline.alloc` produced,
    so `pipeline.wait` and `pipeline.wait_all` keep working on it.

    Example:
      %m = pipeline.slots %s0, %s1 : (memref<256xf32, 128>, memref<256xf32, 128>)
             -> !pipeline.mbuf<memref<256xf32, 128>, 2>
  }];
  let arguments = (ins Variadic<AnyMemRef>:$slots);
  let results = (outs Pipeline_MBuf:$result);
  let assemblyFormat = "`(` $slots `)` attr-dict `:` type($slots) `->` qualified(type($result))";
  let hasVerifier = 1;
}

def Pipeline_SlotOp : Pipeline_Op<"slot", [Pure]> {
  let summary = "Resolve slot `index mod depth` as an ordinary memref";

  let description = [{
    `index` must be a normalized tile number: a unit-step `scf.for` or
    `pumem.for` induction variable, a `pipeline.software_pipeline` `%t` argument, or one of
    those plus a constant.
    A raw induction variable with a non-unit step must not be used directly,
    since e.g. `iv mod 2` with step 32 maps consecutive iterations onto the
    same slot and no rotation happens at all.

    Example: %buf = pipeline.slot %m[%t]
                         : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
  }];
  let arguments = (ins Pipeline_MBuf:$mbuf, Index:$index);
  let results = (outs AnyMemRef:$result);
  let assemblyFormat = "$mbuf `[` $index `]` attr-dict `:` qualified(type($mbuf)) `->` type($result)";
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Transfer layer
//===----------------------------------------------------------------------===//

def Pipeline_TransferOp : Pipeline_Op<"transfer"> {
  let summary = "Issue a non-blocking copy between two memory spaces";

  let description = [{
    Ordering is established only by `pipeline.wait` on the slot that `src` or `dst`
    belongs to; there is no per-transfer token. At least one side must be a
    `pipeline.slot` result, which ties the transfer to a slot and therefore to a
    fence. The direction follows from the operand memory spaces and is never
    written by hand.

    Example: pipeline.transfer %dram, %slot : memref<?xf32> to memref<256xf32, 128>
  }];
  let arguments = (ins Arg<AnyMemRef, "source buffer", [MemRead]>:$src,
                       Arg<AnyMemRef, "destination buffer", [MemWrite]>:$dst);
  let assemblyFormat = "$src `,` $dst attr-dict `:` type($src) `to` type($dst)";
  let hasVerifier = 1;
}

def Pipeline_SlotTransferOp : Pipeline_Op<"slot_transfer"> {
  let summary = "A pipeline.transfer whose slot has already been resolved to a memref";

  let description = [{
    The form `pipeline.transfer` takes once its slot operand has been lowered to a
    plain memref: that memref is an ordinary `arith.select` result, so the
    buffer and the tile index are spelled out to keep the fence reachable.

    Example:
      pipeline.slot_transfer %dram, %buf on %m[%t]
        : memref<256xf32> to memref<256xf32, 128> in !pipeline.mbuf<memref<256xf32, 128>, 2>
  }];
  let arguments = (ins Arg<AnyMemRef, "source buffer", [MemRead]>:$src,
                       Arg<AnyMemRef, "destination buffer", [MemWrite]>:$dst,
                       Pipeline_MBuf:$mbuf, Index:$index);
  let assemblyFormat = [{
    $src `,` $dst `on` $mbuf `[` $index `]` attr-dict `:`
    type($src) `to` type($dst) `in` qualified(type($mbuf))
  }];
  let hasVerifier = 1;
}

def Pipeline_WaitOp : Pipeline_Op<"wait", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Block until every in-flight transfer on one slot completes";

  let description = [{
    The fence granularity is the slot, not the transfer: this waits for every
    transfer issued into slot `index mod depth`, load or store alike. That is
    what lets a store issued in iteration `i` overlap the compute of `i + 1`.

    Example: pipeline.wait %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2>
  }];
  let arguments = (ins Pipeline_MBuf:$mbuf, Index:$index);
  let assemblyFormat = "$mbuf `[` $index `]` attr-dict `:` qualified(type($mbuf))";
  let hasVerifier = 1;
}

def Pipeline_WaitAllOp : Pipeline_Op<"wait_all", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Block until every in-flight transfer on every slot completes";

  let description = [{
    Drains the whole rotating buffer. Used after the loop so the prefetches
    that the last iterations still have in flight cannot outlive the kernel.

    Example: pipeline.wait_all %m : !pipeline.mbuf<memref<256xf32, 128>, 2>
  }];
  let arguments = (ins Pipeline_MBuf:$mbuf);
  let assemblyFormat = "$mbuf attr-dict `:` qualified(type($mbuf))";
}

//===----------------------------------------------------------------------===//
// Structure layer
//===----------------------------------------------------------------------===//

def Pipeline_SoftwarePipelineOp : Pipeline_Op<"software_pipeline", [
    AttrSizedOperandSegments,
    SingleBlockImplicitTerminator<"pipeline::YieldOp">,
    RecursiveMemoryEffects
  ]> {
  let summary = "A loop with a built-in fetch/consume software pipeline";

  let description = [{
    The op owns the schedule: it emits the prologue (`distance` fetches), the
    per-iteration fences, the prefetch guard and the epilogue drain. The
    regions therefore carry no `pipeline.wait`, no boundary guard and no
    duplicated address computation.

    `distance` is how many iterations ahead of the tile it consumes a load is
    issued, and defaults to `depth - 1`, the furthest a buffer of `depth` slots
    can look ahead. A smaller distance leaves a slot untouched for a while
    after its tile was stored, which is what lets the store of one iteration
    overlap the compute of the next ones: the store drains
    `depth - distance - 1` iterations after it was issued.

    Both regions take two index arguments:
      %t   the normalized tile number, (iv - lb) / step -- use for pipeline.slot
      %iv  the raw induction variable value          -- use for address math

    Loop-carried state is threaded through `consume` only; `fetch` cannot
    observe or modify it.

    Example:
    ```mlir
    pipeline.software_pipeline %lb to %ub step %step
      buffers(%m : !pipeline.mbuf<memref<256xf32, 128>, 2>)
      fetch(%t: index, %iv: index) {
        %src = memref.reinterpret_cast %a_ptr to offset: [%iv], sizes: [256], strides: [1]
          : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
        %dst = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
        pipeline.transfer %src, %dst : memref<256xf32, strided<[1], offset: ?>> to memref<256xf32, 128>
      }
      consume(%t: index, %iv: index) {
        %buf = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
        linalg.generic ... outs(%buf : memref<256xf32, 128>) { ... }
      }
    ```
  }];

  let arguments = (ins Index:$lowerBound, Index:$upperBound, Index:$step,
                       Variadic<Pipeline_MBuf>:$buffers,
                       Variadic<AnyType>:$initArgs,
                       OptionalAttr<I64Attr>:$distance);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$fetch, SizedRegion<1>:$consume);

  let extraClassDeclaration = [{
    Block *getFetchBlock() { return &getFetch().front(); }
    Block *getConsumeBlock() { return &getConsume().front(); }
  }];

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

def Pipeline_YieldOp : Pipeline_Op<"yield",
    [Pure, ReturnLike, Terminator, ParentOneOf<["SoftwarePipelineOp"]>]> {
  let summary = "pipeline region yield and termination operation";

  let description = [{
    The `pipeline.yield` operation yields the next value of a loop-carried
    variable from a `pipeline.software_pipeline` region and terminates it. `fetch` never
    yields anything, so its terminator may be left out in the custom syntax
    and the builders will insert one implicitly.
  }];

  let arguments = (ins Variadic<AnyType>:$operands);

  let builders = [OpBuilder<(ins), [{ /* nothing to do */ }]>];

  let assemblyFormat = "attr-dict ($operands^ `:` type($operands))?";
}

#endif
