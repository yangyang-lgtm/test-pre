// RUN: privateuse-opt %s --privateuse-verify-fences -verify-diagnostics -split-input-file

// Cross-op rules R5-R7, which need dominance information and so run as a pass
// over the leaf form. This is the part a hand-written schedule gets wrong:
// the WAR fence in particular is invisible in the pipeline form, and at depth
// 2 an expander that drops it still produces IR where every read is fenced.

// R5: the read of slot %t is only fenced for slot %t + 1, and the read goes
// through a subview of the slot like every real kernel does.
func.func @read_after_write(%ub: index, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
  scf.for %t = %c0 to %ub step %c1 {
    %t1 = arith.addi %t, %c1 : index
    pipeline.wait %m[%t1] : !pipeline.mbuf<memref<256xf32, 128>, 2>
    %buf = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
    %view = memref.subview %buf[0] [%n] [1] : memref<256xf32, 128> to memref<?xf32, strided<[1]>, 128>
    // expected-error @+1 {{slot read is not dominated by a pipeline.wait on the same slot}}
    %v = memref.load %view[%c0] : memref<?xf32, strided<[1]>, 128>
  }
  pipeline.wait_all %m : !pipeline.mbuf<memref<256xf32, 128>, 2>
  return
}

// -----

// R6: the prefetch overwrites slot %t + 1 while the store of the previous
// iteration is still in flight, because only slot %t was waited on.
func.func @write_after_read(%a_ptr: memref<?xf32>, %ub: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cst = arith.constant 0.000000e+00 : f32
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
  scf.for %t = %c0 to %ub step %c1 {
    pipeline.wait %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2>
    %t1 = arith.addi %t, %c1 : index
    %s1 = pipeline.slot %m[%t1] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
    %src = memref.reinterpret_cast %a_ptr to offset: [%t1], sizes: [256], strides: [1]
      : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
    // expected-error @+1 {{slot overwritten before a pipeline.wait on the same slot}}
    pipeline.transfer %src, %s1 : memref<256xf32, strided<[1], offset: ?>> to memref<256xf32, 128>
    %buf = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
    linalg.fill ins(%cst : f32) outs(%buf : memref<256xf32, 128>)
  }
  pipeline.wait_all %m : !pipeline.mbuf<memref<256xf32, 128>, 2>
  return
}

// -----

// R6: a synchronous writer races with an in-flight transfer just like a
// prefetch does, so the fill that zeroes a slot needs a fence as well.
func.func @fill_overwrites_inflight_slot(%a_ptr: memref<?xf32>, %ub: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cst = arith.constant 0.000000e+00 : f32
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
  %s0 = pipeline.slot %m[%c0] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
  %src0 = memref.reinterpret_cast %a_ptr to offset: [%c0], sizes: [256], strides: [1]
    : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
  pipeline.transfer %src0, %s0 : memref<256xf32, strided<[1], offset: ?>> to memref<256xf32, 128>
  scf.for %t = %c0 to %ub step %c1 {
    %buf = pipeline.slot %m[%c0] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
    // expected-error @+1 {{slot overwritten before a pipeline.wait on the same slot}}
    linalg.fill ins(%cst : f32) outs(%buf : memref<256xf32, 128>)
  }
  pipeline.wait_all %m : !pipeline.mbuf<memref<256xf32, 128>, 2>
  return
}

// -----

// R7: without the epilogue drain the last prefetch may still be in flight when
// the kernel returns.
func.func @undrained(%a_ptr: memref<?xf32>, %ub: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cst = arith.constant 0.000000e+00 : f32
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
  scf.for %t = %c0 to %ub step %c1 {
    pipeline.wait %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2>
    %t1 = arith.addi %t, %c1 : index
    pipeline.wait %m[%t1] : !pipeline.mbuf<memref<256xf32, 128>, 2>
    %s1 = pipeline.slot %m[%t1] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
    %src = memref.reinterpret_cast %a_ptr to offset: [%t1], sizes: [256], strides: [1]
      : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
    // expected-error @+1 {{transfer is never drained: no pipeline.wait_all on the buffer after it}}
    pipeline.transfer %src, %s1 : memref<256xf32, strided<[1], offset: ?>> to memref<256xf32, 128>
    %buf = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
    linalg.fill ins(%cst : f32) outs(%buf : memref<256xf32, 128>)
  }
  return
}

// -----

// R7: a drain that runs before the loop cannot cover what the loop issues.
func.func @drain_before_loop(%a_ptr: memref<?xf32>, %ub: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cst = arith.constant 0.000000e+00 : f32
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
  pipeline.wait_all %m : !pipeline.mbuf<memref<256xf32, 128>, 2>
  scf.for %t = %c0 to %ub step %c1 {
    pipeline.wait %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2>
    %t1 = arith.addi %t, %c1 : index
    pipeline.wait %m[%t1] : !pipeline.mbuf<memref<256xf32, 128>, 2>
    %s1 = pipeline.slot %m[%t1] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
    %src = memref.reinterpret_cast %a_ptr to offset: [%t1], sizes: [256], strides: [1]
      : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
    // expected-error @+1 {{transfer is never drained: no pipeline.wait_all on the buffer after it}}
    pipeline.transfer %src, %s1 : memref<256xf32, strided<[1], offset: ?>> to memref<256xf32, 128>
    %buf = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
    linalg.fill ins(%cst : f32) outs(%buf : memref<256xf32, 128>)
  }
  return
}

// -----

// R7: a pipeline nested in another loop drains at the bottom of the outer body,
// so the drain sits in the same loop as the transfers it covers.
func.func @drain_inside_loop(%a_ptr: memref<?xf32>, %ub: index, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cst = arith.constant 0.000000e+00 : f32
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
  scf.for %o = %c0 to %n step %c1 {
    scf.for %t = %c0 to %ub step %c1 {
      pipeline.wait %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2>
      %t1 = arith.addi %t, %c1 : index
      pipeline.wait %m[%t1] : !pipeline.mbuf<memref<256xf32, 128>, 2>
      %s1 = pipeline.slot %m[%t1] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
      %src = memref.reinterpret_cast %a_ptr to offset: [%t1], sizes: [256], strides: [1]
        : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
      pipeline.transfer %src, %s1 : memref<256xf32, strided<[1], offset: ?>> to memref<256xf32, 128>
      %buf = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
      linalg.fill ins(%cst : f32) outs(%buf : memref<256xf32, 128>)
    }
    pipeline.wait_all %m : !pipeline.mbuf<memref<256xf32, 128>, 2>
  }
  return
}

// -----

// R7: a drain that sits deeper in the loop nest than the transfer is not
// accepted: it only runs when the inner loop does, so the transfer may still
// be in flight when the kernel returns.
func.func @drain_deeper_than_transfer(%a_ptr: memref<?xf32>, %ub: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cst = arith.constant 0.000000e+00 : f32
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
  %s0 = pipeline.slot %m[%c0] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
  %src = memref.reinterpret_cast %a_ptr to offset: [%c0], sizes: [256], strides: [1]
    : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
  // expected-error @+1 {{transfer is never drained: no pipeline.wait_all on the buffer after it}}
  pipeline.transfer %src, %s0 : memref<256xf32, strided<[1], offset: ?>> to memref<256xf32, 128>
  scf.for %j = %c0 to %ub step %c1 {
    pipeline.wait %m[%c0] : !pipeline.mbuf<memref<256xf32, 128>, 2>
    %buf = pipeline.slot %m[%c0] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
    linalg.fill ins(%cst : f32) outs(%buf : memref<256xf32, 128>)
    pipeline.wait_all %m : !pipeline.mbuf<memref<256xf32, 128>, 2>
  }
  return
}

// -----

// Slot identity is normalized modulo the depth: at depth 2, %t + 2 is the same
// slot as %t, so this wait does fence the read.
func.func @congruent_offset(%lb: index, %ub: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
  scf.for %t = %lb to %ub step %c1 {
    %t2 = arith.addi %t, %c2 : index
    pipeline.wait %m[%t2] : !pipeline.mbuf<memref<256xf32, 128>, 2>
    %buf = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
    %v = memref.load %buf[%c0] : memref<256xf32, 128>
  }
  pipeline.wait_all %m : !pipeline.mbuf<memref<256xf32, 128>, 2>
  return
}

// -----

// ... while %t + 1 is the other slot, so it does not.
func.func @incongruent_offset(%lb: index, %ub: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
  scf.for %t = %lb to %ub step %c1 {
    %t1 = arith.addi %t, %c1 : index
    pipeline.wait %m[%t1] : !pipeline.mbuf<memref<256xf32, 128>, 2>
    %buf = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
    // expected-error @+1 {{slot read is not dominated by a pipeline.wait on the same slot}}
    %v = memref.load %buf[%c0] : memref<256xf32, 128>
  }
  pipeline.wait_all %m : !pipeline.mbuf<memref<256xf32, 128>, 2>
  return
}

// -----

// The priming write into a never-touched slot needs no fence, so the prologue
// of an expanded pipeline is accepted without one, and neither does the fill
// that zeroes the tile the prefetch is about to overwrite.
func.func @priming_write_needs_no_fence(%a_ptr: memref<?xf32>, %lb: index, %ub: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cst = arith.constant 0.000000e+00 : f32
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
  %has_work = arith.cmpi sgt, %ub, %c0 : index
  scf.if %has_work {
    %s0 = pipeline.slot %m[%c0] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
    %src0 = memref.reinterpret_cast %a_ptr to offset: [%lb], sizes: [256], strides: [1]
      : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
    pipeline.transfer %src0, %s0 : memref<256xf32, strided<[1], offset: ?>> to memref<256xf32, 128>
  }
  scf.for %t = %c0 to %ub step %c1 {
    pipeline.wait %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2>
    %t1 = arith.addi %t, %c1 : index
    pipeline.wait %m[%t1] : !pipeline.mbuf<memref<256xf32, 128>, 2>
    %in_range = arith.cmpi slt, %t1, %ub : index
    scf.if %in_range {
      %s1 = pipeline.slot %m[%t1] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
      %off = arith.addi %lb, %t1 : index
      %src1 = memref.reinterpret_cast %a_ptr to offset: [%off], sizes: [256], strides: [1]
        : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
      pipeline.transfer %src1, %s1 : memref<256xf32, strided<[1], offset: ?>> to memref<256xf32, 128>
    }
    %buf = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
    linalg.fill ins(%cst : f32) outs(%buf : memref<256xf32, 128>)
  }
  pipeline.wait_all %m : !pipeline.mbuf<memref<256xf32, 128>, 2>
  return
}
