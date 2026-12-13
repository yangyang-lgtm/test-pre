// RUN: privateuse-opt %s -verify-diagnostics -split-input-file

// Local rules R1-R4 and pipeline-region rules R8-R13. Each case is IR that
// looks plausible but breaks one rule, so the dialect rejects it at parse time
// rather than letting a wrong schedule reach the backend.

// R4: a depth-1 buffer does not rotate at all.
func.func @depth_too_small() {
  // expected-error @+1 {{depth must be at least 2, got 1}}
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 1>
  return
}

// -----

// R4: a slot has to be a buffer, not a scalar.
func.func @slot_not_a_memref() {
  // expected-error @+1 {{expected a memref slot type, got 'f32'}}
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<f32, 2>
  return
}

// -----

// R1: a transfer with no slot on either side cannot be tied to a fence.
func.func @transfer_without_slot(%g: memref<256xf32>, %l: memref<256xf32, 128>) {
  // expected-error @+1 {{at least one of src and dst must belong to a pipeline.slot}}
  pipeline.transfer %g, %l : memref<256xf32> to memref<256xf32, 128>
  return
}

// -----

// R2: a same-space copy is a local move, not a DMA, and must not be scheduled
// as one.
func.func @transfer_within_one_space(%lb: index, %ub: index) {
  %c1 = arith.constant 1 : index
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
  scf.for %t = %lb to %ub step %c1 {
    %s = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
    %l = memref.alloc() : memref<256xf32, 128>
    // expected-error @+1 {{src and dst must live in different memory spaces, both are in space 128}}
    pipeline.transfer %l, %s : memref<256xf32, 128> to memref<256xf32, 128>
  }
  return
}

// -----

// R3: indexing a slot with a raw induction variable whose step is not 1 maps
// consecutive iterations onto the same slot, so nothing rotates.
func.func @raw_induction_var(%lb: index, %ub: index) {
  %c32 = arith.constant 32 : index
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
  scf.for %iv = %lb to %ub step %c32 {
    // expected-error @+1 {{index must be a constant, a unit-step scf.for or pumem.for induction variable, a pipeline.software_pipeline %t argument, or one of those plus a constant}}
    %s = pipeline.slot %m[%iv] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
  }
  return
}

// -----

// R3: an opaque index value gives no way to relate two slot accesses.
func.func @opaque_index(%idx: index) {
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
  // expected-error @+1 {{index must be a constant, a unit-step scf.for or pumem.for induction variable, a pipeline.software_pipeline %t argument, or one of those plus a constant}}
  %s = pipeline.slot %m[%idx] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
  return
}

// -----

// R3: the slot result must have the slot memref type, otherwise consumers
// silently see a different shape.
func.func @slot_result_type(%lb: index, %ub: index) {
  %c1 = arith.constant 1 : index
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
  scf.for %t = %lb to %ub step %c1 {
    // expected-error @+1 {{result type must match the slot type 'memref<256xf32, 128>'}}
    %s = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<128xf32, 128>
  }
  return
}

// -----

// R8: both regions must start with the tile number and the raw induction
// variable, because that is what the slot index and the address math key off.
func.func @missing_tile_arg(%lb: index, %ub: index) {
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
  // expected-error @+1 {{fetch and consume must start with (%t: index, %iv: index)}}
  pipeline.software_pipeline %lb to %ub step %lb
    buffers(%m : !pipeline.mbuf<memref<256xf32, 128>, 2>)
    fetch(%iv: index) {
      %dst = pipeline.slot %m[%iv] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
      %src = memref.alloc() : memref<256xf32>
      pipeline.transfer %src, %dst : memref<256xf32> to memref<256xf32, 128>
    }
    consume(%t: index, %iv: index) {
      %buf = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
    }
  return
}

// -----

// R9: the schedule belongs to the op, so a hand-placed wait inside a region
// would be silently dropped or double-counted on expansion.
func.func @wait_inside_region(%lb: index, %ub: index) {
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
  // expected-error @+1 {{regions must not contain pipeline.wait or pipeline.wait_all; the schedule belongs to the op}}
  pipeline.software_pipeline %lb to %ub step %lb
    buffers(%m : !pipeline.mbuf<memref<256xf32, 128>, 2>)
    fetch(%t: index, %iv: index) {
      %dst = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
      %src = memref.alloc() : memref<256xf32>
      pipeline.transfer %src, %dst : memref<256xf32> to memref<256xf32, 128>
      pipeline.wait %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2>
    }
    consume(%t: index, %iv: index) {
      %buf = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
    }
  return
}

// -----

// R10: prefetching into %t + 1 instead of %t makes the prologue fill a
// different slot than the body reads -- the leaf-form rules cannot see this,
// since every access is still fenced.
func.func @fetch_into_wrong_slot(%lb: index, %ub: index) {
  %c1 = arith.constant 1 : index
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
  pipeline.software_pipeline %lb to %ub step %lb
    buffers(%m : !pipeline.mbuf<memref<256xf32, 128>, 2>)
    fetch(%t: index, %iv: index) {
      %next = arith.addi %t, %c1 : index
      %dst = pipeline.slot %m[%next] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
      %src = memref.alloc() : memref<256xf32>
      // expected-error @+1 {{fetch must load into slot B[%t] exactly}}
      pipeline.transfer %src, %dst : memref<256xf32> to memref<256xf32, 128>
    }
    consume(%t: index, %iv: index) {
      %buf = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
    }
  return
}

// -----

// R11: consuming a slot other than %t reads data the prologue never filled.
func.func @consume_wrong_slot(%lb: index, %ub: index) {
  %c1 = arith.constant 1 : index
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
  pipeline.software_pipeline %lb to %ub step %lb
    buffers(%m : !pipeline.mbuf<memref<256xf32, 128>, 2>)
    fetch(%t: index, %iv: index) {
      %dst = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
      %src = memref.alloc() : memref<256xf32>
      pipeline.transfer %src, %dst : memref<256xf32> to memref<256xf32, 128>
    }
    consume(%t: index, %iv: index) {
      %next = arith.addi %t, %c1 : index
      // expected-error @+1 {{consume must read slot B[%t] exactly}}
      %buf = pipeline.slot %m[%next] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
    }
  return
}

// -----

// R12: a transfer in `consume` whose source is not the tile slot would write
// the wrong tile out, or refill the slot the compute is still reading.
func.func @store_not_from_slot(%lb: index, %ub: index) {
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
  pipeline.software_pipeline %lb to %ub step %lb
    buffers(%m : !pipeline.mbuf<memref<256xf32, 128>, 2>)
    fetch(%t: index, %iv: index) {
      %dst = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
      %src = memref.alloc() : memref<256xf32>
      pipeline.transfer %src, %dst : memref<256xf32> to memref<256xf32, 128>
    }
    consume(%t: index, %iv: index) {
      %buf = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
      %out = memref.alloc() : memref<256xf32>
      // expected-error @+1 {{consume must store from slot B[%t] exactly}}
      pipeline.transfer %out, %buf : memref<256xf32> to memref<256xf32, 128>
    }
  return
}

// -----

// R13: two allocations of the same type are still two different buffers, so a
// slot of the unlisted one would never be fenced.
func.func @unlisted_buffer(%lb: index, %ub: index) {
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
  %n = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
  pipeline.software_pipeline %lb to %ub step %lb
    buffers(%m : !pipeline.mbuf<memref<256xf32, 128>, 2>)
    fetch(%t: index, %iv: index) {
      // expected-error @+1 {{references a buffer not listed in the pipeline buffers}}
      %dst = pipeline.slot %n[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
      %src = memref.alloc() : memref<256xf32>
      pipeline.transfer %src, %dst : memref<256xf32> to memref<256xf32, 128>
    }
    consume(%t: index, %iv: index) {
      %buf = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
    }
  return
}

// -----

// R13: buffers of different depths cannot share one schedule, because the
// number of fences per iteration is fixed by the depth.
func.func @mixed_depth(%lb: index, %ub: index) {
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
  %n = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 3>
  // expected-error @+1 {{all buffers must have the same depth}}
  pipeline.software_pipeline %lb to %ub step %lb
    buffers(%m, %n : !pipeline.mbuf<memref<256xf32, 128>, 2>, !pipeline.mbuf<memref<256xf32, 128>, 3>)
    fetch(%t: index, %iv: index) {
      %dst = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
      %src = memref.alloc() : memref<256xf32>
      pipeline.transfer %src, %dst : memref<256xf32> to memref<256xf32, 128>
    }
    consume(%t: index, %iv: index) {
      %buf = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
    }
  return
}

// -----

// R13: the prefetch of iteration t writes slot (t + distance) mod depth, which
// must never be the slot that iteration consumes.
func.func @distance_out_of_range(%lb: index, %ub: index) {
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
  // expected-error @+1 {{distance must be in [1, depth - 1], got 2 for depth 2}}
  pipeline.software_pipeline %lb to %ub step %lb
    buffers(%m : !pipeline.mbuf<memref<256xf32, 128>, 2>)
    fetch(%t: index, %iv: index) {
      %dst = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
      %src = memref.alloc() : memref<256xf32>
      pipeline.transfer %src, %dst : memref<256xf32> to memref<256xf32, 128>
    }
    consume(%t: index, %iv: index) {
      %buf = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
    } {distance = 2 : i64}
  return
}

// -----

// R3: a pumem.for induction variable with a non-unit step is no more a tile
// number than its scf.for counterpart.
func.func @raw_pumem_induction_var(%lb: index, %ub: index) {
  %c32 = arith.constant 32 : index
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
  pumem.for %iv = %lb to %ub step %c32 {
    // expected-error @+1 {{index must be a constant, a unit-step scf.for or pumem.for induction variable, a pipeline.software_pipeline %t argument, or one of those plus a constant}}
    %s = pipeline.slot %m[%iv] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
  }
  return
}
