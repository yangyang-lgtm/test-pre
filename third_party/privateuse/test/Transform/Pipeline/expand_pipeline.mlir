// RUN: privateuse-opt %s --privateuse-expand-pipeline --privateuse-verify-fences | FileCheck %s

// The op owns the schedule, so the expansion is fully determined: `distance`
// prologue fetches, a guarded prefetch of tile t + distance fenced by the slot
// it reuses, then the wait on the tile this iteration consumes, and one drain
// per buffer. The second pass in the RUN line is the point of the exercise --
// the emitted schedule has to satisfy R5-R7 without any hand-written help.

// CHECK-LABEL: func.func @depth2
// CHECK: %[[M:.*]] = pipeline.alloc
// CHECK: %[[C0:.*]] = arith.constant 0 : index
// CHECK: %[[C1:.*]] = arith.constant 1 : index
// CHECK: %[[SPAN:.*]] = arith.subi
// CHECK: %[[TRIP:.*]] = arith.ceildivsi %[[SPAN]]
// CHECK: %[[T0:.*]] = arith.constant 0 : index
// CHECK: %[[G0:.*]] = arith.cmpi slt, %[[T0]], %[[TRIP]]
// CHECK: scf.if %[[G0]] {
// CHECK:   %[[S0:.*]] = pipeline.slot %[[M]][%[[T0]]]
// CHECK:   pipeline.transfer %{{.*}}, %[[S0]]
// CHECK: }
// CHECK: scf.for %[[T:.*]] = %[[C0]] to %[[TRIP]] step %[[C1]] {
// CHECK:   %[[TNEXT:.*]] = arith.addi %[[T]]
// CHECK:   pipeline.wait %[[M]][%[[TNEXT]]]
// CHECK:   %[[G:.*]] = arith.cmpi slt, %[[TNEXT]], %[[TRIP]]
// CHECK:   scf.if %[[G]] {
// CHECK:     %[[S1:.*]] = pipeline.slot %[[M]][%[[TNEXT]]]
// CHECK:     pipeline.transfer %{{.*}}, %[[S1]]
// CHECK:   }
// CHECK:   pipeline.wait %[[M]][%[[T]]]
// CHECK:   %[[BUF:.*]] = pipeline.slot %[[M]][%[[T]]]
// CHECK:   linalg.fill ins(%{{.*}} : f32) outs(%[[BUF]]
// CHECK: }
// CHECK: pipeline.wait_all %[[M]]
// CHECK: return
func.func @depth2(%a_ptr: memref<?xf32>, %lb: index, %ub: index, %step: index) {
  %cst = arith.constant 0.000000e+00 : f32
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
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
      linalg.fill ins(%cst : f32) outs(%buf : memref<256xf32, 128>)
    }
  return
}

// -----

// At depth 3 the prologue fills two slots and the prefetch runs two tiles ahead,
// so the reuse slot of the previous iteration is %t + 2.

// CHECK-LABEL: func.func @depth3
// CHECK: %[[M3:.*]] = pipeline.alloc
// CHECK: %[[LB3:.*]] = arith.constant 0 : index
// CHECK: %[[STEP3:.*]] = arith.constant 1 : index
// CHECK: %[[TRIP3:.*]] = arith.ceildivsi
// CHECK: %[[P0:.*]] = arith.constant 0 : index
// CHECK: scf.if %{{.*}} {
// CHECK:   pipeline.slot %[[M3]][%[[P0]]]
// CHECK: }
// CHECK: %[[P1:.*]] = arith.constant 1 : index
// CHECK: scf.if %{{.*}} {
// CHECK:   pipeline.slot %[[M3]][%[[P1]]]
// CHECK: }
// CHECK: scf.for %[[T3:.*]] = %[[LB3]] to %[[TRIP3]] step %[[STEP3]] {
// CHECK:   %[[TNEXT3:.*]] = arith.addi %[[T3]]
// CHECK:   pipeline.wait %[[M3]][%[[TNEXT3]]]
// CHECK:   scf.if %{{.*}} {
// CHECK:     pipeline.slot %[[M3]][%[[TNEXT3]]]
// CHECK:   }
// CHECK:   pipeline.wait %[[M3]][%[[T3]]]
// CHECK: }
// CHECK: pipeline.wait_all %[[M3]]
func.func @depth3(%a_ptr: memref<?xf32>, %lb: index, %ub: index, %step: index) {
  %cst = arith.constant 0.000000e+00 : f32
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 3>
  pipeline.software_pipeline %lb to %ub step %step
    buffers(%m : !pipeline.mbuf<memref<256xf32, 128>, 3>)
    fetch(%t: index, %iv: index) {
      %src = memref.reinterpret_cast %a_ptr to offset: [%iv], sizes: [256], strides: [1]
        : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
      %dst = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 3> -> memref<256xf32, 128>
      pipeline.transfer %src, %dst : memref<256xf32, strided<[1], offset: ?>> to memref<256xf32, 128>
    }
    consume(%t: index, %iv: index) {
      %buf = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 3> -> memref<256xf32, 128>
      linalg.fill ins(%cst : f32) outs(%buf : memref<256xf32, 128>)
    }
  return
}

// -----

// An explicit distance looks less far ahead: at depth 3 with distance 1 the
// prologue fills a single slot and the reuse fence lands on the tile stored two
// iterations ago, which is what gives the store of one iteration a full
// iteration of compute to overlap with.

// CHECK-LABEL: func.func @distance1
// CHECK: %[[MD:.*]] = pipeline.alloc
// CHECK: %[[CD0:.*]] = arith.constant 0 : index
// CHECK: %[[CD1:.*]] = arith.constant 1 : index
// CHECK: %[[SPAND:.*]] = arith.subi
// CHECK: %[[TRIPD:.*]] = arith.ceildivsi %[[SPAND]]
// CHECK: %[[R0:.*]] = arith.constant 0 : index
// CHECK: scf.if
// CHECK:   pipeline.slot %[[MD]][%[[R0]]]
// CHECK-NOT: scf.if
// CHECK: scf.for %[[TD:.*]] = %{{.*}} to %[[TRIPD]] step %{{.*}} {
// CHECK:   %[[NEXTD:.*]] = arith.addi %[[TD]]
// CHECK:   pipeline.wait %[[MD]][%[[NEXTD]]]
// CHECK:   scf.if
// CHECK:     pipeline.slot %[[MD]][%[[NEXTD]]]
// CHECK:   pipeline.wait %[[MD]][%[[TD]]]
// CHECK:   pipeline.transfer
// CHECK: }
// CHECK: pipeline.wait_all %[[MD]]
func.func @distance1(%a_ptr: memref<?xf32>, %lb: index, %ub: index, %step: index) {
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 3>
  pipeline.software_pipeline %lb to %ub step %step
    buffers(%m : !pipeline.mbuf<memref<256xf32, 128>, 3>)
    fetch(%t: index, %iv: index) {
      %src = memref.reinterpret_cast %a_ptr to offset: [%iv], sizes: [256], strides: [1]
        : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
      %dst = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 3> -> memref<256xf32, 128>
      pipeline.transfer %src, %dst : memref<256xf32, strided<[1], offset: ?>> to memref<256xf32, 128>
    }
    consume(%t: index, %iv: index) {
      %buf = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 3> -> memref<256xf32, 128>
      %out = memref.reinterpret_cast %a_ptr to offset: [%iv], sizes: [256], strides: [1]
        : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
      pipeline.transfer %buf, %out : memref<256xf32, 128> to memref<256xf32, strided<[1], offset: ?>>
    } {distance = 1 : i64}
  return
}

// -----

// Loop-carried state is threaded through `consume` only, so it lands on the
// scf.for iter_args and the store from the tile slot stays fenced by wait %t.

// CHECK-LABEL: func.func @carried
// CHECK: scf.for %[[TC:.*]] = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%[[ACC:.*]] = %{{.*}}) -> (f32) {
// CHECK:   pipeline.wait
// CHECK:   scf.if
// CHECK:   pipeline.wait
// CHECK:   %[[BUF:.*]] = pipeline.slot %{{.*}}[%[[TC]]]
// CHECK:   %[[OUT:.*]] = memref.alloc
// CHECK:   pipeline.transfer %[[BUF]], %[[OUT]]
// CHECK:   %[[NEXT:.*]] = arith.addf %[[ACC]]
// CHECK:   scf.yield %[[NEXT]]
// CHECK: }
// CHECK: pipeline.wait_all
// CHECK: return %{{.*}} : f32
func.func @carried(%lb: index, %ub: index, %step: index, %init: f32) -> f32 {
  %cst = arith.constant 0.000000e+00 : f32
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
  %result = pipeline.software_pipeline %lb to %ub step %step
    buffers(%m : !pipeline.mbuf<memref<256xf32, 128>, 2>)
    init_args(%init) -> (f32)
    fetch(%t: index, %iv: index) {
      %src = memref.alloc() : memref<256xf32>
      %dst = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
      pipeline.transfer %src, %dst : memref<256xf32> to memref<256xf32, 128>
    }
    consume(%t: index, %iv: index, %acc: f32) {
      %buf = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
      %out = memref.alloc() : memref<256xf32>
      pipeline.transfer %buf, %out : memref<256xf32, 128> to memref<256xf32>
      %next = arith.addf %acc, %cst : f32
      pipeline.yield %next : f32
    }
  return %result : f32
}

// -----

// %t counts tiles from zero while %iv is the raw induction variable, so a
// pipeline with a lower bound and a step has to rebuild %iv as lb + t * step
// everywhere it clones a region.

// CHECK-LABEL: func.func @index_mapping
// CHECK: %[[LB:.*]] = arith.constant 4 : index
// CHECK: %[[UB:.*]] = arith.constant 20 : index
// CHECK: %[[STEP:.*]] = arith.constant 3 : index
// CHECK: %[[SPAN:.*]] = arith.subi %[[UB]], %[[LB]]
// CHECK: %[[TRIP:.*]] = arith.ceildivsi %[[SPAN]], %[[STEP]]
// CHECK: %[[P0:.*]] = arith.constant 0 : index
// CHECK: scf.if
// CHECK:   %[[MUL0:.*]] = arith.muli %[[P0]], %[[STEP]]
// CHECK:   %[[IV0:.*]] = arith.addi %[[LB]], %[[MUL0]]
// CHECK:   memref.reinterpret_cast %{{.*}} to offset: [%[[IV0]]]
// CHECK: scf.for %[[T:.*]] = %{{.*}} to %[[TRIP]]
// CHECK:   %[[TNEXT:.*]] = arith.addi %[[T]]
// CHECK:   pipeline.wait %{{.*}}[%[[TNEXT]]]
// CHECK:   scf.if
// CHECK:     %[[MUL1:.*]] = arith.muli %[[TNEXT]], %[[STEP]]
// CHECK:     %[[IV1:.*]] = arith.addi %[[LB]], %[[MUL1]]
// CHECK:     memref.reinterpret_cast %{{.*}} to offset: [%[[IV1]]]
// CHECK:   pipeline.wait %{{.*}}[%[[T]]]
// CHECK:   %[[MUL2:.*]] = arith.muli %[[T]], %[[STEP]]
// CHECK:   %[[IV2:.*]] = arith.addi %[[LB]], %[[MUL2]]
// CHECK:   memref.reinterpret_cast %{{.*}} to offset: [%[[IV2]]]
// CHECK: pipeline.wait_all
func.func @index_mapping(%a_ptr: memref<?xf32>) {
  %lb = arith.constant 4 : index
  %ub = arith.constant 20 : index
  %step = arith.constant 3 : index
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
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
      %out = memref.reinterpret_cast %a_ptr to offset: [%iv], sizes: [256], strides: [1]
        : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
      pipeline.transfer %buf, %out : memref<256xf32, 128> to memref<256xf32, strided<[1], offset: ?>>
    }
  return
}

// -----

// At depth 3 the prologue still fills tile numbers 0 and 1, never the raw
// induction variable.

// CHECK-LABEL: func.func @index_mapping_depth3
// CHECK: %[[LB3:.*]] = arith.constant 1 : index
// CHECK: %[[TRIP3:.*]] = arith.ceildivsi
// CHECK: %[[Q0:.*]] = arith.constant 0 : index
// CHECK: scf.if
// CHECK:   %[[MUL3:.*]] = arith.muli %[[Q0]]
// CHECK:   %[[IV3:.*]] = arith.addi %[[LB3]], %[[MUL3]]
// CHECK:   pipeline.slot %{{.*}}[%[[Q0]]]
// CHECK: %[[Q1:.*]] = arith.constant 1 : index
// CHECK: scf.if
// CHECK:   %[[MUL4:.*]] = arith.muli %[[Q1]]
// CHECK:   %[[IV4:.*]] = arith.addi %[[LB3]], %[[MUL4]]
// CHECK:   pipeline.slot %{{.*}}[%[[Q1]]]
// CHECK: scf.for
// CHECK:   %[[TNEXT3:.*]] = arith.addi %{{.*}}, %{{.*}} : index
// CHECK:   pipeline.wait %{{.*}}[%[[TNEXT3]]]
// CHECK:   pipeline.wait %{{.*}}[%{{.*}}]
// CHECK: pipeline.wait_all
func.func @index_mapping_depth3(%a_ptr: memref<?xf32>) {
  %lb = arith.constant 1 : index
  %ub = arith.constant 10 : index
  %step = arith.constant 2 : index
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 3>
  pipeline.software_pipeline %lb to %ub step %step
    buffers(%m : !pipeline.mbuf<memref<256xf32, 128>, 3>)
    fetch(%t: index, %iv: index) {
      %src = memref.reinterpret_cast %a_ptr to offset: [%iv], sizes: [256], strides: [1]
        : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
      %dst = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 3> -> memref<256xf32, 128>
      pipeline.transfer %src, %dst : memref<256xf32, strided<[1], offset: ?>> to memref<256xf32, 128>
    }
    consume(%t: index, %iv: index) {
      %buf = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 3> -> memref<256xf32, 128>
      %out = memref.reinterpret_cast %a_ptr to offset: [%iv], sizes: [256], strides: [1]
        : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
      pipeline.transfer %buf, %out : memref<256xf32, 128> to memref<256xf32, strided<[1], offset: ?>>
    }
  return
}

// -----

// A pipeline nested in another one is expanded first, so the outer expansion
// clones an already expanded body instead of a dangling handle.

// CHECK-LABEL: func.func @nested
// CHECK: %[[MO:.*]] = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
// CHECK: scf.for
// CHECK:   pipeline.wait %[[MO]]
// CHECK:   %[[MI:.*]] = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
// CHECK:   scf.for
// CHECK:     pipeline.wait %[[MI]]
// CHECK:     pipeline.transfer
// CHECK:   pipeline.wait_all %[[MI]]
// CHECK:   pipeline.transfer
// CHECK: pipeline.wait_all %[[MO]]
// CHECK-NOT: pipeline.software_pipeline
func.func @nested(%a_ptr: memref<?xf32>, %lb: index, %ub: index, %step: index, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %mo = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
  pipeline.software_pipeline %lb to %ub step %step
    buffers(%mo : !pipeline.mbuf<memref<256xf32, 128>, 2>)
    fetch(%t: index, %iv: index) {
      %src = memref.reinterpret_cast %a_ptr to offset: [%iv], sizes: [256], strides: [1]
        : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
      %dst = pipeline.slot %mo[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
      pipeline.transfer %src, %dst : memref<256xf32, strided<[1], offset: ?>> to memref<256xf32, 128>
    }
    consume(%t: index, %iv: index) {
      %outer = pipeline.slot %mo[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
      %mi = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
      pipeline.software_pipeline %c0 to %n step %c1
        buffers(%mi : !pipeline.mbuf<memref<256xf32, 128>, 2>)
        fetch(%it: index, %iiv: index) {
          %isrc = memref.reinterpret_cast %a_ptr to offset: [%iiv], sizes: [256], strides: [1]
            : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
          %idst = pipeline.slot %mi[%it] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
          pipeline.transfer %isrc, %idst : memref<256xf32, strided<[1], offset: ?>> to memref<256xf32, 128>
        }
        consume(%it: index, %iiv: index) {
          %inner = pipeline.slot %mi[%it] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
          %iout = memref.reinterpret_cast %a_ptr to offset: [%iiv], sizes: [256], strides: [1]
            : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
          pipeline.transfer %inner, %iout : memref<256xf32, 128> to memref<256xf32, strided<[1], offset: ?>>
        }
      %out = memref.reinterpret_cast %a_ptr to offset: [%iv], sizes: [256], strides: [1]
        : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
      pipeline.transfer %outer, %out : memref<256xf32, 128> to memref<256xf32, strided<[1], offset: ?>>
    }
  return
}
