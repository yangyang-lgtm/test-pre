// RUN: privateuse-opt %s --privateuse-lower-slot-addressing -split-input-file -verify-diagnostics | FileCheck %s

// Stage 1 of the lowering: slot addressing goes away, the fences stay. Every
// slot becomes an arith.select over the memrefs pipeline.alloc used to hide, and
// the transfer keeps the (buffer, tile index) pair it used to read off the
// slot operand.

// CHECK-LABEL: func.func @depth2
// CHECK: %[[S0:.*]] = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
// CHECK: %[[S1:.*]] = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
// CHECK: %[[M:.*]] = pipeline.slots(%[[S0]], %[[S1]])
// CHECK: scf.for %[[T:.*]] = %{{.*}} to %{{.*}} step %{{.*}} {
// CHECK:   pipeline.wait %[[M]][%[[T]]]
// CHECK:   %[[T1:.*]] = arith.addi %[[T]]
// CHECK:   %[[I1:.*]] = arith.remui %[[T1]]
// CHECK:   %[[EQ1:.*]] = arith.cmpi eq, %[[I1]]
// CHECK:   %[[BUF1:.*]] = arith.select %[[EQ1]], %[[S1]], %[[S0]]
// CHECK:   pipeline.slot_transfer %{{.*}}, %[[BUF1]] on %[[M]][%[[T1]]]
// CHECK:   %[[I0:.*]] = arith.remui %[[T]]
// CHECK:   %[[EQ0:.*]] = arith.cmpi eq, %[[I0]]
// CHECK:   %[[BUF0:.*]] = arith.select %[[EQ0]], %[[S1]], %[[S0]]
// CHECK:   linalg.fill ins(%{{.*}} : f32) outs(%[[BUF0]]
// CHECK: }
// CHECK: pipeline.wait_all %[[M]]
func.func @depth2(%a_ptr: memref<?xf32>, %ub: index) {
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
    pipeline.transfer %src, %s1 : memref<256xf32, strided<[1], offset: ?>> to memref<256xf32, 128>
    %buf = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
    linalg.fill ins(%cst : f32) outs(%buf : memref<256xf32, 128>)
  }
  pipeline.wait_all %m : !pipeline.mbuf<memref<256xf32, 128>, 2>
  return
}

// -----

// At depth 3 the chain is two selects, slot 0 staying the default arm.

// CHECK-LABEL: func.func @depth3
// CHECK: %[[S0:.*]] = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
// CHECK: %[[S1:.*]] = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
// CHECK: %[[S2:.*]] = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
// CHECK: %[[M3:.*]] = pipeline.slots(%[[S0]], %[[S1]], %[[S2]])
// CHECK: %[[I:.*]] = arith.remui %[[T:.*]]
// CHECK: %[[EQ1:.*]] = arith.cmpi eq, %[[I]]
// CHECK: %[[SEL1:.*]] = arith.select %[[EQ1]], %[[S1]], %[[S0]]
// CHECK: %[[EQ2:.*]] = arith.cmpi eq, %[[I]]
// CHECK: %[[SEL2:.*]] = arith.select %[[EQ2]], %[[S2]], %[[SEL1]]
// CHECK: linalg.fill ins(%{{.*}} : f32) outs(%[[SEL2]]
func.func @depth3(%lb: index, %ub: index) {
  %c1 = arith.constant 1 : index
  %cst = arith.constant 0.000000e+00 : f32
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 3>
  scf.for %t = %lb to %ub step %c1 {
    pipeline.wait %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 3>
    %buf = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 3> -> memref<256xf32, 128>
    linalg.fill ins(%cst : f32) outs(%buf : memref<256xf32, 128>)
  }
  pipeline.wait_all %m : !pipeline.mbuf<memref<256xf32, 128>, 3>
  return
}

// -----

// A store keeps the slot on the src side, so the operands stay in src, dst
// order and only the slot side becomes a select.

// CHECK-LABEL: func.func @store_from_slot
// CHECK: %[[MS:.*]] = pipeline.slots
// CHECK: %[[BUFS:.*]] = arith.select
// CHECK: pipeline.slot_transfer %[[BUFS]], %{{.*}} on %[[MS]][%{{.*}}]
func.func @store_from_slot(%lb: index, %ub: index) {
  %c1 = arith.constant 1 : index
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
  scf.for %t = %lb to %ub step %c1 {
    pipeline.wait %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2>
    %buf = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
    %out = memref.alloc() : memref<256xf32>
    pipeline.transfer %buf, %out : memref<256xf32, 128> to memref<256xf32>
  }
  pipeline.wait_all %m : !pipeline.mbuf<memref<256xf32, 128>, 2>
  return
}

// -----

// A transfer that touches a view of the slot keeps the fence reachable: the
// slot still becomes a select, and the view keeps pointing at it.

// CHECK-LABEL: func.func @view_of_slot
// CHECK: %[[MS:.*]] = pipeline.slots
// CHECK: %[[BUF:.*]] = arith.select
// CHECK: %[[VIEW:.*]] = memref.subview %[[BUF]]
// CHECK: pipeline.slot_transfer %{{.*}}, %[[VIEW]] on %[[MS]][%{{.*}}]
func.func @view_of_slot(%a_ptr: memref<?xf32>, %lb: index, %ub: index, %n: index) {
  %c1 = arith.constant 1 : index
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
  scf.for %t = %lb to %ub step %c1 {
    %buf = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
    %view = memref.subview %buf[0] [%n] [1] : memref<256xf32, 128> to memref<?xf32, strided<[1]>, 128>
    %src = memref.reinterpret_cast %a_ptr to offset: [%t], sizes: [256], strides: [1]
      : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
    pipeline.transfer %src, %view : memref<256xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1]>, 128>
  }
  return
}

// -----

// One fence cannot order two slots, so the buffer-to-buffer copy has to be
// rejected here rather than silently picking a side.
func.func @both_sides_slots() {
  %c0 = arith.constant 0 : index
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
  %n = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 64>, 2>
  %a = pipeline.slot %m[%c0] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
  %b = pipeline.slot %n[%c0] : !pipeline.mbuf<memref<256xf32, 64>, 2> -> memref<256xf32, 64>
  // expected-error @+1 {{has a pipeline.slot on both sides, which one fence cannot express}}
  pipeline.transfer %a, %b : memref<256xf32, 128> to memref<256xf32, 64>
  return
}

// -----

// pipeline.alloc has no operands to bind a dynamic dimension to.
func.func @dynamic_slot() {
  // expected-error @+1 {{slot type must have a static shape, got 'memref<?xf32, 128>'}}
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<?xf32, 128>, 2>
  return
}
