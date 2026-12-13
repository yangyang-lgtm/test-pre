// RUN: privateuse-opt %s | privateuse-opt | FileCheck %s

// Every op parses, verifies and prints back to the same form, including the
// two-region pipeline with its %t / %iv arguments and the init_args / yield
// threading through `consume` only.

// CHECK-LABEL: func.func @pipeline
// CHECK: %[[M:.*]] = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
// CHECK: pipeline.software_pipeline %{{.*}} to %{{.*}} step %{{.*}} buffers(%[[M]] : !pipeline.mbuf<memref<256xf32, 128>, 2>) fetch(%[[T:.*]]: index, %[[IV:.*]]: index) {
// CHECK:   %[[SRC:.*]] = memref.reinterpret_cast
// CHECK:   %[[DST:.*]] = pipeline.slot %[[M]][%[[T]]] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
// CHECK:   pipeline.transfer %[[SRC]], %[[DST]] : memref<256xf32, strided<[1], offset: ?>> to memref<256xf32, 128>
// CHECK: } consume(%[[T]]: index, %[[IV]]: index) {
// CHECK:   %[[BUF:.*]] = pipeline.slot %[[M]][%[[T]]] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
// CHECK:   linalg.fill ins(%{{.*}} : f32) outs(%[[BUF]] : memref<256xf32, 128>)
// CHECK: }
// CHECK: return
func.func @pipeline(%a_ptr: memref<?xf32>, %lb: index, %ub: index, %step: index) {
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

// CHECK-LABEL: func.func @carried
// CHECK: pipeline.software_pipeline %{{.*}} to %{{.*}} step %{{.*}} buffers(%{{.*}} : !pipeline.mbuf<memref<256xf32, 128>, 2>) init_args(%[[INIT:.*]]) -> (f32) fetch(%{{.*}}: index, %{{.*}}: index) {
// CHECK: } consume(%{{.*}}: index, %{{.*}}: index, %[[ACC:.*]]: f32) {
// CHECK:   pipeline.yield %{{.*}} : f32
// CHECK: }
func.func @carried(%lb: index, %ub: index, %step: index, %init: f32) {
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
      linalg.fill ins(%cst : f32) outs(%buf : memref<256xf32, 128>)
      %next = arith.addf %acc, %cst : f32
      pipeline.yield %next : f32
    }
  return
}

// The fences outlive scf-to-pumem, so a unit-step pumem.for induction variable
// is a tile number just like its scf.for counterpart.

// CHECK-LABEL: func.func @pumem_loop
// CHECK: %[[M:.*]] = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
// CHECK: pumem.for %[[T:.*]] = %{{.*}} to %{{.*}} step %{{.*}} {
// CHECK:   pipeline.wait %[[M]][%[[T]]] : !pipeline.mbuf<memref<256xf32, 128>, 2>
// CHECK:   %[[BUF:.*]] = pipeline.slot %[[M]][%[[T]]] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
// CHECK: }
// CHECK: pipeline.wait_all %[[M]]
func.func @pumem_loop(%lb: index, %ub: index) {
  %c1 = arith.constant 1 : index
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
  pumem.for %t = %lb to %ub step %c1 {
    pipeline.wait %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2>
    %buf = pipeline.slot %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
  }
  pipeline.wait_all %m : !pipeline.mbuf<memref<256xf32, 128>, 2>
  return
}

// A transfer normally touches a view of the slot rather than the slot itself,
// and the fence has to find the slot through it.

// CHECK-LABEL: func.func @view_of_slot
// CHECK: %[[MBUF:.*]] = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
// CHECK: %[[SLOT:.*]] = pipeline.slot %[[MBUF]][%{{.*}}] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
// CHECK: %[[VIEW:.*]] = memref.subview %[[SLOT]]
// CHECK: pipeline.transfer %{{.*}}, %[[VIEW]] : memref<256xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1]>, 128>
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
