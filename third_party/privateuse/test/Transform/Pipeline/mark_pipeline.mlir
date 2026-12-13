// RUN: privateuse-opt %s --privateuse-mark-pipeline -split-input-file | FileCheck %s

// The marking pass turns a loop that loads a local tile, computes on it and
// stores it back into a pipeline.software_pipeline, moving the loads one iteration ahead.
// Anything the pipeline form cannot express has to come out untouched.
//
// A loop that stores out of a rotating tile gets a third slot and a distance
// of one: the store then drains one full iteration after it was issued, which
// is the only way it can overlap the compute. A loop that only loads keeps the
// requested depth and looks as far ahead as that depth allows.

#map = affine_map<(d0) -> (d0)>

// CHECK-LABEL: func.func @load_compute_store
// CHECK: %[[M:.*]] = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 3>
// CHECK: pipeline.software_pipeline %{{.*}} to %{{.*}} step %{{.*}} buffers(%[[M]] : !pipeline.mbuf<memref<256xf32, 128>, 3>) fetch(%[[T:.*]]: index, %[[IV:.*]]: index) {
// CHECK:   %[[SIZE:.*]] = arith.minsi
// CHECK:   %[[SRC:.*]] = memref.reinterpret_cast %arg0 to offset: [%[[IV]]], sizes: [%[[SIZE]]]
// CHECK:   %[[SLOT:.*]] = pipeline.slot %[[M]][%[[T]]] : !pipeline.mbuf<memref<256xf32, 128>, 3> -> memref<256xf32, 128>
// CHECK:   scf.if
// CHECK:     linalg.fill ins(%{{.*}} : f32) outs(%[[SLOT]] : memref<256xf32, 128>)
// CHECK:   %[[SV:.*]] = memref.subview %[[SLOT]]
// CHECK:   pipeline.transfer %[[SRC]], %[[SV]] : memref<?xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1]>, 128>
// CHECK: } consume(%[[T]]: index, %[[IV]]: index) {
// CHECK:   %[[SIZE2:.*]] = arith.minsi
// CHECK:   %[[SLOT2:.*]] = pipeline.slot %[[M]][%[[T]]] : !pipeline.mbuf<memref<256xf32, 128>, 3> -> memref<256xf32, 128>
// CHECK:   linalg.generic
// CHECK:   %[[SV2:.*]] = memref.subview %[[SLOT2]]
// CHECK:   pipeline.transfer %[[SV2]], %{{.*}} : memref<?xf32, strided<[1]>, 128> to memref<?xf32, strided<[1], offset: ?>>
// CHECK: } {distance = 1 : i64}
// CHECK-NOT: scf.for
func.func @load_compute_store(%x: memref<?xf32>, %out: memref<?xf32>, %n: index, %pid: index) {
  %c0 = arith.constant 0 : index
  %c256 = arith.constant 256 : index
  %cst = arith.constant 0.000000e+00 : f32
  %c32 = arith.constant 32 : index
  scf.for %iv = %pid to %n step %c32 {
    %size = arith.minsi %n, %c256 : index
    %src = memref.reinterpret_cast %x to offset: [%iv], sizes: [%size], strides: [1]
      : memref<?xf32> to memref<?xf32, strided<[1], offset: ?>>
    %tile = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
    %partial = arith.cmpi slt, %size, %c256 : index
    scf.if %partial {
      linalg.fill ins(%cst : f32) outs(%tile : memref<256xf32, 128>)
    }
    %sv = memref.subview %tile[0] [%size] [1] : memref<256xf32, 128> to memref<?xf32, strided<[1]>, 128>
    memref.copy %src, %sv : memref<?xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1]>, 128>
    linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]}
      ins(%tile : memref<256xf32, 128>) outs(%tile : memref<256xf32, 128>) {
    ^bb0(%in: f32, %acc: f32):
      %sum = arith.addf %in, %acc : f32
      linalg.yield %sum : f32
    }
    %dst = memref.reinterpret_cast %out to offset: [%iv], sizes: [%size], strides: [1]
      : memref<?xf32> to memref<?xf32, strided<[1], offset: ?>>
    %sv2 = memref.subview %tile[0] [%size] [1] : memref<256xf32, 128> to memref<?xf32, strided<[1]>, 128>
    memref.copy %sv2, %dst : memref<?xf32, strided<[1]>, 128> to memref<?xf32, strided<[1], offset: ?>>
  }
  return
}

// -----

// Loop-carried state is threaded through consume: fetch runs a tile ahead and
// cannot see it, so nothing in fetch may use the carried value.

// CHECK-LABEL: func.func @loop_carried_state
// CHECK: %[[M:.*]] = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
// CHECK: pipeline.software_pipeline %{{.*}} to %{{.*}} step %{{.*}} buffers(%[[M]] : !pipeline.mbuf<memref<256xf32, 128>, 2>) init_args(%{{.*}}) -> (f32)
// CHECK:   fetch(%[[T:.*]]: index, %[[IV:.*]]: index) {
// CHECK:     %[[SRC:.*]] = memref.reinterpret_cast %arg0 to offset: [%[[IV]]]
// CHECK:     %[[SLOT:.*]] = pipeline.slot %[[M]][%[[T]]]
// CHECK:     pipeline.transfer %[[SRC]], %[[SLOT]]
// CHECK:   }
// CHECK:   consume(%[[T]]: index, %[[IV]]: index, %[[ACC:.*]]: f32) {
// CHECK:     %[[SLOT2:.*]] = pipeline.slot %[[M]][%[[T]]]
// CHECK:     %[[LOADED:.*]] = memref.load %[[SLOT2]]
// CHECK:     %[[NEXT:.*]] = arith.addf %[[ACC]], %[[LOADED]]
// CHECK:     pipeline.yield %[[NEXT]] : f32
// CHECK:   }
// CHECK-NOT: scf.for
func.func @loop_carried_state(%x: memref<?xf32>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cst = arith.constant 0.000000e+00 : f32
  scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %cst) -> (f32) {
    %src = memref.reinterpret_cast %x to offset: [%iv], sizes: [256], strides: [1]
      : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
    %tile = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
    memref.copy %src, %tile : memref<256xf32, strided<[1], offset: ?>> to memref<256xf32, 128>
    %loaded = memref.load %tile[%c0] : memref<256xf32, 128>
    %next = arith.addf %acc, %loaded : f32
    scf.yield %next : f32
  }
  return
}

// -----

// A load inside an inner loop belongs to that loop, so the outer loop has
// nothing to prefetch and stays as it was while the inner one is marked.

// CHECK-LABEL: func.func @load_in_inner_loop
// CHECK: scf.for
// CHECK:   %[[M:.*]] = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
// CHECK:   pipeline.software_pipeline
// CHECK:     fetch(%[[T:.*]]: index, %[[IV:.*]]: index) {
// CHECK:       %[[SRC:.*]] = memref.reinterpret_cast %arg0 to offset: [%[[IV]]]
// CHECK:       %[[SLOT:.*]] = pipeline.slot %[[M]][%[[T]]]
// CHECK:       pipeline.transfer %[[SRC]], %[[SLOT]]
// CHECK:     }
// CHECK:     consume(%[[T]]: index, %[[IV]]: index) {
// CHECK:       pipeline.slot %[[M]][%[[T]]]
// CHECK:     }
func.func @load_in_inner_loop(%x: memref<?xf32>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %iv = %c0 to %n step %c1 {
    scf.for %j = %c0 to %c1 step %c1 {
      %src = memref.reinterpret_cast %x to offset: [%j], sizes: [256], strides: [1]
        : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
      %tile = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
      memref.copy %src, %tile : memref<256xf32, strided<[1], offset: ?>> to memref<256xf32, 128>
    }
  }
  return
}

// -----

// Both loops of a nest can be pipelined: the outer one first, then the inner
// one, which ends up inside the outer consume region.

// CHECK-LABEL: func.func @two_levels
// CHECK: %[[MO:.*]] = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 3>
// CHECK: pipeline.software_pipeline
// CHECK:   fetch(%{{.*}}: index, %{{.*}}: index) {
// CHECK:     pipeline.transfer
// CHECK:   }
// CHECK:   consume(%{{.*}}: index, %{{.*}}: index) {
// CHECK:     %[[MI:.*]] = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
// CHECK:     pipeline.software_pipeline
// CHECK:       fetch(%{{.*}}: index, %{{.*}}: index) {
// CHECK:         pipeline.transfer
// CHECK:       }
// CHECK:       consume(%{{.*}}: index, %{{.*}}: index) {
// CHECK:         pipeline.slot %[[MI]]
// CHECK:       }
// CHECK:     pipeline.transfer
// CHECK:   } {distance = 1 : i64}
// CHECK-NOT: scf.for
func.func @two_levels(%x: memref<?xf32>, %n: index, %m: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cst = arith.constant 0.000000e+00 : f32
  scf.for %iv = %c0 to %n step %c1 {
    %src = memref.reinterpret_cast %x to offset: [%iv], sizes: [256], strides: [1]
      : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
    %outer = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
    memref.copy %src, %outer : memref<256xf32, strided<[1], offset: ?>> to memref<256xf32, 128>
    scf.for %j = %c0 to %m step %c1 {
      %isrc = memref.reinterpret_cast %x to offset: [%j], sizes: [256], strides: [1]
        : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
      %inner = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
      memref.copy %isrc, %inner : memref<256xf32, strided<[1], offset: ?>> to memref<256xf32, 128>
      linalg.fill ins(%cst : f32) outs(%inner : memref<256xf32, 128>)
    }
    memref.copy %outer, %src : memref<256xf32, 128> to memref<256xf32, strided<[1], offset: ?>>
  }
  return
}

// -----

// A tile an inner loop carries never leaves the iteration that loaded it, so
// it keeps seeing the slot it was loaded into and the loop still rotates.

// CHECK-LABEL: func.func @tile_carried_by_inner_loop
// CHECK: pipeline.software_pipeline
// CHECK:   fetch
// CHECK:     pipeline.transfer
// CHECK:   consume
// CHECK:     scf.for
// CHECK:       scf.yield
// CHECK:     memref.copy
// CHECK-NOT: scf.for
func.func @tile_carried_by_inner_loop(%x: memref<?xf32>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %iv = %c0 to %n step %c1 {
    %src = memref.reinterpret_cast %x to offset: [%iv], sizes: [256], strides: [1]
      : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
    %tile = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
    memref.copy %src, %tile : memref<256xf32, strided<[1], offset: ?>> to memref<256xf32, 128>
    %carried = scf.for %j = %c0 to %c1 step %c1 iter_args(%t = %tile) -> (memref<256xf32, 128>) {
      scf.yield %t : memref<256xf32, 128>
    }
    memref.copy %carried, %src : memref<256xf32, 128> to memref<256xf32, strided<[1], offset: ?>>
  }
  return
}

// -----

// A tile freed inside the loop cannot rotate: its buffer is allocated once,
// before the pipeline.

// CHECK-LABEL: func.func @tile_freed
// CHECK-NOT: pipeline.
// CHECK: scf.for
func.func @tile_freed(%x: memref<?xf32>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %iv = %c0 to %n step %c1 {
    %src = memref.reinterpret_cast %x to offset: [%iv], sizes: [256], strides: [1]
      : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
    %tile = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
    memref.copy %src, %tile : memref<256xf32, strided<[1], offset: ?>> to memref<256xf32, 128>
    memref.dealloc %tile : memref<256xf32, 128>
  }
  return
}

// -----

// A fetch that needs the state the loop carries cannot run a tile ahead.

// CHECK-LABEL: func.func @fetch_needs_carried_state
// CHECK-NOT: pipeline.
// CHECK: scf.for
func.func @fetch_needs_carried_state(%x: memref<?xf32>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %iv = %c0 to %n step %c1 iter_args(%off = %c0) -> (index) {
    %src = memref.reinterpret_cast %x to offset: [%off], sizes: [256], strides: [1]
      : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
    %tile = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
    memref.copy %src, %tile : memref<256xf32, strided<[1], offset: ?>> to memref<256xf32, 128>
    %next = arith.addi %off, %c1 : index
    scf.yield %next : index
  }
  return
}

// -----

// The number of handles is not budgeted: every loaded tile of the loop gets
// its own rotating buffer.

// CHECK-LABEL: func.func @many_tiles
// CHECK: %[[M0:.*]] = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
// CHECK: %[[M1:.*]] = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
// CHECK: %[[M2:.*]] = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
// CHECK: %[[M3:.*]] = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
// CHECK: %[[M4:.*]] = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
// CHECK: pipeline.software_pipeline {{.*}} buffers(%[[M0]], %[[M1]], %[[M2]], %[[M3]], %[[M4]]
// CHECK-NOT: scf.for
func.func @many_tiles(%x: memref<?xf32>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %iv = %c0 to %n step %c1 {
    %src = memref.reinterpret_cast %x to offset: [%iv], sizes: [256], strides: [1]
      : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
    %t0 = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
    %t1 = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
    %t2 = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
    %t3 = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
    %t4 = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
    memref.copy %src, %t0 : memref<256xf32, strided<[1], offset: ?>> to memref<256xf32, 128>
    memref.copy %src, %t1 : memref<256xf32, strided<[1], offset: ?>> to memref<256xf32, 128>
    memref.copy %src, %t2 : memref<256xf32, strided<[1], offset: ?>> to memref<256xf32, 128>
    memref.copy %src, %t3 : memref<256xf32, strided<[1], offset: ?>> to memref<256xf32, 128>
    memref.copy %src, %t4 : memref<256xf32, strided<[1], offset: ?>> to memref<256xf32, 128>
  }
  return
}

// -----

// -----

// A loop that counts in i32 keeps counting in i32: the pipeline casts the
// bounds to index and casts %iv back inside both regions, because the body
// still does its address math on the i32 induction variable.

// CHECK-LABEL: func.func @integer_bounds
// CHECK: arith.index_cast %{{.*}} : i32 to index
// CHECK: arith.index_cast %{{.*}} : i32 to index
// CHECK: %[[LB:.*]] = arith.index_cast %{{.*}} : i32 to index
// CHECK: pipeline.software_pipeline %[[LB]] to %{{.*}} step %{{.*}} buffers(%{{.*}} : !pipeline.mbuf<memref<256xf32, 128>, 2>) init_args(%{{.*}}) -> (f32) fetch(%[[T:.*]]: index, %[[IV:.*]]: index) {
// CHECK:   %[[IV32:.*]] = arith.index_cast %[[IV]] : index to i32
// CHECK:   pipeline.transfer
// CHECK: } consume(%[[T2:.*]]: index, %[[IV2:.*]]: index, %[[ACC:.*]]: f32) {
// CHECK:   %[[IV32B:.*]] = arith.index_cast %[[IV2]] : index to i32
// CHECK:   pipeline.slot %{{.*}}[%[[T2]]]
// CHECK:   pipeline.yield
// CHECK: }
// CHECK-NOT: scf.for
func.func @integer_bounds(%a_ptr: memref<?xf32>, %lb: i32, %ub: i32, %step: i32, %init: f32) -> f32 {
  %r = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (f32) : i32 {
    %ivx = arith.index_cast %iv : i32 to index
    %src = memref.reinterpret_cast %a_ptr to offset: [%ivx], sizes: [256], strides: [1]
      : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
    %tile = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
    memref.copy %src, %tile : memref<256xf32, strided<[1], offset: ?>> to memref<256xf32, 128>
    %loaded = memref.load %tile[%ivx] : memref<256xf32, 128>
    %next = arith.addf %acc, %loaded : f32
    scf.yield %next : f32
  }
  return %r : f32
}

// -----

// A local move between two tiles stays a synchronous memref.copy: it is not a
// DMA, and pretending otherwise would hand the schedule a transfer it cannot
// order.

// CHECK-LABEL: func.func @local_move_stays_synchronous
// CHECK: pipeline.software_pipeline
// CHECK:   pipeline.transfer
// CHECK:   memref.copy %{{.*}}, %{{.*}} : memref<256xf32, 128> to memref<256xf32, 128>
// CHECK: }
func.func @local_move_stays_synchronous(%x: memref<?xf32>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %iv = %c0 to %n step %c1 {
    %src = memref.reinterpret_cast %x to offset: [%iv], sizes: [256], strides: [1]
      : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
    %tile = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
    %scratch = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
    memref.copy %src, %tile : memref<256xf32, strided<[1], offset: ?>> to memref<256xf32, 128>
    memref.copy %tile, %scratch : memref<256xf32, 128> to memref<256xf32, 128>
    memref.copy %scratch, %src : memref<256xf32, 128> to memref<256xf32, strided<[1], offset: ?>>
  }
  return
}
