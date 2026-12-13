// RUN: privateuse-opt %s --privateuse-close-buffer-lifetimes -split-input-file | FileCheck %s

// A buffer is freed right after the last operation that can touch it, however
// that memory is reached: directly, through a view or a select, or through the
// fences of a rotating buffer.

// CHECK-LABEL: func.func @after_last_use
// CHECK: %[[BUF:.*]] = memref.alloc
// CHECK: linalg.fill
// CHECK: %[[V:.*]] = memref.load %[[BUF]]
// CHECK-NEXT: memref.dealloc %[[BUF]]
// CHECK-NEXT: memref.store %[[V]]
func.func @after_last_use(%out: memref<?xf32>) {
  %c0 = arith.constant 0 : index
  %cst = arith.constant 0.000000e+00 : f32
  %buf = memref.alloc() {alignment = 64 : i64} : memref<16xf32, 128>
  linalg.fill ins(%cst : f32) outs(%buf : memref<16xf32, 128>)
  %v = memref.load %buf[%c0] : memref<16xf32, 128>
  memref.store %v, %out[%c0] : memref<?xf32>
  return
}

// -----

// A use inside a loop is lifted to the loop itself, so the buffer is freed once
// the loop is done with it rather than once per iteration.

// CHECK-LABEL: func.func @used_in_loop
// CHECK: %[[BUF:.*]] = memref.alloc
// CHECK: scf.for
// CHECK:   linalg.fill ins(%{{.*}} : f32) outs(%[[BUF]]
// CHECK: }
// CHECK-NEXT: memref.dealloc %[[BUF]]
func.func @used_in_loop(%ub: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cst = arith.constant 0.000000e+00 : f32
  %buf = memref.alloc() {alignment = 64 : i64} : memref<16xf32, 128>
  scf.for %t = %c0 to %ub step %c1 {
    linalg.fill ins(%cst : f32) outs(%buf : memref<16xf32, 128>)
  }
  return
}

// -----

// CHECK-LABEL: func.func @derived
// CHECK: %[[A:.*]] = memref.alloc
// CHECK: %[[B:.*]] = memref.alloc
// CHECK: %[[SEL:.*]] = arith.select %{{.*}}, %[[A]], %[[B]]
// CHECK: %[[VIEW:.*]] = memref.subview %[[SEL]]
// CHECK: memref.load %[[VIEW]]
// CHECK-DAG: memref.dealloc %[[A]] :
// CHECK-DAG: memref.dealloc %[[B]] :
func.func @derived(%flag: i1) {
  %c0 = arith.constant 0 : index
  %a = memref.alloc() {alignment = 64 : i64} : memref<16xf32, 128>
  %b = memref.alloc() {alignment = 64 : i64} : memref<16xf32, 128>
  %sel = arith.select %flag, %a, %b : memref<16xf32, 128>
  %view = memref.subview %sel[0][8][1] : memref<16xf32, 128> to memref<8xf32, strided<[1]>, 128>
  %v = memref.load %view[%c0] : memref<8xf32, strided<[1]>, 128>
  return
}

// -----

// The fences count as touches, so a slot is never freed while a transfer into it
// may still be in flight.

// CHECK-LABEL: func.func @slots
// CHECK: %[[S0:.*]] = memref.alloc
// CHECK: %[[S1:.*]] = memref.alloc
// CHECK: %[[M:.*]] = pipeline.slots(%[[S0]], %[[S1]])
// CHECK: scf.for
// CHECK:   pipeline.wait %[[M]]
// CHECK:   linalg.fill ins(%{{.*}} : f32) outs(%[[S0]]
// CHECK: }
// CHECK: pipeline.wait_all %[[M]]
// CHECK-DAG: memref.dealloc %[[S0]] :
// CHECK-DAG: memref.dealloc %[[S1]] :
func.func @slots(%ub: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cst = arith.constant 0.000000e+00 : f32
  %s0 = memref.alloc() {alignment = 64 : i64} : memref<16xf32, 128>
  %s1 = memref.alloc() {alignment = 64 : i64} : memref<16xf32, 128>
  %m = pipeline.slots(%s0, %s1) : memref<16xf32, 128>, memref<16xf32, 128> -> !pipeline.mbuf<memref<16xf32, 128>, 2>
  scf.for %t = %c0 to %ub step %c1 {
    pipeline.wait %m[%t] : !pipeline.mbuf<memref<16xf32, 128>, 2>
    linalg.fill ins(%cst : f32) outs(%s0 : memref<16xf32, 128>)
  }
  pipeline.wait_all %m : !pipeline.mbuf<memref<16xf32, 128>, 2>
  return
}

// -----

// A buffer the loop hands to its next iteration has nowhere to be freed, so the one
// an iteration writes and the one it was handed swap roles on every trip. Both are
// then freed like any other buffer.

// CHECK-LABEL: func.func @escaping
// CHECK: %[[INIT:.*]] = memref.alloc
// CHECK: %[[SPARE:.*]] = memref.alloc
// CHECK: %[[RES:.*]]:2 = scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%[[ACC:.*]] = %[[INIT]], %[[SLOT:.*]] = %[[SPARE]]) -> (memref<16xf32, 128>, memref<16xf32, 128>) {
// CHECK:   linalg.fill ins(%{{.*}} : f32) outs(%[[SLOT]]
// CHECK:   scf.yield %[[SLOT]], %[[ACC]] : memref<16xf32, 128>, memref<16xf32, 128>
// CHECK: }
// CHECK: memref.load %[[RES]]
// CHECK-DAG: memref.dealloc %[[INIT]] :
// CHECK-DAG: memref.dealloc %[[SPARE]] :
// CHECK-NOT: memref.alloc
func.func @escaping(%ub: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cst = arith.constant 0.000000e+00 : f32
  %init = memref.alloc() {alignment = 64 : i64} : memref<16xf32, 128>
  %res = scf.for %t = %c0 to %ub step %c1 iter_args(%acc = %init) -> (memref<16xf32, 128>) {
    %buf = memref.alloc() {alignment = 64 : i64} : memref<16xf32, 128>
    linalg.fill ins(%cst : f32) outs(%buf : memref<16xf32, 128>)
    scf.yield %buf : memref<16xf32, 128>
  }
  %v = memref.load %res[%c0] : memref<16xf32, 128>
  return
}

// -----

// CHECK-LABEL: func.func @dead
// CHECK: %[[DEAD:.*]] = memref.alloc
// CHECK-NEXT: memref.dealloc %[[DEAD]]
func.func @dead() {
  %dead = memref.alloc() {alignment = 64 : i64} : memref<16xf32, 128>
  return
}

// -----

// CHECK-LABEL: func.func @already_freed
// CHECK: memref.dealloc
// CHECK-NOT: memref.dealloc
func.func @already_freed() {
  %buf = memref.alloc() {alignment = 64 : i64} : memref<16xf32, 128>
  memref.dealloc %buf : memref<16xf32, 128>
  return
}

// -----

// The buffer an iteration writes and the one it was handed swap roles on every trip,
// so the loop stops allocating and the buffers can be freed once it is done.

// CHECK-LABEL: func.func @rotating
// CHECK: %[[SEED:.*]] = memref.alloc
// CHECK: %[[SPARE:.*]] = memref.alloc
// CHECK: %[[RES:.*]]:2 = scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%[[CARRIED:.*]] = %[[SEED]], %[[SLOT:.*]] = %[[SPARE]]) -> (memref<16xf32, 128>, memref<16xf32, 128>) {
// CHECK:   linalg.generic {{.*}} ins(%[[CARRIED]], %{{.*}} : memref<16xf32, 128>, memref<16xf32, 128>) outs(%[[SLOT]] : memref<16xf32, 128>)
// CHECK:   scf.yield %[[SLOT]], %[[CARRIED]] : memref<16xf32, 128>, memref<16xf32, 128>
// CHECK: }
// CHECK-DAG: memref.dealloc %[[SEED]] :
// CHECK-DAG: memref.dealloc %[[SPARE]] :
// CHECK-NOT: memref.alloc
#map = affine_map<(d0) -> (d0)>
func.func @rotating(%ub: index, %tile: memref<16xf32, 128>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %seed = memref.alloc() {alignment = 64 : i64} : memref<16xf32, 128>
  %res = scf.for %t = %c0 to %ub step %c1 iter_args(%carried = %seed) -> (memref<16xf32, 128>) {
    %new = memref.alloc() {alignment = 64 : i64} : memref<16xf32, 128>
    linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%carried, %tile : memref<16xf32, 128>, memref<16xf32, 128>) outs(%new : memref<16xf32, 128>) {
    ^bb0(%old: f32, %tile_value: f32, %out: f32):
      %m = arith.maxnumf %old, %tile_value : f32
      linalg.yield %m : f32
    }
    scf.yield %new : memref<16xf32, 128>
  }
  return
}

// -----

// A body that reads the buffer before it fills it would see what the buffer kept from
// two iterations ago, so the loop is left alone.

// CHECK-LABEL: func.func @read_before_write
// CHECK: %[[SEED:.*]] = memref.alloc
// CHECK: scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%{{.*}} = %[[SEED]]) -> (memref<16xf32, 128>) {
// CHECK:   %[[NEW:.*]] = memref.alloc
// CHECK:   linalg.generic {{.*}} ins(%[[NEW]]
// CHECK:   scf.yield %[[NEW]] : memref<16xf32, 128>
// CHECK: }
// CHECK: memref.dealloc %[[SEED]]
#map = affine_map<(d0) -> (d0)>
func.func @read_before_write(%ub: index, %tile: memref<16xf32, 128>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %seed = memref.alloc() {alignment = 64 : i64} : memref<16xf32, 128>
  %res = scf.for %t = %c0 to %ub step %c1 iter_args(%carried = %seed) -> (memref<16xf32, 128>) {
    %new = memref.alloc() {alignment = 64 : i64} : memref<16xf32, 128>
    linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%new, %tile : memref<16xf32, 128>, memref<16xf32, 128>) outs(%new : memref<16xf32, 128>) {
    ^bb0(%old: f32, %tile_value: f32, %out: f32):
      %m = arith.maxnumf %old, %tile_value : f32
      linalg.yield %m : f32
    }
    scf.yield %new : memref<16xf32, 128>
  }
  return
}

// -----

// The buffer the loop starts from becomes a slot on the second trip, so a read of it
// after the loop would no longer see what the loop left there.

// CHECK-LABEL: func.func @seed_read_after_loop
// CHECK: %[[SEED:.*]] = memref.alloc
// CHECK: scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%{{.*}} = %[[SEED]]) -> (memref<16xf32, 128>) {
// CHECK:   %[[NEW:.*]] = memref.alloc
// CHECK:   scf.yield %[[NEW]] : memref<16xf32, 128>
// CHECK: }
// CHECK: memref.load %[[SEED]]
// CHECK-NEXT: memref.dealloc %[[SEED]]
#map = affine_map<(d0) -> (d0)>
func.func @seed_read_after_loop(%ub: index, %tile: memref<16xf32, 128>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %seed = memref.alloc() {alignment = 64 : i64} : memref<16xf32, 128>
  %res = scf.for %t = %c0 to %ub step %c1 iter_args(%carried = %seed) -> (memref<16xf32, 128>) {
    %new = memref.alloc() {alignment = 64 : i64} : memref<16xf32, 128>
    linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%carried, %tile : memref<16xf32, 128>, memref<16xf32, 128>) outs(%new : memref<16xf32, 128>) {
    ^bb0(%old: f32, %tile_value: f32, %out: f32):
      %m = arith.maxnumf %old, %tile_value : f32
      linalg.yield %m : f32
    }
    scf.yield %new : memref<16xf32, 128>
  }
  %v = memref.load %seed[%c0] : memref<16xf32, 128>
  return
}

// -----

// The loop hands out a view of the buffer rather than the buffer itself.

// CHECK-LABEL: func.func @yields_view
// CHECK: %[[BASE:.*]] = memref.alloc
// CHECK: scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%{{.*}} = %{{.*}}) -> (memref<8xf32, strided<[1]>, 128>) {
// CHECK:   %[[NEW:.*]] = memref.alloc
// CHECK:   %[[VIEW:.*]] = memref.subview %[[NEW]]
// CHECK:   scf.yield %[[VIEW]] : memref<8xf32, strided<[1]>, 128>
// CHECK: }
// CHECK: memref.dealloc %[[BASE]]
func.func @yields_view(%ub: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cst = arith.constant 0.000000e+00 : f32
  %base = memref.alloc() {alignment = 64 : i64} : memref<16xf32, 128>
  %seed = memref.subview %base[0][8][1] : memref<16xf32, 128> to memref<8xf32, strided<[1]>, 128>
  %res = scf.for %t = %c0 to %ub step %c1 iter_args(%carried = %seed) -> (memref<8xf32, strided<[1]>, 128>) {
    %new = memref.alloc() {alignment = 64 : i64} : memref<16xf32, 128>
    %view = memref.subview %new[0][8][1] : memref<16xf32, 128> to memref<8xf32, strided<[1]>, 128>
    linalg.fill ins(%cst : f32) outs(%view : memref<8xf32, strided<[1]>, 128>)
    scf.yield %view : memref<8xf32, strided<[1]>, 128>
  }
  return
}

// -----

// A view of the buffer reaches no memory, so building one before the buffer is filled
// leaves the loop free to rotate.

// CHECK-LABEL: func.func @view_before_fill
// CHECK: %[[SEED:.*]] = memref.alloc
// CHECK: %[[SPARE:.*]] = memref.alloc
// CHECK: %[[RES:.*]]:2 = scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%[[CARRIED:.*]] = %[[SEED]], %[[SLOT:.*]] = %[[SPARE]]) -> (memref<16xf32, 128>, memref<16xf32, 128>) {
// CHECK:   %[[VIEW:.*]] = memref.subview %[[SLOT]]
// CHECK:   linalg.fill ins(%{{.*}} : f32) outs(%[[SLOT]]
// CHECK:   memref.load %[[VIEW]]
// CHECK:   scf.yield %[[SLOT]], %[[CARRIED]] : memref<16xf32, 128>, memref<16xf32, 128>
// CHECK: }
// CHECK-DAG: memref.dealloc %[[SEED]] :
// CHECK-DAG: memref.dealloc %[[SPARE]] :
// CHECK-NOT: memref.alloc
func.func @view_before_fill(%ub: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cst = arith.constant 0.000000e+00 : f32
  %seed = memref.alloc() {alignment = 64 : i64} : memref<16xf32, 128>
  %res = scf.for %t = %c0 to %ub step %c1 iter_args(%carried = %seed) -> (memref<16xf32, 128>) {
    %new = memref.alloc() {alignment = 64 : i64} : memref<16xf32, 128>
    %view = memref.subview %new[0][8][1] : memref<16xf32, 128> to memref<8xf32, strided<[1]>, 128>
    linalg.fill ins(%cst : f32) outs(%new : memref<16xf32, 128>)
    %v = memref.load %view[%c0] : memref<8xf32, strided<[1]>, 128>
    scf.yield %new : memref<16xf32, 128>
  }
  return
}
