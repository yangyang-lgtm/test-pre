// RUN: privateuse-opt %s --privateuse-pid-loop='num-pids=32' -canonicalize -split-input-file | FileCheck %s

// The launch grid is a run-time value: every kernel carries three i32
// arguments tagged pumem.num_grid = x / y / z. The pass wraps the body in a
// loop from the physical thread id to nx*ny*nz, steps by num_pids and
// decomposes the linear program id with run-time divisions.

// CHECK-LABEL: func.func @exact
// CHECK: %[[NX:.*]] = arith.index_cast %arg1 : i32 to index
// CHECK: %[[NY:.*]] = arith.index_cast %arg2 : i32 to index
// CHECK: %[[NZ:.*]] = arith.index_cast %arg3 : i32 to index
// CHECK: %[[PLANE:.*]] = arith.muli %[[NX]], %[[NY]] : index
// CHECK: %[[TOTAL:.*]] = arith.muli %[[PLANE]], %[[NZ]] : index
// CHECK: %[[TID:.*]] = pumem.get_physical_id : index
// CHECK: scf.for %{{.*}} = %[[TID]] to %[[TOTAL]] step %{{.*}} {
// CHECK: %[[X:.*]] = arith.remsi %{{.*}}, %[[NX]] : index
// CHECK: %{{.*}} = arith.index_cast %[[X]] : index to i32
// CHECK: memref.store
// CHECK: }
// CHECK-NOT: tt.get_program_id
func.func @exact(%out: memref<64xi32>, %gx: i32 {pumem.num_grid = "x"}, %gy: i32 {pumem.num_grid = "y"}, %gz: i32 {pumem.num_grid = "z"}) {
  %pid = tt.get_program_id x : i32
  %idx = arith.index_cast %pid : i32 to index
  memref.store %pid, %out[%idx] : memref<64xi32>
  return
}

// -----

// A kernel without grid arguments is left alone.

// CHECK-LABEL: func.func @no_grid
// CHECK: tt.get_program_id
// CHECK-NOT: scf.for
func.func @no_grid(%out: memref<64xi32>) {
  %pid = tt.get_program_id x : i32
  %idx = arith.index_cast %pid : i32 to index
  memref.store %pid, %out[%idx] : memref<64xi32>
  return
}
