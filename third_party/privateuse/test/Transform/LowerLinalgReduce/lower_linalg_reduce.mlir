// RUN: privateuse-opt %s --privateuse-lower-linalg-reduce -split-input-file | FileCheck %s

// A plain reduce is seeded with the input element at reduction index 0 and loops from 1.

// CHECK-LABEL: func.func @plain_reduce
// CHECK: scf.for
// CHECK:   %[[ZERO:.*]] = arith.constant 0 : index
// CHECK:   %[[SEED:.*]] = memref.load %{{.*}}[%{{.*}}, %[[ZERO]]]
// CHECK:   scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%[[ACC:.*]] = %[[SEED]]) -> (f32) {
// CHECK:     %[[ELEM:.*]] = memref.load %{{.*}}[%{{.*}}, %{{.*}}]
// CHECK:     %[[SUM:.*]] = arith.addf %[[ELEM]], %[[ACC]] : f32
// CHECK:     scf.yield %[[SUM]] : f32
// CHECK:   }
// CHECK:   memref.store
func.func @plain_reduce(%in: memref<4x8xf32>, %init: memref<4xf32>) {
  linalg.generic {
    indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>],
    iterator_types = ["parallel", "reduction"]
  } ins(%in : memref<4x8xf32>) outs(%init : memref<4xf32>) {
  ^bb0(%elem: f32, %acc: f32):
    %0 = arith.addf %elem, %acc : f32
    linalg.yield %0 : f32
  }
  return
}

// -----

// A fused reduce is seeded with what the producer prefix computes at reduction index 0.

// CHECK-LABEL: func.func @fused_reduce
// CHECK: scf.for
// CHECK:   %[[ELEM0:.*]] = memref.load %{{.*}}[%{{.*}}, %{{.*}}]
// CHECK:   %[[CST:.*]] = arith.constant 2.000000e+00 : f32
// CHECK:   %[[SEED:.*]] = arith.mulf %[[ELEM0]], %[[CST]] : f32
// CHECK:   scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%[[ACC:.*]] = %[[SEED]]) -> (f32) {
// CHECK:     arith.mulf
// CHECK:     %[[SUM:.*]] = arith.addf %{{.*}}, %[[ACC]] : f32
// CHECK:     scf.yield %[[SUM]] : f32
// CHECK:   }
// CHECK:   memref.store
func.func @fused_reduce(%a: memref<4x8xf32>, %init: memref<4xf32>) {
  linalg.generic {
    indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>],
    iterator_types = ["parallel", "reduction"],
    pumem.fusion_recipe = [
      {body_ops = 2 : i64, op_name = "linalg.generic"},
      {body_ops = 1 : i64, input_sources = array<i64: -1>, op_name = "linalg.generic"}
    ]
  } ins(%a : memref<4x8xf32>) outs(%init : memref<4xf32>) {
  ^bb0(%elem: f32, %acc: f32):
    %cst = arith.constant 2.000000e+00 : f32
    %0 = arith.mulf %elem, %cst : f32
    %1 = arith.addf %0, %acc : f32
    linalg.yield %1 : f32
  }
  return
}

// -----

// Every accumulator takes its seed from the element source the recipe records for it: the
// fused producer for the first one, the remaining input for the second.

// CHECK-LABEL: func.func @fused_argmax
// CHECK: scf.for
// CHECK:   %[[IDX0:.*]] = memref.load %{{.*}}[%{{.*}}]
// CHECK:   %[[ELEM0:.*]] = memref.load %{{.*}}[%{{.*}}, %{{.*}}]
// CHECK:   %[[CST:.*]] = arith.constant 2.000000e+00 : f32
// CHECK:   %[[SEED0:.*]] = arith.mulf %[[ELEM0]], %[[CST]] : f32
// CHECK:   scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%[[ACC0:.*]] = %[[SEED0]], %[[ACC1:.*]] = %[[IDX0]]) -> (f32, i32) {
// CHECK:     %[[CMP:.*]] = arith.cmpf ogt, %{{.*}}, %[[ACC0]]
// CHECK:     %[[SEL0:.*]] = arith.select %[[CMP]], %{{.*}}, %[[ACC0]] : f32
// CHECK:     %[[SEL1:.*]] = arith.select %[[CMP]], %{{.*}}, %[[ACC1]] : i32
// CHECK:     scf.yield %[[SEL0]], %[[SEL1]] : f32, i32
// CHECK:   }
// CHECK:   memref.store
// CHECK:   memref.store
func.func @fused_argmax(%idx: memref<4xi32>, %a: memref<4x8xf32>, %init: memref<4xf32>, %initIdx: memref<4xi32>) {
  linalg.generic {
    indexing_maps = [affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>,
                     affine_map<(d0, d1) -> (d0)>],
    iterator_types = ["parallel", "reduction"],
    pumem.fusion_recipe = [
      {body_ops = 2 : i64, op_name = "linalg.generic"},
      {body_ops = 3 : i64, input_sources = array<i64: -1, 0>, op_name = "linalg.generic"}
    ]
  } ins(%idx, %a : memref<4xi32>, memref<4x8xf32>) outs(%init, %initIdx : memref<4xf32>, memref<4xi32>) {
  ^bb0(%index: i32, %elem: f32, %acc: f32, %accIdx: i32):
    %cst = arith.constant 2.000000e+00 : f32
    %0 = arith.mulf %elem, %cst : f32
    %1 = arith.cmpf ogt, %0, %acc : f32
    %2 = arith.select %1, %0, %acc : f32
    %3 = arith.select %1, %index, %accIdx : i32
    linalg.yield %2, %3 : f32, i32
  }
  return
}

// -----

// A broadcast input is loaded through its own indexing map, not through the reduction index.

// CHECK-LABEL: func.func @broadcast_input
// CHECK: scf.for
// CHECK:   %[[SEED0:.*]] = memref.load %{{.*}}[%{{.*}}, %{{.*}}]
// CHECK:   %[[SEED1:.*]] = memref.load %{{.*}}[%{{.*}}]
// CHECK:   scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%[[ACC0:.*]] = %[[SEED0]], %[[ACC1:.*]] = %[[SEED1]]) -> (f32, f32) {
// CHECK:     memref.load %{{.*}}[%{{.*}}, %{{.*}}]
// CHECK:     memref.load %{{.*}}[%{{.*}}]
// CHECK:     arith.subf
// CHECK:     scf.yield
// CHECK:   }
func.func @broadcast_input(%a: memref<4x8xf32>, %b: memref<4xf32>, %init0: memref<4xf32>, %init1: memref<4xf32>) {
  linalg.generic {
    indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>,
                     affine_map<(d0, d1) -> (d0)>],
    iterator_types = ["parallel", "reduction"]
  } ins(%a, %b : memref<4x8xf32>, memref<4xf32>) outs(%init0, %init1 : memref<4xf32>, memref<4xf32>) {
  ^bb0(%x: f32, %m: f32, %acc0: f32, %acc1: f32):
    %0 = arith.subf %x, %m : f32
    %1 = arith.addf %0, %acc0 : f32
    %2 = arith.addf %m, %acc1 : f32
    linalg.yield %1, %2 : f32, f32
  }
  return
}

// -----

// A producer that reads a loop index is mapped onto the lowered loops.

// CHECK-LABEL: func.func @fused_index
// CHECK: scf.for
// CHECK:   %[[ZERO:.*]] = arith.constant 0 : index
// CHECK:   %[[SEED0:.*]] = memref.load %{{.*}}[%{{.*}}, %[[ZERO]]]
// CHECK:   scf.for %[[R:.*]] = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%[[ACC0:.*]] = %[[SEED0]], %[[ACC1:.*]] = %[[ZERO]]) -> (f32, index) {
// CHECK:     %[[ELEM:.*]] = memref.load %{{.*}}[%{{.*}}, %[[R]]]
// CHECK:     %[[SUM0:.*]] = arith.addf %[[ELEM]], %[[ACC0]] : f32
// CHECK:     %[[SUM1:.*]] = arith.addi %[[R]], %[[ACC1]] : index
// CHECK:     scf.yield %[[SUM0]], %[[SUM1]] : f32, index
// CHECK:   }
// CHECK-NOT: linalg.index
func.func @fused_index(%a: memref<4x8xf32>, %init0: memref<4xf32>, %init1: memref<4xindex>) {
  linalg.generic {
    indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>],
    iterator_types = ["parallel", "reduction"],
    pumem.fusion_recipe = [
      {body_ops = 1 : i64, op_name = "linalg.generic"},
      {body_ops = 2 : i64, input_sources = array<i64: 0, -1>, op_name = "linalg.generic"}
    ]
  } ins(%a : memref<4x8xf32>) outs(%init0, %init1 : memref<4xf32>, memref<4xindex>) {
  ^bb0(%elem: f32, %acc0: f32, %acc1: index):
    %0 = linalg.index 1 : index
    %1 = arith.addf %elem, %acc0 : f32
    %2 = arith.addi %0, %acc1 : index
    linalg.yield %1, %2 : f32, index
  }
  return
}
