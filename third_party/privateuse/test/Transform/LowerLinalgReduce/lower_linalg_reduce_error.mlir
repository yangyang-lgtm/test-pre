// RUN: not privateuse-opt %s --privateuse-lower-linalg-reduce 2>&1 | FileCheck %s

// A recipe that no longer describes the body is an error rather than a wrong reduction.

// CHECK: cannot lower fused reduction linalg.generic to loops
func.func @stale_recipe(%a: memref<4x8xf32>, %init: memref<4xf32>) {
  linalg.generic {
    indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>],
    iterator_types = ["parallel", "reduction"],
    pumem.fusion_recipe = [
      {body_ops = 3 : i64, op_name = "linalg.generic"},
      {body_ops = 1 : i64, input_sources = array<i64: -1>, op_name = "linalg.generic"}
    ]
  } ins(%a : memref<4x8xf32>) outs(%init : memref<4xf32>) {
  ^bb0(%elem: f32, %acc: f32):
    %0 = arith.addf %elem, %acc : f32
    linalg.yield %0 : f32
  }
  return
}
