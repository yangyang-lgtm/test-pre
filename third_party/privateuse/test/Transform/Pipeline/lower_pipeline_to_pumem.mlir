// RUN: privateuse-opt %s --privateuse-lower-pipeline-to-pumem --privateuse-memref-to-pumem -split-input-file -verify-diagnostics | FileCheck %s

// The fences and the transfers become pumem ops. The rotating buffer becomes
// one pipe handle per slot, every transfer site gets one meta per slot it can
// reach, and nothing of pipeline is left behind. The memref-to-pumem pass that
// follows only flattens the memrefs the new pumem ops still carry.

// CHECK-LABEL: func.func @depth2
// CHECK: %[[H0:.*]] = pumem.pipe_handle : !pumem.pipe_handle
// CHECK: %[[H1:.*]] = pumem.pipe_handle : !pumem.pipe_handle
// CHECK: %[[M0:.*]] = pumem.pipe_meta : !pumem.pipe_meta
// CHECK: %[[M1:.*]] = pumem.pipe_meta : !pumem.pipe_meta
// CHECK: scf.for %[[T:.*]] = %{{.*}} to %{{.*}} step %{{.*}} {
// CHECK:   %[[I:.*]] = arith.remui %[[T]]
// CHECK:   %[[EQ:.*]] = arith.cmpi eq, %[[I]]
// CHECK:   %[[HW:.*]] = arith.select %[[EQ]], %[[H1]], %[[H0]] : !pumem.pipe_handle
// CHECK:   pumem.wait %[[HW]] : !pumem.pipe_handle
// CHECK:   %[[HT:.*]] = arith.select %{{.*}}, %[[H1]], %[[H0]] : !pumem.pipe_handle
// CHECK:   %[[MT:.*]] = arith.select %{{.*}}, %[[M1]], %[[M0]] : !pumem.pipe_meta
// CHECK:   pumem.copy_async %{{.*}}, %{{.*}}, sizes = ({{.*}}), dst_strides = ({{.*}}), src_strides = ({{.*}}), byte_size %{{.*}}, handle %[[HT]], meta %[[MT]] {dir = "dram_to_sram"}
// CHECK: }
// CHECK: pumem.wait %[[H0]] : !pumem.pipe_handle
// CHECK: pumem.wait %[[H1]] : !pumem.pipe_handle
// CHECK-NOT: pipeline.
func.func @depth2(%ub: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %s0 = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
  %s1 = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
  %m = pipeline.slots(%s0, %s1) : memref<256xf32, 128>, memref<256xf32, 128> -> !pipeline.mbuf<memref<256xf32, 128>, 2>
  %dram = memref.alloc() : memref<256xf32>
  scf.for %t = %c0 to %ub step %c1 {
    pipeline.wait %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2>
    %i = arith.remui %t, %c2 : index
    %is1 = arith.cmpi eq, %i, %c1 : index
    %buf = arith.select %is1, %s1, %s0 : memref<256xf32, 128>
    pipeline.slot_transfer %dram, %buf on %m[%t] : memref<256xf32> to memref<256xf32, 128> in !pipeline.mbuf<memref<256xf32, 128>, 2>
  }
  pipeline.wait_all %m : !pipeline.mbuf<memref<256xf32, 128>, 2>
  return
}

// -----

// CHECK-LABEL: func.func @depth3
// CHECK: pumem.pipe_handle : !pumem.pipe_handle
// CHECK: pumem.pipe_handle : !pumem.pipe_handle
// CHECK: pumem.pipe_handle : !pumem.pipe_handle
// CHECK: pumem.pipe_meta : !pumem.pipe_meta
// CHECK: pumem.pipe_meta : !pumem.pipe_meta
// CHECK: pumem.pipe_meta : !pumem.pipe_meta
// CHECK: scf.for
// CHECK:   arith.select %{{.*}}, %{{.*}}, %{{.*}} : !pumem.pipe_handle
// CHECK:   arith.select %{{.*}}, %{{.*}}, %{{.*}} : !pumem.pipe_handle
// CHECK:   pumem.wait %{{.*}} : !pumem.pipe_handle
// CHECK:   arith.select %{{.*}}, %{{.*}}, %{{.*}} : !pumem.pipe_handle
// CHECK:   arith.select %{{.*}}, %{{.*}}, %{{.*}} : !pumem.pipe_handle
// CHECK:   arith.select %{{.*}}, %{{.*}}, %{{.*}} : !pumem.pipe_meta
// CHECK:   arith.select %{{.*}}, %{{.*}}, %{{.*}} : !pumem.pipe_meta
// CHECK:   pumem.copy_async
// CHECK: }
// CHECK: pumem.wait
// CHECK: pumem.wait
// CHECK: pumem.wait
// CHECK-NOT: pipeline.
func.func @depth3(%ub: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %s0 = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
  %s1 = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
  %s2 = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
  %m = pipeline.slots(%s0, %s1, %s2) : memref<256xf32, 128>, memref<256xf32, 128>, memref<256xf32, 128> -> !pipeline.mbuf<memref<256xf32, 128>, 3>
  %dram = memref.alloc() : memref<256xf32>
  scf.for %t = %c0 to %ub step %c1 {
    pipeline.wait %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 3>
    %i = arith.remui %t, %c3 : index
    %is1 = arith.cmpi eq, %i, %c1 : index
    %is2 = arith.cmpi eq, %i, %c2 : index
    %buf01 = arith.select %is1, %s1, %s0 : memref<256xf32, 128>
    %buf = arith.select %is2, %s2, %buf01 : memref<256xf32, 128>
    pipeline.slot_transfer %dram, %buf on %m[%t] : memref<256xf32> to memref<256xf32, 128> in !pipeline.mbuf<memref<256xf32, 128>, 3>
  }
  pipeline.wait_all %m : !pipeline.mbuf<memref<256xf32, 128>, 3>
  return
}

// -----

// CHECK-LABEL: func.func @store_from_slot
// CHECK: pumem.copy_async {{.*}} {dir = "sram_to_dram"}
func.func @store_from_slot(%ub: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %s0 = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
  %s1 = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
  %m = pipeline.slots(%s0, %s1) : memref<256xf32, 128>, memref<256xf32, 128> -> !pipeline.mbuf<memref<256xf32, 128>, 2>
  %dram = memref.alloc() : memref<256xf32>
  scf.for %t = %c0 to %ub step %c1 {
    pipeline.wait %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2>
    %i = arith.remui %t, %c2 : index
    %is1 = arith.cmpi eq, %i, %c1 : index
    %buf = arith.select %is1, %s1, %s0 : memref<256xf32, 128>
    pipeline.slot_transfer %buf, %dram on %m[%t] : memref<256xf32, 128> to memref<256xf32> in !pipeline.mbuf<memref<256xf32, 128>, 2>
  }
  pipeline.wait_all %m : !pipeline.mbuf<memref<256xf32, 128>, 2>
  return
}

// -----

// Two transfer sites on one buffer: the metas are per site, so the buffer
// still owns exactly two handles.
// CHECK-LABEL: func.func @two_sites
// CHECK: pumem.pipe_handle : !pumem.pipe_handle
// CHECK: pumem.pipe_handle : !pumem.pipe_handle
// CHECK: pumem.pipe_meta : !pumem.pipe_meta
// CHECK: pumem.pipe_meta : !pumem.pipe_meta
// CHECK: pumem.pipe_meta : !pumem.pipe_meta
// CHECK: pumem.pipe_meta : !pumem.pipe_meta
// CHECK-NOT: pumem.pipe_meta
// CHECK-NOT: pumem.pipe_handle
// CHECK: scf.for
func.func @two_sites(%ub: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %s0 = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
  %s1 = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
  %m = pipeline.slots(%s0, %s1) : memref<256xf32, 128>, memref<256xf32, 128> -> !pipeline.mbuf<memref<256xf32, 128>, 2>
  %dram = memref.alloc() : memref<256xf32>
  scf.for %t = %c0 to %ub step %c1 {
    pipeline.wait %m[%t] : !pipeline.mbuf<memref<256xf32, 128>, 2>
    %i = arith.remui %t, %c2 : index
    %is1 = arith.cmpi eq, %i, %c1 : index
    %buf = arith.select %is1, %s1, %s0 : memref<256xf32, 128>
    pipeline.slot_transfer %dram, %buf on %m[%t] : memref<256xf32> to memref<256xf32, 128> in !pipeline.mbuf<memref<256xf32, 128>, 2>
    pipeline.slot_transfer %buf, %dram on %m[%t] : memref<256xf32, 128> to memref<256xf32> in !pipeline.mbuf<memref<256xf32, 128>, 2>
  }
  pipeline.wait_all %m : !pipeline.mbuf<memref<256xf32, 128>, 2>
  return
}

// -----

// A prologue fetch is cloned with a constant tile number, so its site can only
// ever reach one slot and gets a single meta.
// CHECK-LABEL: func.func @constant_index_site
// CHECK: pumem.pipe_handle : !pumem.pipe_handle
// CHECK: pumem.pipe_handle : !pumem.pipe_handle
// CHECK: pumem.pipe_meta : !pumem.pipe_meta
// CHECK-NOT: pumem.pipe_meta
// CHECK: pumem.copy_async
// CHECK-NOT: pipeline.
func.func @constant_index_site() {
  %c0 = arith.constant 0 : index
  %s0 = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
  %s1 = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
  %m = pipeline.slots(%s0, %s1) : memref<256xf32, 128>, memref<256xf32, 128> -> !pipeline.mbuf<memref<256xf32, 128>, 2>
  %dram = memref.alloc() : memref<256xf32>
  pipeline.slot_transfer %dram, %s0 on %m[%c0] : memref<256xf32> to memref<256xf32, 128> in !pipeline.mbuf<memref<256xf32, 128>, 2>
  pipeline.wait_all %m : !pipeline.mbuf<memref<256xf32, 128>, 2>
  return
}

// -----

// The pid loop wraps the whole kernel, so a constant index inside a loop is
// the normal shape of a prologue fetch and still gets a single meta.
// CHECK-LABEL: func.func @constant_index_in_loop
// CHECK: pumem.pipe_handle : !pumem.pipe_handle
// CHECK: pumem.pipe_handle : !pumem.pipe_handle
// CHECK: pumem.pipe_meta : !pumem.pipe_meta
// CHECK-NOT: pumem.pipe_meta
// CHECK: scf.for
// CHECK: pumem.copy_async
// CHECK-NOT: pipeline.
func.func @constant_index_in_loop(%ub: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %s0 = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
  %s1 = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
  %m = pipeline.slots(%s0, %s1) : memref<256xf32, 128>, memref<256xf32, 128> -> !pipeline.mbuf<memref<256xf32, 128>, 2>
  %dram = memref.alloc() : memref<256xf32>
  scf.for %t = %c0 to %ub step %c1 {
    pipeline.wait %m[%c0] : !pipeline.mbuf<memref<256xf32, 128>, 2>
    pipeline.slot_transfer %dram, %s0 on %m[%c0] : memref<256xf32> to memref<256xf32, 128> in !pipeline.mbuf<memref<256xf32, 128>, 2>
  }
  pipeline.wait_all %m : !pipeline.mbuf<memref<256xf32, 128>, 2>
  return
}

// -----

func.func @not_lowered() {
  %m = pipeline.alloc {alignment = 64 : i64} : !pipeline.mbuf<memref<256xf32, 128>, 2>
  // expected-error @+1 {{rotating buffer is not defined by pipeline.slots, run -privateuse-lower-slot-addressing first}}
  pipeline.wait_all %m : !pipeline.mbuf<memref<256xf32, 128>, 2>
  return
}

// -----

func.func @slot_still_present() {
  %c0 = arith.constant 0 : index
  %s0 = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
  %s1 = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
  %m = pipeline.slots(%s0, %s1) : memref<256xf32, 128>, memref<256xf32, 128> -> !pipeline.mbuf<memref<256xf32, 128>, 2>
  // expected-error @+1 {{unexpected user of a rotating buffer after the pipeline lowering}}
  %buf = pipeline.slot %m[%c0] : !pipeline.mbuf<memref<256xf32, 128>, 2> -> memref<256xf32, 128>
  return
}
