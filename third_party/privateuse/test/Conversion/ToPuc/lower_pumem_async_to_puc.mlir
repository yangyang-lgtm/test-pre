// RUN: privateuse-opt %s --privateuse-to-puc | FileCheck %s

// The async pipe ops become runtime calls. The copy goes through the
// rank-templated wrapper, which is what packs the three index groups into the
// flat array pipe_copy_enqueue expects, and the fence is a plain pipe_wait.
// The handle and the meta become a puc.local declaration plus a puc.addressof:
// the emitter prints the C++ object and its address, and neither the pumem
// pipe ops nor their types reach puc.

// CHECK-LABEL: puc.func @rank1
// CHECK-SAME: %[[DST:.*]]: !pumem.ptr<f32, 128>, %[[SRC:.*]]: !pumem.ptr<f32, 0>, %[[ELEM:.*]]: index, %[[SIZE:.*]]: index, %[[DSTRIDE:.*]]: index, %[[SSTRIDE:.*]]: index
// CHECK-NOT: pumem.pipe_handle
// CHECK-NOT: pumem.pipe_meta
// CHECK: %[[HOBJ:.*]] = puc.local : !puc.opaque<"pipe_handle_t">
// CHECK: %[[H:.*]] = puc.addressof %[[HOBJ]] : !puc.opaque<"pipe_handle_t"> -> !puc.opaque<"pipe_handle_t*">
// CHECK: %[[MOBJ:.*]] = puc.local : !puc.opaque<"pipe_meta_t">
// CHECK: %[[M:.*]] = puc.addressof %[[MOBJ]] : !puc.opaque<"pipe_meta_t"> -> !puc.opaque<"pipe_meta_t*">
// CHECK: puc.call @pipe_wait(%[[H]]) : (!puc.opaque<"pipe_handle_t*">) -> ()
// CHECK: puc.call @copy_dram_to_sram_async<["1"]>(%[[DST]], %[[SRC]], %[[H]], %[[M]], %[[ELEM]], %[[SIZE]], %[[DSTRIDE]], %[[SSTRIDE]])
// CHECK-NOT: pumem.copy_async
// CHECK-NOT: pumem.wait
// CHECK-NOT: pumem.pipe_handle
// CHECK-NOT: pumem.pipe_meta
func.func @rank1(%dst: !pumem.ptr<f32, 128>, %src: !pumem.ptr<f32, 0>, %elem: index, %size: index, %dst_stride: index, %src_stride: index) {
  %h = pumem.pipe_handle : !pumem.pipe_handle
  %m = pumem.pipe_meta : !pumem.pipe_meta
  pumem.wait %h : !pumem.pipe_handle
  pumem.copy_async %dst, %src, sizes = (%size), dst_strides = (%dst_stride), src_strides = (%src_stride), byte_size %elem, handle %h, meta %m {dir = "dram_to_sram"} : !pumem.ptr<f32, 128>, !pumem.ptr<f32, 0>, !pumem.pipe_handle, !pumem.pipe_meta
  return
}

// -----

// CHECK-LABEL: puc.func @rank2
// CHECK-SAME: %[[DST:.*]]: !pumem.ptr<f32, 0>, %[[SRC:.*]]: !pumem.ptr<f32, 128>, %[[ELEM:.*]]: index, %[[S0:.*]]: index, %[[S1:.*]]: index, %[[D0:.*]]: index, %[[D1:.*]]: index, %[[R0:.*]]: index, %[[R1:.*]]: index
// CHECK-NOT: pumem.pipe_handle
// CHECK-NOT: pumem.pipe_meta
// CHECK: %[[HOBJ:.*]] = puc.local : !puc.opaque<"pipe_handle_t">
// CHECK: %[[H:.*]] = puc.addressof %[[HOBJ]] : !puc.opaque<"pipe_handle_t"> -> !puc.opaque<"pipe_handle_t*">
// CHECK: %[[MOBJ:.*]] = puc.local : !puc.opaque<"pipe_meta_t">
// CHECK: %[[M:.*]] = puc.addressof %[[MOBJ]] : !puc.opaque<"pipe_meta_t"> -> !puc.opaque<"pipe_meta_t*">
// CHECK: puc.call @copy_sram_to_dram_async<["2"]>(%[[DST]], %[[SRC]], %[[H]], %[[M]], %[[ELEM]], %[[S0]], %[[S1]], %[[D0]], %[[D1]], %[[R0]], %[[R1]])
// CHECK-NOT: pumem.copy_async
// CHECK-NOT: pumem.pipe_handle
// CHECK-NOT: pumem.pipe_meta
func.func @rank2(%dst: !pumem.ptr<f32, 0>, %src: !pumem.ptr<f32, 128>, %elem: index, %s0: index, %s1: index, %d0: index, %d1: index, %r0: index, %r1: index) {
  %h = pumem.pipe_handle : !pumem.pipe_handle
  %m = pumem.pipe_meta : !pumem.pipe_meta
  pumem.copy_async %dst, %src, sizes = (%s0, %s1), dst_strides = (%d0, %d1), src_strides = (%r0, %r1), byte_size %elem, handle %h, meta %m {dir = "sram_to_dram"} : !pumem.ptr<f32, 0>, !pumem.ptr<f32, 128>, !pumem.pipe_handle, !pumem.pipe_meta
  return
}

// -----

// A handle picked by a slot select goes through the scalar call like any other
// value, so the call result carries the opaque type too.

// CHECK-LABEL: puc.func @slot_select
// CHECK: %[[O0:.*]] = puc.local : !puc.opaque<"pipe_handle_t">
// CHECK: %[[H0:.*]] = puc.addressof %[[O0]] : !puc.opaque<"pipe_handle_t"> -> !puc.opaque<"pipe_handle_t*">
// CHECK: %[[O1:.*]] = puc.local : !puc.opaque<"pipe_handle_t">
// CHECK: %[[H1:.*]] = puc.addressof %[[O1]] : !puc.opaque<"pipe_handle_t"> -> !puc.opaque<"pipe_handle_t*">
// CHECK: %[[HS:.*]] = puc.call @scalar_select(%{{.*}}, %[[H1]], %[[H0]]) : (i8, !puc.opaque<"pipe_handle_t*">, !puc.opaque<"pipe_handle_t*">) -> !puc.opaque<"pipe_handle_t*">
// CHECK: puc.call @pipe_wait(%[[HS]]) : (!puc.opaque<"pipe_handle_t*">) -> ()
// CHECK-NOT: puarith.select
// CHECK-NOT: pumem.pipe_handle
func.func @slot_select(%cond: i8) {
  %h0 = pumem.pipe_handle : !pumem.pipe_handle
  %h1 = pumem.pipe_handle : !pumem.pipe_handle
  %h = puarith.select %cond, %h1, %h0 : !pumem.pipe_handle
  pumem.wait %h : !pumem.pipe_handle
  return
}
