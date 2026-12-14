import os
import re
import subprocess
import hashlib
import functools
import tempfile

from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, Tuple

from triton.backends.compiler import BaseBackend, GPUTarget

from triton._C.libtriton import ir, passes, privateuse


_EXTERN_C_RE = re.compile(r'extern\s+"C"\s+[\w\s\*&<>:]*?\b(\w+)\s*\(')


@dataclass(frozen=True)
class PrivateUseOptions:
    debug: bool = False
    arch: str = None
    num_warps: int = 0
    num_ctas: int = 0
    num_stages: int = 2
    enable_warp_specialization: bool = False
    enable_fp_fusion: bool = False
    extern_libs = None
    cluster_dims: tuple = (1, 1, 1)
    shared: bool = False
    supported_fp8_dtypes: Tuple[str] = ()
    allow_fp8e4nv: bool = False
    allowed_dot_input_precisions: Tuple[str] = ("ieee", )
    sanitize_overflow: bool = True
    fpsan_homomorphic_casts: bool = False
    instrumentation_mode: str = ""
    num_pids: int = 32
    fuse_vertical: bool = False
    fuse_horizontal: bool = True
    runtime_backend: str = "cpu"
    launcher_attr: str = 'extern "C"'
    kernel_attr: str = "GLOBAL"
    outlined_attr: str = "OUTLINED"

    def __post_init__(self):
        pass

    def hash(self):
        key = '_'.join([f'{name}-{val}' for name, val in self.__dict__.items()])
        return hashlib.sha256(key.encode("utf-8")).hexdigest()


class PrivateUseBackend(BaseBackend):
    binary_ext = 'obj'

    @staticmethod
    def supports_target(target: GPUTarget):
        return target.backend == 'privateuse'

    def __init__(self, target: GPUTarget) -> None:
        super().__init__(target)

    def parse_options(self, opts) -> Any:
        args = {'arch': self.target.arch}
        args.update({k: opts[k] for k in PrivateUseOptions.__dataclass_fields__.keys() if k in opts})
        return PrivateUseOptions(**args)

    def get_codegen_implementation(self, options):
        codegen_fns = {"min_dot_size": lambda lhsType, rhsType: (1, 1, 1)}
        return codegen_fns

    def pack_metadata(self, metadata):
        return (metadata.num_warps, metadata.num_ctas, metadata.shared, metadata.cluster_dims[0],
                metadata.cluster_dims[1], metadata.cluster_dims[2], metadata.name)

    def load_dialects(self, ctx):
        privateuse.load_dialects(ctx)

    @staticmethod
    def make_ttir(mod, metadata, options):
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        passes.common.add_inliner(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_combine(pm)
        passes.ttir.add_reorder_broadcast(pm)
        passes.common.add_cse(pm)
        passes.ttir.add_triton_licm(pm)
        passes.common.add_symbol_dce(pm)
        passes.ttir.add_loop_unroll(pm)
        pm.run(mod, 'make_ttir')
        return mod

    @staticmethod
    def make_privateuse_ir(mod, metadata, options):
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        passes.ttir.add_rewrite_tensor_descriptor_to_pointer(pm)
        passes.common.add_canonicalizer(pm)
        privateuse.add_lower_structured_access(pm)
        privateuse.add_lower_unstructured_access(pm)
        privateuse.add_ptr_to_memref(pm)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)
        privateuse.add_arith_to_linalg(pm)
        privateuse.add_pid_loop(pm, options.num_pids)
        passes.common.add_licm(pm)
        passes.common.add_canonicalizer(pm)
        privateuse.add_linalg_fusion(pm, options.fuse_vertical, options.fuse_horizontal)
        pm.run(mod, 'make_privateuse_ir')
        return mod

    @staticmethod
    def make_bufferize(mod, metadata, options):
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        privateuse.add_collapse_shape(pm)
        privateuse.add_empty_tensor_to_alloc_tensor(pm)
        privateuse.add_bufferize(pm)
        passes.common.add_canonicalizer(pm)
        pm.run(mod, 'make_bufferize')
        return mod

    @staticmethod
    def make_software_pipeline(mod, metadata, options):
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        privateuse.add_mark_pipeline(pm, options.num_stages)
        privateuse.add_expand_pipeline(pm)
        privateuse.add_verify_fences(pm)
        privateuse.add_lower_slot_addressing(pm)
        passes.common.add_canonicalizer(pm)
        pm.run(mod, 'make_software_pipeline')
        return mod

    @staticmethod
    def make_transform(mod, metadata, options):
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        privateuse.add_close_buffer_lifetimes(pm)
        privateuse.add_linalg_to_runtime_call(pm)
        privateuse.add_outline_linalg_ops(pm, options.outlined_attr)
        privateuse.add_dedupe_outlined_funcs(pm)
        privateuse.add_lower_linalg_reduce(pm)
        privateuse.add_convert_linalg_to_loops(pm)
        passes.common.add_canonicalizer(pm)
        privateuse.add_scf_to_pumem(pm)
        privateuse.add_arith_to_puarith(pm)
        privateuse.add_math_to_pumath(pm)
        passes.common.add_canonicalizer(pm)
        pm.run(mod, 'make_transform')
        return mod

    @staticmethod
    def make_pumem(mod, metadata, options):
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        privateuse.add_expand_strided_metadata(pm)
        privateuse.add_memref_expand(pm)
        privateuse.add_lower_affine(pm)
        privateuse.add_lower_pipeline_to_pumem(pm)
        privateuse.add_memref_to_pumem(pm)
        privateuse.add_sink_constant_call_args(pm)
        privateuse.add_arith_to_puarith(pm)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)
        pm.run(mod, 'make_pumem')
        return mod

    @staticmethod
    def make_puc(mod, metadata, options):
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        privateuse.add_reconcile_unrealized_casts(pm)
        privateuse.add_to_puc(pm)
        privateuse.add_puc_localize_carried(pm)
        privateuse.add_puc_simplify_assign(pm)
        privateuse.add_puc_void_ptr_args(pm)
        passes.common.add_cse(pm)
        privateuse.add_puc_launch(pm, options.launcher_attr, options.kernel_attr)
        passes.common.add_canonicalizer(pm)
        pm.run(mod, 'make_puc')
        cpp = privateuse.translate_puc_to_cpp(mod, options.runtime_backend, options.num_pids)
        return cpp

    @staticmethod
    def make_obj(cpp, metadata, options):
        symbols = _EXTERN_C_RE.findall(cpp)
        if len(symbols) != 1:
            raise RuntimeError(f"privateuse: lowered kernel exports {symbols}, expected exactly one entry")
        metadata["name"] = symbols[0]

        runtime_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runtime")
        with tempfile.TemporaryDirectory() as tmpdir:
            src_path = os.path.join(tmpdir, "kernel.cpp")
            so_path = os.path.join(tmpdir, "kernel.so")
            Path(src_path).write_text(cpp)
            subprocess.check_call([
                "g++", "-std=gnu++17", "-O2", "-pthread", "-fPIC", "-shared", f"-I{runtime_dir}", src_path,
                os.path.join(runtime_dir, "cpu_backend_runtime.cpp"),
                os.path.join(runtime_dir, "cpu_backend_runtime_async.cpp"), "-o", so_path
            ])
            return Path(so_path).read_bytes()

    def add_stages(self, stages, options, language):
        stages["ttir"] = lambda src, metadata: self.make_ttir(src, metadata, options)
        stages["privateuseir"] = lambda src, metadata: self.make_privateuse_ir(src, metadata, options)
        stages["bufferize"] = lambda src, metadata: self.make_bufferize(src, metadata, options)
        stages["software_pipeline"] = lambda src, metadata: self.make_software_pipeline(src, metadata, options)
        stages["transform"] = lambda src, metadata: self.make_transform(src, metadata, options)
        stages["pumem"] = lambda src, metadata: self.make_pumem(src, metadata, options)
        stages["puc"] = lambda src, metadata: self.make_puc(src, metadata, options)
        stages["obj"] = lambda src, metadata: self.make_obj(src, metadata, options)

    @functools.lru_cache()
    def hash(self):
        return self.target

    def get_module_map(self) -> Dict[str, Any]:
        return {}
