set(LLVM_TARGET_DEFINITIONS PipelineDialect.td)
mlir_tablegen(PipelineDialect.h.inc -gen-dialect-decls -dialect=pipeline)
mlir_tablegen(PipelineDialect.cpp.inc -gen-dialect-defs -dialect=pipeline)
mlir_tablegen(PipelineTypes.h.inc -gen-typedef-decls -typedefs-dialect=pipeline)
mlir_tablegen(PipelineTypes.cpp.inc -gen-typedef-defs -typedefs-dialect=pipeline)

set(LLVM_TARGET_DEFINITIONS PipelineOps.td)
mlir_tablegen(PipelineOps.h.inc -gen-op-decls)
mlir_tablegen(PipelineOps.cpp.inc -gen-op-defs)

add_public_tablegen_target(PipelineTableGen)
