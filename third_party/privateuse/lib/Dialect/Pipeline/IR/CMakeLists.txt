add_triton_library(PipelineIR
  PipelineDialect.cpp

  DEPENDS
  PipelineTableGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRSupport
  MLIRArithDialect
  MLIRSCFDialect
  MLIRControlFlowInterfaces
  MLIRSideEffectInterfaces
  MLIRViewLikeInterface
  PUMemIR
  PuArithIR
)
