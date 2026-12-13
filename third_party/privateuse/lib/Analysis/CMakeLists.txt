add_triton_library(PrivateUseAnalysis
  AccessAnalysis.cpp
  BufferLifetime.cpp
  ValueRange.cpp

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRCallInterfaces
  MLIRControlFlowInterfaces
  MLIRFunctionInterfaces
  MLIRIR
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRSideEffectInterfaces
  MLIRSupport
  MLIRViewLikeInterface
  PipelineIR
  PrivateUseUtils
  PUMemIR
  TritonIR
)
