add_triton_library(PipelineTransform
  ExpandPipeline.cpp
  LowerPipelineToPumem.cpp
  MarkPipeline.cpp
  VerifyFences.cpp

  DEPENDS
  PipelineTransformPassIncGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRIR
  MLIRLinalgDialect
  MLIRLoopLikeInterface
  MLIRMemRefDialect
  MLIRPass
  MLIRSCFDialect
  MLIRSupport
  MLIRViewLikeInterface
  PUMemIR
  PipelineIR
)
