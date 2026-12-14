add_triton_library(LinalgFusion
  LinalgFusionPass.cpp

  DEPENDS
  LinalgFusionTransformPassIncGen

  LINK_LIBS PUBLIC
  MLIRAffineDialect
  MLIRArithDialect
  MLIRArithUtils
  MLIRBufferizationDialect
  MLIRIR
  MLIRLinalgDialect
  MLIRPass
  MLIRTensorDialect
  PrivateUseUtils
)
