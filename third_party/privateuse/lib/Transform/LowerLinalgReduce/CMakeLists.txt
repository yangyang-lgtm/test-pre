add_triton_library(LowerLinalgReduce
  LowerLinalgReducePass.cpp

  DEPENDS
  LowerLinalgReduceTransformPassIncGen

  LINK_LIBS PUBLIC
  MLIRAffineDialect
  MLIRArithDialect
  MLIRArithUtils
  MLIRFuncDialect
  MLIRIR
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRPass
  MLIRSCFDialect
  PrivateUseUtils
)
