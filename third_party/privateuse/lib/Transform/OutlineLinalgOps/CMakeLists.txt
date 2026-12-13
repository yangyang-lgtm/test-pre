add_triton_library(OutlineLinalgOps
  DedupeOutlinedFuncsPass.cpp
  OutlineLinalgOpsPass.cpp

  DEPENDS
  OutlineLinalgOpsTransformPassIncGen

  LINK_LIBS PUBLIC
  MLIRFuncDialect
  MLIRFunctionInterfaces
  MLIRIR
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRPass
)
