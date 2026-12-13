add_triton_library(CloseBufferLifetimes
  CloseBufferLifetimes.cpp

  DEPENDS
  CloseBufferLifetimesPassIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRMemRefDialect
  MLIRPass
  MLIRSCFDialect
  MLIRSupport
  PrivateUseAnalysis
)
