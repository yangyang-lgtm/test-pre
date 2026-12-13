add_triton_library(PrivateUseSlotAddressing
  LowerSlotAddressing.cpp

  DEPENDS
  PrivateUseSlotAddressingPassIncGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRIR
  MLIRMemRefDialect
  MLIRPass
  MLIRSupport
  PipelineIR
)
