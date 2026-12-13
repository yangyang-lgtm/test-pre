#ifndef PIPELINE_DIALECT_TD
#define PIPELINE_DIALECT_TD

include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/LoopLikeInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Pipeline_Dialect : Dialect {
  let name = "pipeline";

  let cppNamespace = "::mlir::pipeline";

  let summary = "Rotating multi-slot buffers with slot-scoped async fences";

  let useDefaultTypePrinterParser = 1;
}

class Pipeline_Op<string mnemonic, list<Trait> traits = []> :
    Op<Pipeline_Dialect, mnemonic, traits> {
}

class Pipeline_Type<string name, string typeMnemonic, list<Trait> traits = []> :
    TypeDef<Pipeline_Dialect, name, traits> {
  let mnemonic = typeMnemonic;
}

def Pipeline_MBufType : Pipeline_Type<"MBuf", "mbuf"> {
  let summary = "A buffer of `depth` equally sized slots, addressed by tile index";

  let description = [{
    `!pipeline.mbuf<memref<256xf32, 128>, 2>` names two interchangeable copies of
    the same tile buffer. `pipeline.slot` resolves one of them, `pipeline.wait` blocks
    on the transfers that touched it, and the depth decides how many
    iterations of compute a single load can be spread across.

    The slot is an ordinary memref, so every buffer-level op that consumes a
    tile keeps working on a slot result.
  }];

  let parameters = (ins "::mlir::Type":$memref, "int64_t":$depth);

  let assemblyFormat = "`<` $memref `,` $depth `>`";

  let genVerifyDecl = 1;
}

def Pipeline_MBuf : Type<CPred<"::llvm::isa<::mlir::pipeline::MBufType>($_self)">,
                     "a rotating multi-slot buffer", "::mlir::pipeline::MBufType">;

#endif
