#include "privateuse/Dialect/Pipeline/IR/PipelineDialect.h"

#include "llvm/ADT/STLExtras.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "privateuse/Dialect/PuArith/IR/PuArithDialect.h"
#include "privateuse/Dialect/PUMem/IR/PUMemDialect.h"

#define GET_DIALECT_DEFS
#include "privateuse/Dialect/Pipeline/IR/PipelineDialect.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "privateuse/Dialect/Pipeline/IR/PipelineTypes.cpp.inc"

#define GET_OP_CLASSES
#include "privateuse/Dialect/Pipeline/IR/PipelineOps.cpp.inc"

using namespace mlir;
using namespace mlir::pipeline;

void mlir::pipeline::PipelineDialect::initialize()
{
  addTypes<
#define GET_TYPEDEF_LIST
#include "privateuse/Dialect/Pipeline/IR/PipelineTypes.cpp.inc"
    >();
  addOperations<
#define GET_OP_LIST
#include "privateuse/Dialect/Pipeline/IR/PipelineOps.cpp.inc"
    >();
}

static FailureOr<int64_t> constantTileOffset(Value value)
{
  if (auto constant = value.getDefiningOp<arith::ConstantIndexOp>()) return constant.value();
  auto constant = value.getDefiningOp<puarith::ConstantOp>();
  if (!constant) return failure();
  auto attr = dyn_cast<IntegerAttr>(constant.getValueAttr());
  if (!attr || !isa<IndexType>(constant.getType())) return failure();
  return attr.getInt();
}

static bool isUnitStep(Value step)
{
  auto offset = constantTileOffset(step);
  return succeeded(offset) && *offset == 1;
}

FailureOr<TileIndex> mlir::pipeline::decomposeTileIndex(Value index)
{
  if (auto constant = constantTileOffset(index); succeeded(constant)) return TileIndex{Value(), *constant};
 
  Operation* add = index.getDefiningOp();
  if (add && isa<arith::AddIOp, puarith::AddIOp>(add)) {
    for (Value operand : {add->getOperand(0), add->getOperand(1)}) {
      auto offset = constantTileOffset(operand);
      if (failed(offset)) continue;
      Value other = operand == add->getOperand(0) ? add->getOperand(1) : add->getOperand(0);
      auto inner = decomposeTileIndex(other);
      if (failed(inner)) return failure();
      return TileIndex{inner->base, inner->offset + *offset};
    }
    return failure();
  }

  auto arg = dyn_cast<BlockArgument>(index);
  if (!arg) return failure();
  Operation* parent = arg.getOwner()->getParentOp();

  if (auto forOp = dyn_cast<scf::ForOp>(parent))
    if (arg == forOp.getInductionVar() && isUnitStep(forOp.getStep())) return TileIndex{index, 0};

  if (auto forOp = dyn_cast<pumem::ForOp>(parent))
    if (arg == forOp.getInductionVar() && isUnitStep(forOp.getStep())) return TileIndex{index, 0};

  if (auto pipeline = dyn_cast<SoftwarePipelineOp>(parent))
    if (arg.getArgNumber() == 0) return TileIndex{index, 0};

  return failure();
}

static LogicalResult verifyTileIndex(Operation* op, Value index)
{
  if (failed(decomposeTileIndex(index)))
    return op->emitOpError("index must be a constant, a unit-step scf.for or pumem.for induction variable, a "
                           "pipeline.software_pipeline %t argument, or one of those plus a constant");
  return success();
}

SlotOp mlir::pipeline::slotOf(Value value)
{
  while (value) {
    if (auto slot = value.getDefiningOp<SlotOp>()) return slot;
    auto view = value.getDefiningOp<ViewLikeOpInterface>();
    if (!view) return nullptr;
    value = view.getViewSource();
  }
  return nullptr;
}

LogicalResult mlir::pipeline::MBufType::verify(function_ref<InFlightDiagnostic()> emitError, Type memref, int64_t depth)
{
  if (!isa<MemRefType>(memref)) return emitError() << "expected a memref slot type, got " << memref;
  if (depth < 2) return emitError() << "depth must be at least 2, got " << depth;
  return success();
}

LogicalResult mlir::pipeline::SlotOp::verify()
{
  auto mbuf = cast<MBufType>(getMbuf().getType());
  if (getResult().getType() != mbuf.getMemref())
    return emitOpError("result type must match the slot type ") << mbuf.getMemref();
  return verifyTileIndex(*this, getIndex());
}

LogicalResult mlir::pipeline::WaitOp::verify() { return verifyTileIndex(*this, getIndex()); }

LogicalResult mlir::pipeline::SlotsOp::verify()
{
  auto mbuf = cast<MBufType>(getResult().getType());
  if (getSlots().size() != mbuf.getDepth())
    return emitOpError("expected ") << mbuf.getDepth() << " slots, got " << getSlots().size();
  for (Value slot : getSlots())
    if (slot.getType() != mbuf.getMemref())
      return emitOpError("slot type must match the buffer slot type ") << mbuf.getMemref();
  return success();
}

LogicalResult mlir::pipeline::TransferOp::verify()
{
  if (!slotOf(getSrc()) && !slotOf(getDst()))
    return emitOpError("at least one of src and dst must belong to a pipeline.slot");

  auto srcSpace = cast<MemRefType>(getSrc().getType()).getMemorySpace();
  auto dstSpace = cast<MemRefType>(getDst().getType()).getMemorySpace();
  if (srcSpace == dstSpace)
    return emitOpError("src and dst must live in different memory spaces, both are in space ") << srcSpace;
  return success();
}

LogicalResult mlir::pipeline::SlotTransferOp::verify()
{
  auto srcSpace = cast<MemRefType>(getSrc().getType()).getMemorySpace();
  auto dstSpace = cast<MemRefType>(getDst().getType()).getMemorySpace();
  if (srcSpace == dstSpace)
    return emitOpError("src and dst must live in different memory spaces, both are in space ") << srcSpace;
  return verifyTileIndex(*this, getIndex());
}

LogicalResult mlir::pipeline::SoftwarePipelineOp::verify()
{
  if (getBuffers().empty()) return emitOpError("expected at least one rotating buffer");
  if (getInitArgs().size() != getNumResults())
    return emitOpError("mismatch in number of init_args and results");

  for (Region* region : {&getFetch(), &getConsume()}) {
    if (!region->hasOneBlock()) return emitOpError("fetch and consume must each have exactly one block");
    Block& block = region->front();
    if (block.getNumArguments() < 2 || !block.getArgument(0).getType().isIndex() ||
        !block.getArgument(1).getType().isIndex())
      return emitOpError("fetch and consume must start with (%t: index, %iv: index)");
  }
  if (getConsumeBlock()->getNumArguments() != 2 + getInitArgs().size())
    return emitOpError("consume must take one argument per init_args value");

  auto nested = [&](Operation* op) {
    for (Operation* parent = op->getParentOp(); parent && parent != getOperation(); parent = parent->getParentOp())
      if (isa<SoftwarePipelineOp>(parent)) return true;
    return false;
  };

  for (Region* region : {&getFetch(), &getConsume()}) {
    WalkResult walk = region->walk([&](Operation* op) {
      if (nested(op)) return WalkResult::advance();
      return isa<WaitOp, WaitAllOp>(op) ? WalkResult::interrupt() : WalkResult::advance();
    });
    if (walk.wasInterrupted())
      return emitOpError("regions must not contain pipeline.wait or pipeline.wait_all; the schedule belongs to the op");
  }

  DenseSet<Value> carried;
  for (BlockArgument argument : getConsumeBlock()->getArguments().drop_front(2)) carried.insert(argument);
  if (!carried.empty()) {
    WalkResult uses = getFetch().walk([&](Operation* op) {
      if (nested(op)) return WalkResult::advance();
      for (Value operand : op->getOperands())
        if (carried.contains(operand)) return WalkResult::interrupt();
      return WalkResult::advance();
    });
    if (uses.wasInterrupted()) return emitOpError("fetch must not use the state that consume carries");
  }

  DenseSet<Value> declared;
  int64_t depth = cast<MBufType>(getBuffers().front().getType()).getDepth();
  for (Value buffer : getBuffers()) {
    declared.insert(buffer);
    if (cast<MBufType>(buffer.getType()).getDepth() != depth)
      return emitOpError("all buffers must have the same depth");
  }

  if (auto distance = getDistanceAttr()) {
    int64_t lead = distance.getInt();
    if (lead < 1 || lead >= depth)
      return emitOpError("distance must be in [1, depth - 1], got ") << lead << " for depth " << depth;
  }
  WalkResult slots = getOperation()->walk([&](SlotOp slot) -> WalkResult {
    if (nested(slot.getOperation())) return WalkResult::advance();
    if (declared.contains(slot.getMbuf())) return WalkResult::advance();
    slot.emitOpError("references a buffer not listed in the pipeline buffers");
    return WalkResult::interrupt();
  });
  if (slots.wasInterrupted()) return failure();

  Value fetchT   = getFetchBlock()->getArgument(0);
  Value consumeT = getConsumeBlock()->getArgument(0);

  WalkResult fetchWalk = getFetch().walk([&](TransferOp transfer) -> WalkResult {
    if (nested(transfer.getOperation())) return WalkResult::advance();
    auto slot = slotOf(transfer.getDst());
    if (slot && slot.getIndex() == fetchT) return WalkResult::advance();
    transfer.emitOpError("fetch must load into slot B[%t] exactly");
    return WalkResult::interrupt();
  });
  if (fetchWalk.wasInterrupted()) return failure();

  WalkResult consumeSlots = getConsume().walk([&](SlotOp slot) -> WalkResult {
    if (nested(slot.getOperation())) return WalkResult::advance();
    if (slot.getIndex() == consumeT) return WalkResult::advance();
    slot.emitOpError("consume must read slot B[%t] exactly");
    return WalkResult::interrupt();
  });
  if (consumeSlots.wasInterrupted()) return failure();

  WalkResult consumeStores = getConsume().walk([&](TransferOp transfer) -> WalkResult {
    if (nested(transfer.getOperation())) return WalkResult::advance();
    auto slot = slotOf(transfer.getSrc());
    if (slot && slot.getIndex() == consumeT) return WalkResult::advance();
    transfer.emitOpError("consume must store from slot B[%t] exactly");
    return WalkResult::interrupt();
  });
  return consumeStores.wasInterrupted() ? failure() : success();
}

static ParseResult parseIndexArgList(OpAsmParser& parser, SmallVectorImpl<OpAsmParser::Argument>& args)
{
  if (parser.parseLParen()) return failure();
  do {
    OpAsmParser::Argument arg;
    if (parser.parseArgument(arg, /*allowType=*/true)) return failure();
    args.push_back(arg);
  } while (succeeded(parser.parseOptionalComma()));
  return parser.parseRParen();
}

static void printRegionWithArgs(OpAsmPrinter& printer, Region& region, StringRef keyword, bool printTerminator)
{
  Block& block = region.front();
  printer << keyword << '(';
  llvm::interleaveComma(block.getArguments(), printer, [&](BlockArgument arg) {
    printer << arg << ": " << arg.getType();
  });
  printer << ") ";
  printer.printRegion(region, /*printEntryBlockArgs=*/false, /*printBlockTerminators=*/printTerminator);
}

ParseResult mlir::pipeline::SoftwarePipelineOp::parse(OpAsmParser& parser, OperationState& result)
{
  OpAsmParser::UnresolvedOperand lowerBound, upperBound, step;
  if (parser.parseOperand(lowerBound) || parser.parseKeyword("to") || parser.parseOperand(upperBound) ||
      parser.parseKeyword("step") || parser.parseOperand(step))
    return failure();

  SmallVector<OpAsmParser::UnresolvedOperand> buffers;
  SmallVector<Type> bufferTypes;
  if (parser.parseKeyword("buffers") || parser.parseLParen() || parser.parseOperandList(buffers) ||
      parser.parseColon() || parser.parseTypeList(bufferTypes) || parser.parseRParen())
    return failure();

  SmallVector<OpAsmParser::UnresolvedOperand> initArgs;
  if (succeeded(parser.parseOptionalKeyword("init_args"))) {
    if (parser.parseLParen() || parser.parseOperandList(initArgs) || parser.parseRParen() ||
        parser.parseArrowTypeList(result.types))
      return failure();
  }

  Builder& builder = parser.getBuilder();

  SmallVector<OpAsmParser::Argument> fetchArgs;
  if (parser.parseKeyword("fetch") || parseIndexArgList(parser, fetchArgs)) return failure();
  Region* fetch = result.addRegion();
  if (parser.parseRegion(*fetch, fetchArgs, /*enableNameShadowing=*/false)) return failure();
  SoftwarePipelineOp::ensureTerminator(*fetch, builder, result.location);

  SmallVector<OpAsmParser::Argument> consumeArgs;
  if (parser.parseKeyword("consume") || parseIndexArgList(parser, consumeArgs)) return failure();
  Region* consume = result.addRegion();
  if (parser.parseRegion(*consume, consumeArgs, /*enableNameShadowing=*/false)) return failure();
  SoftwarePipelineOp::ensureTerminator(*consume, builder, result.location);

  SmallVector<OpAsmParser::UnresolvedOperand> operands{lowerBound, upperBound, step};
  SmallVector<Type> types(3, builder.getIndexType());
  operands.append(buffers.begin(), buffers.end());
  types.append(bufferTypes.begin(), bufferTypes.end());
  operands.append(initArgs.begin(), initArgs.end());
  types.append(result.types.begin(), result.types.end());
  if (parser.resolveOperands(operands, types, parser.getCurrentLocation(), result.operands)) return failure();

  result.getOrAddProperties<SoftwarePipelineOp::Properties>().setOperandSegmentSizes(
    {1, 1, 1, static_cast<int32_t>(buffers.size()), static_cast<int32_t>(initArgs.size())}
  );

  if (parser.parseOptionalAttrDict(result.attributes)) return failure();
  if (Attribute distance = result.attributes.get("distance")) {
    auto attr = dyn_cast<IntegerAttr>(distance);
    if (!attr) return parser.emitError(parser.getCurrentLocation(), "distance must be an integer attribute");
    result.getOrAddProperties<SoftwarePipelineOp::Properties>().distance = attr;
    result.attributes.erase("distance");
  }
  return success();
}

void mlir::pipeline::SoftwarePipelineOp::print(OpAsmPrinter& printer)
{
  printer << " " << getLowerBound() << " to " << getUpperBound() << " step " << getStep();

  printer << " buffers(";
  llvm::interleaveComma(getBuffers(), printer);
  printer << " : " << getBuffers().getTypes() << ")";

  if (!getInitArgs().empty()) {
    printer << " init_args(";
    llvm::interleaveComma(getInitArgs(), printer);
    printer << ") -> (" << getInitArgs().getTypes() << ")";
  }

  printer << ' ';
  printRegionWithArgs(printer, getFetch(), "fetch", /*printTerminator=*/false);
  printer << ' ';
  printRegionWithArgs(printer, getConsume(), "consume", /*printTerminator=*/!getInitArgs().empty());

  printer.printOptionalAttrDict((*this)->getAttrDictionary().getValue(), {"operandSegmentSizes"});
}
