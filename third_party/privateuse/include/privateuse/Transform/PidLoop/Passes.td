#ifndef PRIVATEUSE_TRANSFORM_PIDLOOP_PASSES_TD
#define PRIVATEUSE_TRANSFORM_PIDLOOP_PASSES_TD

include "mlir/Pass/PassBase.td"

def PidLoop : Pass<"privateuse-pid-loop", "mlir::ModuleOp"> {
  let summary = "Map program ids onto physical threads";
  let description = [{
    Maps the program ids of every public kernel onto the physical threads:

      %tid = pumem.get_physical_id
      scf.for %l = %tid to %total step num_pids {
        ... kernel body, with every tt.get_program_id replaced by the
            decomposition of %l into the x, y and z program ids ...
      }

    The grid is a launch-time value: ArithToLinalg appends three i32 arguments
    tagged pumem.num_grid = x / y / z to every kernel, and this pass reads them
    to bound the loop (total = nx * ny * nz) and to decompose the linear
    program id at run time (x = %l % nx, y = (%l / nx) % ny, z = %l / nx / ny).
    num_pids is the number of physical threads and becomes the loop step.

    A kernel without tagged grid arguments is left untouched.

    Kernels are the public, non-external functions with a single block and no
    results; private helpers are left untouched.
  }];
  let options = [
    Option<"numPids", "num-pids", "int64_t", /*default=*/"0",
           "Number of physical threads; the program loop strides by it">
  ];
  let constructor = "mlir::triton::createPidLoopPass()";
}

#endif
