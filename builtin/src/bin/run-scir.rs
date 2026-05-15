use builtin::scir::{scir_solve, scir_solve_joint_optimize_parallel, scir_solve_par};
use clap::{Parser, ValueEnum};
use serde_json;
use solver::utils::{self, IOError};

#[derive(Clone, ValueEnum)]
enum Arch {
    Compact,
    SquareSparse,
}

#[derive(Clone, ValueEnum)]
enum Mode {
    Onepass,
    Parallel,
    JointOptimizePar,
}

#[derive(Parser)]
struct Args {
    circuit: String,
    arch: Arch,
    mode: Mode,
}

fn main() -> Result<(), IOError> {
    let args = Args::parse();
    let circ = utils::extract_scmr_gates(&args.circuit);
    let arch = match args.arch {
        Arch::Compact => builtin::scir::compact_layout(circ.qubits.len()),
        Arch::SquareSparse => builtin::scir::square_sparse_layout(circ.qubits.len()),
    };
    let res = match args.mode {
        Mode::Onepass => scir_solve(&circ, &arch),
        Mode::Parallel => scir_solve_par(&circ, &arch),
        Mode::JointOptimizePar => scir_solve_joint_optimize_parallel(&circ, &arch),
    };
    serde_json::to_writer(std::io::stdout(), &res).map_err(IOError::OutputErr)
}
