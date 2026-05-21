use builtin::scir::{
    scir_solve, scir_solve_chunked, scir_solve_chunked_alternating,
    scir_solve_joint_optimize_parallel, scir_solve_par,
};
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
    Chunked,
    ChunkedAlternating,
}

#[derive(Parser)]
struct Args {
    circuit: String,
    arch: Arch,
    mode: Mode,
    /// Number of chunks for chunked modes (default: 4)
    #[arg(long, default_value_t = 1)]
    chunks: usize,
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
        Mode::Chunked => scir_solve_chunked(&circ, &arch, args.chunks),
        Mode::ChunkedAlternating => scir_solve_chunked_alternating(&circ, &arch, args.chunks),
    };

    eprintln!(
        "done  steps={}  cost={:.1}",
        res.steps.len(),
        res.cost
    );
    serde_json::to_writer(std::io::stdout(), &res).map_err(IOError::OutputErr)
}
