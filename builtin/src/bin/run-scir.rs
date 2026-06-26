use builtin::checker::check_result;
use builtin::scir::{
    default_registry, scir_solve, scir_solve_chunked, scir_solve_chunked_alternating,
    scir_solve_joint_optimize_parallel, scir_solve_par, scir_transitions,
};
use clap::{Parser, ValueEnum};
use serde_json;
use solver::utils::{self, IOError};

#[derive(Clone, ValueEnum)]
enum Arch {
    Compact,
    SquareSparse,
    TestCompact,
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
    /// Skip mapping heuristic (isomorphism + SA); use a random initial map instead
    #[arg(long, default_value_t = false)]
    no_heuristic: bool,
    /// Write JSON output to this file instead of stdout
    #[arg(long)]
    output: Option<String>,
    /// Run the checker on the result and report any errors
    #[arg(long, default_value_t = false)]
    check: bool,
}

fn main() -> Result<(), IOError> {
    let args = Args::parse();
    let circ = utils::extract_scmr_gates(&args.circuit);
    let arch = match args.arch {
        Arch::Compact => builtin::scir::compact_layout(circ.qubits.len()),
        Arch::SquareSparse => builtin::scir::square_sparse_layout(circ.qubits.len()),
        Arch::TestCompact => builtin::scir::test_compact(circ.qubits.len()),
    };

    let h = !args.no_heuristic;
    let res = match args.mode {
        Mode::Onepass => scir_solve(&circ, &arch, h),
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

    if args.check {
        let registry = default_registry();
        let transitions_fn = |step: &_| scir_transitions(step, &arch);
        match check_result(&res, &arch, &registry, &transitions_fn) {
            Ok(()) => eprintln!("check passed"),
            Err(errors) => {
                eprintln!("check failed: {} error(s)", errors.len());
                for e in &errors {
                    eprintln!("  {:?}", e);
                }
                std::process::exit(1);
            }
        }
    }

    match args.output {
        Some(path) => {
            let file = std::fs::File::create(&path).expect("failed to create output file");
            serde_json::to_writer(file, &res).map_err(IOError::OutputErr)
        }
        None => serde_json::to_writer(std::io::stdout(), &res).map_err(IOError::OutputErr),
    }
}
