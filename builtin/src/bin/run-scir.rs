use builtin::checker::check_result;
use mimalloc::MiMalloc;
use builtin::scir::{
    compress_to_parallel_depth, default_registry, scir_random_map, scir_solve, scir_solve_chunked,
    scir_solve_chunked_alternating, scir_solve_chunked_alternating_with_map,
    scir_solve_chunked_with_map, scir_solve_joint_optimize_parallel,
    scir_solve_parallel_merge, scir_solve_parallel_merge_streaming,
    scir_solve_parallel_merge_with_map, scir_solve_par, scir_transitions, ReconcileStrategy,
};
use builtin::scir::ScirGateImplementation;
use clap::{Parser, ValueEnum};
use serde::Serialize;
use serde_json;
use solver::structures::CompilerResult;
use solver::utils::{self, IOError};

/// `CompilerResult` plus the CLI-computed pre-compression depth, streamed as one
/// flat JSON object (identical shape to the old `to_value`-then-insert output).
#[derive(Serialize)]
struct OutputResult<'a> {
    #[serde(flatten)]
    result: &'a CompilerResult<ScirGateImplementation>,
    pre_compress_depth: usize,
}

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
    /// FastLS-style chunking: every chunk routes independently in parallel
    /// from the same fixed map, with no reconciliation between chunks (see
    /// `scir_solve_parallel_merge`'s doc comment for what that means and
    /// doesn't guarantee for SCIR).
    ParallelMerge,
}

#[derive(Clone, ValueEnum)]
enum Reconcile {
    Reversal,
    ReversalCompressed,
    Maps,
    Sabre,
}

#[derive(Parser)]
struct Args {
    circuit: String,
    arch: Arch,
    mode: Mode,
    /// Number of chunks for chunked modes
    #[arg(long, default_value_t = 1)]
    chunks: usize,
    /// Steps re-solved together at each chunk seam, for --mode parallel-merge
    #[arg(long, default_value_t = 0)]
    merge_layers: usize,
    /// Reconciliation strategy for chunked modes
    #[arg(long, value_enum, default_value_t = Reconcile::Reversal)]
    reconcile: Reconcile,
    /// Skip mapping heuristic (isomorphism + SA); use a random initial map instead
    #[arg(long, default_value_t = false)]
    no_heuristic: bool,
    /// Write JSON output to this file instead of stdout
    #[arg(long)]
    output: Option<String>,
    /// Run the checker on the result and report any errors
    #[arg(long, default_value_t = false)]
    check: bool,
    /// Report the parallel depth (merge non-conflicting adjacent steps)
    #[arg(long, default_value_t = false)]
    depth: bool,
    /// Fix the initial qubit mapping seed (for reproducible / fair comparisons)
    #[arg(long)]
    seed: Option<u64>,
    /// Stream the result JSON to --output as it is produced instead of holding the
    /// whole result in memory. parallel-merge only; incompatible with --check and
    /// --depth (both need the full result loaded — run them on the written file's
    /// content separately if needed).
    #[arg(long, default_value_t = false)]
    stream: bool,
}

/// The search allocates heavily (map clones, per-step candidate sets); the
/// system allocator showed up in the profile.
#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn main() -> Result<(), IOError> {
    let args = Args::parse();
    let circ = utils::extract_scmr_gates(&args.circuit);
    let arch = match args.arch {
        Arch::Compact => builtin::scir::compact_layout(circ.qubits.len()),
        Arch::SquareSparse => builtin::scir::square_sparse_layout(circ.qubits.len()),
        Arch::TestCompact => builtin::scir::test_compact(circ.qubits.len()),
    };

    let reconcile = match args.reconcile {
        Reconcile::Reversal => ReconcileStrategy::Reversal,
        Reconcile::ReversalCompressed => ReconcileStrategy::ReversalCompressed,
        Reconcile::Maps => ReconcileStrategy::Maps,
        Reconcile::Sabre => ReconcileStrategy::Sabre,
    };

    if args.stream {
        if !matches!(args.mode, Mode::ParallelMerge) {
            eprintln!("--stream is only supported with --mode parallel-merge");
            std::process::exit(2);
        }
        if args.check || args.depth {
            eprintln!("--stream is incompatible with --check and --depth (they need the full result in memory)");
            std::process::exit(2);
        }
        let Some(path) = &args.output else {
            eprintln!("--stream requires --output <path>");
            std::process::exit(2);
        };
        let m0 = match args.seed {
            Some(seed) => scir_random_map(&circ, &arch, seed),
            None => builtin::scir::scir_random_alg_map(&circ, &arch),
        };
        let file = std::fs::File::create(path).expect("failed to create output file");
        let summary = scir_solve_parallel_merge_streaming(
            &circ,
            &arch,
            args.chunks,
            args.merge_layers,
            m0,
            std::io::BufWriter::new(file),
        )
        .expect("streaming solve failed");
        eprintln!(
            "streamed {} steps, {} transitions, pre_compress_depth={}",
            summary.steps, summary.transitions, summary.pre_compress_depth
        );
        return Ok(());
    }

    let h = !args.no_heuristic;
    let mut res = match (args.mode, args.seed) {
        (Mode::Chunked, Some(seed)) => {
            let m0 = scir_random_map(&circ, &arch, seed);
            scir_solve_chunked_with_map(&circ, &arch, args.chunks, reconcile, m0)
        }
        (Mode::ChunkedAlternating, Some(seed)) => {
            let m0 = scir_random_map(&circ, &arch, seed);
            scir_solve_chunked_alternating_with_map(&circ, &arch, args.chunks, reconcile, m0)
        }
        (Mode::ParallelMerge, Some(seed)) => {
            let m0 = scir_random_map(&circ, &arch, seed);
            scir_solve_parallel_merge_with_map(&circ, &arch, args.chunks, args.merge_layers, m0)
        }
        (Mode::Onepass, _) => scir_solve(&circ, &arch, h),
        (Mode::Parallel, _) => scir_solve_par(&circ, &arch),
        (Mode::JointOptimizePar, _) => scir_solve_joint_optimize_parallel(&circ, &arch),
        (Mode::Chunked, None) => scir_solve_chunked(&circ, &arch, args.chunks, reconcile),
        (Mode::ChunkedAlternating, None) => scir_solve_chunked_alternating(&circ, &arch, args.chunks, reconcile),
        (Mode::ParallelMerge, None) => scir_solve_parallel_merge(&circ, &arch, args.chunks, args.merge_layers),
    };

    let pre_compress_steps = res.steps.len();
    let pre_compress_moves = res.transitions.iter().filter(|t| t.as_str() != "id").count();

    if args.depth {
        res = compress_to_parallel_depth(&res);
    }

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

    // Stream the result straight to the writer. The previous `serde_json::to_value`
    // round-trip (used to splice in `pre_compress_depth`) materialised the whole
    // result as a `Value` tree first — BTree nodes plus an owned `String` key per
    // map entry per step — which measured 15-20x the size of the native structs
    // (3.6 GB live for a 62k-step result, the dominant cost of the entire run).
    // A `#[serde(flatten)]` wrapper adds the extra field with no intermediate tree.
    let out = OutputResult {
        result: &res,
        pre_compress_depth: pre_compress_steps + pre_compress_moves,
    };

    match args.output {
        Some(path) => {
            let file = std::fs::File::create(&path).expect("failed to create output file");
            serde_json::to_writer(std::io::BufWriter::new(file), &out).map_err(IOError::OutputErr)
        }
        None => serde_json::to_writer(std::io::BufWriter::new(std::io::stdout()), &out)
            .map_err(IOError::OutputErr),
    }
}
