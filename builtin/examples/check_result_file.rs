//! Loads a result JSON written by run-scir (streamed or not) and validates it:
//! full checker pass plus every circuit gate implemented exactly once.
//!
//! Usage: check_result_file <circuit.qasm> <result.json>

use builtin::checker::check_result;
use builtin::scir::{compact_layout, default_registry, scir_transitions, ScirGateImplementation};
use solver::structures::CompilerResult;
use solver::utils::extract_scmr_gates;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (circ_path, result_path) = (&args[1], &args[2]);
    let circ = extract_scmr_gates(circ_path);
    let arch = compact_layout(circ.qubits.len());

    let file = std::fs::File::open(result_path).expect("open result file");
    let result: CompilerResult<ScirGateImplementation> =
        serde_json::from_reader(std::io::BufReader::new(file)).expect("parse result JSON");

    assert_eq!(
        result.transitions.len(),
        result.steps.len() - 1,
        "transitions/steps invariant violated"
    );

    let mut seen: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for s in &result.steps {
        for ig in &s.implemented_gates {
            *seen.entry(ig.gate.id).or_insert(0) += 1;
        }
    }
    let mut bad = 0;
    for gate in &circ.gates {
        match seen.get(&gate.id) {
            Some(1) => {}
            Some(n) => {
                eprintln!("gate {} implemented {} times", gate.id, n);
                bad += 1;
            }
            None => {
                eprintln!("gate {} missing", gate.id);
                bad += 1;
            }
        }
    }
    if bad > 0 {
        eprintln!("FAILED: {} gate-coverage errors", bad);
        std::process::exit(1);
    }

    let registry = default_registry();
    let transitions = |step: &_| scir_transitions(step, &arch);
    match check_result(&result, &arch, &registry, &transitions) {
        Ok(()) => println!(
            "PASSED: {} steps, {} gates, checker clean",
            result.steps.len(),
            circ.gates.len()
        ),
        Err(errors) => {
            eprintln!("FAILED: {} checker error(s)", errors.len());
            for e in errors.iter().take(5) {
                eprintln!("  {:?}", e);
            }
            std::process::exit(1);
        }
    }
}
