use std::collections::{HashMap, HashSet};

use solver::structures::*;

use crate::scir::{GateDefRegistry, ScirArchitecture, ScirGateImplementation};

type ScirStep = Step<ScirGateImplementation>;

#[derive(Debug)]
pub enum CheckError {
    /// The recorded implementation is not in the realization set for this gate.
    InvalidRealization { step_idx: usize, gate_id: usize },
    /// The recorded transition repr does not match any candidate transition from this step.
    InvalidTransition { step_idx: usize, repr: String },
    /// The map in `step_idx` does not match the expected map derived from the
    /// previous step's gate effects and transition.
    MapMismatch {
        step_idx: usize,
        qubit: Qubit,
        expected: PatchState,
        found: Option<PatchState>,
    },
}

/// Checks that every gate implementation in `result` is a valid realization
/// and that map effects are correctly applied between consecutive steps.
///
/// `transitions_fn` mirrors the signature passed to `solve`: given a step it
/// returns the candidate transitions so we can look up the applied one by repr.
pub fn check_result<T>(
    result: &CompilerResult<ScirGateImplementation>,
    arch: &ScirArchitecture,
    registry: &GateDefRegistry,
    transitions_fn: &impl Fn(&ScirStep) -> Vec<T>,
) -> Result<(), Vec<CheckError>>
where
    T: Transition<ScirGateImplementation, ScirArchitecture>,
{
    let mut errors = Vec::new();

    for (i, step) in result.steps.iter().enumerate() {
        check_realizations(step, arch, registry, i, &mut errors);

        if i + 1 < result.steps.iter().count() {
            let transition_repr = result.transitions.get(i).map(|s| s.as_str());
            check_map_transition(
                step,
                &result.steps[i + 1],
                arch,
                registry,
                transitions_fn,
                transition_repr,
                i + 1,
                &mut errors,
            );
        }
    }

    if errors.is_empty() { Ok(()) } else { Err(errors) }
}

/// For each implemented gate in `step`, verifies the recorded implementation
/// appears in the realization set.
///
/// Note: realizations are checked against a step with no other gates yet
/// implemented (same map, empty implemented_gates). This is conservative —
/// it catches invalid paths but does not verify that the specific ordering
/// used during solving was also conflict-free.
/// TODO: thread through per-gate ordering so we can check against the exact
/// prefix state that was present when each gate was routed.
fn check_realizations(
    step: &ScirStep,
    arch: &ScirArchitecture,
    registry: &GateDefRegistry,
    step_idx: usize,
    errors: &mut Vec<CheckError>,
) {
    let empty_step = ScirStep {
        time: step.time,
        map: step.map.clone(),
        implemented_gates: HashSet::new(),
        in_progress: HashMap::new(),
    };

    for ig in &step.implemented_gates {
        let valid: HashSet<ScirGateImplementation> = registry
            .get_def(&ig.gate.gate_type())
            .map(|def| def.realizations(&empty_step, arch, &ig.gate).collect())
            .unwrap_or_default();

        if !valid.contains(&ig.implementation) {
            errors.push(CheckError::InvalidRealization {
                step_idx,
                gate_id: ig.gate.id,
            });
        }
    }
}

/// Verifies that `next_step.map` equals the map you get by:
///   1. Applying each completed gate's `map_effect` to `step.map`.
///   2. Applying the transition identified by `transition_repr`.
///   3. Applying map effects for any `in_progress` gates that finish by `next_step.time`.
fn check_map_transition<T>(
    step: &ScirStep,
    next_step: &ScirStep,
    _arch: &ScirArchitecture,
    registry: &GateDefRegistry,
    transitions_fn: &impl Fn(&ScirStep) -> Vec<T>,
    transition_repr: Option<&str>,
    next_step_idx: usize,
    errors: &mut Vec<CheckError>,
) where
    T: Transition<ScirGateImplementation, ScirArchitecture>,
{
    // Start from the current map and apply gate effects for gates completed this step.
    let mut expected_map = step.map.clone();
    let completed: Vec<_> = step.implemented_gates.iter().cloned().collect();
    crate::scir::apply_map_effects(&mut expected_map, &completed, registry);

    // Apply the matching transition.
    let intermediate_step = {
        let pre_transition = ScirStep {
            time: step.time,
            map: expected_map,
            implemented_gates: step.implemented_gates.clone(),
            in_progress: step.in_progress.clone(),
        };
        let candidates = transitions_fn(&pre_transition);
        let matched: Option<&T> = transition_repr
            .and_then(|repr| candidates.iter().find(|t| t.repr() == repr));
        match matched {
            Some(t) => t.apply(&pre_transition),
            None => {
                if let Some(repr) = transition_repr {
                    errors.push(CheckError::InvalidTransition {
                        step_idx: next_step_idx,
                        repr: repr.to_string(),
                    });
                }
                pre_transition
            }
        }
    };

    // Apply map effects for any in_progress gates that finish by next_step.time.
    let mut expected_map = intermediate_step.map.clone();
    let deferred_done: Vec<_> = intermediate_step.in_progress.iter()
        .filter(|(_, &finish_at)| finish_at <= next_step.time)
        .map(|(ig, _)| ig.clone())
        .collect();
    crate::scir::apply_map_effects(&mut expected_map, &deferred_done, registry);

    // Compare expected vs recorded.
    for (qubit, expected_ps) in &expected_map {
        let found = next_step.map.get(qubit).cloned();
        match &found {
            Some(ps) if ps == expected_ps => {}
            _ => errors.push(CheckError::MapMismatch {
                step_idx: next_step_idx,
                qubit: *qubit,
                expected: expected_ps.clone(),
                found,
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scir::{compact_layout, default_registry, scir_solve, scir_transitions};
    use solver::utils::extract_scmr_gates;

    #[test]
    fn checker_passes_on_3_17_13() {
        let circ = extract_scmr_gates("../demo/3_17_13.qasm");
        let arch = compact_layout(circ.qubits.len());
        let result = scir_solve(&circ, &arch);
        let registry = default_registry();

        // serde_json::to_writer(std::io::stdout(), &result).unwrap();

        let transitions = |step: &crate::scir::ScirStep| scir_transitions(step, &arch);
        match check_result(&result, &arch, &registry, &transitions) {
            Ok(()) => {}
            Err(errors) => panic!("checker found {} error(s): {:?}", errors.len(), errors),
        }
    }

    #[test]
    fn alternating_chunked_solve_produces_valid_result() {
        use crate::scir::{scir_solve_chunked_alternating, scir_transitions};
        let circ = extract_scmr_gates("../demo/3_17_13.qasm");
        let arch = compact_layout(circ.qubits.len());
        let result = scir_solve_chunked_alternating(&circ, &arch, 4);
        // serde_json::to_writer(std::io::stdout(), &result).unwrap();
        assert!(!result.steps.is_empty(), "alternating result should have steps");
        let all_implemented: std::collections::HashSet<usize> = result.steps.iter()
            .flat_map(|s| s.implemented_gates.iter().map(|ig| ig.gate.id))
            .collect();
        for gate in &circ.gates {
            assert!(all_implemented.contains(&gate.id),
                "gate {} not implemented in alternating result", gate.id);
        }
        let registry = default_registry();
        let transitions = |step: &crate::scir::ScirStep| scir_transitions(step, &arch);
        match check_result(&result, &arch, &registry, &transitions) {
            Ok(()) => {}
            Err(errors) => panic!("checker found {} error(s): {:?}", errors.len(), errors),
        }
    }

    #[test]
    fn chunked_solve_produces_valid_result() {
        use crate::scir::{scir_solve_chunked, scir_transitions};
        let circ = extract_scmr_gates("../demo/3_17_13.qasm");
        let arch = compact_layout(circ.qubits.len());
        let result = scir_solve_chunked(&circ, &arch, 3);
        // serde_json::to_writer(std::io::stdout(), &result).unwrap();
        assert!(!result.steps.is_empty(), "chunked result should have steps");
        // All circuit gates must appear in implemented_gates across all steps.
        let all_implemented: std::collections::HashSet<usize> = result.steps.iter()
            .flat_map(|s| s.implemented_gates.iter().map(|ig| ig.gate.id))
            .collect();
        for gate in &circ.gates {
            assert!(all_implemented.contains(&gate.id),
                "gate {} not implemented in chunked result", gate.id);
        }
        let registry = default_registry();
        let transitions = |step: &crate::scir::ScirStep| scir_transitions(step, &arch);
        match check_result(&result, &arch, &registry, &transitions) {
            Ok(()) => {}
            Err(errors) => panic!("checker found {} error(s): {:?}", errors.len(), errors),
        }
    }
}
