use std::collections::HashSet;

use solver::structures::*;

use crate::scir::{GateDefRegistry, ScirArchitecture, ScirGateImplementation};

type ScirStep = Step<ScirGateImplementation>;

#[derive(Debug)]
pub enum CheckError {
    /// The recorded implementation is not in the realization set for this gate.
    InvalidRealization { step_idx: usize, gate_id: usize },
    /// The map in `step_idx` does not match the expected map derived from the
    /// previous step's gate effects and transition.
    MapMismatch {
        step_idx: usize,
        qubit: Qubit,
        expected: Location,
        found: Location,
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
        map: step.map.clone(),
        implemented_gates: HashSet::new(),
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
    // Start from the current map and apply gate effects.
    let mut expected_map = step.map.clone();
    let completed: Vec<_> = step.implemented_gates.iter().cloned().collect();
    crate::scir::apply_map_effects(&mut expected_map, &completed, registry);

    // Apply the matching transition on top.
    // TODO: when non-identity transitions exist (e.g. SWAPs), apply them here
    // by matching on `transition_repr` rather than always using the first
    // transition. For now `IdTransition` is the only transition so the map is
    // unchanged after the transition step.
    let after_transition_map = {
        let intermediate_step = ScirStep {
            map: expected_map,
            implemented_gates: step.implemented_gates.clone(),
        };
        let candidates = transitions_fn(&intermediate_step);
        let matched: Option<&T> = transition_repr
            .and_then(|repr| candidates.iter().find(|t| t.repr() == repr));
        match matched {
            Some(t) => t.apply(&intermediate_step).map,
            None => {
                // TODO: emit a dedicated error variant when the transition repr
                // cannot be matched rather than falling back silently.
                intermediate_step.map
            }
        }
    };

    // Compare expected vs recorded.
    for (qubit, &expected_loc) in &after_transition_map {
        let found_loc = next_step.map.get(qubit).copied();
        match found_loc {
            Some(loc) if loc == expected_loc => {}
            Some(loc) => errors.push(CheckError::MapMismatch {
                step_idx: next_step_idx,
                qubit: *qubit,
                expected: expected_loc,
                found: loc,
            }),
            None => errors.push(CheckError::MapMismatch {
                step_idx: next_step_idx,
                qubit: *qubit,
                expected: expected_loc,
                found: Location::new(usize::MAX),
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

        match check_result(&result, &arch, &registry, &scir_transitions) {
            Ok(()) => {}
            Err(errors) => panic!("checker found {} error(s): {:?}", errors.len(), errors),
        }
    }
}
