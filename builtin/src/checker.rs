// Fx hashing: these maps are keyed by small integers and are rebuilt
// constantly in the routing loop, where SipHash dominated the profile.
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};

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
        implemented_gates: HashSet::default(),
        in_progress: HashMap::default(),
    };

    for ig in &step.implemented_gates {
        let valid = registry
            .get_def(&ig.gate.gate_type())
            .map(|def| def.is_valid_realization(&empty_step, arch, &ig.gate, &ig.implementation))
            .unwrap_or(false);

        if !valid {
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
    let mut expected_map = (*step.map).clone();
    let completed: Vec<_> = step.implemented_gates.iter().cloned().collect();
    crate::scir::apply_map_effects(&mut expected_map, &completed, registry);

    // Apply the matching transition.
    let intermediate_step = {
        let pre_transition = ScirStep {
            time: step.time,
            map: std::sync::Arc::new(expected_map),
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
    let mut expected_map = (*intermediate_step.map).clone();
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
    use crate::scir::{compact_layout, default_registry, scir_solve, scir_transitions, test_compact, ReconcileStrategy};
    use solver::utils::extract_scmr_gates;

    #[test]
    fn checker_passes_on_3_17_13() {
        let circ = extract_scmr_gates("../demo/3_17_13.qasm");
        let arch = compact_layout(circ.qubits.len());
        let result = scir_solve(&circ, &arch, false);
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
        let arch = test_compact(circ.qubits.len());
        let result = scir_solve_chunked_alternating(&circ, &arch, 4, ReconcileStrategy::Reversal);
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
        let arch = test_compact(circ.qubits.len());
        let result = scir_solve_chunked(&circ, &arch, 3, ReconcileStrategy::Reversal);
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

    /// `scir_solve_parallel_merge` now reconciles every seam (chunk boundary or
    /// re-solved merge circuit) with Move gates, so — unlike its first pass — the
    /// spliced result should pass the full checker, not just a gate-coverage check.
    #[test]
    fn parallel_merge_solve_produces_valid_result() {
        use crate::scir::{scir_solve_parallel_merge, scir_transitions};
        let circ = extract_scmr_gates("../demo/3_17_13.qasm");
        let arch = test_compact(circ.qubits.len());
        let result = scir_solve_parallel_merge(&circ, &arch, 3, 2);
        assert!(!result.steps.is_empty(), "parallel-merge result should have steps");

        let mut seen: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
        for s in &result.steps {
            for ig in &s.implemented_gates {
                *seen.entry(ig.gate.id).or_insert(0) += 1;
            }
        }
        for gate in &circ.gates {
            match seen.get(&gate.id) {
                Some(1) => {}
                Some(n) => panic!("gate {} implemented {} times, expected exactly once", gate.id, n),
                None => panic!("gate {} not implemented in parallel-merge result", gate.id),
            }
        }
        assert_eq!(seen.len(), circ.gates.len(), "no extra gates should appear");

        let registry = default_registry();
        let transitions = |step: &crate::scir::ScirStep| scir_transitions(step, &arch);
        match check_result(&result, &arch, &registry, &transitions) {
            Ok(()) => {}
            Err(errors) => panic!("checker found {} error(s): {:?}", errors.len(), errors),
        }
    }

    /// The streaming variant must produce output that, loaded back, is exactly as
    /// valid as the in-RAM path's result: full checker pass plus every circuit
    /// gate implemented exactly once. This round-trips through the actual JSON
    /// bytes the CLI would write, so it also covers the serialize/deserialize
    /// pair (including the in_progress seq encoding).
    #[test]
    fn parallel_merge_streaming_output_is_valid() {
        use crate::scir::{
            scir_random_alg_map, scir_solve_parallel_merge_streaming, scir_transitions,
            ScirGateImplementation,
        };
        use solver::structures::CompilerResult;

        let circ = extract_scmr_gates("../demo/3_17_13.qasm");
        let arch = test_compact(circ.qubits.len());
        for merge_layers in [0usize, 2] {
            let m0 = scir_random_alg_map(&circ, &arch);
            let mut buf: Vec<u8> = Vec::new();
            let summary =
                scir_solve_parallel_merge_streaming(&circ, &arch, 3, merge_layers, m0, &mut buf)
                    .expect("streaming solve should succeed");

            let result: CompilerResult<ScirGateImplementation> =
                serde_json::from_slice(&buf).expect("streamed JSON should parse back");
            assert_eq!(result.steps.len(), summary.steps);
            assert_eq!(result.transitions.len(), summary.transitions);
            assert_eq!(
                result.transitions.len(),
                result.steps.len() - 1,
                "transitions/steps invariant"
            );

            let mut seen: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
            for s in &result.steps {
                for ig in &s.implemented_gates {
                    *seen.entry(ig.gate.id).or_insert(0) += 1;
                }
            }
            for gate in &circ.gates {
                match seen.get(&gate.id) {
                    Some(1) => {}
                    Some(n) => panic!(
                        "merge_layers={}: gate {} implemented {} times, expected exactly once",
                        merge_layers, gate.id, n
                    ),
                    None => panic!(
                        "merge_layers={}: gate {} not implemented in streamed result",
                        merge_layers, gate.id
                    ),
                }
            }

            let registry = default_registry();
            let transitions = |step: &crate::scir::ScirStep| scir_transitions(step, &arch);
            match check_result(&result, &arch, &registry, &transitions) {
                Ok(()) => {}
                Err(errors) => panic!(
                    "merge_layers={}: checker found {} error(s): {:?}",
                    merge_layers,
                    errors.len(),
                    errors
                ),
            }
        }
    }

    /// With `merge_layers == 0` this is pure per-chunk solve + reconciliation
    /// (no re-solved boundary circuits) — exercised separately since it skips
    /// the boundary-circuit path entirely.
    #[test]
    fn parallel_merge_solve_with_zero_merge_layers_produces_valid_result() {
        use crate::scir::{scir_solve_parallel_merge, scir_transitions};
        let circ = extract_scmr_gates("../demo/3_17_13.qasm");
        let arch = test_compact(circ.qubits.len());
        let result = scir_solve_parallel_merge(&circ, &arch, 4, 0);
        let all_implemented: std::collections::HashSet<usize> = result.steps.iter()
            .flat_map(|s| s.implemented_gates.iter().map(|ig| ig.gate.id))
            .collect();
        for gate in &circ.gates {
            assert!(all_implemented.contains(&gate.id),
                "gate {} not implemented with merge_layers=0", gate.id);
        }

        let registry = default_registry();
        let transitions = |step: &crate::scir::ScirStep| scir_transitions(step, &arch);
        match check_result(&result, &arch, &registry, &transitions) {
            Ok(()) => {}
            Err(errors) => panic!("checker found {} error(s): {:?}", errors.len(), errors),
        }
    }

    /// Compute the location footprint of a gate op (at original step j) or move op
    /// (transition j → j+1), mirroring the flat-op logic in `compress_to_parallel_depth`.
    fn gate_op_locations(
        result: &CompilerResult<ScirGateImplementation>,
        step_idx: usize,
    ) -> std::collections::HashSet<solver::structures::Location> {
        use std::collections::HashSet;
        let mut locs = HashSet::default();
        let step = &result.steps[step_idx];
        for ig in &step.implemented_gates {
            for q in &ig.gate.qubits {
                if let Some(ps) = step.map.get(q) { locs.insert(ps.location); }
            }
            for &loc in ig.implementation.ancillae() { locs.insert(loc); }
        }
        locs
    }

    fn move_op_locations(
        result: &CompilerResult<ScirGateImplementation>,
        src_step: usize,
    ) -> std::collections::HashSet<solver::structures::Location> {
        use std::collections::HashSet;
        let mut locs = HashSet::default();
        let (prev, next) = (&result.steps[src_step], &result.steps[src_step + 1]);
        for (q, prev_ps) in prev.map.iter() {
            if next.map.get(q).map(|ps| ps.location) != Some(prev_ps.location) {
                locs.insert(prev_ps.location);
                if let Some(ps) = next.map.get(q) { locs.insert(ps.location); }
            }
        }
        locs
    }

    /// Build the same flat op list that `compress_to_parallel_depth` uses:
    /// for each original step j, emit a gate op (if any gates) then a move op (if j < n-1).
    /// Returns (op_locs, is_move, step_idx) for each op.
    fn build_op_list(
        result: &CompilerResult<ScirGateImplementation>,
    ) -> Vec<(std::collections::HashSet<solver::structures::Location>, bool, usize)> {
        let n = result.steps.len();
        let mut ops = Vec::new();
        for j in 0..n {
            if !result.steps[j].implemented_gates.is_empty() {
                ops.push((gate_op_locations(result, j), false, j));
            }
            if j < n - 1 {
                ops.push((move_op_locations(result, j), true, j));
            }
        }
        ops
    }

    /// Verify that every parallel slot in `compressed`:
    /// 1. All ops (gate and move) within the slot have pairwise disjoint location sets.
    /// 2. The slot's move count matches the "parallel(N)" label.
    /// 3. Each move op is individually valid (via check_result on a 2-step sub-result).
    /// 4. The slot's end map matches the original.
    fn assert_slots_non_conflicting(
        original: &CompilerResult<ScirGateImplementation>,
        compressed: &CompilerResult<ScirGateImplementation>,
        arch: &crate::scir::ScirArchitecture,
    ) {
        use std::collections::HashSet;
        use crate::scir::{default_registry, scir_transitions};
        use solver::structures::Location;
        let registry = default_registry();
        let transitions_fn = |step: &_| scir_transitions(step, arch);

        let ops = build_op_list(original);

        // Re-run the same greedy grouping as compress_to_parallel_depth so we get
        // exact slot boundaries (including which gate ops fall in which slot).
        let mut slot_ranges: Vec<(usize, usize)> = vec![]; // (first_op_idx, last_op_idx)
        if !ops.is_empty() {
            let mut slot_start = 0usize;
            let mut slot_locs: HashSet<Location> = ops[0].0.clone();
            for i in 1..ops.len() {
                if ops[i].0.is_disjoint(&slot_locs) {
                    slot_locs.extend(&ops[i].0);
                } else {
                    slot_ranges.push((slot_start, i - 1));
                    slot_start = i;
                    slot_locs = ops[i].0.clone();
                }
            }
            slot_ranges.push((slot_start, ops.len() - 1));
        }

        assert_eq!(
            slot_ranges.len(), compressed.transitions.len(),
            "number of slots from re-grouping ({}) differs from compressed transitions ({})",
            slot_ranges.len(), compressed.transitions.len()
        );

        for (slot, &(op_start, op_end)) in slot_ranges.iter().enumerate() {
            let slot_ops = &ops[op_start..=op_end];

            // Check 1: pairwise disjointness of all ops in the slot.
            for a in 0..slot_ops.len() {
                for b in (a + 1)..slot_ops.len() {
                    assert!(
                        slot_ops[a].0.is_disjoint(&slot_ops[b].0),
                        "slot {} has conflicting ops {} (is_move={}, step={}) and \
                         {} (is_move={}, step={}): overlap={:?}",
                        slot,
                        op_start + a, slot_ops[a].1, slot_ops[a].2,
                        op_start + b, slot_ops[b].1, slot_ops[b].2,
                        slot_ops[a].0.intersection(&slot_ops[b].0).collect::<Vec<_>>()
                    );
                }
            }

            // Check 2: move count matches the "parallel(N)" label.
            let move_count = slot_ops.iter().filter(|o| o.1).count();
            let label_count: usize = compressed.transitions[slot]
                .trim_start_matches("parallel(")
                .trim_end_matches(')')
                .parse()
                .expect("transition label should be 'parallel(N)'");
            assert_eq!(move_count, label_count,
                "slot {} move count {} != label parallel({})", slot, move_count, label_count);

            // Check 3: each move op is individually valid via check_result.
            for op in slot_ops.iter().filter(|o| o.1) {
                let src = op.2;
                let move_result = CompilerResult {
                    steps: original.steps[src..=src + 1].to_vec(),
                    transitions: original.transitions[src..src + 1].to_vec(),
                    cost: 0.0,
                    thread_id: None,
                    elapsed_time: None,
                };
                match check_result(&move_result, arch, &registry, &transitions_fn) {
                    Ok(()) => {}
                    Err(errors) => panic!(
                        "slot {} move op at transition {} failed check: {:?}",
                        slot, src, errors
                    ),
                }
            }

            // Check 4: compressed slot end map matches original.
            let last_move_src = slot_ops.iter().filter(|o| o.1).map(|o| o.2).max();
            let expected_end_map = match last_move_src {
                Some(j) => &original.steps[j + 1].map,
                None    => &compressed.steps[slot].map,
            };
            assert_eq!(
                &compressed.steps[slot + 1].map, expected_end_map,
                "slot {} end map does not match original", slot
            );
        }
    }

    #[test]
    fn depth_compress_preserves_correctness() {
        use crate::scir::{compress_to_parallel_depth, scir_solve};
        let circ = extract_scmr_gates("../demo/3_17_13.qasm");
        let arch = compact_layout(circ.qubits.len());
        let result = scir_solve(&circ, &arch, false);
        let compressed = compress_to_parallel_depth(&result);

        let depth = compressed.steps.len().saturating_sub(1);
        assert!(depth > 0, "depth should be positive");
        assert!(depth <= result.steps.len().saturating_sub(1),
            "parallel depth {} should not exceed sequential step count {}", depth, result.steps.len() - 1);
        // Cost is now total physical time (sum of slot durations): each slot contributes
        // 2 (move-only) or 4 (gate), so cost is in [2*depth, 4*depth].
        assert!(compressed.cost as usize >= 2 * depth && compressed.cost as usize <= 4 * depth,
            "cost {} not in expected range [{}, {}]", compressed.cost, 2 * depth, 4 * depth);
        assert_eq!(compressed.transitions.len(), depth, "transitions.len() should equal depth");

        // Each slot must only merge non-conflicting transitions.
        assert_slots_non_conflicting(&result, &compressed, &arch);

        // All gates must be present in the compressed result.
        let all_implemented: std::collections::HashSet<usize> = compressed.steps.iter()
            .flat_map(|s| s.implemented_gates.iter().map(|ig| ig.gate.id))
            .collect();
        for gate in &circ.gates {
            assert!(all_implemented.contains(&gate.id),
                "gate {} missing from compressed result", gate.id);
        }

        // Final map must match.
        assert_eq!(
            result.steps.last().unwrap().map,
            compressed.steps.last().unwrap().map,
            "compressed final map should match original"
        );
    }

    #[test]
    fn depth_compress_chunked_preserves_correctness() {
        use crate::scir::{compress_to_parallel_depth, scir_solve_chunked};
        let circ = extract_scmr_gates("../demo/3_17_13.qasm");
        let arch = test_compact(circ.qubits.len());
        let result = scir_solve_chunked(&circ, &arch, 3, ReconcileStrategy::Reversal);
        let compressed = compress_to_parallel_depth(&result);

        let depth = compressed.steps.len().saturating_sub(1);
        assert!(depth <= result.steps.len().saturating_sub(1),
            "parallel depth {} should not exceed sequential step count {}", depth, result.steps.len() - 1);
        assert!(compressed.cost as usize >= 2 * depth && compressed.cost as usize <= 4 * depth,
            "cost {} not in expected range [{}, {}]", compressed.cost, 2 * depth, 4 * depth);

        assert_slots_non_conflicting(&result, &compressed, &arch);

        let all_implemented: std::collections::HashSet<usize> = compressed.steps.iter()
            .flat_map(|s| s.implemented_gates.iter().map(|ig| ig.gate.id))
            .collect();
        for gate in &circ.gates {
            assert!(all_implemented.contains(&gate.id),
                "gate {} missing from compressed chunked result", gate.id);
        }

        assert_eq!(
            result.steps.last().unwrap().map,
            compressed.steps.last().unwrap().map,
            "compressed final map should match original"
        );
    }
}
