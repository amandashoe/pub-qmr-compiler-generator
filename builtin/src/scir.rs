use std::collections::{HashMap, HashSet};

use itertools::Itertools;
use petgraph::{graph::NodeIndex, Graph};
use serde::Serialize;
use rand::Rng;

use rayon::prelude::*;
use solver::{backend::{solve, solve_from_map, solve_joint_optimize_parallel, solve_parallel}, structures::*, utils::*};
#[derive(Debug, Serialize, Clone)]
pub struct ScirArchitecture {
    pub width: usize,
    pub height: usize,
    pub alg_qubits: Vec<Location>,
    pub magic_state_qubits: Vec<Location>,
}

impl Architecture for ScirArchitecture {
    fn locations(&self) -> Vec<Location> {
        return self.alg_qubits.clone();
    }

    fn graph(&self) -> (Graph<Location, ()>, HashMap<Location, NodeIndex>) {
        return self.get_graph();
    }
}
impl ScirArchitecture {
    fn get_graph(&self) -> (Graph<Location, ()>, HashMap<Location, NodeIndex>) {
        let mut g = Graph::new();
        let mut index_map = HashMap::new();
        for i in 0..self.height {
            for j in 0..self.width {
                let loc = Location::new(i * self.width + j);
                let v = g.add_node(loc);
                index_map.insert(loc, v);
            }
        }
        for i in 0..self.height {
            for j in 0..self.width {
                // edge to above
                if i > 0 {
                    let v1 = index_map[&Location::new(i * self.width + j)];
                    let v2 = index_map[&Location::new((i - 1) * self.width + j)];
                    g.update_edge(v1, v2, ());
                    g.update_edge(v2, v1, ());
                }
                // edge to below
                if i < self.height - 1 {
                    let v1 = index_map[&Location::new(i * self.width + j)];
                    let v2 = index_map[&Location::new((i + 1) * self.width + j)];
                    g.add_edge(v1, v2, ());
                    g.update_edge(v2, v1, ());
                }
                // edge to left
                if j > 0 {
                    let v1 = index_map[&Location::new(i * self.width + j)];
                    let v2 = index_map[&Location::new(i * self.width + j - 1)];
                    g.update_edge(v1, v2, ());
                    g.update_edge(v2, v1, ());
                }
                // edge to right
                if j < self.width - 1 {
                    let v1 = index_map[&Location::new(i * self.width + j)];
                    let v2 = index_map[&Location::new(i * self.width + j + 1)];
                    g.update_edge(v1, v2, ());
                    g.update_edge(v2, v1, ());
                }
            }
        }
        return (g, index_map);
    }
}

pub fn compact_layout(alg_qubit_count: usize) -> ScirArchitecture {
    let width = (2 * alg_qubit_count.div_ceil(2)) + 1;
    let height = 5;
    let mut alg_qubits = Vec::new();
    for i in (1..width - 1).step_by(2) {
        alg_qubits.push(Location::new(width + i));
        alg_qubits.push(Location::new(i + width * 3));
    }
    let mut perimeter = Vec::new();
    let top_edge = (0..width).map(|i| Location::new(i));
    let right_edge = (1..height).map(|i| Location::new(i * width + width - 1));
    let bottom_edge = (0..width - 1)
        .rev()
        .map(|i| Location::new(i + width * (height - 1)));
    let left_edge = (1..height - 1).rev().map(|i| Location::new(i * width));
    perimeter.extend(top_edge);
    perimeter.extend(right_edge);
    perimeter.extend(bottom_edge);
    perimeter.extend(left_edge);
    // iterate over every other location on the perimeter
    let mut magic_state_qubits = Vec::new();
    for i in (1..perimeter.len()).step_by(2) {
        magic_state_qubits.push(perimeter[i]);
    }
    return ScirArchitecture {
        width,
        height,
        alg_qubits,
        magic_state_qubits,
    };
}

/// Like compact_layout but all algorithm qubits are placed consecutively in row 1,
/// with no gaps between them. Any gate between non-adjacent qubits requires MOVEs.
pub fn test_compact(alg_qubit_count: usize) -> ScirArchitecture {
    // Wide enough that all qubits fit side-by-side in one interior row.
    let width = ( alg_qubit_count) + 1;
    let height = 5;
    let alg_qubits: Vec<Location> = (1..=alg_qubit_count)
        .map(|col| Location::new(width + col))
        .collect();
    let mut perimeter = Vec::new();
    let top_edge = (0..width).map(|i| Location::new(i));
    let right_edge = (1..height).map(|i| Location::new(i * width + width - 1));
    let bottom_edge = (0..width - 1)
        .rev()
        .map(|i| Location::new(i + width * (height - 1)));
    let left_edge = (1..height - 1).rev().map(|i| Location::new(i * width));
    perimeter.extend(top_edge);
    perimeter.extend(right_edge);
    perimeter.extend(bottom_edge);
    perimeter.extend(left_edge);
    let mut magic_state_qubits = Vec::new();
    for i in (1..perimeter.len()).step_by(2) {
        magic_state_qubits.push(perimeter[i]);
    }
    ScirArchitecture { width, height, alg_qubits, magic_state_qubits }
}

pub fn square_sparse_layout(alg_qubit_count: usize) -> ScirArchitecture {
    let agc = alg_qubit_count as f64;
    let width = 2 * (agc.sqrt().ceil() as usize) + 3;
    let height = width;
    let mut alg_qubits = Vec::new();
    let interior = |coord| coord > 0 && coord < width - 1;
    for i in 0..width * height {
        let (x, y) = (i % width, i / width);
        if interior(x) && interior(y) && x % 2 == 0 && y % 2 == 0 {
            alg_qubits.push(Location::new(i));
        }
    }
    let mut perimeter = Vec::new();
    let top_edge = (0..width).map(|i| Location::new(i));
    let right_edge = (1..height).map(|i| Location::new(i * width + width - 1));
    let bottom_edge = (0..width - 1)
        .rev()
        .map(|i| Location::new(i + width * (height - 1)));
    let left_edge = (1..height - 1).rev().map(|i| Location::new(i * width));
    perimeter.extend(top_edge);
    perimeter.extend(right_edge);
    perimeter.extend(bottom_edge);
    perimeter.extend(left_edge);
    let mut magic_state_qubits = Vec::new();
    for i in (1..perimeter.len()).step_by(2) {
        magic_state_qubits.push(perimeter[i]);
    }
    return ScirArchitecture {
        width,
        height,
        alg_qubits,
        magic_state_qubits,
    };
}
#[derive(Debug, Serialize, Clone, Hash, PartialEq, Eq)]
pub struct ScirGateImplementation {
    ancillae: Vec<Location>,
}
impl GateImplementation for ScirGateImplementation {}

pub type ScirStep = Step<ScirGateImplementation>;

#[derive(Debug)]
pub struct ScirTransition {
    pub gate: Option<ImplementedGate<ScirGateImplementation>>,
    pub duration: usize,
}

impl Transition<ScirGateImplementation, ScirArchitecture> for ScirTransition {
    fn apply(&self, step: &ScirStep) -> ScirStep {
        let next_time = step.time + 1;
        let mut in_progress = step.in_progress.clone();

        if let Some(ig) = &self.gate {
            let finish_at = next_time + self.duration;
            in_progress.insert(ig.clone(), finish_at);
        }

        ScirStep {
            time: next_time,
            map: step.map.clone(),
            implemented_gates: HashSet::new(),
            in_progress,
        }
    }

    fn repr(&self) -> String {
        match &self.gate {
            None => "id".to_string(),
            Some(ig) => {
                let q = ig.gate.qubits[0].get_index();
                let anc = ig.gate.qubits[1].get_anc_index();
                format!("move_q{}_to_a{}", q, anc)
            }
        }
    }

    fn cost(&self, _arch: &ScirArchitecture) -> f64 {
        match &self.gate {
            None => 0.0,
            Some(_) => 1.0,
        }
    }
}

pub fn scir_transitions(step: &ScirStep, arch: &ScirArchitecture) -> Vec<ScirTransition> {
    let registry = default_registry();
    let free_ancilla = free_ancilla_locations(step, arch);
    let blocked = blocked_locations(step, arch);
    let mut transitions = vec![ScirTransition { gate: None, duration: 0 }];
    transitions.extend(registry.transition_gates(step, arch, &free_ancilla, &blocked));
    println!("generated {} transitions", transitions.len());
    transitions
}

fn scir_step_cost(_step: &ScirStep, _arch: &ScirArchitecture) -> f64 {
    return 1.0;
}

// ── Gate definitions ──────────────────────────────────────────────────────────

fn free_ancilla_locations(step: &ScirStep, arch: &ScirArchitecture) -> HashSet<Location> {
    let in_progress_locs: HashSet<Location> = step.in_progress.keys()
        .flat_map(|ig| {
            ig.implementation.ancillae.iter().cloned()
                .chain(ig.gate.qubits.iter().filter_map(|q| step.map.get(q)).map(|ps| ps.location))
        })
        .collect();

    step.map.values()
        .filter(|ps| ps.patch_type == PatchType::Ancilla
            && !in_progress_locs.contains(&ps.location))
        .map(|ps| ps.location)
        .collect()
}

fn blocked_locations(step: &ScirStep, arch: &ScirArchitecture) -> Vec<Location> {
    let free_ancilla = free_ancilla_locations(step, arch);
    let blocked: HashSet<Location> = step.map.values()
        .map(|ps| ps.location)
        .chain(arch.magic_state_qubits.iter().cloned())
        .filter(|loc| !free_ancilla.contains(loc))
        .collect();
    blocked.into_iter().collect()
}

fn free_ancilla_neighbors(loc: Location, arch: &ScirArchitecture, free_ancilla: &HashSet<Location>) -> Vec<Location> {
    let (graph, index_map) = arch.graph();
    let loc_index: HashMap<NodeIndex, Location> = index_map.iter().map(|(l, i)| (*i, *l)).collect();
    graph.neighbors(index_map[&loc])
        .map(|idx| loc_index[&idx])
        .filter(|l| free_ancilla.contains(l))
        .collect()
}

struct CxGateDef;
impl GateDef<ScirArchitecture, ScirGateImplementation> for CxGateDef {
    fn duration(&self) -> usize {
        4
    }

    fn realizations(
        &self,
        step: &ScirStep,
        arch: &ScirArchitecture,
        gate: &Gate,
    ) -> Box<dyn Iterator<Item = ScirGateImplementation>> {
        let blocked = blocked_locations(step, arch);
        let (cpos, tpos) = (step.map[&gate.qubits[0]].location, step.map[&gate.qubits[1]].location);
        let starts = vertical_neighbors(cpos, arch.width, arch.height);
        let ends = horizontal_neighbors(tpos, arch.width);
        Box::new(shortest_path(arch, starts, ends, blocked).into_iter().map(|p| ScirGateImplementation { ancillae: p }))
    }

    fn is_valid_realization(&self, step: &ScirStep, arch: &ScirArchitecture, gate: &Gate, implementation: &ScirGateImplementation) -> bool {
        let blocked = blocked_locations(step, arch);
        let (cpos, tpos) = (step.map[&gate.qubits[0]].location, step.map[&gate.qubits[1]].location);
        let starts = vertical_neighbors(cpos, arch.width, arch.height);
        let ends = horizontal_neighbors(tpos, arch.width);
        all_paths(arch, starts, ends, blocked).any(|p| p == implementation.ancillae)
    }
}

struct TGateDef;
impl GateDef<ScirArchitecture, ScirGateImplementation> for TGateDef {
    fn duration(&self) -> usize {
        4
    }

    fn realizations(
        &self,
        step: &ScirStep,
        arch: &ScirArchitecture,
        gate: &Gate,
    ) -> Box<dyn Iterator<Item = ScirGateImplementation>> {
        let blocked = blocked_locations(step, arch);
        let pos = step.map[&gate.qubits[0]].location;
        let starts = vertical_neighbors(pos, arch.width, arch.height);
        let ends = arch
            .magic_state_qubits
            .iter()
            .flat_map(|&m| horizontal_neighbors(m, arch.width))
            .collect();
        Box::new(shortest_path(arch, starts, ends, blocked).into_iter().map(|p| ScirGateImplementation { ancillae: p }))
    }

    fn is_valid_realization(&self, step: &ScirStep, arch: &ScirArchitecture, gate: &Gate, implementation: &ScirGateImplementation) -> bool {
        let blocked = blocked_locations(step, arch);
        let pos = step.map[&gate.qubits[0]].location;
        let starts = vertical_neighbors(pos, arch.width, arch.height);
        let ends: Vec<Location> = arch
            .magic_state_qubits
            .iter()
            .flat_map(|&m| horizontal_neighbors(m, arch.width))
            .collect();
        all_paths(arch, starts, ends, blocked).any(|p| p == implementation.ancillae)
    }
}

struct MoveGateDef;
impl GateDef<ScirArchitecture, ScirGateImplementation> for MoveGateDef {
    fn duration(&self) -> usize { 2 }

    fn realizations(
        &self,
        _step: &ScirStep,
        _arch: &ScirArchitecture,
        _gate: &Gate,
    ) -> Box<dyn Iterator<Item = ScirGateImplementation>> {
        Box::new(std::iter::empty())
    }

    fn map_effect(
        &self,
        gate: &Gate,
        _implementation: &ScirGateImplementation,
        map: &QubitMap,
    ) -> HashMap<Qubit, PatchState> {
        let alg_qubit = gate.qubits[0];
        let anc_qubit = gate.qubits[1];
        let mut result = HashMap::new();
        if let (Some(alg_ps), Some(anc_ps)) = (map.get(&alg_qubit), map.get(&anc_qubit)) {
            let source_loc = alg_ps.location;
            let target_loc = anc_ps.location;
            result.insert(alg_qubit, PatchState { location: target_loc, ..alg_ps.clone() });
            result.insert(anc_qubit, PatchState { location: source_loc, ..anc_ps.clone() });
        }
        result
    }

    fn transition_gates(
        &self,
        step: &ScirStep,
        arch: &ScirArchitecture,
        free_ancilla: &HashSet<Location>,
        blocked: &[Location],
    ) -> Box<dyn Iterator<Item = ImplementedGate<ScirGateImplementation>>> {
        let in_progress_qubits: HashSet<Qubit> = step.in_progress.keys()
            .flat_map(|ig| ig.gate.qubits.iter().cloned())
            .collect();

        // Build a reverse map so we can look up which qubit is at a given location.
        let loc_to_qubit: HashMap<Location, Qubit> = step.map.iter()
            .map(|(q, ps)| (ps.location, *q))
            .collect();

        let mut gates = Vec::new();
        let mut rng = rand::thread_rng();
        for (qubit, ps) in &step.map {
            if qubit.is_ancilla() || in_progress_qubits.contains(qubit) {
                continue;
            }
            for dest in free_ancilla_neighbors(ps.location, arch, free_ancilla) {
                let anc_qubit = loc_to_qubit.get(&dest).copied().unwrap();
                gates.push(ImplementedGate {
                    gate: Gate {
                        operation: Operation::Move,
                        qubits: vec![*qubit, anc_qubit],
                        id: rng.gen(),
                    },
                    implementation: ScirGateImplementation {
                        ancillae: vec![],
                    },
                });
            }
        }
        Box::new(gates.into_iter())
    }
}

// ── Registry ──────────────────────────────────────────────────────────────────

pub struct GateDefRegistry {
    defs: HashMap<GateType, Box<dyn GateDef<ScirArchitecture, ScirGateImplementation> + Send + Sync>>,
}

impl GateDefRegistry {
    pub fn new() -> Self {
        GateDefRegistry { defs: HashMap::new() }
    }

    pub fn register(
        &mut self,
        gate_type: GateType,
        def: impl GateDef<ScirArchitecture, ScirGateImplementation> + Send + Sync + 'static,
    ) {
        self.defs.insert(gate_type, Box::new(def));
    }

    pub fn get_def(&self, gate_type: &GateType) -> Option<&(dyn GateDef<ScirArchitecture, ScirGateImplementation> + Send + Sync)> {
        self.defs.get(gate_type).map(|b| b.as_ref())
    }

    /// Returns the duration of a gate according to its registered def.
    pub fn duration(&self, gate: &Gate) -> usize {
        self.get_def(&gate.gate_type())
            .map(|d| d.duration())
            .unwrap()
    }

    /// Produces the `implement_gate` closure expected by `solve`.
    pub fn implement_gate_fn(
        &self,
    ) -> impl Fn(&ScirStep, &ScirArchitecture, &Gate) -> Box<dyn Iterator<Item = ScirGateImplementation>> + '_ {
        |step, arch, gate| {
            match self.get_def(&gate.gate_type()) {
                Some(def) => def.realizations(step, arch, gate),
                None => panic!("no implementation found for gate type {:?}", gate.gate_type()),
            }
        }
    }

    /// Returns a closure suitable for passing as `duration_fn` to solve functions.
    pub fn duration_fn(&self) -> impl Fn(&Gate) -> usize + '_ {
        |gate| self.duration(gate)
    }

    /// Returns all valid transitions from the current step across all registered defs.
    pub fn transition_gates(&self, step: &ScirStep, arch: &ScirArchitecture, free_ancilla: &HashSet<Location>, blocked: &[Location]) -> Vec<ScirTransition> {
        self.defs.iter()
            .flat_map(|(_, def)| {
                let duration = def.duration();
                def.transition_gates(step, arch, free_ancilla, blocked)
                    .map(move |ig| ScirTransition { gate: Some(ig), duration })
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// Returns a closure suitable for passing as `map_effect_fn` to solve functions.
    pub fn map_effect_fn(&self) -> impl Fn(&Gate, &ScirGateImplementation, &QubitMap) -> HashMap<Qubit, PatchState> + '_ {
        |gate, implementation, map| {
            self.get_def(&gate.gate_type())
                .map(|def| def.map_effect(gate, implementation, map))
                .unwrap_or_default()
        }
    }
}

pub fn default_registry() -> GateDefRegistry {
    let mut r = GateDefRegistry::new();
    r.register(GateType::CX, CxGateDef);
    r.register(GateType::T, TGateDef);
    r.register(GateType::Move, MoveGateDef);
    r
}

// ── Map-effect helper ─────────────────────────────────────────────────────────

/// Applies the map_effect of each completed gate, merging deltas into `map`.
pub fn apply_map_effects(
    map: &mut QubitMap,
    completed: &[ImplementedGate<ScirGateImplementation>],
    registry: &GateDefRegistry,
) {
    for ig in completed {
        if let Some(def) = registry.get_def(&ig.gate.gate_type()) {
            let effect = def.map_effect(&ig.gate, &ig.implementation, map);
            map.extend(effect);
        }
    }
}

fn mapping_heuristic(arch: &ScirArchitecture, circ: &Circuit, map: &QubitMap) -> f64 {
    struct Range {
        x: (usize, usize),
        y: (usize, usize),
    }
    let mut overlaps = 0;
    fn get_gate_range(gate: &Gate, arch: &ScirArchitecture, map: &QubitMap) -> Range {
        match &gate.operation {
            Operation::CX => {
                let (ctrl_x, ctrl_y) = (
                    map[&gate.qubits[0]].location.get_index() % arch.width,
                    map[&gate.qubits[0]].location.get_index() / arch.width,
                );
                let (tar_x, tar_y) = (
                    map[&gate.qubits[1]].location.get_index() % arch.width,
                    map[&gate.qubits[1]].location.get_index() / arch.width,
                );
                let x_range = if ctrl_x < tar_x {
                    (ctrl_x, tar_x)
                } else {
                    (tar_x, ctrl_x)
                };
                let y_range = if ctrl_y < tar_y {
                    (ctrl_y, tar_y)
                } else {
                    (tar_y, ctrl_y)
                };
                return Range {
                    x: x_range,
                    y: y_range,
                };
            }
            Operation::T => {
                let (qubit_x, qubit_y) = (
                    map[&gate.qubits[0]].location.get_index() % arch.width,
                    map[&gate.qubits[0]].location.get_index() / arch.width,
                );
                let magic_states_2d = arch
                    .magic_state_qubits
                    .iter()
                    .map(|s| (s.get_index() % arch.width, s.get_index() / arch.width));
                let (msf_x, msf_y) = magic_states_2d
                    .min_by_key(|(x, y)| {
                        (*x as isize - qubit_x as isize).abs()
                            + (*y as isize - qubit_y as isize).abs()
                    })
                    .expect("should not be routing T gates with no magic states");
                let x_range = if msf_x < qubit_x {
                    (msf_x, qubit_x)
                } else {
                    (qubit_x, msf_x)
                };
                let y_range = if msf_y < qubit_y {
                    (msf_y, qubit_y)
                } else {
                    (qubit_y, msf_y)
                };
                return Range {
                    x: x_range,
                    y: y_range,
                };
            }
            Operation::Move => panic!("did not expect Move gate"),
            Operation::PauliRot { .. } => panic!("did not expect PauliRot gate"),
            Operation::PauliMeasurement { sign, axis } => {
                panic!("did not expect PauliMeasure gate")
            }
        }
    }
    fn overlap(r1: Range, r2: Range) -> bool {
        if r1.x.1 < r2.x.0 || r2.x.1 < r1.x.0 {
            return false;
        }
        if r1.y.1 < r2.y.0 || r2.y.1 < r1.y.0 {
            return false;
        }
        return true;
    }
    let mut c = circ.clone();
    let layers = circuit_to_layers(&mut c);
    for layer in layers {
        for (g1, g2) in layer.iter().tuple_combinations() {
            let r1 = get_gate_range(g1, arch, map);
            let r2 = get_gate_range(g2, arch, map);
            if overlap(r1, r2) {
                overlaps += 1;
            }
        }
    }
    return overlaps as f64;
}

pub fn scir_solve(c: &Circuit, a: &ScirArchitecture, use_heuristic: bool) -> CompilerResult<ScirGateImplementation> {
    let registry = default_registry();
    let transitions = |step: &ScirStep| scir_transitions(step, a);
    let heuristic = if use_heuristic { Some(mapping_heuristic as fn(&ScirArchitecture, &Circuit, &QubitMap) -> f64) } else { None };
    return solve(
        c,
        a,
        &transitions,
        &registry.implement_gate_fn(),
        scir_step_cost,
        heuristic,
        true,
        &registry.duration_fn(),
        &registry.map_effect_fn(),
    );
}

pub fn scir_solve_par(c: &Circuit, a: &ScirArchitecture) -> CompilerResult<ScirGateImplementation> {
    let registry = default_registry();
    let transitions = |step: &ScirStep| scir_transitions(step, a);
    return solve_parallel(
        c,
        a,
        &transitions,
        registry.implement_gate_fn(),
        scir_step_cost,
        Some(mapping_heuristic),
        true,
        &registry.duration_fn(),
        &registry.map_effect_fn(),
    );
}

pub fn scir_solve_joint_optimize_parallel(c: &Circuit, a: &ScirArchitecture) -> CompilerResult<ScirGateImplementation> {
    let registry = default_registry();
    let transitions = |step: &ScirStep| scir_transitions(step, a);
    return solve_joint_optimize_parallel(
        c,
        a,
        &transitions,
        registry.implement_gate_fn(),
        scir_step_cost,
        Some(mapping_heuristic),
        true,
        &registry.duration_fn(),
        &registry.map_effect_fn(),
    );
}

/// Solves `c` starting from a pre-computed algorithm-qubit map, bypassing mapping search.
pub fn scir_solve_with_map(c: &Circuit, a: &ScirArchitecture, map: &QubitMap) -> CompilerResult<ScirGateImplementation> {
    let registry = default_registry();
    let transitions = |step: &ScirStep| scir_transitions(step, a);
    let implement_gate = registry.implement_gate_fn();
    let duration_fn = registry.duration_fn();
    let map_effect_fn = registry.map_effect_fn();
    solve_from_map(
        c,
        a,
        map,
        &transitions,
        &implement_gate,
        scir_step_cost,
        true,
        &duration_fn,
        &map_effect_fn,
    )
}

/// Generates MOVE steps to transform the algorithm-qubit positions in `from` to
/// those in `to`. Returns a `CompilerResult` with no circuit gates — only transitions.
pub fn reconcile_maps(
    from: &QubitMap,
    to: &QubitMap,
    arch: &ScirArchitecture,
) -> CompilerResult<ScirGateImplementation> {
    let registry = default_registry();
    let map_effect_fn = registry.map_effect_fn();

    let mut current = ScirStep {
        time: 0,
        map: from.clone(),
        implemented_gates: HashSet::new(),
        in_progress: HashMap::new(),
    };

    let mut steps = vec![current.clone()];
    let mut transitions_taken: Vec<String> = vec![];

    loop {
        let all_done = to.iter()
            .filter(|(q, _)| !q.is_ancilla())
            .all(|(q, ps)| current.map.get(q).map(|cps| cps.location) == Some(ps.location));
        if all_done {
            break;
        }

        // Use scir_transitions so every chosen repr is guaranteed valid for the checker.
        let candidates = scir_transitions(&current, arch);

        // Among all MOVEs in candidates that affect a misplaced algorithm qubit, pick the
        // one whose landing location is closest (on the raw architecture graph) to that
        // qubit's target. This makes progress even when the target is temporarily blocked
        // by another algorithm qubit that hasn't been reconciled yet.
        let mut best: Option<(ScirTransition, usize)> = None;
        for (q, target_ps) in to.iter().filter(|(q, _)| !q.is_ancilla()) {
            if current.map.get(q).map(|ps| ps.location) == Some(target_ps.location) {
                continue;
            }
            for t in &candidates {
                if let Some(ig) = &t.gate {
                    if ig.gate.qubits[0] != *q { continue; }
                    let dest = current.map[&ig.gate.qubits[1]].location;
                    let dist = shortest_path(arch, vec![dest], vec![target_ps.location], vec![])
                        .map(|p| p.len().saturating_sub(1))
                        .unwrap_or(usize::MAX);
                    if best.as_ref().map_or(true, |&(_, d)| dist < d) {
                        best = Some((ScirTransition {
                            gate: Some(ig.clone()),
                            duration: t.duration,
                        }, dist));
                    }
                }
            }
        }
        let chosen = best.map(|(t, _)| t);

        match chosen {
            Some(t) => {
                transitions_taken.push(t.repr());
                current = t.apply(&current);
                current.apply_completions(&map_effect_fn);
                steps.push(current.clone());
                // Drain in_progress with identity transitions.
                while !current.in_progress.is_empty() {
                    let id_t = ScirTransition { gate: None, duration: 0 };
                    transitions_taken.push(id_t.repr());
                    current = id_t.apply(&current);
                    current.apply_completions(&map_effect_fn);
                    steps.push(current.clone());
                }
            }
            None => {
                let id_t = ScirTransition { gate: None, duration: 0 };
                transitions_taken.push(id_t.repr());
                current = id_t.apply(&current);
                current.apply_completions(&map_effect_fn);
                steps.push(current.clone());
            }
        }

    }

    CompilerResult {
        steps,
        transitions: transitions_taken,
        cost: 0.0,
        thread_id: None,
        elapsed_time: None,
    }
}

/// Adjusts all time values in a CompilerResult by `offset`.
fn offset_result(
    result: CompilerResult<ScirGateImplementation>,
    offset: usize,
) -> CompilerResult<ScirGateImplementation> {
    let steps = result.steps.into_iter().map(|s| ScirStep {
        time: s.time + offset,
        map: s.map,
        implemented_gates: s.implemented_gates,
        in_progress: s.in_progress.into_iter().map(|(ig, finish)| (ig, finish + offset)).collect(),
    }).collect();
    CompilerResult { steps, transitions: result.transitions, cost: result.cost, thread_id: result.thread_id, elapsed_time: result.elapsed_time }
}

/// Drains any remaining `in_progress` gates from the last step of a result by appending
/// identity steps until `in_progress` is empty. This ensures the result ends with a
/// fully-settled map so it can be cleanly stitched to a subsequent result.
fn drain_in_progress(result: &mut CompilerResult<ScirGateImplementation>) {
    let registry = default_registry();
    let map_effect_fn = registry.map_effect_fn();
    let mut current = result.steps.last().cloned().unwrap();
    while !current.in_progress.is_empty() {
        let id_t = ScirTransition { gate: None, duration: 0 };
        result.transitions.push(id_t.repr());
        current = id_t.apply(&current);
        current.apply_completions(&map_effect_fn);
        result.steps.push(current.clone());
    }
}

/// Stitches a sequence of `CompilerResult`s into one, adjusting times so they form
/// a contiguous timeline.
///
/// Each result must end with empty `in_progress` (use `drain_in_progress` first).
/// An explicit "id" transition is inserted at each stitch boundary so transition
/// indices stay aligned and `finish_at` values are computed with the correct step time.
fn combine_results(
    results: Vec<CompilerResult<ScirGateImplementation>>,
) -> CompilerResult<ScirGateImplementation> {
    let mut all_steps: Vec<ScirStep> = Vec::new();
    let mut all_transitions: Vec<String> = Vec::new();
    let mut total_cost = 0.0;
    let mut time_offset = 0usize;

    for (idx, result) in results.into_iter().enumerate() {
        let last_time = result.steps.last().map(|s| s.time).unwrap_or(0);
        let shifted = offset_result(result, time_offset);
        total_cost += shifted.cost;
        // Add a boundary "id" transition between this result and the previous one.
        // This keeps transition indices aligned and advances the step time by 1 so
        // that subsequent finish_at values (which use step.time+1) are correct.
        if idx > 0 {
            all_transitions.push("id".to_string());
        }
        all_transitions.extend(shifted.transitions);
        all_steps.extend(shifted.steps);
        time_offset += last_time + 1;
    }

    CompilerResult {
        steps: all_steps,
        transitions: all_transitions,
        cost: total_cost,
        thread_id: None,
        elapsed_time: None,
    }
}

/// Renames ancilla qubit IDs throughout a result using `rename`, a map from old to new IDs.
/// Ancilla IDs are arbitrary labels, so renaming them consistently across all steps,
/// gates, and transition strings preserves the physical semantics of the result.
fn rename_result(
    result: CompilerResult<ScirGateImplementation>,
    rename: &HashMap<Qubit, Qubit>,
) -> CompilerResult<ScirGateImplementation> {
    if rename.is_empty() { return result; }

    let rq = |q: &Qubit| *rename.get(q).unwrap_or(q);
    let rename_ig = |ig: ImplementedGate<ScirGateImplementation>| ImplementedGate {
        gate: Gate { qubits: ig.gate.qubits.iter().map(rq).collect(), ..ig.gate },
        implementation: ig.implementation,
    };

    let steps = result.steps.into_iter().map(|step| {
        let map = step.map.into_iter().map(|(q, ps)| (rq(&q), ps)).collect();
        let in_progress = step.in_progress.into_iter()
            .map(|(ig, t)| (rename_ig(ig), t)).collect();
        let implemented_gates = step.implemented_gates.into_iter()
            .map(rename_ig).collect();
        ScirStep { map, in_progress, implemented_gates, ..step }
    }).collect();

    // Transition strings encode ancilla IDs as "move_q{alg}_to_a{anc_idx}".
    // Build anc_idx rename: old get_anc_index() -> new get_anc_index().
    let anc_idx_rename: HashMap<usize, usize> = rename.iter()
        .filter(|(q, _)| q.is_ancilla())
        .map(|(old, new)| (old.get_anc_index(), new.get_anc_index()))
        .collect();

    let transitions = result.transitions.into_iter().map(|t| {
        if let Some(rest) = t.strip_prefix("move_") {
            if let Some((alg_part, anc_part)) = rest.split_once("_to_a") {
                if let Ok(idx) = anc_part.parse::<usize>() {
                    let new_idx = *anc_idx_rename.get(&idx).unwrap_or(&idx);
                    return format!("move_{}_to_a{}", alg_part, new_idx);
                }
            }
        }
        t
    }).collect();

    CompilerResult { steps, transitions, ..result }
}

/// Builds a rename map so that `source_map`'s ancilla IDs align with `target_map`.
/// For each ancilla `q` in `source_map` at location `l`, if `target_map` has a
/// different qubit `q'` at `l`, emits `rename[q] = q'`.
fn build_ancilla_rename(target_map: &QubitMap, source_map: &QubitMap) -> HashMap<Qubit, Qubit> {
    let loc_to_q: HashMap<Location, Qubit> = target_map.iter()
        .map(|(q, ps)| (ps.location, *q))
        .collect();
    source_map.iter()
        .filter(|(q, _)| q.is_ancilla())
        .filter_map(|(q, ps)| {
            let target_q = *loc_to_q.get(&ps.location)?;
            if target_q != *q { Some((*q, target_q)) } else { None }
        })
        .collect()
}

/// Convenience: renames native ancilla IDs (Qubit::new_ancilla(l) at each location l)
/// to the displaced IDs found in `map`. Used when the next chunk starts from a fresh
/// solve (native IDs) but the preceding result left ancillae in non-native positions.
fn build_ancilla_rename_from_native(map: &QubitMap) -> HashMap<Qubit, Qubit> {
    let native_source: QubitMap = map.iter()
        .filter(|(q, _)| q.is_ancilla())
        .map(|(_, ps)| (Qubit::new_ancilla(ps.location), ps.clone()))
        .collect();
    build_ancilla_rename(map, &native_source)
}

/// Reconciles M_end → M_0 by replaying the chunk's MOVE transitions in reverse temporal
/// order and reverse direction. Guaranteed correct and cycle-free since the forward moves
/// are what created M_end from M_0 in the first place.
fn reconcile_by_reversal(
    chunk_result: &CompilerResult<ScirGateImplementation>,
) -> CompilerResult<ScirGateImplementation> {
    let registry = default_registry();
    let map_effect_fn = registry.map_effect_fn();

    // Extract (alg_qubit, from_loc, to_loc) for each step where an alg qubit moved.
    let forward_moves: Vec<(Qubit, Location, Location)> = chunk_result.steps
        .windows(2)
        .flat_map(|w| {
            let (prev, next) = (&w[0], &w[1]);
            prev.map.iter()
                .filter(|(q, _)| !q.is_ancilla())
                .filter_map(|(q, prev_ps)| {
                    let next_loc = next.map.get(q)?.location;
                    (prev_ps.location != next_loc).then_some((*q, prev_ps.location, next_loc))
                })
                .collect::<Vec<_>>()
        })
        .collect();

    let mut current = ScirStep {
        time: 0,
        map: chunk_result.steps.last().unwrap().map.clone(),
        implemented_gates: HashSet::new(),
        in_progress: HashMap::new(),
    };
    let mut steps = vec![current.clone()];
    let mut transitions_taken: Vec<String> = vec![];
    let mut cost = 0.0;

    for (alg_q, from_loc, to_loc) in forward_moves.into_iter().rev() {
        if current.map.get(&alg_q).map(|ps| ps.location) != Some(to_loc) {
            continue; // already reversed by an earlier step
        }
        let anc_q = match current.map.iter()
            .find(|(_, ps)| ps.location == from_loc)
            .map(|(q, _)| *q)
        {
            Some(q) if q.is_ancilla() => q,
            _ => continue, // from_loc occupied by an alg qubit; skip
        };
        let ig = ImplementedGate {
            gate: Gate {
                operation: Operation::Move,
                qubits: vec![alg_q, anc_q],
                id: rand::thread_rng().gen(),
            },
            implementation: ScirGateImplementation { ancillae: vec![] },
        };
        let t = ScirTransition { gate: Some(ig), duration: 2 };
        transitions_taken.push(t.repr());
        cost += 2.0; // 1.0 step cost + 1.0 MOVE transition cost
        current = t.apply(&current);
        current.apply_completions(&map_effect_fn);
        steps.push(current.clone());
        while !current.in_progress.is_empty() {
            let id_t = ScirTransition { gate: None, duration: 0 };
            transitions_taken.push(id_t.repr());
            cost += 1.0; // 1.0 step cost, 0.0 identity transition cost
            current = id_t.apply(&current);
            current.apply_completions(&map_effect_fn);
            steps.push(current.clone());
        }
    }

    CompilerResult { steps, transitions: transitions_taken, cost, thread_id: None, elapsed_time: None }
}

fn random_alg_map(circ: &Circuit, arch: &ScirArchitecture) -> QubitMap {
    use rand::seq::SliceRandom;
    let mut rng = rand::thread_rng();
    arch.alg_qubits
        .choose_multiple(&mut rng, circ.qubits.len())
        .zip(circ.qubits.iter())
        .map(|(loc, q)| (*q, PatchState::default_alg(*loc)))
        .collect()
}

/// Solves a circuit in parallel by splitting into `n_chunks` independent sub-circuits.
///
/// All chunks start from the same initial map M_0 (derived by solving chunk 0).
/// Each chunk is solved and (except the last) reconciled back to M_0 in parallel.
/// At each chunk boundary, ancilla qubit IDs in the subsequent chunk (and its reconcile)
/// are renamed to match the ancilla IDs left by the preceding reconcile, keeping the
/// stitched result consistent without physically moving ancillas.
pub fn scir_solve_chunked(
    circ: &Circuit,
    arch: &ScirArchitecture,
    n_chunks: usize,
) -> CompilerResult<ScirGateImplementation> {
    let chunks = chunk_circuit(circ, n_chunks);

    // TODO: solving chunk 0 to find a good M_0 could improve quality here.
    let m0 = random_alg_map(circ, arch);

    let n = chunks.len();

    // Solve all chunks in parallel from M_0; reconcile all but the last back to M_0.
    let chunk_pairs: Vec<(CompilerResult<ScirGateImplementation>, Option<CompilerResult<ScirGateImplementation>>)> =
        chunks.par_iter().enumerate().map(|(i, chunk)| {
            let mut result = scir_solve_with_map(chunk, arch, &m0);
            drain_in_progress(&mut result);
            let reconcile = if i < n - 1 {
                Some(reconcile_by_reversal(&result))
            } else {
                None
            };
            (result, reconcile)
        }).collect();

    // Flatten, renaming ancilla IDs at each chunk boundary so the stitched maps are
    // consistent: the first step of chunk i+1 uses the same ancilla IDs as the last
    // step of reconcile i.
    let mut sequence: Vec<CompilerResult<ScirGateImplementation>> = Vec::new();
    let mut rename: HashMap<Qubit, Qubit> = HashMap::new();

    for (mut result, opt_reconcile) in chunk_pairs {
        if !rename.is_empty() {
            result = rename_result(result, &rename);
        }
        if let Some(mut rec) = opt_reconcile {
            if !rename.is_empty() {
                rec = rename_result(rec, &rename);
            }
            rename = build_ancilla_rename_from_native(&rec.steps.last().unwrap().map);
            sequence.push(result);
            sequence.push(rec);
        } else {
            sequence.push(result);
        }
    }

    combine_results(sequence)
}

/// Parses a MOVE transition repr like "move_q3_to_a7" and returns a reconstructed
/// ImplementedGate. The `gate_id` is used as the Gate's id field (must be unique per
/// in_progress HashMap to avoid key collisions).
fn parse_move_repr(
    repr: &str,
    gate_id: usize,
) -> Option<ImplementedGate<ScirGateImplementation>> {
    let rest = repr.strip_prefix("move_")?;
    let (alg_part, anc_part) = rest.split_once("_to_a")?;
    let alg_idx: usize = alg_part.strip_prefix("q")?.parse().ok()?;
    let anc_idx: usize = anc_part.parse().ok()?;
    Some(ImplementedGate {
        gate: Gate {
            operation: Operation::Move,
            qubits: vec![
                Qubit::new(alg_idx),
                Qubit::new_ancilla(Location::new(anc_idx)),
            ],
            id: gate_id,
        },
        implementation: ScirGateImplementation { ancillae: vec![] },
    })
}

/// Reverses a `CompilerResult` so that it represents the same qubit movements
/// in the opposite temporal order.
///
/// MOVE gates have duration=2, so a MOVE at transition k causes a map change
/// between steps k+2 and k+3 (the checker applies it when intermediate_time=k+3
/// and finish_at=k+3). For a map change between reversed steps p and p+1, the
/// MOVE must be placed at reversed transition p-2 (finish_at = p+1).
///
/// If any MOVE was near the END of the original result (original transition j
/// with j > n-6), its correct reversed position p-2 = n-6-j would be negative.
/// We prepend `pad` identity steps to shift everything into non-negative range.
fn reverse_result(
    mut result: CompilerResult<ScirGateImplementation>,
) -> CompilerResult<ScirGateImplementation> {
    drain_in_progress(&mut result);
    let n = result.steps.len(); // number of steps; n-1 transitions
    if n == 0 {
        return result;
    }

    let move_duration = MoveGateDef.duration(); // 2

    // Collect (original_transition_index, repr) for every MOVE in the forward result.
    let move_positions: Vec<(usize, String)> = result
        .transitions
        .iter()
        .enumerate()
        .filter(|(_, t)| t.starts_with("move_"))
        .map(|(j, t)| (j, t.clone()))
        .collect();

    // For original MOVE at transition j, its map change in the reversed result
    // falls between reversed steps (n-4-j) and (n-3-j) (before padding).
    // The MOVE must be at reversed transition (n-4-j) - 2 = n-6-j.
    // Compute the minimum reversed position to determine required padding.
    let min_rev_pos: isize = move_positions
        .iter()
        .map(|(j, _)| (n as isize) - 6 - (*j as isize))
        .min()
        .unwrap_or(0);
    let pad = if min_rev_pos < 0 { (-min_rev_pos) as usize } else { 0 };

    let total_steps = n + pad;
    let total_transitions = (n - 1) + pad;

    // Build reversed transitions: start with all "id", then place each MOVE at
    // its corrected reversed position.
    let mut rev_transitions: Vec<String> = vec!["id".to_string(); total_transitions];
    let mut gate_id: usize = usize::MAX / 2;
    for (j, repr) in &move_positions {
        let pos = (pad as isize + (n as isize) - 6 - (*j as isize)) as usize;
        rev_transitions[pos] = repr.clone();
    }

    // Reversed maps: `pad` copies of the last (drained) map, then original steps reversed.
    let last_map = result.steps.last().unwrap().map.clone();
    let rev_maps: Vec<QubitMap> = (0..pad)
        .map(|_| last_map.clone())
        .chain(result.steps.iter().rev().map(|s| s.map.clone()))
        .collect();

    // Reversed implemented_gates: empty for pad steps, then original steps reversed.
    let rev_implemented: Vec<HashSet<ImplementedGate<ScirGateImplementation>>> = (0..pad)
        .map(|_| HashSet::new())
        .chain(result.steps.iter().rev().map(|s| s.implemented_gates.clone()))
        .collect();

    // Reconstruct in_progress by simulating forward through rev_transitions.
    let mut pending: Vec<(ImplementedGate<ScirGateImplementation>, usize)> = Vec::new();
    let mut in_progress_per_step: Vec<HashMap<ImplementedGate<ScirGateImplementation>, usize>> =
        Vec::with_capacity(total_steps);

    for k in 0..total_steps {
        let ip: HashMap<_, _> = pending
            .iter()
            .filter(|(_, fa)| *fa > k)
            .map(|(ig, fa)| (ig.clone(), *fa))
            .collect();
        in_progress_per_step.push(ip);

        if k < total_transitions {
            if let Some(ig) = parse_move_repr(&rev_transitions[k], gate_id) {
                gate_id = gate_id.wrapping_sub(1);
                let finish_at = k + 1 + move_duration;
                pending.push((ig, finish_at));
            }
            pending.retain(|(_, fa)| *fa > k + 1);
        }
    }

    let steps: Vec<ScirStep> = (0..total_steps)
        .map(|k| ScirStep {
            time: k,
            map: rev_maps[k].clone(),
            implemented_gates: rev_implemented[k].clone(),
            in_progress: in_progress_per_step[k].clone(),
        })
        .collect();

    CompilerResult {
        steps,
        transitions: rev_transitions,
        cost: result.cost,
        thread_id: None,
        elapsed_time: None,
    }
}

/// Solves a circuit in parallel using alternating-direction chunks to reduce
/// the number of reconcile steps by approximately half.
///
/// Even-indexed chunks (0, 2, 4, …) are routed forward from M_0.
/// Odd-indexed chunks (1, 3, 5, …) are routed by reversing the sub-circuit,
/// solving from M_0, then reversing the result so it runs M_end'→M_0.
///
/// Seams:
///   even→odd  requires a reconcile (M_end_even → M_end_odd')
///   odd→even  requires no reconcile (reversed odd chunk ends at M_0)
pub fn scir_solve_chunked_alternating(
    circ: &Circuit,
    arch: &ScirArchitecture,
    n_chunks: usize,
) -> CompilerResult<ScirGateImplementation> {
    let chunks = chunk_circuit(circ, n_chunks);

    // TODO: solving chunk 0 to find a good M_0 could improve quality here.
    let m0 = random_alg_map(circ, arch);
    let n = chunks.len();

    // Wrap in Option so we can take() even chunks while still borrowing odd chunks as refs.
    let mut chunk_results: Vec<Option<CompilerResult<ScirGateImplementation>>> = chunks
        .par_iter()
        .enumerate()
        .map(|(i, chunk)| {
            Some(if i % 2 == 0 {
                let mut r = scir_solve_with_map(chunk, arch, &m0);
                drain_in_progress(&mut r);
                r
            } else {
                reverse_result(scir_solve_with_map(&chunk.reversed(), arch, &m0))
            })
        })
        .collect();

    // Pre-extract odd chunk start maps before the stitching loop.
    let odd_start_maps: Vec<Option<QubitMap>> = chunk_results.iter()
        .enumerate()
        .map(|(i, r)| (i % 2 == 1).then(|| r.as_ref().unwrap().steps[0].map.clone()))
        .collect();

    let mut sequence: Vec<CompilerResult<ScirGateImplementation>> = Vec::new();
    let mut rename: HashMap<Qubit, Qubit> = HashMap::new();

    for i in 0..n {
        let result = rename_result(chunk_results[i].take().unwrap(), &rename);
        if i + 1 == n {
            sequence.push(result);
        } else if i % 2 == 0 {
            // Even→odd seam: two-phase reversal — no search, no cycles.
            // Phase 1: reverse even chunk  →  M_end_even to M_0
            let phase1 = reconcile_by_reversal(&result);
            // Phase 2: reverse odd result  →  M_0 to M_start_odd
            // (odd result goes M_start_odd→M_0, so reversing it goes M_0→M_start_odd)
            let odd_result = chunk_results[i + 1].as_ref().unwrap();
            let phase2 = reconcile_by_reversal(odd_result);
            // Align ancilla IDs at the phase1/phase2 boundary.
            let inner_rename = build_ancilla_rename(
                &phase1.steps.last().unwrap().map,
                &phase2.steps[0].map,
            );
            let phase2 = rename_result(phase2, &inner_rename);
            let rec = combine_results(vec![phase1, phase2]);
            let raw_odd_start = odd_start_maps[i + 1].as_ref().unwrap();
            rename = build_ancilla_rename(&rec.steps.last().unwrap().map, raw_odd_start);
            sequence.push(result);
            sequence.push(rec);
        } else {
            rename = build_ancilla_rename_from_native(&result.steps.last().unwrap().map);
            sequence.push(result);
        }
    }

    combine_results(sequence)
}