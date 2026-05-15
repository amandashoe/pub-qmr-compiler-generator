use std::collections::{HashMap, HashSet};

use itertools::Itertools;
use petgraph::{graph::NodeIndex, Graph};
use serde::Serialize;

use solver::{backend::{solve, solve_joint_optimize_parallel, solve_parallel}, structures::*, utils::*};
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

type ScirStep = Step<ScirGateImplementation>;
#[derive(Debug)]
pub struct IdTransition;
impl Transition<ScirGateImplementation, ScirArchitecture> for IdTransition {
    fn apply(&self, step: &ScirStep) -> ScirStep {
        return ScirStep {
            time: step.time,
            implemented_gates: HashSet::new(),
            map: step.map.clone(),
            in_progress: step.in_progress.clone(),
        };
    }
    fn repr(&self) -> String {
        return "id".to_string();
    }

    fn cost(&self, _arch: &ScirArchitecture) -> f64 {
        0.0
    }
}

pub fn scir_transitions(_step: &ScirStep) -> Vec<IdTransition> {
    return vec![IdTransition];
}

fn scir_step_cost(_step: &ScirStep, _arch: &ScirArchitecture) -> f64 {
    return 1.0;
}

// ── Gate definitions ──────────────────────────────────────────────────────────

fn blocked_locations(step: &ScirStep, arch: &ScirArchitecture) -> Vec<Location> {
    // in_progress already contains all current-step gates (added during max_step)
    // as well as any multi-step carry-forward gates, so we use it as the sole source.
    let paths: Vec<Location> = step
        .in_progress
        .keys()
        .flat_map(|x| x.implementation.ancillae.clone())
        .collect();
    let mapped: Vec<_> = step.map.values().map(|ps| ps.location).collect();
    mapped
        .into_iter()
        .chain(arch.magic_state_qubits.iter().cloned())
        .chain(paths)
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
        Box::new(all_paths(arch, starts, ends, blocked).map(|p| ScirGateImplementation { ancillae: p }))
    }

    // map_effect: default (CX does not move qubits)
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
        Box::new(all_paths(arch, starts, ends, blocked).map(|p| ScirGateImplementation { ancillae: p }))
    }

    // map_effect: default (T gate does not move qubits)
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

    /// Returns a closure suitable for passing as `map_effect_fn` to solve functions.
    pub fn map_effect_fn(&self) -> impl Fn(&Gate, &ScirGateImplementation) -> HashMap<Qubit, PatchState> + '_ {
        |gate, implementation| {
            self.get_def(&gate.gate_type())
                .map(|def| def.map_effect(gate, implementation))
                .unwrap_or_default()
        }
    }
}

pub fn default_registry() -> GateDefRegistry {
    let mut r = GateDefRegistry::new();
    r.register(GateType::CX, CxGateDef);
    r.register(GateType::T, TGateDef);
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
            map.extend(def.map_effect(&ig.gate, &ig.implementation));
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
            Operation::PauliRot { axis, angle } => panic!("did not expect PauliRot gate"),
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

pub fn scir_solve(c: &Circuit, a: &ScirArchitecture) -> CompilerResult<ScirGateImplementation> {
    let registry = default_registry();
    return solve(
        c,
        a,
        &scir_transitions,
        &registry.implement_gate_fn(),
        scir_step_cost,
        Some(mapping_heuristic),
        true,
        &registry.duration_fn(),
        &registry.map_effect_fn(),
    );
}

pub fn scir_solve_par(c: &Circuit, a: &ScirArchitecture) -> CompilerResult<ScirGateImplementation> {
    let registry = default_registry();
    return solve_parallel(
        c,
        a,
        &scir_transitions,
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
    return solve_joint_optimize_parallel(
        c,
        a,
        &scir_transitions,
        registry.implement_gate_fn(),
        scir_step_cost,
        Some(mapping_heuristic),
        true,
        &registry.duration_fn(),
        &registry.map_effect_fn(),
    );
}