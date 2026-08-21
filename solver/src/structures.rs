use crate::config::CONFIG;
use crate::topology::{LocationSet, Topology};
use crate::utils::simulated_anneal;
use crate::utils::swap_random_array_elements;
use itertools::Itertools;
use petgraph::graph::NodeIndex;
use petgraph::Graph;
use serde::Deserialize;
use serde::Serialize;
// Fx hashing: these maps are keyed by small integers and are rebuilt
// constantly in the routing loop, where SipHash dominated the profile.
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::fmt::Debug;
use std::hash::Hash;
use std::ops::Add;
use std::ops::Div;
use std::ops::Index;
use std::ops::Mul;
use std::ops::Sub;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

#[derive(Hash, PartialEq, Eq, Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Qubit(isize);
impl Qubit {
    pub fn new(i: usize) -> Self {
        Qubit(i as isize)
    }
    /// Creates an ancilla qubit with a negative ID derived from `loc`.
    /// Ancilla IDs are `-(location_index + 1)`, ensuring they're always negative.
    pub fn new_ancilla(loc: Location) -> Self {
        Qubit(-(loc.get_index() as isize) - 1)
    }
    /// Returns the index for algorithm qubits. Do not call on ancilla qubits.
    pub fn get_index(&self) -> usize {
        self.0 as usize
    }
    pub fn get_anc_index(&self) -> usize {
        -(self.0 + 1) as usize
    }
    pub fn is_ancilla(&self) -> bool {
        self.0 < 0
    }
}

impl<T> Index<Qubit> for Vec<T> {
    type Output = T;

    fn index(&self, q: Qubit) -> &Self::Output {
        &self[q.get_index()]
    }
}


#[derive(Hash, PartialEq, Eq, Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct Location(usize);

impl<T> Index<Location> for Vec<T> {
    type Output = T;

    fn index(&self, loc: Location) -> &Self::Output {
        &self[loc.get_index()]
    }
}

// Implement +
impl Add for Location {
    type Output = Location;

    fn add(self, rhs: Location) -> Location {
        Location(self.0 + rhs.0)
    }
}

// Implement -
impl Sub for Location {
    type Output = Location;

    fn sub(self, rhs: Location) -> Location {
        Location(self.0 - rhs.0)
    }
}

// Implement *
impl Mul for Location {
    type Output = Location;

    fn mul(self, rhs: Location) -> Location {
        Location(self.0 * rhs.0)
    }
}

// Implement /
impl Div for Location {
    type Output = Location;

    fn div(self, rhs: Location) -> Location {
        Location(self.0 / rhs.0)
    }
}

impl Add<usize> for Location {
    type Output = Location;
    fn add(self, rhs: usize) -> Location {
        Location(self.0 + rhs)
    }
}

impl Sub<usize> for Location {
    type Output = Location;
    fn sub(self, rhs: usize) -> Location {
        Location(self.0 - rhs)
    }
}

impl Mul<usize> for Location {
    type Output = Location;
    fn mul(self, rhs: usize) -> Location {
        Location(self.0 * rhs)
    }
}

impl Div<usize> for Location {
    type Output = Location;
    fn div(self, rhs: usize) -> Location {
        Location(self.0 / rhs)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BoundaryType {
    X,
    Z,
}

impl BoundaryType {
    pub fn opposite(&self) -> Self {
        match self {
            BoundaryType::X => BoundaryType::Z,
            BoundaryType::Z => BoundaryType::X,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PatchType {
    Algorithm,
    Ancilla,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PatchState {
    pub location: Location,
    pub patch_type: PatchType,
    /// Top and bottom boundary type; left/right are always the opposite.
    /// `None` for ancilla patches, which have no logical boundaries.
    pub top_bottom: Option<BoundaryType>,
}

impl PatchState {
    pub fn left_right(&self) -> Option<BoundaryType> {
        self.top_bottom.as_ref().map(|b| b.opposite())
    }

    pub fn default_alg(location: Location) -> Self {
        PatchState { location, patch_type: PatchType::Algorithm, top_bottom: Some(BoundaryType::X) }
    }

    pub fn default_ancilla(location: Location) -> Self {
        PatchState { location, patch_type: PatchType::Ancilla, top_bottom: None }
    }
}

pub type QubitMap = HashMap<Qubit, PatchState>;

impl Location {
    pub fn new(i: usize) -> Self {
        return Location(i);
    }
    pub fn get_index(&self) -> usize {
        return self.0;
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PauliTerm {
    PauliI,
    PauliX,
    PauliY,
    PauliZ,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Operation {
    CX,
    T,
    Move,
    PauliRot {
        axis: Vec<PauliTerm>,
        angle: (isize, usize),
    },
    PauliMeasurement {
        sign: bool,
        axis: Vec<PauliTerm>,
    },
}
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GateType {
    CX,
    T,
    Move,
    PauliRot,
    PauliMeasurement,
}

#[derive(Clone, Debug, Eq, Hash, Serialize, Deserialize)]
pub struct Gate {
    pub operation: Operation,
    pub qubits: Vec<Qubit>,
    pub id: usize,
}

impl Gate {
    fn filter_by_pauli_term(&self, term: &PauliTerm) -> Vec<Qubit> {
        match &self.operation {
            Operation::CX | Operation::T | Operation::Move => vec![],
            Operation::PauliRot { axis, .. } | Operation::PauliMeasurement { axis, .. } => (0
                ..axis.len())
                .filter(|i| axis[*i] == *term)
                .map(Qubit::new)
                .collect(),
        }
    }

    pub fn x_indices(&self) -> Vec<Qubit> {
        self.filter_by_pauli_term(&PauliTerm::PauliX)
    }

    pub fn y_indices(&self) -> Vec<Qubit> {
        self.filter_by_pauli_term(&PauliTerm::PauliY)
    }

    pub fn z_indices(&self) -> Vec<Qubit> {
        self.filter_by_pauli_term(&PauliTerm::PauliZ)
    }

    pub fn gate_type(&self) -> GateType {
        match &self.operation {
            Operation::CX => GateType::CX,
            Operation::T => GateType::T,
            Operation::Move => GateType::Move,
            Operation::PauliRot { .. } => GateType::PauliRot,
            Operation::PauliMeasurement { .. } => GateType::PauliMeasurement,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Circuit {
    pub gates: Vec<Gate>,
    pub qubits: HashSet<Qubit>,
}

impl PartialEq for Gate {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

thread_local! {
    /// Layering of the circuit currently scoped by `Circuit::with_layer_cache`.
    static LAYER_CACHE: RefCell<Option<(*const Circuit, Rc<Vec<Vec<usize>>>)>> =
        const { RefCell::new(None) };
}

impl Circuit {
    pub fn layers(&self) -> Layers {
        Layers {
            remaining: self.gates.clone(),
        }
    }

    /// Gate indices grouped into ASAP layers, reusing the cached layering when
    /// this circuit is the one currently scoped by [`Circuit::with_layer_cache`].
    ///
    /// The mapping heuristic re-derives the layering on every simulated
    /// annealing iteration even though it depends only on the circuit.
    pub fn layer_indices(&self) -> Rc<Vec<Vec<usize>>> {
        if let Some(cached) = LAYER_CACHE.with(|cache| {
            cache
                .borrow()
                .as_ref()
                .filter(|(owner, _)| std::ptr::eq(*owner, self))
                .map(|(_, layers)| Rc::clone(layers))
        }) {
            return cached;
        }
        Rc::new(self.compute_layer_indices())
    }

    /// Caches this circuit's layering for the duration of `f`.
    ///
    /// The cache is keyed on the circuit's address and is installed only while
    /// `f` runs, during which `self` is necessarily alive, so the key cannot be
    /// reused by a different circuit.
    pub fn with_layer_cache<R>(&self, f: impl FnOnce() -> R) -> R {
        let layers = Rc::new(self.compute_layer_indices());
        let previous = LAYER_CACHE.with(|cache| {
            cache
                .borrow_mut()
                .replace((self as *const Circuit, layers))
        });
        let result = f();
        LAYER_CACHE.with(|cache| *cache.borrow_mut() = previous);
        result
    }

    fn compute_layer_indices(&self) -> Vec<Vec<usize>> {
        let mut last_layer_of_qubit: HashMap<Qubit, usize> = HashMap::default();
        let mut layers: Vec<Vec<usize>> = Vec::new();
        for (index, gate) in self.gates.iter().enumerate() {
            let layer = gate
                .qubits
                .iter()
                .filter_map(|q| last_layer_of_qubit.get(q).copied())
                .max()
                .map_or(0, |l| l + 1);
            for q in &gate.qubits {
                last_layer_of_qubit.insert(*q, layer);
            }
            if layer >= layers.len() {
                layers.resize_with(layer + 1, Vec::new);
            }
            layers[layer].push(index);
        }
        layers
    }

    /// ASAP layering, borrowing the gates instead of cloning them.
    ///
    /// Equivalent to repeatedly taking `get_front_layer()` and removing it
    /// (see `circuit_to_layers`), but in a single pass: a gate sits one layer
    /// after the latest gate it shares a qubit with.
    pub fn layer_refs(&self) -> Vec<Vec<&Gate>> {
        let mut last_layer_of_qubit: HashMap<Qubit, usize> = HashMap::default();
        let mut layers: Vec<Vec<&Gate>> = Vec::new();
        for gate in &self.gates {
            let layer = gate
                .qubits
                .iter()
                .filter_map(|q| last_layer_of_qubit.get(q).copied())
                .max()
                .map_or(0, |l| l + 1);
            for q in &gate.qubits {
                last_layer_of_qubit.insert(*q, layer);
            }
            if layer >= layers.len() {
                layers.resize_with(layer + 1, Vec::new);
            }
            layers[layer].push(gate);
        }
        layers
    }

    pub fn get_front_layer(&self) -> Vec<Gate> {
        let mut blocked_qubits: HashSet<Qubit> = HashSet::default();
        let mut gates = Vec::new();
        for g in &self.gates {
            let gate_qubits = &g.qubits;
            let not_blocked = gate_qubits.iter().all(|q| !blocked_qubits.contains(q));
            if not_blocked {
                gates.push(g.clone());
            }
            blocked_qubits.extend(gate_qubits);
        }
        return gates;
    }
    pub fn remove_gates(&mut self, gates: &Vec<Gate>) {
        // Gate equality is by id, so a set membership test turns this from
        // O(remaining * removed) into O(remaining + removed).
        let removed: HashSet<usize> = gates.iter().map(|g| g.id).collect();
        self.gates.retain(|g| !removed.contains(&g.id));
    }
    pub fn reversed(&self) -> Circuit {
        let mut copy = self.clone();
        copy.gates.reverse();
        return copy;
    }
}

pub struct Layers {
    remaining: Vec<Gate>,
}

impl Iterator for Layers {
    type Item = Vec<Gate>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining.is_empty() {
            return None;
        }

        let mut blocked_qubits: HashSet<Qubit> = HashSet::default();
        let mut this_layer = Vec::new();
        let mut rest = Vec::new();

        // drain all remaining, partition into layer vs. rest
        for gate in self.remaining.drain(..) {
            let gate_qubits = &gate.qubits;
            let not_blocked = gate_qubits.iter().all(|q| !blocked_qubits.contains(q));
            if not_blocked {
                // none of its qubits are blocked → include in this layer
                this_layer.push(gate.clone());
            } else {
                // had a conflict → defer to next iteration
                rest.push(gate.clone());
            }
            blocked_qubits.extend(gate_qubits);
        }

        // keep the leftovers for the next round
        self.remaining = rest;
        Some(this_layer)
    }
}

pub fn circuit_from_gates(gates: &[Gate]) -> Circuit {
    let mut qubits = HashSet::default();
    for gate in gates {
        for qubit in &gate.qubits {
            qubits.insert(*qubit);
        }
    }
    return Circuit {
        gates: gates.to_vec(),
        qubits,
    };
}

pub trait GateImplementation: Clone + Serialize + Hash + Eq + Debug {}

pub trait GateDef<A: Architecture, I: GateImplementation> {
    /// Number of compiler time-steps this gate occupies.
    fn duration(&self) -> usize;

    /// Valid physical realizations of this gate given the current step and architecture.
    fn realizations(
        &self,
        step: &Step<I>,
        arch: &A,
        gate: &Gate,
    ) -> Box<dyn Iterator<Item = I>>;

    /// Returns updated PatchState entries for qubits that change when this gate completes.
    /// `map` is the current qubit map, available so implementations can preserve existing
    /// fields (e.g. boundary type) and only change what needs to change.
    /// Default: no change.
    fn map_effect(
        &self,
        _gate: &Gate,
        _implementation: &I,
        _map: &QubitMap,
    ) -> HashMap<Qubit, PatchState> {
        HashMap::default()
    }

    /// Returns true if `implementation` is a valid realization of `gate` in `step`.
    /// Default checks membership in `realizations`. Override for more efficient or
    /// comprehensive validation (e.g. using all_paths instead of shortest_path).
    fn is_valid_realization(&self, step: &Step<I>, arch: &A, gate: &Gate, implementation: &I) -> bool {
        self.realizations(step, arch, gate).any(|r| &r == implementation)
    }

    /// Valid (gate, implementation) pairs that this gate type can contribute as transitions
    /// from the current step. Used for gates that are not pre-specified in the circuit
    /// (e.g. MOVE), where the gate itself is derived from the current state.
    /// Default: no transition gates.
    fn transition_gates(
        &self,
        _step: &Step<I>,
        _arch: &A,
        _free_ancilla: &LocationSet,
        _blocked: &[Location],
    ) -> Box<dyn Iterator<Item = ImplementedGate<I>>>
    where
        I: 'static,
    {
        Box::new(std::iter::empty())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Step<T: GateImplementation> {
    pub time: usize,
    /// `map` is read (never mutated) by every gate-realization and
    /// step-scoring call for the whole duration of one step's routing search
    /// (see `max_step`'s precondition and `apply_completions` below, the only
    /// place a step's map ever changes). `max_step_all_orders` scores many
    /// candidate orderings per step and used to deep-clone the entire map —
    /// effectively the whole grid — for every single one. `Rc` turns that
    /// into a refcount bump; `apply_completions` uses `Rc::make_mut` for the
    /// one place that does need to write to it.
    pub map: Arc<QubitMap>,
    pub implemented_gates: HashSet<ImplementedGate<T>>,
    #[serde(serialize_with = "serialize_in_progress", deserialize_with = "deserialize_in_progress")]
    pub in_progress: HashMap<ImplementedGate<T>, usize>, // gate → finish_at (absolute elapsed time)
}

fn serialize_in_progress<T, S>(
    map: &HashMap<ImplementedGate<T>, usize>,
    serializer: S,
) -> Result<S::Ok, S::Error>
where
    T: GateImplementation,
    S: serde::Serializer,
{
    use serde::ser::SerializeSeq;
    let mut seq = serializer.serialize_seq(Some(map.len()))?;
    for (k, v) in map {
        seq.serialize_element(&(k, v))?;
    }
    seq.end()
}

/// Inverse of `serialize_in_progress`: a sequence of `(gate, finish_at)` pairs
/// back into the map. Exists so a serialized `CompilerResult` can be loaded
/// again (e.g. to run the checker over output that was streamed to disk).
fn deserialize_in_progress<'de, T, D>(
    deserializer: D,
) -> Result<HashMap<ImplementedGate<T>, usize>, D::Error>
where
    T: GateImplementation + Deserialize<'de>,
    D: serde::Deserializer<'de>,
{
    let pairs: Vec<(ImplementedGate<T>, usize)> = Vec::deserialize(deserializer)?;
    Ok(pairs.into_iter().collect())
}

impl<G: GateImplementation> Step<G> {
    pub fn apply_completions(
        &mut self,
        map_effect_fn: &impl Fn(&Gate, &G, &QubitMap) -> HashMap<Qubit, PatchState>,
    ) {
        let done: Vec<ImplementedGate<G>> = self.in_progress.iter()
            .filter(|(_, &finish)| finish <= self.time)
            .map(|(ig, _)| ig.clone())
            .collect();
        for ig in done {
            self.in_progress.remove(&ig);
            let effect = map_effect_fn(&ig.gate, &ig.implementation, &self.map);
            // The only site that ever writes to a step's map. The step's `Arc` is
            // shared with its predecessor in the step history (`Transition::apply`
            // clones the `Arc`, not the map), so `make_mut` deep-clones the whole
            // map — necessary when there is an effect to apply (the predecessor
            // must keep the old map), pure waste when there isn't: most gate types
            // have no map effect at all, and unguarded this cloned the full map
            // once per completing gate.
            if !effect.is_empty() {
                Arc::make_mut(&mut self.map).extend(effect);
            }
        }
    }

    pub fn max_step<A: Architecture, I: IntoIterator<Item = G>>(
        &mut self,
        executable: &Vec<Gate>,
        arch: &A,
        implement_gate: &impl Fn(&Step<G>, &A, &Gate) -> I,
        duration_fn: &impl Fn(&Gate) -> usize,
        map_effect_fn: &impl Fn(&Gate, &G, &QubitMap) -> HashMap<Qubit, PatchState>,
    ) {
        assert!(self.implemented_gates.is_empty());
        for gate in executable {
            let implementation = implement_gate(self, arch, gate).into_iter().next();
            match implementation {
                None => continue,
                Some(implementation) => {
                    let finish_at = self.time + duration_fn(gate);
                    let ig = ImplementedGate {
                        gate: gate.clone(),
                        implementation,
                    };
                    self.in_progress.insert(ig.clone(), finish_at);
                    self.implemented_gates.insert(ig);
                }
            }
        }
    }

    pub fn max_step_all_orders<A: Architecture, I: IntoIterator<Item = G>>(
        &mut self,
        executable: &Vec<Gate>,
        arch: &A,
        implement_gate: impl Fn(&Step<G>, &A, &Gate) -> I,
        crit_table: &HashMap<usize, usize>,
        routing_search_initial_temp: f64,
        routing_search_term_temp: f64,
        routing_search_cool_rate: f64,
        duration_fn: &impl Fn(&Gate) -> usize,
        map_effect_fn: &impl Fn(&Gate, &G, &QubitMap) -> HashMap<Qubit, PatchState>,
    ) {
        assert!(self.implemented_gates.is_empty());
        let mut best_total_criticality = 0;
        let orders = executable.iter().cloned().permutations(executable.len());
        if executable.len() < CONFIG.exhaustive_search_threshold {
            for order in orders {
                let mut step = Step {
                    time: self.time,
                    map: Arc::clone(&self.map),
                    implemented_gates: HashSet::default(),
                    in_progress: self.in_progress.clone(),
                };
                step.max_step(&order, arch, &implement_gate, duration_fn, map_effect_fn);
                let candidate_total_criticality: usize =
                    step.gates().into_iter().map(|x| crit_table[&x.id]).sum();

                if candidate_total_criticality > best_total_criticality {
                    *self = step;
                    best_total_criticality = candidate_total_criticality;
                }
                if self.implemented_gates.len() == executable.len() {
                    return;
                }
            }
        } else {
            let cost_function = |order: &Vec<Gate>| {
                let mut step = Step {
                    time: self.time,
                    map: Arc::clone(&self.map),
                    implemented_gates: HashSet::default(),
                    in_progress: self.in_progress.clone(),
                };
                step.max_step(&order, arch, &implement_gate, duration_fn, map_effect_fn);
                return step
                    .gates()
                    .into_iter()
                    .map(|x| crit_table[&x.id])
                    .sum::<usize>() as f64;
            };
            let random_neighbor = swap_random_array_elements;
            let best_order = simulated_anneal(
                executable.clone(),
                routing_search_initial_temp,
                routing_search_term_temp,
                routing_search_cool_rate,
                random_neighbor,
                cost_function,
            );
            let mut step = Step {
                time: self.time,
                map: Arc::clone(&self.map),
                implemented_gates: HashSet::default(),
                in_progress: self.in_progress.clone(),
            };
            step.max_step(&best_order, arch, &implement_gate, duration_fn, map_effect_fn);
            *self = step;
        }
    }

    pub fn max_step_all_implementations<A: Architecture, I: IntoIterator<Item = G>>(
        &mut self,
        executable: &Vec<Gate>,
        arch: &A,
        implement_gate: impl Fn(&Step<G>, &A, &Gate) -> I,
        duration_fn: &impl Fn(&Gate) -> usize,
        map_effect_fn: &impl Fn(&Gate, &G, &QubitMap) -> HashMap<Qubit, PatchState>,
    ) {
        assert!(self.implemented_gates.is_empty());
        let orders = executable.iter().cloned().permutations(executable.len());
        for order in orders {
            for gate in order {
                let mut seen = HashSet::default();
                for implementation in implement_gate(self, arch, &gate).into_iter() {
                    let seen = seen.insert(implementation.clone());
                    assert!(seen);
                    if !self.gates().contains(&gate) {
                        let finish_at = self.time + duration_fn(&gate);
                        let ig = ImplementedGate {
                            gate: gate.clone(),
                            implementation,
                        };
                        self.in_progress.insert(ig.clone(), finish_at);
                        self.implemented_gates.insert(ig);
                    }
                }
            }
        }
    }
    pub fn gates(&self) -> Vec<Gate> {
        return self
            .implemented_gates
            .iter()
            .map(|gi| gi.gate.clone())
            .collect();
    }

    pub fn map(&self) -> &QubitMap {
        return &self.map;
    }

    pub fn implemented_gates(&self) -> HashSet<ImplementedGate<G>> {
        return self.implemented_gates.clone();
    }
}

pub trait Transition<T: GateImplementation, A: Architecture> {
    fn apply(&self, step: &Step<T>) -> Step<T>;
    fn repr(&self) -> String;
    fn cost(&self, arch: &A) -> f64;
}

pub trait Architecture {
    fn locations(&self) -> Vec<Location>;
    fn graph(&self) -> (Graph<Location, ()>, HashMap<Location, NodeIndex>);

    /// Cached adjacency for the routing search.
    ///
    /// `graph()` rebuilds a fresh `petgraph::Graph` on every call, which is far
    /// too expensive to do per path query. Implementations should build a
    /// [`Topology`] once (e.g. behind a `OnceCell`) and hand out a reference to
    /// it. [`Topology::from_graph`] derives one from `graph()`.
    fn topology(&self) -> &Topology;
}

#[derive(Debug, Serialize, Deserialize, Clone, Hash, PartialEq, Eq)]
pub struct ImplementedGate<T: GateImplementation> {
    pub gate: Gate,
    pub implementation: T,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct CompilerResult<T: GateImplementation> {
    pub steps: Vec<Step<T>>,
    pub transitions: Vec<String>,
    pub cost: f64,
    pub thread_id : Option<String>,
    pub elapsed_time : Option<u64>
}

#[cfg(test)]
mod tests {
    use super::*;
    use petgraph::Graph;

    // ── Minimal mock types ────────────────────────────────────────────────────

    #[derive(Clone, Debug, Serialize, Hash, PartialEq, Eq)]
    struct MockImpl {
        remote: bool,
    }
    impl MockImpl {
        fn remote(&self) -> bool { self.remote }
    }
    impl GateImplementation for MockImpl {}

    struct MockArch {
        n_comm_qubits: usize,
        bell_success_prob: f64,
        bell_attempt_interval: f64,
        max_bell_rate: f64,
        code_distance: usize,
        t_cycle: f64,
    }
    impl MockArch {
        fn bell_pair_rate(&self) -> f64 {
            if self.bell_attempt_interval == 0.0 { return f64::MAX; }
            let rate_from_qubits = self.n_comm_qubits as f64 / self.bell_attempt_interval;
            self.bell_success_prob * rate_from_qubits.min(self.max_bell_rate)
        }
        fn syndrome_bell_demand(&self) -> usize { 2 * self.code_distance }
        fn max_bell_pairs_per_cycle(&self, cycle_time: f64) -> usize {
            let rate = self.bell_pair_rate();
            if rate >= f64::MAX / 2.0 { return usize::MAX; }
            (rate * cycle_time) as usize
        }
        fn gate_bell_budget(&self, cycle_time: f64) -> usize {
            self.max_bell_pairs_per_cycle(cycle_time)
                .saturating_sub(self.syndrome_bell_demand())
        }
        fn is_saturated(&self) -> bool {
            if self.bell_attempt_interval == 0.0 { return false; }
            (self.n_comm_qubits as f64 / self.bell_attempt_interval) >= self.max_bell_rate
        }
    }
    impl Architecture for MockArch {
        fn locations(&self) -> Vec<Location> { vec![] }
        fn graph(&self) -> (Graph<Location, ()>, HashMap<Location, NodeIndex>) {
            (Graph::new(), HashMap::default())
        }
        fn topology(&self) -> &Topology {
            static EMPTY: std::sync::OnceLock<Topology> = std::sync::OnceLock::new();
            EMPTY.get_or_init(|| Topology::from_graph(&Graph::new()))
        }
    }

    fn sinclair_arch() -> MockArch {
        MockArch {
            n_comm_qubits: 160,
            bell_success_prob: 0.10,
            bell_attempt_interval: 1.0,
            max_bell_rate: 10.0,
            code_distance: 20,
            t_cycle: 80.0,
        }
    }

    fn cx_gate(id: usize) -> Gate {
        Gate { operation: Operation::CX, qubits: vec![Qubit::new(0), Qubit::new(1)], id }
    }

    fn empty_step() -> Step<MockImpl> {
        Step { time: 0, map: Arc::new(HashMap::default()), implemented_gates: HashSet::default(), in_progress: HashMap::default() }
    }

    // ── Bell pair hardware math (Sinclair et al. numbers) ────────────────────

    #[test]
    fn test_bell_pair_rate_sinclair_params() {
        let arch = sinclair_arch();
        // R_Bell = P_aa × min(N_comm/τ, R_max) = 0.10 × min(160, 10) = 1.0 MHz
        assert!((arch.bell_pair_rate() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_is_saturated_sinclair_params() {
        let arch = sinclair_arch();
        // 160/1.0 = 160 >= R_max=10 → saturated
        assert!(arch.is_saturated());
    }

    #[test]
    fn test_syndrome_bell_demand_sinclair_params() {
        let arch = sinclair_arch();
        // 2 × code_distance = 2 × 20 = 40
        assert_eq!(arch.syndrome_bell_demand(), 40);
    }

    #[test]
    fn test_gate_bell_budget_zero_at_baseline_t_cycle() {
        let arch = sinclair_arch();
        // At baseline t_cycle = syndrome_demand / R_Bell = 40 / 1.0 = 40 μs:
        // max_bell_pairs = floor(1.0 × 40) = 40, budget = 40 - 40 = 0
        let baseline = arch.syndrome_bell_demand() as f64 / arch.bell_pair_rate();
        assert_eq!(arch.gate_bell_budget(baseline), 0);
    }

    #[test]
    fn test_gate_bell_budget_positive_with_t_cycle_80() {
        let arch = sinclair_arch();
        // t_cycle = 80 μs (user-supplied): budget = floor(1.0 × 80) - 40 = 40
        assert_eq!(arch.gate_bell_budget(arch.t_cycle), 40);
    }

    // ── Budget deferral via max_step ─────────────────────────────────────────

    /// Simulates the emitted budget wrapper: with baseline t_cycle (budget=0),
    /// all remote gates should be deferred (max_step implements zero gates).
    #[test]
    fn test_budget_zero_defers_all_remote_gates() {
        let arch = sinclair_arch();
        let gates = vec![cx_gate(0), cx_gate(1), cx_gate(2)];
        let mut step = empty_step();

        let budgeted = |step: &Step<MockImpl>, arch: &MockArch, _gate: &Gate| -> Option<MockImpl> {
            // Use baseline t_cycle (syndrome_demand / R_Bell = 40 μs) → budget=0
            let baseline = arch.syndrome_bell_demand() as f64 / arch.bell_pair_rate();
            let budget = arch.gate_bell_budget(baseline);
            let remote_count = step.implemented_gates.iter()
                .filter(|g| g.implementation.remote())
                .count();
            if remote_count >= budget { return None; }
            Some(MockImpl { remote: true })
        };

        step.max_step(&gates, &arch, &budgeted, &|_| 1, &|_, _, _| HashMap::default());
        assert_eq!(step.implemented_gates.len(), 0,
            "Expected all remote gates deferred with budget=0, but {} were implemented",
            step.implemented_gates.len());
    }

    /// With t_cycle=80 μs (user-supplied), budget=40 so all 3 gates schedule.
    #[test]
    fn test_budget_forty_allows_all_remote_gates() {
        let arch = sinclair_arch();
        let gates = vec![cx_gate(0), cx_gate(1), cx_gate(2)];
        let mut step = empty_step();

        let budgeted = |step: &Step<MockImpl>, arch: &MockArch, _gate: &Gate| -> Option<MockImpl> {
            // arch.t_cycle = 80 μs → budget = floor(1.0×80) - 40 = 40
            let budget = arch.gate_bell_budget(arch.t_cycle);
            let remote_count = step.implemented_gates.iter()
                .filter(|g| g.implementation.remote())
                .count();
            if remote_count >= budget { return None; }
            Some(MockImpl { remote: true })
        };

        step.max_step(&gates, &arch, &budgeted, &|_| 1, &|_, _, _| HashMap::default());
        assert_eq!(step.implemented_gates.len(), 3,
            "Expected all 3 remote gates with budget=40, got {}",
            step.implemented_gates.len());
    }

    /// With budget=1 (t_cycle=41 μs), exactly one remote gate is scheduled per cycle.
    #[test]
    fn test_budget_one_allows_single_remote_gate() {
        let arch = sinclair_arch();
        let gates = vec![cx_gate(0), cx_gate(1), cx_gate(2)];
        let mut step = empty_step();

        let budgeted = |step: &Step<MockImpl>, arch: &MockArch, _gate: &Gate| -> Option<MockImpl> {
            // t_cycle = 41 μs → budget = floor(1.0×41) - 40 = 1
            let budget = arch.gate_bell_budget(41.0);
            let remote_count = step.implemented_gates.iter()
                .filter(|g| g.implementation.remote())
                .count();
            if remote_count >= budget { return None; }
            Some(MockImpl { remote: true })
        };

        step.max_step(&gates, &arch, &budgeted, &|_| 1, &|_, _, _| HashMap::default());
        assert_eq!(step.implemented_gates.len(), 1,
            "Expected exactly 1 remote gate with budget=1, got {}",
            step.implemented_gates.len());
    }

    /// Local gates (remote=false) are never counted against the Bell pair budget.
    #[test]
    fn test_local_gates_not_counted_against_budget() {
        let arch = sinclair_arch();
        let gates = vec![cx_gate(0), cx_gate(1), cx_gate(2)];
        let mut step = empty_step();

        // realize_gate always returns a local gate
        let local_realize = |_step: &Step<MockImpl>, _arch: &MockArch, _gate: &Gate| -> Option<MockImpl> {
            Some(MockImpl { remote: false })
        };

        step.max_step(&gates, &arch, &local_realize, &|_| 1, &|_, _, _| HashMap::default());
        // All 3 local gates should be scheduled regardless of Bell pair budget
        assert_eq!(step.implemented_gates.len(), 3,
            "Local gates should not be limited by Bell pair budget");
    }
}
