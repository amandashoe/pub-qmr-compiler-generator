// Fx hashing: these maps are keyed by small integers and are rebuilt
// constantly in the routing loop, where SipHash dominated the profile.
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};

use itertools::Itertools;
use petgraph::{graph::NodeIndex, Graph};
use serde::{Deserialize, Serialize};
use rand::Rng;

use rayon::prelude::*;
use once_cell::sync::OnceCell;
use std::sync::Arc;
use solver::topology::{LocationSet, Topology};
use solver::{backend::{solve, solve_from_map, solve_joint_optimize_parallel, solve_parallel}, structures::*, utils::*};
#[derive(Debug, Serialize, Clone)]
pub struct ScirArchitecture {
    pub width: usize,
    pub height: usize,
    pub alg_qubits: Vec<Location>,
    pub magic_state_qubits: Vec<Location>,
    /// Built on first use from `get_graph()` and reused for every path query.
    #[serde(skip)]
    topology: OnceCell<Topology>,
}

impl Architecture for ScirArchitecture {
    fn locations(&self) -> Vec<Location> {
        return self.alg_qubits.clone();
    }

    fn graph(&self) -> (Graph<Location, ()>, HashMap<Location, NodeIndex>) {
        return self.get_graph();
    }

    fn topology(&self) -> &Topology {
        self.topology
            .get_or_init(|| Topology::from_graph(&self.get_graph().0))
    }
}
impl ScirArchitecture {
    fn get_graph(&self) -> (Graph<Location, ()>, HashMap<Location, NodeIndex>) {
        let mut g = Graph::new();
        let mut index_map = HashMap::default();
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
        topology: OnceCell::new(),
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
    ScirArchitecture { width, height, alg_qubits, magic_state_qubits, topology: OnceCell::new() }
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
        topology: OnceCell::new(),
    };
}
#[derive(Debug, Serialize, Deserialize, Clone, Hash, PartialEq, Eq)]
pub struct ScirGateImplementation {
    ancillae: Vec<Location>,
}
impl GateImplementation for ScirGateImplementation {}

impl ScirGateImplementation {
    pub fn ancillae(&self) -> &[Location] {
        &self.ancillae
    }
}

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
            implemented_gates: HashSet::default(),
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
    // Built once: this is called for every step of the search.
    static REGISTRY: OnceCell<GateDefRegistry> = OnceCell::new();
    let registry = REGISTRY.get_or_init(default_registry);
    let free_ancilla = free_ancilla_locations(step, arch);
    let blocked = blocked_locations(step, arch);
    let mut transitions = vec![ScirTransition { gate: None, duration: 0 }];
    transitions.extend(registry.transition_gates(step, arch, &free_ancilla, &blocked));
    transitions
}

fn scir_step_cost(_step: &ScirStep, _arch: &ScirArchitecture) -> f64 {
    return 1.0;
}

// ── Gate definitions ──────────────────────────────────────────────────────────

fn free_ancilla_locations(step: &ScirStep, arch: &ScirArchitecture) -> LocationSet {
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
    // Collected straight into a `Vec` rather than through a `HashSet`: this
    // runs once per gate realization over a map that covers the whole grid, and
    // the callers (path search, path validation) stamp locations idempotently,
    // so duplicates are harmless.
    let mut blocked = Vec::with_capacity(step.map.len() + arch.magic_state_qubits.len());
    blocked.extend(
        step.map
            .values()
            .map(|ps| ps.location)
            .filter(|loc| !free_ancilla.contains(loc)),
    );
    blocked.extend(
        arch.magic_state_qubits
            .iter()
            .copied()
            .filter(|loc| !free_ancilla.contains(loc)),
    );
    blocked
}

thread_local! {
    /// Occupancy for the step currently being routed, reused across every gate
    /// realization within `max_step`/`max_step_all_orders`.
    ///
    /// `blocked_locations` recomputes "which locations are occupied" from
    /// scratch on every call — an `O(grid)` scan of the whole map — and
    /// `shortest_path` then re-stamps that whole list into its own scratch
    /// before searching. Both costs are paid once per gate, per candidate
    /// order, even though almost none of that state changes gate-to-gate
    /// within one step: `step.map` is fixed for the duration of `max_step`
    /// (see its `assert!(self.implemented_gates.is_empty())` precondition —
    /// every fresh call starts with zero gates realized), and the only thing
    /// that grows as gates are placed is `step.in_progress`.
    ///
    /// So instead this tracks occupancy as a persistent bitmap: rebuilt from
    /// `step.map` once when a fresh step starts routing (signalled by
    /// `implemented_gates` being empty), then updated by folding in each
    /// newly in-progress gate's locations as it appears — including any
    /// gates already in progress before this step began (T gates and moves
    /// that take more than one step to finish).
    static OCCUPANCY_SCRATCH: std::cell::RefCell<OccupancyScratch> =
        std::cell::RefCell::new(OccupancyScratch::default());
}

#[derive(Default)]
struct OccupancyScratch {
    /// Locations currently blocked: every algorithm-qubit location, plus any
    /// ancilla location occupied by a gate that's mid-flight.
    occupancy: LocationSet,
    /// Gate ids already folded into `occupancy`, so repeated calls within the
    /// same step only process newly in-progress gates.
    folded: HashSet<usize>,
    /// The algorithm-qubit + uncovered-magic-state locations for the most
    /// recently seen map (see `refresh`'s doc comment for why this is safe
    /// and worth caching), and the `Arc` allocation it was computed from.
    ///
    /// This holds a real `Arc` clone, not just its raw pointer: comparing
    /// only a `*const QubitMap` saved from a *previous* call is an ABA hazard
    /// — once every other handle to that allocation is dropped, the
    /// allocator is free to reuse the same address for an unrelated,
    /// completely different map, and a bare-pointer comparison would then
    /// wrongly call it a cache hit. Keeping the `Arc` alive here means that
    /// can never happen: as long as this field holds it, no other `Arc::new`
    /// can ever receive that address.
    cached_base: LocationSet,
    cached_base_for: Option<Arc<QubitMap>>,
}

impl OccupancyScratch {
    /// Refreshes and returns this step's occupancy bitmap.
    ///
    /// Matches `blocked_locations`'s semantics exactly (see that function):
    /// a location is blocked unless it's a currently-idle ancilla. Since every
    /// map location is either an algorithm qubit's location or an ancilla
    /// placeholder, and ancilla locations occupied by in-progress gates are
    /// exactly the non-idle ones, that reduces to: algorithm-qubit locations,
    /// any magic-state location the map doesn't otherwise cover (kept for
    /// parity with `blocked_locations`, though in practice magic states are
    /// always map entries), plus the locations of every in-progress gate.
    ///
    /// The first part — call it the "base" — depends only on `step.map`, not
    /// on which gates are in progress. `max_step_all_orders` scores many
    /// candidate steps per layer (once per permutation, or once per simulated
    /// annealing iteration), and every one of them is built with
    /// `map: Arc::clone(&self.map)` — the exact same allocation. Deriving the
    /// base by scanning the whole map was showing up as the dominant cost
    /// once per-candidate map cloning was removed (see the parent commit), so
    /// this caches it by the map's `Arc` pointer and only rebuilds when that
    /// pointer actually changes (a genuinely different map, e.g. a different
    /// candidate transition, or a Move having changed qubit positions since
    /// the last step). Pointer identity is exact here — it isn't a heuristic
    /// — because it can only match when the `Arc` is the very same
    /// allocation, which is only possible via `Arc::clone`.
    fn refresh(&mut self, step: &ScirStep, arch: &ScirArchitecture) -> &LocationSet {
        if step.implemented_gates.is_empty() {
            let cache_hit = self.cached_base_for.as_ref().is_some_and(|cached| Arc::ptr_eq(cached, &step.map));
            if !cache_hit {
                self.cached_base.clear();
                for ps in step.map.values() {
                    if ps.patch_type == PatchType::Algorithm {
                        self.cached_base.insert(ps.location);
                    }
                }
                let map_locs: LocationSet = step.map.values().map(|ps| ps.location).collect();
                for &m in &arch.magic_state_qubits {
                    if !map_locs.contains(&m) {
                        self.cached_base.insert(m);
                    }
                }
                self.cached_base_for = Some(Arc::clone(&step.map));
            }
            self.occupancy.copy_from(&self.cached_base);
            self.folded.clear();
        }
        for ig in step.in_progress.keys() {
            if self.folded.insert(ig.gate.id) {
                for &loc in &ig.implementation.ancillae {
                    self.occupancy.insert(loc);
                }
                for q in &ig.gate.qubits {
                    if let Some(ps) = step.map.get(q) {
                        self.occupancy.insert(ps.location);
                    }
                }
            }
        }
        &self.occupancy
    }
}

/// A straight or single-bend route between two grid locations, checked
/// against `occupancy` directly — no graph traversal.
///
/// Ported from FastLS's `l_route`: on a physical grid, most CX realizations
/// are a straight line or an L-shaped detour around one obstacle, so trying
/// those first lets the common case skip the BFS in `shortest_path_masked`
/// entirely. Returns `None` if none of the four candidate shapes (straight,
/// or either order of the two L-shaped corners) is fully clear; the caller
/// then falls back to full BFS, which still finds a path via a longer or more
/// complex route if one exists.
fn l_route(occupancy: &LocationSet, width: usize, start: Location, end: Location) -> Option<Vec<Location>> {
    let w = width;
    let (sx, sy) = (start.get_index() % w, start.get_index() / w);
    let (ex, ey) = (end.get_index() % w, end.get_index() / w);

    let clear_horizontal = |y: usize, x0: usize, x1: usize| (x0..=x1).all(|x| !occupancy.contains(&Location::new(y * w + x)));
    let clear_vertical = |x: usize, y0: usize, y1: usize| (y0..=y1).all(|y| !occupancy.contains(&Location::new(y * w + x)));

    let (x_lo, x_hi) = (sx.min(ex), sx.max(ex));
    let (y_lo, y_hi) = (sy.min(ey), sy.max(ey));

    if sy == ey {
        if !clear_horizontal(sy, x_lo, x_hi) {
            return None;
        }
        let route: Vec<Location> = (x_lo..=x_hi).map(|x| Location::new(sy * w + x)).collect();
        return Some(if sx > ex { route.into_iter().rev().collect() } else { route });
    }
    if sx == ex {
        if !clear_vertical(sx, y_lo, y_hi) {
            return None;
        }
        let route: Vec<Location> = (y_lo..=y_hi).map(|y| Location::new(y * w + sx)).collect();
        return Some(if sy > ey { route.into_iter().rev().collect() } else { route });
    }

    // Upper L: horizontal along the start's row to the corner (ex, sy), then
    // vertical up the end's column.
    if clear_horizontal(sy, x_lo, x_hi) && clear_vertical(ex, y_lo, y_hi) {
        let mut route = Vec::with_capacity(x_hi - x_lo + y_hi - y_lo + 1);
        if sx < ex {
            route.extend((sx..=ex).map(|x| Location::new(sy * w + x)));
        } else {
            route.extend((ex..=sx).rev().map(|x| Location::new(sy * w + x)));
        }
        if sy < ey {
            route.extend(((sy + 1)..=ey).map(|y| Location::new(y * w + ex)));
        } else {
            route.extend((ey..sy).rev().map(|y| Location::new(y * w + ex)));
        }
        return Some(route);
    }

    // Lower L: vertical along the start's column to the corner (sx, ey), then
    // horizontal across to the end.
    if clear_vertical(sx, y_lo, y_hi) && clear_horizontal(ey, x_lo, x_hi) {
        let mut route = Vec::with_capacity(x_hi - x_lo + y_hi - y_lo + 1);
        if sy < ey {
            route.extend((sy..=ey).map(|y| Location::new(y * w + sx)));
        } else {
            route.extend((ey..=sy).rev().map(|y| Location::new(y * w + sx)));
        }
        if sx < ex {
            route.extend(((sx + 1)..=ex).map(|x| Location::new(ey * w + x)));
        } else {
            route.extend((ex..sx).rev().map(|x| Location::new(ey * w + x)));
        }
        return Some(route);
    }

    None
}

/// Tries [`l_route`] for every (start, end) pair — at most 2×2, since a grid
/// location has at most two vertical and two horizontal neighbours.
fn double_l_route(occupancy: &LocationSet, width: usize, starts: &[Location], ends: &[Location]) -> Option<Vec<Location>> {
    starts.iter().find_map(|&s| ends.iter().find_map(|&e| l_route(occupancy, width, s, e)))
}

/// Finds a route for a CX realization: tries a straight or single-bend path
/// first (see [`double_l_route`]), then falls back to full BFS.
///
/// FastLS applies this shortcut only to CX (its two-qubit gate) and not to
/// single-qubit T-gate routing to a magic state, since a T gate's candidate
/// ends span every magic-state location's neighbours — not bounded to 2 — so
/// trying every combination isn't the same cheap shortcut. `TGateDef` below
/// keeps using [`shortest_realization_path`] directly.
fn cx_realization_path(step: &ScirStep, arch: &ScirArchitecture, starts: &[Location], ends: &[Location]) -> Option<Vec<Location>> {
    let fast = OCCUPANCY_SCRATCH.with(|scratch| {
        let mut scratch = scratch.borrow_mut();
        let occupancy = scratch.refresh(step, arch);
        double_l_route(occupancy, arch.width, starts, ends)
    });
    fast.or_else(|| shortest_realization_path(step, arch, starts, ends))
}

/// Finds the shortest path for a CX/T realization using the incrementally
/// maintained occupancy bitmap, rather than recomputing and re-stamping the
/// blocked set from scratch on every call. See [`OCCUPANCY_SCRATCH`].
fn shortest_realization_path(
    step: &ScirStep,
    arch: &ScirArchitecture,
    starts: &[Location],
    ends: &[Location],
) -> Option<Vec<Location>> {
    let mut path = Vec::new();
    let found = OCCUPANCY_SCRATCH.with(|scratch| {
        let mut scratch = scratch.borrow_mut();
        let blocked = scratch.refresh(step, arch);
        solver::utils::with_path_scratch(|path_scratch| {
            solver::topology::shortest_path_masked(
                arch.topology(),
                starts,
                ends,
                blocked,
                path_scratch,
                &mut path,
            )
        })
    });
    found.then_some(path)
}

fn free_ancilla_neighbors(loc: Location, arch: &ScirArchitecture, free_ancilla: &LocationSet) -> Vec<Location> {
    let topology = arch.topology();
    let Some(id) = topology.id(loc) else {
        return Vec::new();
    };
    topology
        .neighbors(id)
        .iter()
        .map(|&n| topology.location(n))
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
        let (cpos, tpos) = (step.map[&gate.qubits[0]].location, step.map[&gate.qubits[1]].location);
        let starts = vertical_neighbors(cpos, arch.width, arch.height);
        let ends = horizontal_neighbors(tpos, arch.width);
        Box::new(
            cx_realization_path(step, arch, &starts, &ends)
                .into_iter()
                .map(|p| ScirGateImplementation { ancillae: p }),
        )
    }

    fn is_valid_realization(&self, step: &ScirStep, arch: &ScirArchitecture, gate: &Gate, implementation: &ScirGateImplementation) -> bool {
        let blocked = blocked_locations(step, arch);
        let (cpos, tpos) = (step.map[&gate.qubits[0]].location, step.map[&gate.qubits[1]].location);
        let starts = vertical_neighbors(cpos, arch.width, arch.height);
        let ends = horizontal_neighbors(tpos, arch.width);
        path_is_valid(arch, &starts, &ends, &blocked, &implementation.ancillae)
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
        let pos = step.map[&gate.qubits[0]].location;
        let starts = vertical_neighbors(pos, arch.width, arch.height);
        let ends: Vec<Location> = arch
            .magic_state_qubits
            .iter()
            .flat_map(|&m| horizontal_neighbors(m, arch.width))
            .collect();
        Box::new(
            shortest_realization_path(step, arch, &starts, &ends)
                .into_iter()
                .map(|p| ScirGateImplementation { ancillae: p }),
        )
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
        path_is_valid(arch, &starts, &ends, &blocked, &implementation.ancillae)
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
        let mut result = HashMap::default();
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
        free_ancilla: &LocationSet,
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
        for (qubit, ps) in step.map.iter() {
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
        GateDefRegistry { defs: HashMap::default() }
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
    pub fn transition_gates(&self, step: &ScirStep, arch: &ScirArchitecture, free_ancilla: &LocationSet, blocked: &[Location]) -> Vec<ScirTransition> {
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
    // The layering depends only on the circuit, not the map, but this runs once
    // per simulated-annealing iteration, so it must not clone the circuit.
    // Cached while the mapping search is running, so this costs no allocation
    // per simulated-annealing iteration.
    let layers = circ.layer_indices();
    for layer in layers.iter() {
        for (i1, i2) in layer.iter().tuple_combinations() {
            let r1 = get_gate_range(&circ.gates[*i1], arch, map);
            let r2 = get_gate_range(&circ.gates[*i2], arch, map);
            if overlap(r1, r2) {
                overlaps += 1;
            }
        }
    }
    return overlaps as f64;
}

/// Compresses a CompilerResult by merging adjacent steps whose operations use disjoint
/// physical locations (and can therefore execute in parallel). Each step in the returned
/// result corresponds to one parallel time slot; `result.steps.len() - 1` is the parallel
/// depth and `result.cost` equals that depth.
pub fn compress_to_parallel_depth(
    result: &CompilerResult<ScirGateImplementation>,
) -> CompilerResult<ScirGateImplementation> {
    let n = result.steps.len();
    if n <= 1 {
        return CompilerResult {
            steps: result.steps.clone(),
            transitions: vec![],
            cost: 0.0,
            thread_id: None,
            elapsed_time: None,
        };
    }

    // Build a flat list of atomic operations in sequential order.
    // For each original step j we emit (in order):
    //   1. A gate op  — if step[j] has implemented_gates; uses step[j].map qubit positions
    //                   and ancilla locations.
    //   2. A move op  — the transition j→j+1 (for j < n-1); uses source + destination
    //                   locations of every qubit that moved.
    //
    // Keeping gate and move ops as separate entries is the key: if a gate at step[j+1]
    // uses qubit Q at location B, and move j→j+1 brings Q to B, then both ops touch B
    // and the disjointness check will keep them in different slots — correctly enforcing
    // that the gate cannot execute until the enabling move has completed.
    #[derive(Clone)]
    enum OpKind { Gate(usize), Move(usize) } // step index for both
    struct Op { locs: HashSet<Location>, kind: OpKind }

    let mut ops: Vec<Op> = Vec::new();
    for j in 0..n {
        let step = &result.steps[j];
        if !step.implemented_gates.is_empty() {
            let mut locs = HashSet::default();
            for ig in &step.implemented_gates {
                for q in &ig.gate.qubits {
                    if let Some(ps) = step.map.get(q) { locs.insert(ps.location); }
                }
                for &loc in &ig.implementation.ancillae { locs.insert(loc); }
            }
            ops.push(Op { locs, kind: OpKind::Gate(j) });
        }
        if j < n - 1 {
            let mut locs = HashSet::default();
            let next = &result.steps[j + 1];
            for (q, prev_ps) in step.map.iter() {
                if next.map.get(q).map(|ps| ps.location) != Some(prev_ps.location) {
                    locs.insert(prev_ps.location);
                    if let Some(ps) = next.map.get(q) { locs.insert(ps.location); }
                }
            }
            ops.push(Op { locs, kind: OpKind::Move(j) });
        }
    }

    if ops.is_empty() {
        return CompilerResult {
            steps: result.steps.clone(),
            transitions: vec![],
            cost: 0.0,
            thread_id: None,
            elapsed_time: None,
        };
    }

    // Greedy adjacent grouping: an op joins the current slot if its locations are
    // disjoint from every op already in the slot.
    let mut groups: Vec<(usize, usize)> = vec![]; // (first_op_idx, last_op_idx) inclusive
    let mut slot_start = 0usize;
    let mut slot_locs: HashSet<Location> = ops[0].locs.clone();

    for i in 1..ops.len() {
        if ops[i].locs.is_disjoint(&slot_locs) {
            slot_locs.extend(&ops[i].locs);
        } else {
            groups.push((slot_start, i - 1));
            slot_start = i;
            slot_locs = ops[i].locs.clone();
        }
    }
    groups.push((slot_start, ops.len() - 1));

    // Build output: one step per parallel slot plus the initial state.
    let mut out_steps: Vec<ScirStep> = vec![ScirStep {
        time: 0,
        map: result.steps[0].map.clone(),
        implemented_gates: HashSet::default(),
        in_progress: HashMap::default(),
    }];
    let mut out_transitions: Vec<String> = vec![];

    for (slot_idx, &(op_start, op_end)) in groups.iter().enumerate() {
        let mut gates: HashSet<ImplementedGate<ScirGateImplementation>> = HashSet::default();
        let mut last_move_src: Option<usize> = None;
        let mut move_count = 0usize;

        for op_i in op_start..=op_end {
            match ops[op_i].kind {
                OpKind::Gate(j) => { gates.extend(result.steps[j].implemented_gates.iter().cloned()); }
                OpKind::Move(j) => { last_move_src = Some(j); move_count += 1; }
            }
        }

        // End map: after all moves in the slot are applied simultaneously.
        // Since moves are non-conflicting, this equals the map after the last move's
        // source step + 1. If the slot contains no moves (gate-only slot), the map
        // is unchanged from the previous slot.
        let end_map = match last_move_src {
            Some(j) => result.steps[j + 1].map.clone(),
            None    => out_steps.last().unwrap().map.clone(),
        };

        out_transitions.push(format!("parallel({})", move_count));
        out_steps.push(ScirStep {
            time: slot_idx + 1,
            map: end_map,
            implemented_gates: gates,
            in_progress: HashMap::default(),
        });
    }

    // Compute total physical time as sum of slot durations.
    // Each slot's duration = max duration of any op it contains:
    //   - Gate ops (CX/T): duration 4
    //   - Move ops (non-identity): duration 2
    //   - Move ops (identity, empty locs): duration 0
    let total_time: usize = groups.iter().map(|&(op_start, op_end)| {
        (op_start..=op_end)
            .map(|i| match ops[i].kind {
                OpKind::Gate(_) => 4usize,
                OpKind::Move(_) => if ops[i].locs.is_empty() { 0 } else { 2 },
            })
            .max()
            .unwrap_or(0)
    }).sum();
    let depth = total_time as f64;
    CompilerResult {
        steps: out_steps,
        transitions: out_transitions,
        cost: depth,
        thread_id: None,
        elapsed_time: None,
    }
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
        false,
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
        map: Arc::new(from.clone()),
        implemented_gates: HashSet::default(),
        in_progress: HashMap::default(),
    };

    let mut steps = vec![current.clone()];
    let mut transitions_taken: Vec<String> = vec![];
    let mut cost = 0.0;
    let dist_field = DistanceField::for_targets(arch, to);

    loop {
        let all_done = to.iter()
            .filter(|(q, _)| !q.is_ancilla())
            .all(|(q, ps)| current.map.get(q).map(|cps| cps.location) == Some(ps.location));
        if all_done {
            break;
        }

        // Use scir_transitions so every chosen repr is guaranteed valid for the checker.
        let candidates = scir_transitions(&current, arch);

        // Pick the MOVE for a misplaced qubit with minimum distance delta. Never take
        // identity while qubits are misplaced: when no improving move exists we still take
        // the least-bad one, otherwise qubits that block each other deadlock forever.
        let mut best: Option<(ScirTransition, i64)> = None;
        for (q, target_ps) in to.iter().filter(|(q, _)| !q.is_ancilla()) {
            let cur_loc = match current.map.get(q) {
                Some(ps) => ps.location,
                None => continue,
            };
            if cur_loc == target_ps.location { continue; }
            for t in &candidates {
                if let Some(ig) = &t.gate {
                    if ig.gate.qubits[0] != *q { continue; }
                    let dest = current.map[&ig.gate.qubits[1]].location;
                    let delta = dist_field.dist(target_ps.location, dest) as i64
                        - dist_field.dist(target_ps.location, cur_loc) as i64;
                    if best.as_ref().map_or(true, |&(_, d)| delta < d) {
                        best = Some((ScirTransition { gate: Some(ig.clone()), duration: t.duration }, delta));
                    }
                }
            }
        }

        match best {
            Some((t, _)) => {
                transitions_taken.push(t.repr());
                cost += 2.0;
                current = t.apply(&current);
                current.apply_completions(&map_effect_fn);
                steps.push(current.clone());
                while !current.in_progress.is_empty() {
                    let id_t = ScirTransition { gate: None, duration: 0 };
                    transitions_taken.push(id_t.repr());
                    cost += 1.0;
                    current = id_t.apply(&current);
                    current.apply_completions(&map_effect_fn);
                    steps.push(current.clone());
                }
            }
            None => {
                // No moves at all — all misplaced qubits are surrounded by algorithm qubits.
                let id_t = ScirTransition { gate: None, duration: 0 };
                transitions_taken.push(id_t.repr());
                cost += 1.0;
                current = id_t.apply(&current);
                current.apply_completions(&map_effect_fn);
                steps.push(current.clone());
            }
        }

    }

    compress_reconcile_result(CompilerResult {
        steps,
        transitions: transitions_taken,
        cost,
        thread_id: None,
        elapsed_time: None,
    })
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
        let map: QubitMap = step.map.iter().map(|(q, ps)| (rq(q), ps.clone())).collect();
        debug_assert_eq!(
            map.len(), step.map.len(),
            "rename_result collision: two entries renamed to the same qubit id"
        );
        let map = Arc::new(map);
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
/// Which reconciliation strategy to use between chunks.
#[derive(Clone, Copy, Debug)]
pub enum ReconcileStrategy {
    /// Replay the chunk's MOVE transitions in reverse order (fast, cycle-free).
    Reversal,
    /// Like Reversal but cancels loops in each qubit's trajectory first, so only the net
    /// displacement is reversed rather than every intermediate hop.
    ReversalCompressed,
    /// Greedy nearest-neighbor: pick the MOVE that brings the moved qubit closest to its target.
    Maps,
    /// SABRE-style: score each MOVE by the total reduction in Σ dist(q, target) across all
    /// misplaced qubits, with per-qubit decay to avoid one qubit monopolising moves.
    Sabre,
}

/// Dispatch to the chosen reconciliation strategy.
fn do_reconcile(
    strategy: ReconcileStrategy,
    result: &CompilerResult<ScirGateImplementation>,
    target_map: &QubitMap,
    arch: &ScirArchitecture,
) -> CompilerResult<ScirGateImplementation> {
    match strategy {
        ReconcileStrategy::Reversal => reconcile_by_reversal(result),
        ReconcileStrategy::ReversalCompressed => reconcile_by_reversal_compressed(result),
        ReconcileStrategy::Maps => {
            let end_map = &result.steps.last().unwrap().map;
            reconcile_maps(end_map, target_map, arch)
        }
        ReconcileStrategy::Sabre => {
            let end_map = &result.steps.last().unwrap().map;
            reconcile_sabre(end_map, target_map, arch)
        }
    }
}

/// Unblocked BFS distance from `source` to every location in `topology`, indexed by
/// dense node id. Unreachable locations get `usize::MAX / 2` (matches `graph_dist`'s
/// old fallback for "no path").
fn bfs_distances(topology: &Topology, source: Location) -> Vec<usize> {
    let mut dist = vec![usize::MAX / 2; topology.len()];
    let Some(start) = topology.id(source) else { return dist };
    dist[start as usize] = 0;
    let mut queue = std::collections::VecDeque::new();
    queue.push_back(start);
    while let Some(node) = queue.pop_front() {
        let d = dist[node as usize];
        for &next in topology.neighbors(node) {
            if dist[next as usize] > d + 1 {
                dist[next as usize] = d + 1;
                queue.push_back(next);
            }
        }
    }
    dist
}

/// Precomputed unblocked hop-distance from every algorithm-qubit target location in a
/// reconciliation's `to` map to every location in the architecture.
///
/// `reconcile_maps`/`reconcile_sabre` re-evaluate "distance to target" for every
/// candidate move, for every misplaced qubit, on every iteration of their outer loop —
/// with a fresh `shortest_path` BFS per evaluation, that's O(iterations * candidates *
/// misplaced qubits) BFS runs over the same handful of unblocked, static targets. Since
/// the grid is unblocked and the targets don't change during reconciliation, one BFS per
/// target (there are at most as many as the circuit has algorithm qubits) computed once
/// up front turns every later lookup into an O(1) array index.
struct DistanceField<'a> {
    topology: &'a Topology,
    by_target: HashMap<Location, Vec<usize>>,
}

impl<'a> DistanceField<'a> {
    fn for_targets(arch: &'a ScirArchitecture, to: &QubitMap) -> Self {
        let topology = arch.topology();
        let mut by_target = HashMap::default();
        for (_, ps) in to.iter().filter(|(q, _)| !q.is_ancilla()) {
            by_target.entry(ps.location).or_insert_with(|| bfs_distances(topology, ps.location));
        }
        DistanceField { topology, by_target }
    }

    fn dist(&self, target: Location, from: Location) -> usize {
        match (self.by_target.get(&target), self.topology.id(from)) {
            (Some(d), Some(id)) => d[id as usize],
            _ => usize::MAX / 2,
        }
    }
}

/// SABRE-style reconciliation. Scores each candidate MOVE by how much it reduces
/// Σ dist(q_current, q_target) across all misplaced qubits, with per-qubit decay
/// to prevent one qubit monopolising all moves.
fn reconcile_sabre(
    from: &QubitMap,
    to: &QubitMap,
    arch: &ScirArchitecture,
) -> CompilerResult<ScirGateImplementation> {
    let registry = default_registry();
    let map_effect_fn = registry.map_effect_fn();

    let mut current = ScirStep {
        time: 0,
        map: Arc::new(from.clone()),
        implemented_gates: HashSet::default(),
        in_progress: HashMap::default(),
    };
    let mut steps = vec![current.clone()];
    let mut transitions_taken: Vec<String> = vec![];
    let mut cost = 0.0;

    let targets: HashMap<Qubit, Location> = to.iter()
        .filter(|(q, _)| !q.is_ancilla())
        .map(|(q, ps)| (*q, ps.location))
        .collect();
    let dist_field = DistanceField::for_targets(arch, to);

    // Per-qubit decay: recently-moved qubits get penalised so others get a turn.
    let mut decay: HashMap<Qubit, f64> = HashMap::default();

    loop {
        let misplaced: Vec<Qubit> = targets.iter()
            .filter(|(q, &tgt)| current.map.get(q).map(|ps| ps.location) != Some(tgt))
            .map(|(q, _)| *q)
            .collect();

        if misplaced.is_empty() { break; }

        let n_misplaced = misplaced.len() as f64;
        let candidates = scir_transitions(&current, arch);

        // Score each MOVE: ΔH / n_misplaced + decay[q]
        // ΔH = change in total distance caused by moving q to dest.
        // Additive decay (not multiplicative): a heavily-moved qubit pays a fixed penalty
        // rather than having its delta amplified. With multiplicative decay, an improving
        // move (negative delta) gets MORE negative as decay grows, so it permanently wins
        // — causing oscillation. Additive decay lets other qubits' improving moves overtake
        // a penalised qubit, which changes the configuration and breaks the deadlock.
        let mut best: Option<(ScirTransition, f64)> = None;
        for t in &candidates {
            if let Some(ig) = &t.gate {
                let q = ig.gate.qubits[0];
                if !targets.contains_key(&q) { continue; }
                let q_loc = current.map[&q].location;
                let dest   = current.map[&ig.gate.qubits[1]].location;
                let tgt    = targets[&q];

                let delta_h = (dist_field.dist(tgt, dest) as f64
                    - dist_field.dist(tgt, q_loc) as f64)
                    / n_misplaced;
                let score = delta_h + decay.get(&q).copied().unwrap_or(0.0);

                if best.as_ref().map_or(true, |&(_, s)| score < s) {
                    best = Some((ScirTransition { gate: Some(ig.clone()), duration: t.duration }, score));
                }
            }
        }

        match best {
            Some((t, _)) => {
                let ig = t.gate.as_ref().unwrap();
                let moved_q = ig.gate.qubits[0];
                // Increment decay for the moved qubit; halve all others.
                for (q, d) in decay.iter_mut() {
                    if *q == moved_q { *d += 1.0; } else { *d *= 0.5; }
                }
                decay.entry(moved_q).or_insert(1.0);
                transitions_taken.push(t.repr());
                cost += 2.0;
                current = t.apply(&current);
                current.apply_completions(&map_effect_fn);
                steps.push(current.clone());
                while !current.in_progress.is_empty() {
                    let id_t = ScirTransition { gate: None, duration: 0 };
                    transitions_taken.push(id_t.repr());
                    cost += 1.0;
                    current = id_t.apply(&current);
                    current.apply_completions(&map_effect_fn);
                    steps.push(current.clone());
                }
            }
            None => {
                // No moves at all (e.g. all misplaced qubits have no adjacent ancilla).
                let id_t = ScirTransition { gate: None, duration: 0 };
                transitions_taken.push(id_t.repr());
                cost += 1.0;
                current = id_t.apply(&current);
                current.apply_completions(&map_effect_fn);
                steps.push(current.clone());
            }
        }
    }

    compress_reconcile_result(CompilerResult { steps, transitions: transitions_taken, cost, thread_id: None, elapsed_time: None })
}

/// Like `reconcile_by_reversal` but first compresses each qubit's move sequence by cancelling
/// loops — positions that were visited and then returned to. Only the net displacement of
/// each qubit is reversed, skipping intermediate oscillations.
fn reconcile_by_reversal_compressed(
    chunk_result: &CompilerResult<ScirGateImplementation>,
) -> CompilerResult<ScirGateImplementation> {
    let registry = default_registry();
    let map_effect_fn = registry.map_effect_fn();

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

    // For each qubit, compress its move sequence by cancelling loops.
    // pos_stack[i] = qubit position after i canonical moves.
    // index_stack[i] = index into forward_moves of the move that brought us to pos_stack[i+1].
    // Invariant: all positions in pos_stack are distinct.
    let mut canonical_indices: HashSet<usize> = HashSet::default();
    let mut moves_by_qubit: HashMap<Qubit, Vec<usize>> = HashMap::default();
    for (i, (q, _, _)) in forward_moves.iter().enumerate() {
        moves_by_qubit.entry(*q).or_default().push(i);
    }

    for (_q, indices) in &moves_by_qubit {
        let mut pos_stack: Vec<Location> = Vec::new();
        let mut index_stack: Vec<usize> = Vec::new();

        if let Some(&first) = indices.first() {
            pos_stack.push(forward_moves[first].1); // initial from_loc
        }

        for &idx in indices {
            let to = forward_moves[idx].2;
            if let Some(loop_pos) = pos_stack.iter().position(|&p| p == to) {
                // Revisiting a prior position — cancel everything back to it.
                let cancelled: Vec<usize> = index_stack.drain(loop_pos..).collect();
                pos_stack.truncate(loop_pos + 1);
                for ci in cancelled {
                    canonical_indices.remove(&ci);
                }
                // The current move is also cancelled (it returns us to loop_pos, not a new place).
            } else {
                pos_stack.push(to);
                index_stack.push(idx);
                canonical_indices.insert(idx);
            }
        }
    }

    // Compressed forward moves in original order, for clean reversal.
    let compressed: Vec<(Qubit, Location, Location)> = forward_moves.iter()
        .enumerate()
        .filter(|(i, _)| canonical_indices.contains(i))
        .map(|(_, &m)| m)
        .collect();

    let mut current = ScirStep {
        time: 0,
        map: chunk_result.steps.last().unwrap().map.clone(),
        implemented_gates: HashSet::default(),
        in_progress: HashMap::default(),
    };
    let mut steps = vec![current.clone()];
    let mut transitions_taken: Vec<String> = vec![];
    let mut cost = 0.0;

    for (alg_q, from_loc, to_loc) in compressed.into_iter().rev() {
        if current.map.get(&alg_q).map(|ps| ps.location) != Some(to_loc) {
            continue;
        }
        let anc_q = match current.map.iter()
            .find(|(_, ps)| ps.location == from_loc)
            .map(|(q, _)| *q)
        {
            Some(q) if q.is_ancilla() => q,
            _ => continue,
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
        cost += 2.0;
        current = t.apply(&current);
        current.apply_completions(&map_effect_fn);
        steps.push(current.clone());
        while !current.in_progress.is_empty() {
            let id_t = ScirTransition { gate: None, duration: 0 };
            transitions_taken.push(id_t.repr());
            cost += 1.0;
            current = id_t.apply(&current);
            current.apply_completions(&map_effect_fn);
            steps.push(current.clone());
        }
    }

    CompilerResult { steps, transitions: transitions_taken, cost, thread_id: None, elapsed_time: None }
}

/// Like `reconcile_by_reversal`, but replays *every* recorded move forward — in
/// original order, not reversed — using freshly synthesized Move gates with random
/// ids, exactly like that function's own synthesized reversal moves. It only ever
/// reads position deltas between consecutive steps (`.windows(2)` over
/// `chunk_result.steps`) and never touches `chunk_result`'s own `implemented_gates`, so
/// it's safe to call on a history whose gates have been (or will be) migrated
/// elsewhere for independent re-solving: reusing that history's *own* realizations
/// directly would count each such gate as implemented twice.
///
/// Deliberately *not* loop-compressed (contrast `reconcile_by_reversal_compressed`):
/// compression only promises to restore each algorithm qubit's own net position, not
/// which specific ancilla ends up at each location along the way — chained swaps that
/// share an intermediate ancilla mean skipping "cancelled" hops can land a *different*
/// (but functionally valid) ancilla permutation than the original. That's fine when
/// the result only needs to reconcile against a target that doesn't care about ancilla
/// identity, but here the far end must match this piece's own already-solved kept
/// portion exactly, ancilla for ancilla — so every recorded hop is replayed.
///
/// Used by `scir_solve_parallel_merge_with_map` to replay a chunk's own captured,
/// trimmed-off head (see `take_head_gates`) back onto a seam, without resurrecting the
/// gate implementations that were extracted out of it for the boundary-merge circuit
/// to re-solve fresh.
fn replay_forward(
    chunk_result: &CompilerResult<ScirGateImplementation>,
) -> CompilerResult<ScirGateImplementation> {
    let registry = default_registry();
    let map_effect_fn = registry.map_effect_fn();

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
        map: chunk_result.steps.first().unwrap().map.clone(),
        implemented_gates: HashSet::default(),
        in_progress: HashMap::default(),
    };
    let mut steps = vec![current.clone()];
    let mut transitions_taken: Vec<String> = vec![];
    let mut cost = 0.0;

    // Mirror image of `reconcile_by_reversal`'s loop: `alg_q` starts at `from_loc`
    // (this history's original source) and needs to *arrive* at `to_loc`, so the swap
    // partner is whichever ancilla currently sits at `to_loc`, not `from_loc`.
    for (alg_q, from_loc, to_loc) in forward_moves.into_iter() {
        if current.map.get(&alg_q).map(|ps| ps.location) != Some(from_loc) {
            continue; // already moved on by an earlier step
        }
        let anc_q = match current.map.iter()
            .find(|(_, ps)| ps.location == to_loc)
            .map(|(q, _)| *q)
        {
            Some(q) if q.is_ancilla() => q,
            _ => continue, // to_loc occupied by an alg qubit; skip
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
        cost += 2.0;
        current = t.apply(&current);
        current.apply_completions(&map_effect_fn);
        steps.push(current.clone());
        while !current.in_progress.is_empty() {
            let id_t = ScirTransition { gate: None, duration: 0 };
            transitions_taken.push(id_t.repr());
            cost += 1.0;
            current = id_t.apply(&current);
            current.apply_completions(&map_effect_fn);
            steps.push(current.clone());
        }
    }

    CompilerResult { steps, transitions: transitions_taken, cost, thread_id: None, elapsed_time: None }
}

/// Bridges `piece`'s actual (possibly tail-trimmed) end back to `m0` by mechanically
/// reversing its own recorded moves (`reconcile_by_reversal` — deliberately the
/// uncompressed variant; see `replay_forward` for why) — no search, and (since a plain
/// full reversal always lands exactly back where it started, ancilla for ancilla) no
/// leftover ancilla state to reconcile or rename either.
///
/// If `piece` was itself head-trimmed, `head_bridge` is its own captured, removed
/// prefix (see `take_head_gates`) — the piece's *real* start was `m0`, the kept
/// portion's own moves only reverse back to wherever the head-trim cut it off.
/// Prepending that prefix before reversing extends the reversal to cover the piece's
/// entire original history, so it still lands at true `m0` rather than stopping short.
fn bridge_to_m0(
    piece: &CompilerResult<ScirGateImplementation>,
    head_bridge: Option<&[ScirStep]>,
) -> CompilerResult<ScirGateImplementation> {
    match head_bridge {
        Some(bridge_steps) => {
            let steps: Vec<ScirStep> = bridge_steps.iter().chain(piece.steps.iter()).cloned().collect();
            let full = CompilerResult {
                steps,
                transitions: Vec::new(),
                cost: 0.0,
                thread_id: None,
                elapsed_time: None,
            };
            reconcile_by_reversal(&full)
        }
        None => reconcile_by_reversal(piece),
    }
}

/// Replays a piece's own captured head bridge (`take_head_gates`) forward: "m0 -> this
/// piece's current start", using freshly synthesized moves (`replay_forward_compressed`)
/// rather than the bridge's original steps' own gate realizations, which have been
/// migrated elsewhere for independent re-solving.
fn replay_head_bridge(bridge_steps: &[ScirStep]) -> CompilerResult<ScirGateImplementation> {
    let full = CompilerResult {
        steps: bridge_steps.to_vec(),
        transitions: Vec::new(),
        cost: 0.0,
        thread_id: None,
        elapsed_time: None,
    };
    replay_forward(&full)
}

/// Post-process any reconciliation result by cancelling loops in each qubit's trajectory.
/// If a qubit visited position P, wandered elsewhere, then returned to P, all intermediate
/// hops are stripped — only the net displacement moves remain. This removes oscillation
/// overhead introduced by search-based reconciliation.
fn compress_reconcile_result(
    result: CompilerResult<ScirGateImplementation>,
) -> CompilerResult<ScirGateImplementation> {
    let registry = default_registry();
    let map_effect_fn = registry.map_effect_fn();

    let moves: Vec<(Qubit, Location, Location)> = result.steps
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

    // Loop cancellation: same algorithm as reconcile_by_reversal_compressed.
    let mut canonical_indices: HashSet<usize> = HashSet::default();
    let mut moves_by_qubit: HashMap<Qubit, Vec<usize>> = HashMap::default();
    for (i, (q, _, _)) in moves.iter().enumerate() {
        moves_by_qubit.entry(*q).or_default().push(i);
    }
    for (_q, indices) in &moves_by_qubit {
        let mut pos_stack: Vec<Location> = Vec::new();
        let mut index_stack: Vec<usize> = Vec::new();
        if let Some(&first) = indices.first() {
            pos_stack.push(moves[first].1);
        }
        for &idx in indices {
            let to = moves[idx].2;
            if let Some(loop_pos) = pos_stack.iter().position(|&p| p == to) {
                let cancelled: Vec<usize> = index_stack.drain(loop_pos..).collect();
                pos_stack.truncate(loop_pos + 1);
                for ci in cancelled {
                    canonical_indices.remove(&ci);
                }
            } else {
                pos_stack.push(to);
                index_stack.push(idx);
                canonical_indices.insert(idx);
            }
        }
    }

    // Replay canonical moves in forward order from the initial state.
    let mut current = ScirStep {
        time: 0,
        map: result.steps[0].map.clone(),
        implemented_gates: HashSet::default(),
        in_progress: HashMap::default(),
    };
    let mut steps = vec![current.clone()];
    let mut transitions_taken: Vec<String> = vec![];
    let mut cost = 0.0;

    for (alg_q, _, to_loc) in moves.iter()
        .enumerate()
        .filter(|(i, _)| canonical_indices.contains(i))
        .map(|(_, m)| m)
    {
        let anc_q = match current.map.iter()
            .find(|(_, ps)| ps.location == *to_loc)
            .map(|(q, _)| *q)
        {
            Some(q) if q.is_ancilla() => q,
            _ => continue,
        };
        let ig = ImplementedGate {
            gate: Gate {
                operation: Operation::Move,
                qubits: vec![*alg_q, anc_q],
                id: rand::thread_rng().gen(),
            },
            implementation: ScirGateImplementation { ancillae: vec![] },
        };
        let t = ScirTransition { gate: Some(ig), duration: 2 };
        transitions_taken.push(t.repr());
        cost += 2.0;
        current = t.apply(&current);
        current.apply_completions(&map_effect_fn);
        steps.push(current.clone());
        while !current.in_progress.is_empty() {
            let id_t = ScirTransition { gate: None, duration: 0 };
            transitions_taken.push(id_t.repr());
            cost += 1.0;
            current = id_t.apply(&current);
            current.apply_completions(&map_effect_fn);
            steps.push(current.clone());
        }
    }

    CompilerResult { steps, transitions: transitions_taken, cost, thread_id: None, elapsed_time: None }
}

/// order and reverse direction. Guaranteed correct and cycle-free since the forward moves
/// are what created M_end from M_0 in the first place.
fn reconcile_by_reversal(
    chunk_result: &CompilerResult<ScirGateImplementation>,
) -> CompilerResult<ScirGateImplementation> {
    reversal_from_moves(
        forward_moves_of(&chunk_result.steps),
        chunk_result.steps.last().unwrap().map.clone(),
    )
}

/// Extracts (alg_qubit, from_loc, to_loc) for each consecutive-step pair where an
/// algorithm qubit moved. This is the entire input a reversal bridge needs from a
/// piece's history, and it's tiny compared to the history itself — which lets the
/// streaming assembly drop a piece's full step list before its outgoing bridge is
/// built (see `scir_solve_parallel_merge_streaming`).
fn forward_moves_of(steps: &[ScirStep]) -> Vec<(Qubit, Location, Location)> {
    steps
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
        .collect()
}

/// The mechanical reversal itself: replays `forward_moves` backwards starting from
/// `end_map`, landing exactly back at wherever those moves originally started.
fn reversal_from_moves(
    forward_moves: Vec<(Qubit, Location, Location)>,
    end_map: Arc<QubitMap>,
) -> CompilerResult<ScirGateImplementation> {
    let registry = default_registry();
    let map_effect_fn = registry.map_effect_fn();

    let mut current = ScirStep {
        time: 0,
        map: end_map,
        implemented_gates: HashSet::default(),
        in_progress: HashMap::default(),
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

/// Public accessor for the same unseeded random algorithm-qubit placement the
/// `scir_solve_*` entry points use internally, for callers (like the CLI's
/// streaming mode) that need to build the map themselves.
pub fn scir_random_alg_map(circ: &Circuit, arch: &ScirArchitecture) -> QubitMap {
    random_alg_map(circ, arch)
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

/// Generate an initial algorithm-qubit map from a fixed seed (reproducible).
pub fn scir_random_map(circ: &Circuit, arch: &ScirArchitecture, seed: u64) -> QubitMap {
    use rand::SeedableRng;
    use rand::seq::SliceRandom;
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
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
    reconcile: ReconcileStrategy,
) -> CompilerResult<ScirGateImplementation> {
    let m0 = random_alg_map(circ, arch);
    scir_solve_chunked_with_map(circ, arch, n_chunks, reconcile, m0)
}

pub fn scir_solve_chunked_with_map(
    circ: &Circuit,
    arch: &ScirArchitecture,
    n_chunks: usize,
    reconcile: ReconcileStrategy,
    m0: QubitMap,
) -> CompilerResult<ScirGateImplementation> {
    let chunks = chunk_circuit(circ, n_chunks);

    let n = chunks.len();

    // Solve all chunks in parallel from M_0; reconcile all but the last back to M_0.
    let chunk_pairs: Vec<(CompilerResult<ScirGateImplementation>, Option<CompilerResult<ScirGateImplementation>>)> =
        chunks.par_iter().enumerate().map(|(i, chunk)| {
            let mut result = scir_solve_with_map(chunk, arch, &m0);
            drain_in_progress(&mut result);
            let rec = if i < n - 1 {
                Some(do_reconcile(reconcile, &result, &m0, arch))
            } else {
                None
            };
            (result, rec)
        }).collect();

    // Flatten, renaming ancilla IDs at each chunk boundary so the stitched maps are
    // consistent: the first step of chunk i+1 uses the same ancilla IDs as the last
    // step of reconcile i.
    let mut sequence: Vec<CompilerResult<ScirGateImplementation>> = Vec::new();
    let mut rename: HashMap<Qubit, Qubit> = HashMap::default();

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
    let rev_maps: Vec<Arc<QubitMap>> = (0..pad)
        .map(|_| last_map.clone())
        .chain(result.steps.iter().rev().map(|s| s.map.clone()))
        .collect();

    // Reversed implemented_gates: empty for pad steps, then original steps reversed.
    let rev_implemented: Vec<HashSet<ImplementedGate<ScirGateImplementation>>> = (0..pad)
        .map(|_| HashSet::default())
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
    reconcile: ReconcileStrategy,
) -> CompilerResult<ScirGateImplementation> {
    let m0 = random_alg_map(circ, arch);
    scir_solve_chunked_alternating_with_map(circ, arch, n_chunks, reconcile, m0)
}

pub fn scir_solve_chunked_alternating_with_map(
    circ: &Circuit,
    arch: &ScirArchitecture,
    n_chunks: usize,
    reconcile: ReconcileStrategy,
    m0: QubitMap,
) -> CompilerResult<ScirGateImplementation> {
    let chunks = chunk_circuit(circ, n_chunks);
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
    let odd_start_maps: Vec<Option<Arc<QubitMap>>> = chunk_results.iter()
        .enumerate()
        .map(|(i, r)| (i % 2 == 1).then(|| r.as_ref().unwrap().steps[0].map.clone()))
        .collect();

    let mut sequence: Vec<CompilerResult<ScirGateImplementation>> = Vec::new();
    let mut rename: HashMap<Qubit, Qubit> = HashMap::default();

    for i in 0..n {
        let result = rename_result(chunk_results[i].take().unwrap(), &rename);
        if i + 1 == n {
            sequence.push(result);
        } else if i % 2 == 0 {
            let raw_odd_start = odd_start_maps[i + 1].as_ref().unwrap();
            let rec = match reconcile {
                ReconcileStrategy::Reversal | ReconcileStrategy::ReversalCompressed => {
                    let odd_result = chunk_results[i + 1].as_ref().unwrap();
                    let (phase1, phase2) = match reconcile {
                        ReconcileStrategy::ReversalCompressed => (
                            reconcile_by_reversal_compressed(&result),
                            reconcile_by_reversal_compressed(odd_result),
                        ),
                        _ => (
                            reconcile_by_reversal(&result),
                            reconcile_by_reversal(odd_result),
                        ),
                    };
                    let inner_rename = build_ancilla_rename(
                        &phase1.steps.last().unwrap().map,
                        &phase2.steps[0].map,
                    );
                    combine_results(vec![phase1, rename_result(phase2, &inner_rename)])
                }
                ReconcileStrategy::Maps => {
                    let end_map = &result.steps.last().unwrap().map;
                    reconcile_maps(end_map, raw_odd_start, arch)
                }
                ReconcileStrategy::Sabre => {
                    let end_map = &result.steps.last().unwrap().map;
                    reconcile_sabre(end_map, raw_odd_start, arch)
                }
            };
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

/// Removes and returns the gates of `result`'s last `n` steps, shortening it in
/// place to the steps before them. Mirrors FastLS's
/// `routing.split_off(split_idx)` in `refine_route_edges`.
fn take_tail_gates(result: &mut CompilerResult<ScirGateImplementation>, n: usize) -> Vec<Gate> {
    let split_idx = result.steps.len().saturating_sub(n);
    let removed_steps = result.steps.split_off(split_idx);
    // `transitions[i]` describes steps[i] -> steps[i+1], so removing the last
    // `n` steps also invalidates the last `n` transitions (the ones leading
    // into and between the removed steps). Leaving them in place — the
    // original bug here — desyncs every transition index after this point
    // from the step it's actually supposed to describe.
    let kept_transitions = result.transitions.len().saturating_sub(n);
    result.transitions.truncate(kept_transitions);
    removed_steps
        .into_iter()
        .flat_map(|s| s.implemented_gates.into_iter().map(|ig| ig.gate))
        .collect()
}

/// Removes and returns the gates of `result`'s first `n` steps, shortening it
/// in place to the steps after them. Mirrors FastLS's `routing.drain(..adjusted_layers)`.
/// Removes and returns the gates of `result`'s first `n` steps, shortening it in
/// place to the steps after them, and also returns the removed prefix's own steps
/// (`None` if nothing was removed) — the piece was solved fresh from `m0`, so this
/// prefix *is* "m0 -> the piece's new start", ready for `bridge_to_m0`/
/// `replay_head_bridge` to turn into a seam bridge without a search.
fn take_head_gates(
    result: &mut CompilerResult<ScirGateImplementation>,
    n: usize,
) -> (Vec<Gate>, Option<Vec<ScirStep>>) {
    let n_steps = n.min(result.steps.len());
    if n_steps == 0 {
        return (Vec::new(), None);
    }
    let removed_steps: Vec<ScirStep> = result.steps.drain(..n_steps).collect();
    // See `take_tail_gates`: the first `n_steps` transitions describe exactly
    // the removed prefix and must be dropped along with it.
    let n_transitions = n_steps.min(result.transitions.len());
    result.transitions.drain(..n_transitions);
    let gates = removed_steps.iter()
        .flat_map(|s| s.implemented_gates.iter().map(|ig| ig.gate.clone()))
        .collect();
    // `bridge_to_m0`/`replay_head_bridge` derive moves from position deltas between
    // *consecutive* steps, so the bridge needs to reach all the way to this piece's
    // new first step, not stop one transition short of it — hence the extra clone.
    let mut steps = removed_steps;
    if let Some(first_kept) = result.steps.first() {
        steps.push(first_kept.clone());
    }
    (gates, Some(steps))
}

/// Solves `circ` by splitting it into `n_chunks` pieces (see `chunk_circuit`)
/// and routing each independently, in parallel, from the same fixed map `m0` —
/// then, if `merge_layers > 0`, re-solving the seam between each pair of
/// adjacent chunks as one combined mini-circuit so gates near a chunk
/// boundary can route together instead of being hard-partitioned by it —
/// and finally reconciling every seam with Move gates so the result is a
/// single map-consistent timeline.
///
/// This ports FastLS's `parallel_merge_routing` / `refine_route_edges`
/// (`fastls/src/mapping.rs`, `fastls/src/routing/simulated_annealing.rs`) for
/// the parallel-chunk-then-refine structure, plus reconciliation on top of
/// it (FastLS needs none: its routing phase runs over an already-fixed
/// mapping, with no Move-like transition, so parallel chunks sharing one map
/// can never drift apart). SCIR's search can choose Move mid-chunk, so a
/// chunk's own routing can relocate qubits away from `m0` before the next
/// chunk — which also starts fresh from `m0` — begins.
///
/// The pieces being stitched here are not just the `n_chunks` chunks,
/// though: once a chunk has had its head and/or tail steps pulled out for
/// boundary merging, the remaining "middle" no longer starts at `m0` either —
/// it starts wherever its own (now discarded) head evolved the map to. So
/// reconciliation here bridges each piece's actual ending map to the next
/// piece's actual starting map, not to a fixed target the way
/// `scir_solve_chunked*`'s reconciliation does (there, every piece really is
/// a whole chunk, and every chunk really does start at `m0`) — the two
/// specialize to the same thing when there's no boundary merging to disturb
/// that. Ancilla identity is renamed across each seam the same way
/// `scir_solve_chunked*` does (`build_ancilla_rename_from_native` /
/// `rename_result`): reconciliation only chases algorithm-qubit targets, so
/// whichever ancilla a Move happens to leave at a given location generally
/// won't match the next (freshly solved, canonically-numbered) piece's own
/// name for that location.
pub fn scir_solve_parallel_merge(
    circ: &Circuit,
    arch: &ScirArchitecture,
    n_chunks: usize,
    merge_layers: usize,
) -> CompilerResult<ScirGateImplementation> {
    let m0 = random_alg_map(circ, arch);
    scir_solve_parallel_merge_with_map(circ, arch, n_chunks, merge_layers, m0)
}

pub fn scir_solve_parallel_merge_with_map(
    circ: &Circuit,
    arch: &ScirArchitecture,
    n_chunks: usize,
    merge_layers: usize,
    m0: QubitMap,
) -> CompilerResult<ScirGateImplementation> {
    let chunks = chunk_circuit(circ, n_chunks);

    let mut results: Vec<CompilerResult<ScirGateImplementation>> = chunks
        .par_iter()
        .map(|chunk| {
            let mut result = scir_solve_with_map(chunk, arch, &m0);
            drain_in_progress(&mut result);
            result
        })
        .collect();

    let (mut pieces, mut piece_head_bridge): (
        Vec<CompilerResult<ScirGateImplementation>>,
        Vec<Option<Vec<ScirStep>>>,
    ) = if merge_layers == 0 || results.len() <= 1 {
        let n = results.len();
        (results, vec![None; n])
    } else {
        // One boundary circuit per seam between adjacent chunks, built from the
        // tail gates of the chunk before it and the head gates of the chunk
        // after it. `adjusted` is computed once per chunk (from its length
        // *before* either extraction) and reused for both, exactly like FastLS's
        // `adjusted_layers`: that's what keeps tail+head from ever trying to
        // remove more steps than the chunk has.
        let mut boundary_gates: Vec<Vec<Gate>> = vec![Vec::new(); results.len() - 1];
        let mut head_bridges: Vec<Option<Vec<ScirStep>>> = vec![None; results.len()];
        for i in 0..results.len() {
            let adjusted = merge_layers.min(results[i].steps.len() / 2);
            if i + 1 < results.len() {
                boundary_gates[i].extend(take_tail_gates(&mut results[i], adjusted));
            }
            if i > 0 {
                let (gates, bridge) = take_head_gates(&mut results[i], adjusted);
                boundary_gates[i - 1].extend(gates);
                head_bridges[i] = bridge;
            }
            // A gate that started in the kept portion but was due to *complete*
            // during the now-removed tail leaves a dangling `in_progress` entry:
            // nothing left in this piece will ever drain it, since the steps
            // that would have (via `apply_completions`) are gone. Left alone,
            // that qubit reads as permanently "still moving" to anything that
            // later inspects this piece's last step — including a bridging
            // reconciliation's own `scir_transitions` call, which then refuses
            // to move it. Re-draining after trimming settles it the same way
            // the untrimmed per-chunk solve already was above.
            if !results[i].steps.is_empty() {
                drain_in_progress(&mut results[i]);
            }
        }

        let boundary_circuits: Vec<Circuit> = boundary_gates
            .into_iter()
            .map(|gates| {
                let mut c = circuit_from_gates(&gates);
                c.qubits = circ.qubits.clone();
                c
            })
            .collect();

        let merged: Vec<CompilerResult<ScirGateImplementation>> = boundary_circuits
            .par_iter()
            .map(|bc| {
                let mut r = scir_solve_with_map(bc, arch, &m0);
                drain_in_progress(&mut r);
                r
            })
            .collect();

        // Interleave: results[0], merged[0], results[1], merged[1], ..., results[last],
        // carrying each results[i]'s head bridge (see `take_head_gates`) along with it —
        // merged pieces are fresh, untrimmed solves and never have one.
        let mut sequence = Vec::with_capacity(results.len() + merged.len());
        let mut bridges = Vec::with_capacity(results.len() + merged.len());
        let mut results_iter = results.into_iter().zip(head_bridges);
        let mut merged_iter = merged.into_iter();
        if let Some((first, first_bridge)) = results_iter.next() {
            sequence.push(first);
            bridges.push(first_bridge);
        }
        for m in merged_iter.by_ref() {
            sequence.push(m);
            bridges.push(None);
            if let Some((r, b)) = results_iter.next() {
                sequence.push(r);
                bridges.push(b);
            }
        }
        debug_assert!(results_iter.next().is_none());
        (sequence, bridges)
    };

    // A chunk fully consumed by its two neighbouring boundaries (when
    // `merge_layers` is at least half the chunk's own length on both sides)
    // leaves a legitimately empty "middle" here: its gates already migrated
    // into the boundary circuits above — themselves fresh, untrimmed solves — so
    // the placeholder, and whatever head bridge it carried, can just be dropped
    // rather than reconciled around: its two surviving neighbours are still each
    // a plain "starts at m0" piece with nothing lost.
    let (kept_pieces, kept_bridges): (Vec<_>, Vec<_>) = pieces.into_iter().zip(piece_head_bridge)
        .filter(|(p, _)| !p.steps.is_empty())
        .unzip();
    pieces = kept_pieces;
    piece_head_bridge = kept_bridges;

    if pieces.len() <= 1 {
        return combine_results(pieces);
    }

    // Bridge every seam mechanically, computed in parallel: reverse the piece before
    // it back to `m0` (`bridge_to_m0` — every piece started at `m0`, so a plain
    // reversal always lands exactly back there, with no search and no leftover
    // ancilla state to reconcile or rename), then, if the piece after it was itself
    // head-trimmed, replay its own captured head bridge straight back on
    // (`replay_head_bridge` — "m0 -> that piece's start", using freshly synthesized
    // moves rather than resurrecting gate realizations that were migrated into a
    // boundary-merge circuit for independent re-solving). Each gap depends only on its
    // own two neighbouring pieces.
    let gap_recs: Vec<CompilerResult<ScirGateImplementation>> = (0..pieces.len() - 1)
        .into_par_iter()
        .map(|i| {
            let reversed = bridge_to_m0(&pieces[i], piece_head_bridge[i].as_deref());
            match &piece_head_bridge[i + 1] {
                Some(bridge_steps) => combine_results(vec![reversed, replay_head_bridge(bridge_steps)]),
                None => reversed,
            }
        })
        .collect();

    let mut sequence = Vec::with_capacity(pieces.len() * 2 - 1);
    let mut pieces_iter = pieces.into_iter();
    if let Some(first) = pieces_iter.next() {
        sequence.push(first);
    }
    for rec in gap_recs {
        sequence.push(rec);
        if let Some(p) = pieces_iter.next() {
            sequence.push(p);
        }
    }
    debug_assert!(pieces_iter.next().is_none());

    combine_results(sequence)
}

/// Counters for a streamed parallel-merge run (`scir_solve_parallel_merge_streaming`),
/// standing in for the fields a caller would otherwise read off the returned
/// `CompilerResult` — which streaming deliberately never materialises.
pub struct StreamSummary {
    pub steps: usize,
    pub transitions: usize,
    pub cost: f64,
    /// steps + non-"id" transitions, matching the CLI's `pre_compress_depth`.
    pub pre_compress_depth: usize,
}

/// Incrementally writes a `CompilerResult`-shaped JSON object, one stitched piece at
/// a time, replicating `combine_results` + `offset_result` semantics (time offsets,
/// the boundary "id" transition between consecutive results) without ever holding
/// more than one piece in memory. Steps are written as they arrive; the (small)
/// transitions list is buffered and written into the envelope at `finish`.
struct StreamedResultWriter<W: std::io::Write> {
    out: W,
    wrote_any_step: bool,
    wrote_any_result: bool,
    time_offset: usize,
    transitions: Vec<String>,
    steps_written: usize,
    cost: f64,
}

impl<W: std::io::Write> StreamedResultWriter<W> {
    fn new(mut out: W) -> std::io::Result<Self> {
        out.write_all(b"{\"steps\":[")?;
        Ok(StreamedResultWriter {
            out,
            wrote_any_step: false,
            wrote_any_result: false,
            time_offset: 0,
            transitions: Vec::new(),
            steps_written: 0,
            cost: 0.0,
        })
    }

    /// Appends one stitched result, mirroring what `combine_results` does when it
    /// concatenates: a boundary "id" transition ahead of every result after the
    /// first, every step time (and in-progress finish time) shifted by the running
    /// offset, and the offset advanced past this result's last step.
    fn append(&mut self, result: CompilerResult<ScirGateImplementation>) -> std::io::Result<()> {
        if result.steps.is_empty() {
            return Ok(());
        }
        if self.wrote_any_result {
            self.transitions.push("id".to_string());
        }
        let last_time = result.steps.last().map(|s| s.time).unwrap_or(0);
        for step in result.steps {
            let shifted = ScirStep {
                time: step.time + self.time_offset,
                map: step.map,
                implemented_gates: step.implemented_gates,
                in_progress: step.in_progress.into_iter()
                    .map(|(ig, finish)| (ig, finish + self.time_offset))
                    .collect(),
            };
            if self.wrote_any_step {
                self.out.write_all(b",")?;
            }
            serde_json::to_writer(&mut self.out, &shifted)
                .map_err(std::io::Error::other)?;
            self.wrote_any_step = true;
            self.steps_written += 1;
        }
        self.transitions.extend(result.transitions);
        self.cost += result.cost;
        self.time_offset += last_time + 1;
        self.wrote_any_result = true;
        Ok(())
    }

    fn finish(mut self) -> std::io::Result<StreamSummary> {
        let non_id = self.transitions.iter().filter(|t| t.as_str() != "id").count();
        let summary = StreamSummary {
            steps: self.steps_written,
            transitions: self.transitions.len(),
            cost: self.cost,
            pre_compress_depth: self.steps_written + non_id,
        };
        self.out.write_all(b"],\"transitions\":")?;
        serde_json::to_writer(&mut self.out, &self.transitions)
            .map_err(std::io::Error::other)?;
        write!(
            self.out,
            ",\"cost\":{},\"thread_id\":null,\"elapsed_time\":null,\"pre_compress_depth\":{}}}",
            self.cost, summary.pre_compress_depth
        )?;
        self.out.flush()?;
        Ok(summary)
    }
}

/// What the emitter keeps of an already-written piece so its *outgoing* bridge can
/// still be built after the piece's full step history has been dropped: the net
/// move list (input to `reversal_from_moves`) and the ending map. Both are tiny
/// next to the history itself.
struct GapSource {
    moves: Vec<(Qubit, Location, Location)>,
    end_map: Arc<QubitMap>,
}

/// Memory-bounded variant of `scir_solve_parallel_merge_with_map` that writes the
/// result JSON incrementally instead of returning it.
///
/// Identical pipeline and identical output shape, different lifetimes: chunks are
/// solved in waves of (at most) rayon's thread count, each stitched piece is written
/// to `out` and dropped as soon as its seam with the next piece is resolved, and a
/// piece's outgoing bridge is rebuilt from its retained `GapSource` rather than its
/// full history. Peak memory is therefore proportional to one wave of chunk
/// histories, not the whole circuit — the full-result assembly that
/// `scir_solve_parallel_merge_with_map` (and everything downstream of it) performs
/// is exactly what this exists to avoid.
///
/// Two deliberate divergences from the in-RAM path, neither observable in the
/// output's validity: boundary seam circuits are solved sequentially as their two
/// chunks land (in-RAM solves them as one parallel batch), and trimming interleaves
/// with solving instead of running as one pass — each chunk's head/tail regions are
/// disjoint (`adjusted <= len/2`, captured pre-trim), so the order the two trims
/// happen in does not change what either removes.
pub fn scir_solve_parallel_merge_streaming<W: std::io::Write>(
    circ: &Circuit,
    arch: &ScirArchitecture,
    n_chunks: usize,
    merge_layers: usize,
    m0: QubitMap,
    out: W,
) -> std::io::Result<StreamSummary> {
    let chunks = chunk_circuit(circ, n_chunks);
    let n = chunks.len();
    let wave = rayon::current_num_threads().max(1);

    let mut writer = StreamedResultWriter::new(out)?;
    // The previously written piece's bridge source, plus the head bridge of the
    // piece about to be written (both needed to build the gap between them).
    let mut pending_gap: Option<GapSource> = None;

    // Solved-but-not-yet-consumed chunks, each with its pre-trim `adjusted`.
    let mut solved: std::collections::VecDeque<(CompilerResult<ScirGateImplementation>, usize)> =
        std::collections::VecDeque::new();
    let mut next_to_solve = 0usize;

    let mut solve_more = |solved: &mut std::collections::VecDeque<_>, next_to_solve: &mut usize| {
        if *next_to_solve >= n {
            return;
        }
        let end = (*next_to_solve + wave).min(n);
        let batch: Vec<(CompilerResult<ScirGateImplementation>, usize)> = chunks
            [*next_to_solve..end]
            .par_iter()
            .map(|chunk| {
                let mut result = scir_solve_with_map(chunk, arch, &m0);
                drain_in_progress(&mut result);
                let adjusted = merge_layers.min(result.steps.len() / 2);
                (result, adjusted)
            })
            .collect();
        solved.extend(batch);
        *next_to_solve = end;
    };

    // Writes `piece` (skipping empties, matching the in-RAM retain filter), emitting
    // the gap from the previously written piece first. `head_bridge` is this piece's
    // own captured trimmed-off head (None for boundary pieces and untrimmed chunks).
    let mut emit = |writer: &mut StreamedResultWriter<W>,
                    pending_gap: &mut Option<GapSource>,
                    piece: CompilerResult<ScirGateImplementation>,
                    head_bridge: Option<Vec<ScirStep>>|
     -> std::io::Result<()> {
        if piece.steps.is_empty() {
            return Ok(());
        }
        if let Some(prev) = pending_gap.take() {
            let reversed = reversal_from_moves(prev.moves, prev.end_map);
            let gap = match &head_bridge {
                Some(bridge_steps) => {
                    combine_results(vec![reversed, replay_head_bridge(bridge_steps)])
                }
                None => reversed,
            };
            writer.append(gap)?;
        }
        // Capture this piece's own outgoing-bridge source before the history is
        // consumed by the writer. The head-bridge prefix ends with a clone of the
        // piece's first step, so concatenating the two move lists is the same as
        // extracting over the chained history (the junction pair moves nothing).
        let mut moves = head_bridge.as_deref().map(forward_moves_of).unwrap_or_default();
        moves.extend(forward_moves_of(&piece.steps));
        *pending_gap = Some(GapSource {
            moves,
            end_map: piece.steps.last().unwrap().map.clone(),
        });
        writer.append(piece)
    };

    if merge_layers == 0 || n <= 1 {
        for _ in 0..n {
            if solved.is_empty() {
                solve_more(&mut solved, &mut next_to_solve);
            }
            let (piece, _) = solved.pop_front().unwrap();
            emit(&mut writer, &mut pending_gap, piece, None)?;
        }
        return writer.finish();
    }

    // The head bridge captured while trimming chunk i+1 at seam i belongs to the
    // *middle* piece of chunk i+1, which is only emitted at seam i+1 — held here
    // in between.
    let mut pending_head_bridge: Option<Vec<ScirStep>> = None;

    for i in 0..n {
        // Seam i needs chunks i and i+1 solved.
        while solved.len() < 2 && next_to_solve < n {
            solve_more(&mut solved, &mut next_to_solve);
        }

        if i + 1 < n {
            let (mut middle, adjusted_i) = solved.pop_front().unwrap();
            let mut boundary_gates = take_tail_gates(&mut middle, adjusted_i);
            let (next_chunk, adjusted_next) = solved.front_mut().unwrap();
            let (head_gates, head_bridge_next) = take_head_gates(next_chunk, *adjusted_next);
            boundary_gates.extend(head_gates);
            if !middle.steps.is_empty() {
                drain_in_progress(&mut middle);
            }

            let mut bc = circuit_from_gates(&boundary_gates);
            bc.qubits = circ.qubits.clone();
            let mut boundary = scir_solve_with_map(&bc, arch, &m0);
            drain_in_progress(&mut boundary);

            // The head bridge captured here belongs to chunk i+1 (the next middle
            // piece); stash it alongside the queued chunk by re-tagging the queue
            // entry is unnecessary — it is only ever needed for the emission right
            // after this boundary, and the boundary itself never has one.
            let middle_head_bridge = std::mem::replace(&mut pending_head_bridge, head_bridge_next);
            emit(&mut writer, &mut pending_gap, middle, middle_head_bridge)?;
            emit(&mut writer, &mut pending_gap, boundary, None)?;
        } else {
            let (mut middle, _) = solved.pop_front().unwrap();
            if !middle.steps.is_empty() {
                drain_in_progress(&mut middle);
            }
            let middle_head_bridge = pending_head_bridge.take();
            emit(&mut writer, &mut pending_gap, middle, middle_head_bridge)?;
        }
    }

    writer.finish()
}

#[cfg(test)]
mod l_route_tests {
    use super::*;

    #[test]
    fn straight_line_when_clear() {
        let occ = LocationSet::default();
        let path = l_route(&occ, 5, Location::new(0), Location::new(4)).expect("clear row");
        assert_eq!(path, vec![Location::new(0), Location::new(1), Location::new(2), Location::new(3), Location::new(4)]);
    }

    #[test]
    fn none_when_row_blocked_and_no_l_available() {
        // 1-row grid: no L-shaped detour is possible, so a block on the only
        // row must return None (BFS then also finds nothing).
        let mut occ = LocationSet::default();
        occ.insert(Location::new(2));
        assert!(l_route(&occ, 5, Location::new(0), Location::new(4)).is_none());
    }

    #[test]
    fn l_shaped_detour_around_a_blocked_row() {
        // 3-wide grid (row0 = 0,1,2; row1 = 3,4,5). Blocking the middle of
        // row0 rules out the "upper L" (which routes along row0 first) but
        // leaves the "lower L" (down column 0, then across row1) clear.
        let width = 3;
        let mut occ = LocationSet::default();
        occ.insert(Location::new(1));
        let path = l_route(&occ, width, Location::new(0), Location::new(5)).expect("lower L should be clear");
        assert_eq!(path, vec![Location::new(0), Location::new(3), Location::new(4), Location::new(5)]);
        for loc in &path {
            assert!(!occ.contains(loc));
        }
    }

    #[test]
    fn none_when_neither_l_shape_is_clear() {
        let width = 3;
        let mut occ = LocationSet::default();
        occ.insert(Location::new(1)); // blocks the upper L's row0 segment
        occ.insert(Location::new(3)); // blocks the lower L's column segment
        assert!(l_route(&occ, width, Location::new(0), Location::new(5)).is_none());
    }

    #[test]
    fn matches_bfs_length_when_both_find_a_path() {
        use solver::topology::{shortest_path_masked, PathScratch, Topology};
        use petgraph::graph::Graph;

        let width = 6usize;
        let height = 6usize;
        let mut g = Graph::new();
        let mut ids = vec![];
        for i in 0..width * height {
            ids.push(g.add_node(Location::new(i)));
        }
        for y in 0..height {
            for x in 0..width {
                let v = ids[y * width + x];
                if x + 1 < width { g.add_edge(v, ids[y * width + x + 1], ()); }
                if y + 1 < height { g.add_edge(v, ids[(y + 1) * width + x], ()); }
            }
        }
        let topology = Topology::from_graph(&g);
        let mut scratch = PathScratch::new(topology.len());

        let mut occ = LocationSet::default();
        for &blocked in &[7usize, 13, 19] {
            occ.insert(Location::new(blocked));
        }

        let start = Location::new(0);
        let end = Location::new(width * height - 1);

        let mut bfs_path = Vec::new();
        let bfs_found = shortest_path_masked(&topology, &[start], &[end], &occ, &mut scratch, &mut bfs_path);

        match l_route(&occ, width, start, end) {
            Some(fast_path) => {
                assert!(bfs_found);
                assert_eq!(fast_path.len(), bfs_path.len(), "l_route must never find a longer path than BFS");
                for loc in &fast_path {
                    assert!(!occ.contains(loc));
                }
            }
            None => {
                // l_route only covers 4 shapes; BFS may still find a longer
                // detour. Nothing to assert beyond "no false positive", which
                // the Some branch above already covers.
            }
        }
    }

    #[test]
    fn double_l_route_finds_a_working_pair() {
        let occ = LocationSet::default();
        let starts = vec![Location::new(0), Location::new(5)];
        let ends = vec![Location::new(9), Location::new(4)];
        let path = double_l_route(&occ, 5, &starts, &ends).expect("some pair should connect on an empty grid");
        assert!(starts.contains(path.first().unwrap()));
        assert!(ends.contains(path.last().unwrap()));
    }

    #[test]
    fn double_l_route_none_when_every_pair_is_blocked() {
        // Single row: the sy==ey branch never falls back to an L shape, so
        // blocking the only cell between every start and every end leaves no
        // candidate pair with a route.
        let mut occ = LocationSet::default();
        occ.insert(Location::new(2));
        let starts = vec![Location::new(0), Location::new(1)];
        let ends = vec![Location::new(3), Location::new(4)];
        assert!(double_l_route(&occ, 5, &starts, &ends).is_none());
    }
}
