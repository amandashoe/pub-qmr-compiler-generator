use crate::config::CONFIG;
use crate::structures::*;
use crate::utils::*;
use itertools::Itertools;
use petgraph::graph::NodeIndex;
use petgraph::Graph;
use rand::seq::IndexedRandom;
use rayon::prelude::*;
use signal_hook::consts::{SIGINT, SIGTERM};
use signal_hook::flag;
use rustc_hash::FxHashSet as HashSet;
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use std::time::Instant;
use rustc_hash::FxHashMap as HashMap;
use std::fmt::Debug;

fn random_map<T: Architecture>(c: &Circuit, arch: &T) -> QubitMap {
    let mut map = HashMap::default();
    let mut rng = &mut rand::rng();
    let locations = arch.locations();
    let v = locations.choose_multiple(&mut rng, c.qubits.len());
    for (q, l) in c.qubits.iter().zip(v) {
        map.insert(*q, PatchState::default_alg(*l));
    }
    return map;
}

/// The architecture graph the isomorphism search embeds into.
///
/// Built once per search: `arch.graph()` reconstructs the whole graph on every
/// call, and this used to be rebuilt for every circuit prefix.
fn isomorphism_search_graph<T: Architecture>(arch: &T) -> Graph<Location, ()> {
    let (graph, _) = arch.graph();
    if arch.locations().len() < graph.node_count() {
        reduced_graph(arch)
    } else {
        graph
    }
}

fn isomorphism_map<T: Architecture>(c: &Circuit, arch: &T) -> Option<QubitMap> {
    isomorphism_map_in(c, arch, &isomorphism_search_graph(arch))
}

fn isomorphism_map_in<T: Architecture>(
    c: &Circuit,
    arch: &T,
    graph: &Graph<Location, ()>,
) -> Option<QubitMap> {
    let interact_graph = build_interaction_graph(c);
    let graph = graph.clone();
    let alg_locs: HashSet<Location> = arch.locations().into_iter().collect();
    let isom = vf2::subgraph_isomorphisms(&interact_graph, &graph).first();
    isom.map(|v| {
        v.iter()
            .enumerate()
            .map(|(q, i)| {
                let loc = graph[NodeIndex::new(*i)];
                let patch_type = if alg_locs.contains(&loc) { PatchType::Algorithm } else { PatchType::Ancilla };
                (interact_graph[NodeIndex::new(q)], PatchState { location: loc, patch_type, top_bottom: Some(BoundaryType::X) })
            })
            .collect()
    })
}

fn _isomorphism_map_with_timeout<T: Architecture + Send + Sync + Clone + 'static>(
    c: &Circuit,
    arch: &T,
    timeout: Duration,
) -> Option<QubitMap> {
    let (tx, rx) = std::sync::mpsc::channel();
    let c_clone = c.clone();
    let arch_clone = arch.clone();
    thread::spawn(move || {
        let result = isomorphism_map(&c_clone, &arch_clone);
        let _ = tx.send(result);
    });

    match rx.recv_timeout(timeout) {
        Ok(res) => res,
        Err(_) => None,
    }
}

fn randomly_extend_partial_map<T: Architecture>(c: &Circuit, arch: &T, map: &QubitMap) -> QubitMap {
    let mut extended = map.clone();
    let mut rng = &mut rand::rng();
    let unmapped_qubits: Vec<_> = c.qubits.iter().filter(|q| !map.contains_key(q)).collect();
    let occupied: HashSet<Location> = map.values().map(|ps| ps.location).collect();
    let available_locations: Vec<_> = arch
        .locations()
        .into_iter()
        .filter(|l| !occupied.contains(l))
        .collect();
    let chosen_locations = available_locations.choose_multiple(&mut rng, c.qubits.len());
    for (q, l) in unmapped_qubits.iter().zip(chosen_locations) {
        extended.insert(**q, PatchState::default_alg(*l));
    }
    return extended;
}

/// Largest circuit prefix that still embeds into the architecture, mapped and
/// randomly extended to the full qubit set.
///
/// A prefix's interaction graph only gains edges as the prefix grows, so if a
/// prefix embeds then every shorter prefix does too. Feasibility is therefore
/// monotone and the largest feasible prefix can be found by binary search in
/// `O(log n)` subgraph-isomorphism calls instead of scanning every prefix.
fn incremental_isomorphism_map<T: Architecture>(c: &Circuit, arch: &T) -> Option<QubitMap> {
    // Matches the previous bounds: prefixes `1..c.gates.len()`, so a
    // single-gate circuit has nothing to search.
    if c.gates.len() < 2 {
        return None;
    }
    let graph = isomorphism_search_graph(arch);

    let feasible = |len: usize| isomorphism_map_in(&circuit_from_gates(&c.gates[..len]), arch, &graph);

    let mut best: Option<QubitMap> = None;
    let (mut low, mut high) = (1usize, c.gates.len() - 1);
    while low <= high {
        let mid = low + (high - low) / 2;
        match feasible(mid) {
            Some(map) => {
                best = Some(map);
                low = mid + 1;
            }
            None => {
                if mid == 1 {
                    return None;
                }
                high = mid - 1;
            }
        }
    }

    best.map(|m| randomly_extend_partial_map(c, arch, &m))
}

fn incremental_isomorphism_map_with_timeout<T: Architecture + Send + Sync + Clone + 'static>(
    c: &Circuit,
    arch: &T,
    timeout: Duration,
) -> Option<QubitMap> {
    let (tx, rx) = std::sync::mpsc::channel();
    let c_clone = c.clone();
    let arch_clone = arch.clone();
    thread::spawn(move || {
        let result = incremental_isomorphism_map(&c_clone, &arch_clone);
        let _ = tx.send(result);
    });

    match rx.recv_timeout(timeout) {
        Ok(res) => res,
        Err(_) => None,
    }
}

/// Samples one neighbouring map: either swap two qubits' locations, or move a
/// qubit onto a free location.
///
/// The move space is `|qubits| * (|qubits| - 1) + |qubits| * |free locations|`.
/// Materialising it as boxed closures — as this used to — allocated that many
/// heap closures on *every* simulated-annealing iteration. Sampling an index
/// out of the same space and applying only the chosen move is equivalent and
/// costs one map clone.
fn random_neighbor<T: Architecture>(map: &QubitMap, arch: &T) -> QubitMap {
    let qubits: Vec<Qubit> = map.keys().copied().collect();
    if qubits.len() < 2 {
        return map.clone();
    }

    let occupied: HashSet<Location> = map.values().map(|ps| ps.location).collect();
    let free: Vec<Location> = arch
        .locations()
        .into_iter()
        .filter(|l| !occupied.contains(l))
        .collect();

    let swap_moves = qubits.len() * (qubits.len() - 1);
    let move_moves = qubits.len() * free.len();
    let total = swap_moves + move_moves;
    if total == 0 {
        return map.clone();
    }

    let mut new_map = map.clone();
    let choice = rand::random_range(..total);
    if choice < swap_moves {
        // Index into the ordered pairs (q1, q2) with q1 != q2.
        let i = choice / (qubits.len() - 1);
        let mut j = choice % (qubits.len() - 1);
        if j >= i {
            j += 1;
        }
        let (q1, q2) = (qubits[i], qubits[j]);
        let loc1 = map[&q1].location;
        let loc2 = map[&q2].location;
        // Swap only the location field; patch type and boundary stay with the qubit.
        new_map.get_mut(&q1).unwrap().location = loc2;
        new_map.get_mut(&q2).unwrap().location = loc1;
    } else {
        let rest = choice - swap_moves;
        let q = qubits[rest / free.len()];
        let l = free[rest % free.len()];
        new_map.get_mut(&q).unwrap().location = l;
    }
    new_map
}

fn sim_anneal_mapping_search<T: Architecture>(
    start: QubitMap,
    arch: &T,
    initial_temp: f64,
    term_temp: f64,
    cool_rate: f64,
    heuristic: impl Fn(&QubitMap) -> f64,
) -> QubitMap {
    return simulated_anneal(
        start,
        initial_temp,
        term_temp,
        cool_rate,
        |m| random_neighbor(m, arch),
        heuristic,
    );
}

fn route<
    A: Architecture,
    R: Transition<G, A> + Debug,
    G: GateImplementation + Debug,
    I: IntoIterator<Item = G>,
    J: IntoIterator<Item = R>,
>(
    c: &Circuit,
    arch: &A,
    map: &QubitMap,
    transitions: &impl Fn(&Step<G>) -> J,
    implement_gate: &impl Fn(&Step<G>, &A, &Gate) -> I,
    step_cost: fn(&Step<G>, &A) -> f64,
    map_eval: &impl Fn(&Circuit, &QubitMap) -> f64,
    explore_routing_orders: bool,
    crit_table: &HashMap<usize, usize>,
    id: usize,
    duration_fn: &impl Fn(&Gate) -> usize,
    map_effect_fn: &impl Fn(&Gate, &G, &QubitMap) -> HashMap<Qubit, PatchState>,
) -> CompilerResult<G> {
    let mut steps = Vec::new();
    let mut trans_taken = Vec::new();
    // Extend algorithm-qubit map with ancilla entries for every unoccupied grid location.
    let alg_locs: HashSet<Location> = map.values().map(|ps| ps.location).collect();
    let (grid, _) = arch.graph();
    let mut initial_map = map.clone();
    for loc in grid.node_weights() {
        if !alg_locs.contains(loc) {
            initial_map.insert(Qubit::new_ancilla(*loc), PatchState::default_ancilla(*loc));
        }
    }
    let mut step_0 = Step {
        time: 0,
        map: Arc::new(initial_map),
        implemented_gates: HashSet::default(),
        in_progress: HashMap::default(),
    };
    step_0.apply_completions(map_effect_fn);
    let mut current_circ = c.clone();
    let mut cost = step_cost(&step_0, arch);
    let executable = &c.get_front_layer();
    let mut routing_search_cool_rate = CONFIG.routing_search_cool_rate;
    let routing_search_initial_temp = CONFIG.routing_search_initial_temp;
    let routing_search_term_temp = CONFIG.routing_search_term_temp;
    if id < 4 {
        routing_search_cool_rate = CONFIG.limited_search_cool_rates[id];
    }
    if explore_routing_orders {
        step_0.max_step_all_orders(
            executable,
            arch,
            &implement_gate,
            crit_table,
            routing_search_initial_temp,
            routing_search_term_temp,
            routing_search_cool_rate,
            duration_fn,
            map_effect_fn,
        );
    } else {
        step_0.max_step(executable, arch, &implement_gate, duration_fn, map_effect_fn);
    }
    current_circ.remove_gates(&(step_0.gates()));
    steps.push(step_0);
    // The greedy walk can fall into a basin: a set of map configurations where no
    // single transition makes any front-layer gate implementable, and escape requires
    // a multi-move excursion through worse-cost states that a one-step-lookahead
    // search will never take. Random tie-breaking alone does not get out — a trapped
    // search was observed taking 270k+ steps (~40s) at a fixed remaining-gate count
    // without implementing anything. When no gate has been implemented for
    // STALL_KICK_THRESHOLD consecutive steps, take a short burst of cost-blind random
    // transitions to jump elsewhere in the configuration space, doubling the burst
    // length (up to STALL_KICK_MAX_LEN) each time the stall repeats. Healthy searches
    // implement gates every few steps and never come near the threshold, so their
    // behaviour is completely unchanged.
    const STALL_KICK_THRESHOLD: usize = 500;
    const STALL_KICK_INITIAL_LEN: usize = 20;
    const STALL_KICK_MAX_LEN: usize = 320;
    let mut steps_since_progress = 0usize;
    let mut kick_len = STALL_KICK_INITIAL_LEN;
    while current_circ.gates.len() > 0 {
        if steps_since_progress >= STALL_KICK_THRESHOLD {
            let mut progressed = false;
            for _ in 0..kick_len {
                let last = steps.last().unwrap();
                let mut options: Vec<R> = transitions(last).into_iter().collect();
                if options.is_empty() {
                    break;
                }
                let trans = options.swap_remove(rand::random_range(..options.len()));
                let mut next_step = trans.apply(last);
                next_step.apply_completions(map_effect_fn);
                // Still grab anything that happens to become implementable mid-kick;
                // the cheap first-found variant is enough here.
                let executable = current_circ.get_front_layer();
                next_step.max_step(&executable, arch, &implement_gate, duration_fn, map_effect_fn);
                current_circ.remove_gates(&next_step.gates());
                progressed = !next_step.implemented_gates.is_empty();
                cost += step_cost(&next_step, arch);
                cost += trans.cost(arch);
                trans_taken.push(trans.repr());
                steps.push(next_step);
                if progressed {
                    break;
                }
            }
            steps_since_progress = 0;
            kick_len = if progressed {
                STALL_KICK_INITIAL_LEN
            } else {
                (kick_len * 2).min(STALL_KICK_MAX_LEN)
            };
            continue;
        }
        let last = steps.last().unwrap();
        let best = find_best_next_step(
            &current_circ,
            arch,
            &transitions,
            &implement_gate,
            last,
            step_cost,
            &map_eval,
            explore_routing_orders,
            &crit_table,
            id,
            duration_fn,
            map_effect_fn,
        );
        match best {
            Some((s, trans, _b)) => {
                if s.implemented_gates.is_empty() {
                    steps_since_progress += 1;
                } else {
                    steps_since_progress = 0;
                    kick_len = STALL_KICK_INITIAL_LEN;
                }
                current_circ.remove_gates(&s.gates());
                cost += step_cost(&s, arch);
                steps.push(s);
                trans_taken.push(trans.repr());
                cost += trans.cost(arch);
            }
            None => {
                panic!("No valid next step found");
            }
        }
    }
    return CompilerResult {
        steps,
        transitions: trans_taken,
        cost,
        thread_id: Some(id.to_string()),
        elapsed_time: None,
    };
}

fn find_best_next_step<
    A: Architecture,
    R: Transition<G, A> + Debug,
    G: GateImplementation,
    I: IntoIterator<Item = G>,
    J: IntoIterator<Item = R>,
>(
    c: &Circuit,
    arch: &A,
    transitions: &impl Fn(&Step<G>) -> J,
    implement_gate: impl Fn(&Step<G>, &A, &Gate) -> I,
    last_step: &Step<G>,
    step_cost: fn(&Step<G>, &A) -> f64,
    map_eval: impl Fn(&Circuit, &QubitMap) -> f64,
    explore_routing_orders: bool,
    crit_table: &HashMap<usize, usize>,
    id: usize,
    duration_fn: &impl Fn(&Gate) -> usize,
    map_effect_fn: &impl Fn(&Gate, &G, &QubitMap) -> HashMap<Qubit, PatchState>,
) -> Option<(Step<G>, R, f64)> {
    let mut best_options = Vec::new();
    let mut best_cost = std::f64::MAX;
    // `layers().next()` clones the whole remaining gate list to build a
    // partition we then throw away; `get_front_layer()` computes the same first
    // layer without that clone.
    // NOTE: `next_layer` reproduces the pre-existing behaviour of taking the
    // *first* layer again rather than the second one. See the report.
    let executable = c.get_front_layer();
    let next_layer = c.get_front_layer();
    let mut routing_search_cool_rate = CONFIG.routing_search_cool_rate;
    let routing_search_initial_temp = CONFIG.routing_search_initial_temp;
    let routing_search_term_temp = CONFIG.routing_search_term_temp;
    if id < 4 {
        routing_search_cool_rate = CONFIG.limited_search_cool_rates[id];
    }
    for trans in transitions(last_step) {
        // time is set by trans.apply — each transition encodes its own duration
        let mut next_step = trans.apply(last_step);
        next_step.apply_completions(map_effect_fn);

        if explore_routing_orders {
            next_step.max_step_all_orders(
                &executable,
                arch,
                &implement_gate,
                crit_table,
                routing_search_initial_temp,
                routing_search_term_temp,
                routing_search_cool_rate,
                duration_fn,
                map_effect_fn,
            );
        } else {
            next_step.max_step(&executable, arch, &implement_gate, duration_fn, map_effect_fn);
        }
        let s_cost = step_cost(&next_step, arch);
        let t_cost = trans.cost(arch);
        let front_layer_cost =
            map_eval(&circuit_from_gates(&executable), &next_step.map) / (executable.len() as f64);
        let next_layer_cost =
            map_eval(&circuit_from_gates(&next_layer), &next_step.map) / (next_layer.len() as f64);
        let m_cost = front_layer_cost + CONFIG.extended_set_weight * next_layer_cost;
        let total_criticality: usize = next_step
            .gates()
            .into_iter()
            .map(|x| crit_table[&x.id])
            .sum();
        let weighted_vals = std::iter::zip(
            vec![CONFIG.alpha, CONFIG.beta, CONFIG.gamma, CONFIG.delta],
            vec![s_cost, t_cost, m_cost, -(total_criticality as f64)],
        );
        let cost = drop_zeros_and_normalize(weighted_vals);
        // println!(
        //     "executable : {:?}, transition : {:?} , cost : {:?}",
        //     executable, trans, cost
        // );
        if cost <= best_cost {
            if cost < best_cost {
                best_options.clear();
                best_cost = cost;
            }
            best_options.push((next_step, trans, cost));
        }
    }

    if best_options.is_empty() {
        None
    } else {
        let index = rand::random_range(..best_options.len());
        Some(best_options.remove(index))
    }
}

pub fn solve<
    A: Architecture + Send + Sync + Clone + 'static,
    R: Transition<G, A> + Debug,
    G: GateImplementation + Debug,
    I: IntoIterator<Item = G>,
    J: IntoIterator<Item = R>,
>(
    c: &Circuit,
    arch: &A,
    transitions: &impl Fn(&Step<G>) -> J,
    implement_gate: &impl Fn(&Step<G>, &A, &Gate) -> I,
    step_cost: fn(&Step<G>, &A) -> f64,
    mapping_heuristic: Option<fn(&A, &Circuit, &QubitMap) -> f64>,
    explore_routing_orders: bool,
    duration_fn: &impl Fn(&Gate) -> usize,
    map_effect_fn: &impl Fn(&Gate, &G, &QubitMap) -> HashMap<Qubit, PatchState>,
) -> CompilerResult<G> {
    let crit_table = &build_criticality_table(c);
    match mapping_heuristic {
        Some(heuristic) => {
            let map_h = |m: &QubitMap| heuristic(arch, c, m);
            let route_h = |c: &Circuit, m: &QubitMap| heuristic(arch, c, m);
            let isom_map = incremental_isomorphism_map_with_timeout(
                c,
                arch,
                Duration::from_secs(CONFIG.isom_search_timeout),
            );

            let isom_cost = isom_map.clone().map(|x| map_h(&x));

            let sa_map = match isom_cost {
                Some(c2) if c2 == 0.0 => None,
                _ => Some(c.with_layer_cache(|| {
                    sim_anneal_mapping_search(
                        isom_map.clone().unwrap_or_else(|| random_map(c, arch)),
                        arch,
                        CONFIG.mapping_search_initial_temp,
                        CONFIG.mapping_search_term_temp,
                        CONFIG.mapping_search_cool_rate,
                        &map_h,
                    )
                })),
            };
            let sa_cost = sa_map.clone().map(|x| map_h(&x));
            let map = match (isom_cost, sa_cost) {
                (Some(i_c), None) => isom_map.unwrap(),
                (Some(i_c), Some(s_c)) if i_c < s_c => isom_map.unwrap(),
                _ => sa_map.unwrap(),
            };
            // println!("locations {:?}, map : {:?}", arch.locations(), map);
            return route(
                c,
                arch,
                &map,
                transitions,
                &implement_gate,
                step_cost,
                &route_h,
                explore_routing_orders,
                crit_table,
                0,
                duration_fn,
                map_effect_fn,
            );
        }
        None => {
            let map = random_map(c, arch);
            return route(
                c,
                arch,
                &map,
                transitions,
                &implement_gate,
                step_cost,
                &|_c, _m| 0.0,
                explore_routing_orders,
                crit_table,
                0,
                duration_fn,
                map_effect_fn,
            );
        }
    }
}

pub fn sabre_solve<
    A: Architecture + Send + Sync + Clone + 'static,
    R: Transition<G, A> + Debug,
    G: GateImplementation + Debug,
    I: IntoIterator<Item = G>,
>(
    c: &Circuit,
    arch: &A,
    transitions: &impl Fn(&Step<G>) -> Vec<R>,
    implement_gate: &impl Fn(&Step<G>, &A, &Gate) -> I,
    step_cost: fn(&Step<G>, &A) -> f64,
    mapping_heuristic: Option<fn(&A, &Circuit, &QubitMap) -> f64>,
    explore_routing_orders: bool,
    duration_fn: &impl Fn(&Gate) -> usize,
    map_effect_fn: &impl Fn(&Gate, &G, &QubitMap) -> HashMap<Qubit, PatchState>,
) -> CompilerResult<G> {
    match serde_json::to_writer(std::fs::File::create("config_full.json").unwrap(), &*CONFIG) {
        Ok(_) => (),
        Err(e) => panic!("Error writing config file {}", e),
    }
    let crit_table = &build_criticality_table(c);
    let mut map = match mapping_heuristic {
        Some(heuristic) => {
            let map_h = |m: &QubitMap| heuristic(arch, c, m);
            let isom_map: Option<QubitMap> =
                incremental_isomorphism_map_with_timeout(
                    c,
                    arch,
                    Duration::from_secs(CONFIG.isom_search_timeout),
                );

            let isom_cost = isom_map.clone().map(|x| map_h(&x));
            let sa_map = match isom_cost {
                Some(c2) if c2 == 0.0 => None,
                _ => Some(c.with_layer_cache(|| {
                    sim_anneal_mapping_search(
                        isom_map.clone().unwrap_or_else(|| random_map(c, arch)),
                        arch,
                        CONFIG.mapping_search_initial_temp,
                        CONFIG.mapping_search_term_temp,
                        CONFIG.mapping_search_cool_rate,
                        &map_h,
                    )
                })),
            };
            let sa_cost = sa_map.clone().map(|x| map_h(&x));
            match (isom_cost, sa_cost) {
                (Some(i_c), Some(s_c)) if i_c < s_c => isom_map.unwrap(),
                _ => sa_map.unwrap(),
            }
        }
        None => random_map(c, arch),
    };
    let route_h: Box<dyn Fn(&Circuit, &QubitMap) -> f64> =
        if let Some(ref heuristic) = mapping_heuristic {
            Box::new(|c: &Circuit, m: &QubitMap| heuristic(arch, c, m))
        } else {
            Box::new(|_c: &Circuit, _m: &QubitMap| 0.0)
        };

    for _ in 0..CONFIG.sabre_iterations {
        for circ in [c, &c.reversed()] {
            let res = route(
                circ,
                arch,
                &map,
                transitions,
                &implement_gate,
                step_cost,
                &route_h,
                explore_routing_orders,
                crit_table,
                0,
                duration_fn,
                map_effect_fn,
            );
            map = (*res.steps.last().unwrap().map).clone();
        }
    }
    return route(
        c,
        arch,
        &map,
        transitions,
        &implement_gate,
        step_cost,
        &route_h,
        explore_routing_orders,
        crit_table,
        0,
        duration_fn,
        map_effect_fn,
    );
}

pub fn solve_with_cached_heuristic<
    A: Architecture + Send + Sync + Clone + 'static,
    R: Transition<G, A> + Debug,
    G: GateImplementation + Debug,
    I: IntoIterator<Item = G>,
>(
    c: &Circuit,
    arch: &A,
    transitions: &impl Fn(&Step<G>) -> Vec<R>,
    implement_gate: impl Fn(&Step<G>, &A, &Gate) -> I,
    step_cost: fn(&Step<G>, &A) -> f64,
    mapping_heuristic: Option<fn(&A, &Circuit, &QubitMap) -> f64>,
    delta_on_move: impl Fn(&QubitMap, Move) -> f64,
    explore_routing_orders: bool,
    duration_fn: &impl Fn(&Gate) -> usize,
    map_effect_fn: &impl Fn(&Gate, &G, &QubitMap) -> HashMap<Qubit, PatchState>,
) -> CompilerResult<G> {
    let crit_table = &build_criticality_table(c);
    let mut map = match mapping_heuristic {
        Some(heuristic) => {
            let map_h = |m: &QubitMap| heuristic(arch, c, m);
            let isom_map: Option<QubitMap> =
                incremental_isomorphism_map_with_timeout(
                    c,
                    arch,
                    Duration::from_secs(CONFIG.isom_search_timeout),
                );

            let isom_cost = isom_map.clone().map(|x| map_h(&x));
            let sa_map = match isom_cost {
                Some(c) if c == 0.0 => None,
                _ => Some(fast_mapping_simulated_anneal(
                    &isom_map.clone().unwrap_or_else(|| random_map(c, arch)),
                    arch,
                    CONFIG.mapping_search_initial_temp,
                    CONFIG.mapping_search_term_temp,
                    CONFIG.mapping_search_cool_rate,
                    map_h,
                    delta_on_move,
                )),
            };

            let sa_cost = sa_map.clone().map(|x| map_h(&x));
            match (isom_cost, sa_cost) {
                (Some(i_c), Some(s_c)) if i_c < s_c => isom_map.unwrap(),
                _ => sa_map.unwrap(),
            }
        }
        None => random_map(c, arch),
    };
    let route_h: Box<dyn Fn(&Circuit, &QubitMap) -> f64> =
        if let Some(ref heuristic) = mapping_heuristic {
            Box::new(|c: &Circuit, m: &QubitMap| heuristic(arch, c, m))
        } else {
            Box::new(|_c: &Circuit, _m: &QubitMap| 0.0)
        };

    for _ in 0..CONFIG.sabre_iterations {
        for circ in [c, &c.reversed()] {
            let res = route(
                circ,
                arch,
                &map,
                transitions,
                &implement_gate,
                step_cost,
                &route_h,
                explore_routing_orders,
                crit_table,
                0,
                duration_fn,
                map_effect_fn,
            );
            map = (*res.steps.last().unwrap().map).clone();
        }
    }
    return route(
        c,
        arch,
        &map,
        transitions,
        &implement_gate,
        step_cost,
        &route_h,
        explore_routing_orders,
        crit_table,
        0,
        duration_fn,
        map_effect_fn,
    );
}

pub fn solve_parallel<
    A: Architecture + Send + Sync + Clone + 'static,
    R: Transition<G, A> + Debug,
    G: GateImplementation + Debug + Send,
    I: IntoIterator<Item = G>,
>(
    c: &Circuit,
    arch: &A,
    transitions: &(impl Fn(&Step<G>) -> Vec<R> + std::marker::Sync),
    implement_gate: impl Fn(&Step<G>, &A, &Gate) -> I + std::marker::Sync + std::marker::Send,
    step_cost: fn(&Step<G>, &A) -> f64,
    mapping_heuristic: Option<fn(&A, &Circuit, &QubitMap) -> f64>,
    explore_routing_orders: bool,
    duration_fn: &(impl Fn(&Gate) -> usize + Sync + Send),
    map_effect_fn: &(impl Fn(&Gate, &G, &QubitMap) -> HashMap<Qubit, PatchState> + Sync + Send),
) -> CompilerResult<G> {
    (0..CONFIG.parallel_searches)
        .into_par_iter()
        .map(|_| {
            solve(
                c,
                arch,
                transitions,
                &implement_gate,
                step_cost,
                mapping_heuristic,
                explore_routing_orders,
                duration_fn,
                map_effect_fn,
            )
        })
        .min_by(|a, b| {
            // if cost is f64, handle NaN/partial_cmp
            a.cost
                .partial_cmp(&b.cost)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .expect("num_trials should be > 0")
}

pub fn sabre_solve_parallel<
    A: Architecture + Send + Sync + Clone + 'static,
    R: Transition<G, A> + Debug,
    G: GateImplementation + Debug + Send,
    I: IntoIterator<Item = G>,
>(
    c: &Circuit,
    arch: &A,
    transitions: &(impl Fn(&Step<G>) -> Vec<R> + std::marker::Sync),
    implement_gate: impl Fn(&Step<G>, &A, &Gate) -> I + std::marker::Sync + std::marker::Send,
    step_cost: fn(&Step<G>, &A) -> f64,
    mapping_heuristic: Option<fn(&A, &Circuit, &QubitMap) -> f64>,
    explore_routing_orders: bool,
    duration_fn: &(impl Fn(&Gate) -> usize + Sync + Send),
    map_effect_fn: &(impl Fn(&Gate, &G, &QubitMap) -> HashMap<Qubit, PatchState> + Sync + Send),
) -> CompilerResult<G> {
    (0..CONFIG.parallel_searches)
        .into_par_iter()
        .map(|_| {
            sabre_solve(
                c,
                arch,
                transitions,
                &implement_gate,
                step_cost,
                mapping_heuristic,
                explore_routing_orders,
                duration_fn,
                map_effect_fn,
            )
        })
        .min_by(|a, b| {
            // if cost is f64, handle NaN/partial_cmp
            a.cost
                .partial_cmp(&b.cost)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .expect("num_trials should be > 0")
}

pub fn solve_joint_optimize<
    A: Architecture + Send + Sync + Clone + 'static,
    R: Transition<G, A> + Debug,
    G: GateImplementation + Debug,
    I: IntoIterator<Item = G>,
    J: IntoIterator<Item = R>,
>(
    c: &Circuit,
    arch: &A,
    transitions: &impl Fn(&Step<G>) -> J,
    implement_gate: impl Fn(&Step<G>, &A, &Gate) -> I,
    step_cost: fn(&Step<G>, &A) -> f64,
    mapping_heuristic: Option<fn(&A, &Circuit, &QubitMap) -> f64>,
    explore_routing_orders: bool,
    id: usize,
    duration_fn: &impl Fn(&Gate) -> usize,
    map_effect_fn: &impl Fn(&Gate, &G, &QubitMap) -> HashMap<Qubit, PatchState>,
) -> CompilerResult<G> {
    let start = Instant::now();
    // register SIGINT/SIGTERM handler
    let terminate = Arc::new(AtomicBool::new(false));
    flag::register(SIGINT, Arc::clone(&terminate)).expect("Failed to register SIGINT handler");
    flag::register(SIGTERM, Arc::clone(&terminate)).expect("Failed to register SIGTERM handler");

    let isom_map: Option<QubitMap> = incremental_isomorphism_map_with_timeout(
        c,
        arch,
        Duration::from_secs(CONFIG.isom_search_timeout),
    );
    let start_map = isom_map.unwrap_or_else(|| random_map(c, arch));
    let crit_table = &build_criticality_table(c);
    let route_h: Box<dyn Fn(&Circuit, &QubitMap) -> f64> =
        if let Some(ref heuristic) = mapping_heuristic {
            Box::new(move |c, m| heuristic(arch, c, m))
        } else {
            Box::new(|_, _| 0.0)
        };

    // initial solution
    let mut best_res = route(
        c,
        arch,
        &start_map,
        transitions,
        &implement_gate,
        step_cost,
        &route_h,
        explore_routing_orders,
        crit_table,
        id,
        duration_fn,
        map_effect_fn,
    );
    let mut best_cost = best_res.cost;
    let mut current_map = start_map;
    let mut current_cost = best_cost;
    let mut temp = CONFIG.mapping_search_initial_temp;
    let current_time = Instant::now();
    let elapsed = Duration::as_secs(&(current_time - start));
    let to_write = CompilerResult {
        elapsed_time: Some(elapsed),
        ..best_res
    };
    {
        let stdout = std::io::stdout();
        let mut out = stdout.lock();
        let _ = serde_json::to_writer(&mut out, &to_write).map_err(IOError::OutputErr);
        let _ = out.write_all(b"\n");
    }

    // simulated annealing loop
    while temp > CONFIG.mapping_search_term_temp {
        // check for SIGINT/SIGTERM
        if terminate.load(Ordering::Relaxed) {
            eprintln!(
                "Termination signal received in thread {}— returning best solution so far (cost = {})",
                id,
                best_cost
            );
            break;
        }

        let next = random_neighbor(&current_map, arch);
        let next_res = route(
            c,
            arch,
            &next,
            transitions,
            &implement_gate,
            step_cost,
            &route_h,
            explore_routing_orders,
            crit_table,
            id,
            duration_fn,
            map_effect_fn,
        );
        let next_cost = next_res.cost;

        let delta_curr = next_cost - current_cost;
        let delta_best = next_cost - best_cost;
        let accept = rand::random::<f64>() < (-delta_curr / temp).exp();

        if delta_best < 0.0 {
            best_res = next_res;
            best_cost = next_cost;
            current_map = next;
            current_cost = next_cost;
            let current_time = Instant::now();
            let elapsed = Duration::as_secs(&(current_time - start));
            let to_write = CompilerResult {
                elapsed_time: Some(elapsed),
                ..best_res
            };
            {
                let stdout = std::io::stdout();
                let mut out = stdout.lock();
                let _ = serde_json::to_writer(&mut out, &to_write).map_err(IOError::OutputErr);
                let _ = out.write_all(b"\n");
            }
        } else if accept {
            current_map = next;
            current_cost = next_cost;
        }

        temp *= CONFIG.mapping_search_cool_rate;
    }

    to_write
}

pub fn solve_joint_optimize_parallel<
    A: Architecture + Send + Sync + Clone + 'static,
    R: Transition<G, A> + Debug,
    G: GateImplementation + Debug + Send,
    I: IntoIterator<Item = G>,
    J: IntoIterator<Item = R>,
>(
    c: &Circuit,
    arch: &A,
    transitions: &(impl Fn(&Step<G>) -> J + std::marker::Sync),
    implement_gate: impl Fn(&Step<G>, &A, &Gate) -> I + std::marker::Sync + std::marker::Send,
    step_cost: fn(&Step<G>, &A) -> f64,
    mapping_heuristic: Option<fn(&A, &Circuit, &QubitMap) -> f64>,
    explore_routing_orders: bool,
    duration_fn: &(impl Fn(&Gate) -> usize + Sync + Send),
    map_effect_fn: &(impl Fn(&Gate, &G, &QubitMap) -> HashMap<Qubit, PatchState> + Sync + Send),
) -> CompilerResult<G> {
    (0..CONFIG.parallel_searches)
        .into_par_iter()
        .enumerate()
        .map(|(id, _)| {
            solve_joint_optimize(
                c,
                arch,
                transitions,
                &implement_gate,
                step_cost,
                mapping_heuristic,
                explore_routing_orders,
                id,
                duration_fn,
                map_effect_fn,
            )
        })
        .min_by(|a, b| {
            // if cost is f64, handle NaN/partial_cmp
            a.cost
                .partial_cmp(&b.cost)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .expect("num_trials should be > 0")
}

/// Solves a circuit starting from a given initial algorithm-qubit map, skipping
/// the mapping heuristic search. Ancilla qubits are added automatically (as in `route`).
pub fn solve_from_map<
    A: Architecture + Send + Sync + Clone + 'static,
    R: Transition<G, A> + Debug,
    G: GateImplementation + Debug,
    I: IntoIterator<Item = G>,
    J: IntoIterator<Item = R>,
>(
    c: &Circuit,
    arch: &A,
    initial_map: &QubitMap,
    transitions: &impl Fn(&Step<G>) -> J,
    implement_gate: &impl Fn(&Step<G>, &A, &Gate) -> I,
    step_cost: fn(&Step<G>, &A) -> f64,
    explore_routing_orders: bool,
    duration_fn: &impl Fn(&Gate) -> usize,
    map_effect_fn: &impl Fn(&Gate, &G, &QubitMap) -> HashMap<Qubit, PatchState>,
) -> CompilerResult<G> {
    let crit_table = &build_criticality_table(c);
    route(
        c,
        arch,
        initial_map,
        transitions,
        implement_gate,
        step_cost,
        &|_c, _m| 0.0,
        explore_routing_orders,
        crit_table,
        0,
        duration_fn,
        map_effect_fn,
    )
}
