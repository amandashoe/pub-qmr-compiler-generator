//! Cached search topology for an [`Architecture`].
//!
//! The routing search used to call `Architecture::graph()` on every path query,
//! which rebuilt the whole `petgraph::Graph` plus a `Location -> NodeIndex` map
//! and then removed one node per blocked location. `Topology` is that same
//! adjacency information, built once and reused: dense `u32` ids, a CSR
//! neighbour array, and a direct `Location -> id` lookup table.
//!
//! Blocked locations are no longer removed from the graph. They are stamped in
//! scratch state owned by the caller ([`PathScratch`]), so a query costs
//! `O(|blocked| + |visited|)` instead of a graph rebuild.

use petgraph::graph::Graph;
use petgraph::visit::EdgeRef;

use crate::structures::Location;

/// Dense identifier for a location within a [`Topology`].
pub type NodeId = u32;

const NO_NODE: NodeId = NodeId::MAX;

/// Immutable adjacency structure for one architecture.
#[derive(Debug, Clone)]
pub struct Topology {
    /// `id -> Location`.
    locations: Vec<Location>,
    /// `Location::get_index() -> id`, or [`NO_NODE`] when the location is not
    /// part of the architecture. Sized to the largest location index + 1.
    index: Vec<NodeId>,
    /// CSR offsets into `adjacency`; `adj_start.len() == locations.len() + 1`.
    adj_start: Vec<u32>,
    /// Concatenated neighbour ids.
    adjacency: Vec<NodeId>,
}

impl Topology {
    /// Builds a topology from the architecture's `graph()` representation.
    ///
    /// Edges are treated as undirected: an edge in either direction makes the
    /// two endpoints neighbours, matching how the previous `petgraph`-based
    /// search traversed the (doubly-inserted) grid graph.
    pub fn from_graph(graph: &Graph<Location, ()>) -> Self {
        let locations: Vec<Location> = graph.node_weights().copied().collect();

        let max_index = locations
            .iter()
            .map(|loc| loc.get_index())
            .max()
            .map_or(0, |m| m + 1);
        let mut index = vec![NO_NODE; max_index];
        for (id, loc) in locations.iter().enumerate() {
            index[loc.get_index()] = id as NodeId;
        }

        // Collect undirected neighbour sets, then flatten into CSR form.
        let mut neighbours: Vec<Vec<NodeId>> = vec![Vec::new(); locations.len()];
        for edge in graph.edge_references() {
            let a = index[graph[edge.source()].get_index()];
            let b = index[graph[edge.target()].get_index()];
            if a == NO_NODE || b == NO_NODE || a == b {
                continue;
            }
            neighbours[a as usize].push(b);
            neighbours[b as usize].push(a);
        }

        let mut adj_start = Vec::with_capacity(locations.len() + 1);
        let mut adjacency = Vec::new();
        for list in neighbours.iter_mut() {
            list.sort_unstable();
            list.dedup();
            adj_start.push(adjacency.len() as u32);
            adjacency.extend_from_slice(list);
        }
        adj_start.push(adjacency.len() as u32);

        Topology {
            locations,
            index,
            adj_start,
            adjacency,
        }
    }

    /// Number of locations in the architecture.
    #[inline]
    pub fn len(&self) -> usize {
        self.locations.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.locations.is_empty()
    }

    /// Dense id for `loc`, or `None` if it is not part of the architecture.
    #[inline]
    pub fn id(&self, loc: Location) -> Option<NodeId> {
        match self.index.get(loc.get_index()) {
            Some(&id) if id != NO_NODE => Some(id),
            _ => None,
        }
    }

    /// Location for a dense id. Panics if `id` is out of range.
    #[inline]
    pub fn location(&self, id: NodeId) -> Location {
        self.locations[id as usize]
    }

    /// Neighbours of `id` as dense ids.
    #[inline]
    pub fn neighbors(&self, id: NodeId) -> &[NodeId] {
        let start = self.adj_start[id as usize] as usize;
        let end = self.adj_start[id as usize + 1] as usize;
        &self.adjacency[start..end]
    }

    /// True when `a` and `b` are adjacent.
    #[inline]
    pub fn adjacent(&self, a: NodeId, b: NodeId) -> bool {
        self.neighbors(a).contains(&b)
    }

    /// All locations, in dense-id order.
    #[inline]
    pub fn locations(&self) -> &[Location] {
        &self.locations
    }
}

/// Reusable scratch buffers for path queries.
///
/// Every per-node array is *generation stamped*: instead of clearing them
/// between queries we bump `generation` and treat a stamp as set only when it
/// equals the current generation. Clearing therefore costs `O(1)` except on the
/// rare `u32` wrap.
pub struct PathScratch {
    generation: u32,
    visited: Vec<u32>,
    blocked: Vec<u32>,
    goal: Vec<u32>,
    came_from: Vec<NodeId>,
    queue: Vec<NodeId>,
}

impl PathScratch {
    pub fn new(size: usize) -> Self {
        PathScratch {
            generation: 0,
            visited: vec![0; size],
            blocked: vec![0; size],
            goal: vec![0; size],
            came_from: vec![NO_NODE; size],
            queue: Vec::with_capacity(size),
        }
    }

    /// Resizes if the topology is larger than the buffers were built for, then
    /// starts a fresh generation.
    fn begin(&mut self, size: usize) {
        if self.visited.len() < size {
            self.visited.resize(size, 0);
            self.blocked.resize(size, 0);
            self.goal.resize(size, 0);
            self.came_from.resize(size, NO_NODE);
        }
        if self.generation == u32::MAX {
            self.visited.fill(0);
            self.blocked.fill(0);
            self.goal.fill(0);
            self.generation = 1;
        } else {
            self.generation += 1;
        }
        self.queue.clear();
    }

    #[inline]
    fn is_blocked(&self, id: NodeId) -> bool {
        self.blocked[id as usize] == self.generation
    }

    #[inline]
    fn is_goal(&self, id: NodeId) -> bool {
        self.goal[id as usize] == self.generation
    }

    #[inline]
    fn is_visited(&self, id: NodeId) -> bool {
        self.visited[id as usize] == self.generation
    }
}

impl Default for PathScratch {
    fn default() -> Self {
        PathScratch::new(0)
    }
}

/// Shortest path from any location in `starts` to any location in `ends`,
/// avoiding `blocked`, written into `out` as locations (endpoints included).
///
/// Returns `false` (leaving `out` empty) when no such path exists. Blocked
/// starts and ends are ignored, matching the previous behaviour where blocked
/// nodes were removed from the graph before the search.
///
/// This is a single multi-source, multi-target breadth-first search. The
/// previous implementation ran one Dijkstra per `(start, end)` pair and kept
/// the best, which repeated the same work up to `starts.len() * ends.len()`
/// times.
pub fn shortest_path_into(
    topology: &Topology,
    starts: &[Location],
    ends: &[Location],
    blocked: &[Location],
    scratch: &mut PathScratch,
    out: &mut Vec<Location>,
) -> bool {
    out.clear();
    scratch.begin(topology.len());

    for loc in blocked {
        if let Some(id) = topology.id(*loc) {
            scratch.blocked[id as usize] = scratch.generation;
        }
    }

    let mut any_goal = false;
    for loc in ends {
        if let Some(id) = topology.id(*loc) {
            if !scratch.is_blocked(id) {
                scratch.goal[id as usize] = scratch.generation;
                any_goal = true;
            }
        }
    }
    if !any_goal {
        return false;
    }

    // Seed every unblocked start. A start that is itself a goal wins outright.
    let mut found = NO_NODE;
    for loc in starts {
        let Some(id) = topology.id(*loc) else { continue };
        if scratch.is_blocked(id) || scratch.is_visited(id) {
            continue;
        }
        scratch.visited[id as usize] = scratch.generation;
        scratch.came_from[id as usize] = NO_NODE;
        if scratch.is_goal(id) {
            found = id;
            break;
        }
        scratch.queue.push(id);
    }

    if found == NO_NODE {
        let mut head = 0;
        'search: while head < scratch.queue.len() {
            let current = scratch.queue[head];
            head += 1;

            for &next in topology.neighbors(current) {
                if scratch.is_visited(next) || scratch.is_blocked(next) {
                    continue;
                }
                scratch.visited[next as usize] = scratch.generation;
                scratch.came_from[next as usize] = current;
                if scratch.is_goal(next) {
                    found = next;
                    break 'search;
                }
                scratch.queue.push(next);
            }
        }
    }

    if found == NO_NODE {
        return false;
    }

    // Walk predecessors back to the start, then reverse.
    let mut current = found;
    loop {
        out.push(topology.location(current));
        let previous = scratch.came_from[current as usize];
        if previous == NO_NODE {
            break;
        }
        current = previous;
    }
    out.reverse();
    true
}

/// Like [`shortest_path_into`], but `blocked` is a persistent bitmap checked
/// directly during traversal, instead of a location list stamped into scratch
/// before the search starts.
///
/// `shortest_path_into` costs `O(blocked.len())` per call no matter how much of
/// the grid the search actually visits, because it has to stamp every blocked
/// location into scratch first. That is fine when `blocked` is rebuilt fresh
/// each call, but a caller that already maintains a live occupancy bitmap
/// across many searches (e.g. routing every gate in a step against the same,
/// incrementally-updated set of occupied locations) should query it directly
/// instead of re-flattening it into a list every time.
pub fn shortest_path_masked(
    topology: &Topology,
    starts: &[Location],
    ends: &[Location],
    blocked: &LocationSet,
    scratch: &mut PathScratch,
    out: &mut Vec<Location>,
) -> bool {
    out.clear();
    scratch.begin(topology.len());

    let is_blocked = |id: NodeId| blocked.contains(&topology.location(id));

    let mut any_goal = false;
    for loc in ends {
        if let Some(id) = topology.id(*loc) {
            if !is_blocked(id) {
                scratch.goal[id as usize] = scratch.generation;
                any_goal = true;
            }
        }
    }
    if !any_goal {
        return false;
    }

    // Seed every unblocked start. A start that is itself a goal wins outright.
    let mut found = NO_NODE;
    for loc in starts {
        let Some(id) = topology.id(*loc) else { continue };
        if is_blocked(id) || scratch.is_visited(id) {
            continue;
        }
        scratch.visited[id as usize] = scratch.generation;
        scratch.came_from[id as usize] = NO_NODE;
        if scratch.is_goal(id) {
            found = id;
            break;
        }
        scratch.queue.push(id);
    }

    if found == NO_NODE {
        let mut head = 0;
        'search: while head < scratch.queue.len() {
            let current = scratch.queue[head];
            head += 1;

            for &next in topology.neighbors(current) {
                if scratch.is_visited(next) || is_blocked(next) {
                    continue;
                }
                scratch.visited[next as usize] = scratch.generation;
                scratch.came_from[next as usize] = current;
                if scratch.is_goal(next) {
                    found = next;
                    break 'search;
                }
                scratch.queue.push(next);
            }
        }
    }

    if found == NO_NODE {
        return false;
    }

    let mut current = found;
    loop {
        out.push(topology.location(current));
        let previous = scratch.came_from[current as usize];
        if previous == NO_NODE {
            break;
        }
        current = previous;
    }
    out.reverse();
    true
}

/// True when `path` is a valid simple path from a location in `starts` to one
/// in `ends` that avoids every location in `blocked`.
///
/// This replaces `all_paths(..).any(|p| p == path)`, which enumerated simple
/// paths by depth-first search — exponential in the worst case — to answer a
/// question that only depends on the candidate itself.
pub fn is_valid_path(
    topology: &Topology,
    starts: &[Location],
    ends: &[Location],
    blocked: &[Location],
    path: &[Location],
    scratch: &mut PathScratch,
) -> bool {
    if path.is_empty() {
        return false;
    }
    scratch.begin(topology.len());

    for loc in blocked {
        if let Some(id) = topology.id(*loc) {
            scratch.blocked[id as usize] = scratch.generation;
        }
    }

    if !starts.contains(&path[0]) || !ends.contains(&path[path.len() - 1]) {
        return false;
    }

    let mut previous: Option<NodeId> = None;
    for loc in path {
        let Some(id) = topology.id(*loc) else {
            return false;
        };
        if scratch.is_blocked(id) {
            return false;
        }
        // `visited` doubles as the "already on this path" marker, so a repeated
        // location makes the path non-simple.
        if scratch.is_visited(id) {
            return false;
        }
        scratch.visited[id as usize] = scratch.generation;

        if let Some(prev) = previous {
            if !topology.adjacent(prev, id) {
                return false;
            }
        }
        previous = Some(id);
    }

    true
}

/// A set of locations backed by a bitmap indexed by location.
///
/// The routing loop rebuilds "which locations are free ancillae" for every gate
/// realization and only ever asks for membership. A hash set made that one of
/// the hottest allocations in the profile; locations are small dense integers,
/// so a bitmap answers the same question without hashing.
#[derive(Debug, Clone, Default)]
pub struct LocationSet {
    bits: Vec<bool>,
}

impl LocationSet {
    pub fn with_capacity(locations: usize) -> Self {
        LocationSet {
            bits: vec![false; locations],
        }
    }

    #[inline]
    pub fn insert(&mut self, loc: Location) {
        let index = loc.get_index();
        if index >= self.bits.len() {
            self.bits.resize(index + 1, false);
        }
        self.bits[index] = true;
    }

    #[inline]
    pub fn contains(&self, loc: &Location) -> bool {
        self.bits.get(loc.get_index()).copied().unwrap_or(false)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        !self.bits.iter().any(|b| *b)
    }

    /// Resets every bit to unset, keeping the allocation for reuse.
    #[inline]
    pub fn clear(&mut self) {
        self.bits.fill(false);
    }

    /// Overwrites `self` with `other`'s contents, reusing `self`'s existing
    /// allocation when it's already large enough instead of the fresh
    /// allocation a plain `self.clone_from(other)` would do (derived `Clone`
    /// doesn't specialize `clone_from` to reuse capacity, so it just clones
    /// `other` and drops the old value).
    pub fn copy_from(&mut self, other: &LocationSet) {
        self.bits.resize(other.bits.len(), false);
        self.bits.copy_from_slice(&other.bits);
    }
}

impl FromIterator<Location> for LocationSet {
    fn from_iter<I: IntoIterator<Item = Location>>(iter: I) -> Self {
        let mut set = LocationSet::default();
        for loc in iter {
            set.insert(loc);
        }
        set
    }
}

#[cfg(test)]
mod location_set_tests {
    use super::*;

    #[test]
    fn membership_matches_insertions() {
        let set: LocationSet = [Location::new(0), Location::new(7)].into_iter().collect();
        assert!(set.contains(&Location::new(0)));
        assert!(set.contains(&Location::new(7)));
        assert!(!set.contains(&Location::new(3)));
        // Out of range reads are misses, not panics.
        assert!(!set.contains(&Location::new(1000)));
        assert!(!LocationSet::with_capacity(4).contains(&Location::new(2)));
        assert!(LocationSet::with_capacity(4).is_empty());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::path_graph;

    fn grid(width: usize, height: usize) -> Graph<Location, ()> {
        let mut g = Graph::new();
        let mut ids = Vec::new();
        for i in 0..width * height {
            ids.push(g.add_node(Location::new(i)));
        }
        for y in 0..height {
            for x in 0..width {
                let v = ids[y * width + x];
                if x + 1 < width {
                    g.add_edge(v, ids[y * width + x + 1], ());
                }
                if y + 1 < height {
                    g.add_edge(v, ids[(y + 1) * width + x], ());
                }
            }
        }
        g
    }

    #[test]
    fn builds_neighbours_from_grid() {
        let topology = Topology::from_graph(&grid(3, 3));
        assert_eq!(topology.len(), 9);
        let centre = topology.id(Location::new(4)).unwrap();
        assert_eq!(topology.neighbors(centre).len(), 4);
        let corner = topology.id(Location::new(0)).unwrap();
        assert_eq!(topology.neighbors(corner).len(), 2);
    }

    #[test]
    fn finds_shortest_path_and_respects_blocks() {
        let topology = Topology::from_graph(&grid(3, 3));
        let mut scratch = PathScratch::new(topology.len());
        let mut path = Vec::new();

        assert!(shortest_path_into(
            &topology,
            &[Location::new(0)],
            &[Location::new(2)],
            &[],
            &mut scratch,
            &mut path,
        ));
        assert_eq!(path.len(), 3);
        assert_eq!(path[0], Location::new(0));
        assert_eq!(path[2], Location::new(2));

        // Blocking the direct row forces a detour through the middle row.
        assert!(shortest_path_into(
            &topology,
            &[Location::new(0)],
            &[Location::new(2)],
            &[Location::new(1)],
            &mut scratch,
            &mut path,
        ));
        assert_eq!(path.len(), 5);
        assert!(!path.contains(&Location::new(1)));
    }

    #[test]
    fn start_that_is_also_a_goal_is_a_unit_path() {
        let topology = Topology::from_graph(&grid(3, 3));
        let mut scratch = PathScratch::new(topology.len());
        let mut path = Vec::new();
        assert!(shortest_path_into(
            &topology,
            &[Location::new(4)],
            &[Location::new(4)],
            &[],
            &mut scratch,
            &mut path,
        ));
        assert_eq!(path, vec![Location::new(4)]);
    }

    #[test]
    fn blocked_endpoints_yield_no_path() {
        let topology = Topology::from_graph(&grid(3, 3));
        let mut scratch = PathScratch::new(topology.len());
        let mut path = Vec::new();
        assert!(!shortest_path_into(
            &topology,
            &[Location::new(0)],
            &[Location::new(2)],
            &[Location::new(2)],
            &mut scratch,
            &mut path,
        ));
        assert!(path.is_empty());
        assert!(!shortest_path_into(
            &topology,
            &[Location::new(0)],
            &[Location::new(2)],
            &[Location::new(0)],
            &mut scratch,
            &mut path,
        ));
    }

    #[test]
    fn multi_source_picks_the_closest_pair() {
        let topology = Topology::from_graph(&grid(5, 1));
        let mut scratch = PathScratch::new(topology.len());
        let mut path = Vec::new();
        assert!(shortest_path_into(
            &topology,
            &[Location::new(0), Location::new(3)],
            &[Location::new(4)],
            &[],
            &mut scratch,
            &mut path,
        ));
        assert_eq!(path, vec![Location::new(3), Location::new(4)]);
    }

    #[test]
    fn validates_paths() {
        let topology = Topology::from_graph(&grid(3, 3));
        let mut scratch = PathScratch::new(topology.len());
        let starts = [Location::new(0)];
        let ends = [Location::new(2)];

        let good = [Location::new(0), Location::new(1), Location::new(2)];
        assert!(is_valid_path(&topology, &starts, &ends, &[], &good, &mut scratch));

        // Blocked interior.
        assert!(!is_valid_path(
            &topology,
            &starts,
            &ends,
            &[Location::new(1)],
            &good,
            &mut scratch
        ));

        // Non-adjacent hop.
        let jump = [Location::new(0), Location::new(2)];
        assert!(!is_valid_path(&topology, &starts, &ends, &[], &jump, &mut scratch));

        // Wrong endpoints.
        let wrong = [Location::new(1), Location::new(2)];
        assert!(!is_valid_path(&topology, &starts, &ends, &[], &wrong, &mut scratch));

        // Repeated location is not a simple path.
        let repeat = [
            Location::new(0),
            Location::new(1),
            Location::new(0),
            Location::new(1),
            Location::new(2),
        ];
        assert!(!is_valid_path(&topology, &starts, &ends, &[], &repeat, &mut scratch));
    }

    #[test]
    fn disconnected_components_have_no_path() {
        let topology = Topology::from_graph(&path_graph(3));
        let mut scratch = PathScratch::new(topology.len());
        let mut path = Vec::new();
        assert!(shortest_path_into(
            &topology,
            &[Location::new(0)],
            &[Location::new(2)],
            &[],
            &mut scratch,
            &mut path,
        ));
        // Removing the middle disconnects the two ends.
        assert!(!shortest_path_into(
            &topology,
            &[Location::new(0)],
            &[Location::new(2)],
            &[Location::new(1)],
            &mut scratch,
            &mut path,
        ));
    }

    #[test]
    fn masked_search_matches_stamped_search() {
        let topology = Topology::from_graph(&grid(3, 3));
        let mut scratch = PathScratch::new(topology.len());
        let (mut stamped, mut masked) = (Vec::new(), Vec::new());

        let blocked_set: LocationSet = [Location::new(1)].into_iter().collect();
        assert!(shortest_path_into(
            &topology,
            &[Location::new(0)],
            &[Location::new(2)],
            &[Location::new(1)],
            &mut scratch,
            &mut stamped,
        ));
        assert!(shortest_path_masked(
            &topology,
            &[Location::new(0)],
            &[Location::new(2)],
            &blocked_set,
            &mut scratch,
            &mut masked,
        ));
        assert_eq!(stamped, masked);
    }

    #[test]
    fn masked_search_respects_blocked_endpoints() {
        let topology = Topology::from_graph(&grid(3, 3));
        let mut scratch = PathScratch::new(topology.len());
        let mut path = Vec::new();

        let blocked_end: LocationSet = [Location::new(2)].into_iter().collect();
        assert!(!shortest_path_masked(
            &topology,
            &[Location::new(0)],
            &[Location::new(2)],
            &blocked_end,
            &mut scratch,
            &mut path,
        ));
        assert!(path.is_empty());

        let blocked_start: LocationSet = [Location::new(0)].into_iter().collect();
        assert!(!shortest_path_masked(
            &topology,
            &[Location::new(0)],
            &[Location::new(2)],
            &blocked_start,
            &mut scratch,
            &mut path,
        ));
    }

    #[test]
    fn masked_search_reuses_scratch_across_generations() {
        // Regression check for a scratch/generation bug: run several masked
        // searches with different blocked sets on the same scratch buffer and
        // confirm each call only sees its own blocked set, not a stale one.
        let topology = Topology::from_graph(&grid(3, 3));
        let mut scratch = PathScratch::new(topology.len());
        let mut path = Vec::new();

        let none: LocationSet = LocationSet::default();
        let block_middle: LocationSet = [Location::new(1)].into_iter().collect();

        assert!(shortest_path_masked(&topology, &[Location::new(0)], &[Location::new(2)], &none, &mut scratch, &mut path));
        assert_eq!(path.len(), 3);

        assert!(shortest_path_masked(&topology, &[Location::new(0)], &[Location::new(2)], &block_middle, &mut scratch, &mut path));
        assert_eq!(path.len(), 5);

        assert!(shortest_path_masked(&topology, &[Location::new(0)], &[Location::new(2)], &none, &mut scratch, &mut path));
        assert_eq!(path.len(), 3);
    }
}
