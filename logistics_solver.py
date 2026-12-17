from collections import deque
import heapq
import math

import search


# AI Sources Disclosure:
# I used Google Gemini (via Antigravity) while working on this assignment for:
# - Brainstorming safe pruning, mainly checking if ideas would work and fine tuning them, but few came from AI.
# - Designing and reasoning about the admissibility of the A* heuristic components (also here, few came from AI and few came from me)
# - Writing, refactoring, optimizing, and documenting parts of the Python code.
# - I asked to generate test cases that include in island cycles + multiple ferry rides to check admissibility and correctness.

class _LogisticsState:
    """Compact state wrapper bundling raw coordinates with a symmetry-canonical hash key.

    Encoding inside the tuples:
    - trucks[i] = (loc, None) if on road at loc, or (None, ferry_idx) if aboard a ferry.
    - ferries[i] = docked_port (location ID).
    - packages[i] = (loc, None) if on ground at loc, or (None, truck_idx) if loaded.
    """

    __slots__ = ("trucks", "ferries", "packages", "canon", "_hash")

    def __init__(self, trucks, ferries, packages, canon):
        """Store raw entity tuples along with their canonical tuple and precomputed hash."""
        self.trucks = trucks
        self.ferries = ferries
        self.packages = packages
        self.canon = canon
        self._hash = hash(canon)

    def __hash__(self):
        """Return precomputed hash of the symmetry-canonical representation."""
        return self._hash

    def __eq__(self, other):
        """Compare states via canonical key so symmetric states merge in closed/open sets."""
        return isinstance(other, _LogisticsState) and self.canon == other.canon

    def __repr__(self):
        """Format raw state tuples for debugging."""
        return repr((self.trucks, self.ferries, self.packages))


class LogisticsProblem(search.Problem):
    """A* formulation for Island Logistics with sound pruning and admissible cut/flow bounds."""

    @staticmethod
    def _connected_components(num_nodes, neighbors):
        """Label undirected connected components via DFS and return (labels, count)."""
        labels = [-1] * num_nodes
        num_components = 0
        # Outer loop picks each unvisited vertex; inner DFS marks its full component.
        for start_node in range(num_nodes):
            if labels[start_node] == -1:
                stack = [start_node]
                labels[start_node] = num_components
                while stack:
                    curr = stack.pop()
                    for nbr in neighbors[curr]:
                        if labels[nbr] == -1:
                            labels[nbr] = num_components
                            stack.append(nbr)
                num_components += 1
        return tuple(labels), num_components

    @staticmethod
    def _build_island_adjacency(islands, ferry_indices, ferry_island_sets, skip_ferries=()):
        """Build undirected adjacency among islands connected by non-skipped ferries."""
        adj = {island: set() for island in islands}
        # Every ferry connects its served islands as a clique unless explicitly skipped.
        for f_idx in ferry_indices:
            if f_idx in skip_ferries:
                continue
            island_set = ferry_island_sets[f_idx]
            for isl_a in island_set:
                for isl_b in island_set:
                    if isl_a != isl_b:
                        adj[isl_a].add(isl_b)
        return adj

    @staticmethod
    def _diameter_sweep(nodes, dist_fn):
        """Find two approximate graph-diameter endpoints and their distance maps."""
        dist_0 = dist_fn(nodes[0])
        root_a = max(nodes, key=lambda node: (dist_0.get(node, 0), node))
        dist_a = dist_fn(root_a)
        root_b = max(nodes, key=lambda node: (dist_a.get(node, 0), node))
        dist_b = dist_fn(root_b)
        return root_a, dist_a, root_b, dist_b

    @staticmethod
    def _assign_type_ids(signatures):
        """Map comparable entity signatures to compact canonical IDs 0..k-1."""
        type_map = {}
        type_ids = []
        for sig in signatures:
            type_id = type_map.get(sig)
            if type_id is None:
                type_id = len(type_map)
                type_map[sig] = type_id
            type_ids.append(type_id)
        return tuple(type_ids), len(type_map)

    @staticmethod
    def _floyd_warshall(num_locations, weighted_edges, is_float=False):
        """Compute all-pairs shortest paths on an undirected weighted graph."""
        zero = 0.0 if is_float else 0
        inf = float("inf")
        mat = [
            [zero if u == v else inf for v in range(num_locations)]
            for u in range(num_locations)
        ]
        for u, v, w in weighted_edges:
            if w < mat[u][v]:
                mat[u][v] = w
                mat[v][u] = w
        # Standard triple loop: try routing each pair (u, v) through intermediate node mid.
        for mid in range(num_locations):
            row_mid = mat[mid]
            for u in range(num_locations):
                d_um = mat[u][mid]
                if d_um == inf:
                    continue
                row_u = mat[u]
                for v in range(num_locations):
                    cand = d_um + row_mid[v]
                    if cand < row_u[v]:
                        row_u[v] = cand
        return tuple(tuple(row) for row in mat)

    @staticmethod
    def _build_ferry_dist_tables(
        num_locations, base_dist, ferry_served_ports, ferry_max_trucks, shared=False
    ):
        """Precompute O(1) distance tables for trucks currently aboard a ferry."""
        disembark_cost = 1.0 if shared else 1
        tables = []
        # For each ferry and current docked port, precompute the cheapest exit to every target.
        for f_idx, served_ports in enumerate(ferry_served_ports):
            k_max = ferry_max_trucks[f_idx]
            # Shared relaxation amortizes the cost-3 sail across k_max truck slots.
            sail_and_disembark = (
                1.0 + (3.0 / max(1, k_max)) if shared else 4
            )
            f_table = {}
            for cur_port in served_ports:
                cur_row = base_dist[cur_port]
                row = []
                for target_loc in range(num_locations):
                    # Option 1: disembark at cur_port and continue on base graph.
                    best = disembark_cost + cur_row[target_loc]
                    # Option 2: sail directly to another served port first, then disembark.
                    for port in served_ports:
                        cost = sail_and_disembark + base_dist[port][target_loc]
                        if cost < best:
                            best = cost
                    row.append(best)
                f_table[cur_port] = tuple(row)
            tables.append(f_table)
        return tuple(tables)

    def _build_nb_road_zones(
        self,
        comp_nb_road_cnt,
        comp_br_road_cnt,
        island_has_nb,
        island_locs,
        active_ferry_ports,
        bridge_edges,
        important_locs,
    ):
        """Build per-island disjoint non-bridge road layer cut families per component."""
        comp_zones = [[] for _ in range(self.num_comps)]
        inf = 10**9
        # Inspect each component that has more non-bridge than bridge road edges.
        for c_idx in range(self.num_comps):
            if not self.comp_packages[c_idx] or comp_nb_road_cnt[c_idx] <= comp_br_road_cnt[c_idx]:
                continue
            has_ferries = len(self.comp_ferries[c_idx]) > 0
            for island in self.comp_islands[c_idx]:
                if island not in island_has_nb:
                    continue
                locs = island_locs[island]
                island_ports = [u for u in locs if u in active_ferry_ports] if has_ferries else []

                def bfs01(src):
                    """0-1 BFS counting non-bridge roads inside the island (virtual -1 collapses all ports)."""
                    dists = {src: 0}
                    queue = deque([src])
                    # Bridge roads have weight 0 (pushed left); non-bridge roads have weight 1 (pushed right).
                    while queue:
                        u = queue.popleft()
                        cur_dist = dists[u]
                        if u == -1:
                            for port in island_ports:
                                if cur_dist < dists.get(port, inf):
                                    dists[port] = cur_dist
                                    queue.appendleft(port)
                        else:
                            if island_ports and u in active_ferry_ports:
                                if cur_dist < dists.get(-1, inf):
                                    dists[-1] = cur_dist
                                    queue.appendleft(-1)
                            for v in self.road_neighbors[u]:
                                w = 0 if (u, v) in bridge_edges else 1
                                next_dist = cur_dist + w
                                if next_dist < dists.get(v, inf):
                                    dists[v] = next_dist
                                    if w == 0:
                                        queue.appendleft(v)
                                    else:
                                        queue.append(v)
                    return dists

                roots = []
                if island_ports:
                    roots.append(-1)
                    port_dists = bfs01(-1)
                    non_zero = [u for u in locs if port_dists.get(u, 0) > 0]
                    for u in non_zero:
                        if u in important_locs:
                            roots.append(u)
                            if len(roots) >= 3:
                                break
                    if len(roots) == 1 and non_zero:
                        roots.append(non_zero[0])
                else:
                    root_a, dist_a, root_b, dist_b = self._diameter_sweep(locs, bfs01)
                    roots = [root_a, root_b]
                    if len(locs) >= 4:
                        # Add an off-axis location far from both diameter ends to capture side branches.
                        root_c = max(
                            locs, key=lambda u: (min(dist_a.get(u, 0), dist_b.get(u, 0)), u)
                        )
                        if root_c not in roots:
                            roots.append(root_c)
                            dist_c = bfs01(root_c)
                            root_d = max(locs, key=lambda u: (dist_c.get(u, 0), u))
                            if root_d not in roots:
                                roots.append(root_d)

                seen_families = set()
                island_families = []
                # Turn each root's BFS distance levels into a family of nested bitmask cuts.
                for root in roots:
                    dists = bfs01(root)
                    outside_dist = dists.get(-1, 0)
                    levels = sorted({dists[u] for u in locs})
                    if len(levels) < 2:
                        continue
                    layer_masks = []
                    for i in range(len(levels) - 1):
                        threshold = levels[i]
                        # Keep outside/ports in side A so cuts remain strictly within this island.
                        use_gt = (not island_ports) or (outside_dist <= threshold)
                        mask_b = 0
                        for u in locs:
                            if (dists[u] > threshold) if use_gt else (dists[u] <= threshold):
                                mask_b |= 1 << u
                        if mask_b:
                            layer_masks.append(mask_b)
                    family_key = tuple(layer_masks)
                    if family_key and family_key not in seen_families:
                        seen_families.add(family_key)
                        island_families.append(family_key)
                if island_families:
                    comp_zones[c_idx].append(tuple(island_families))
        return tuple(tuple(zones) for zones in comp_zones)

    def _build_set3_zones(
        self,
        comp_nb_road_cnt,
        comp_br_road_cnt,
        comp_locs,
        bridge_edges,
        ferry_island_sets,
    ):
        """Build weighted layer cuts over Set-3 (non-bridge roads + non-sea-bridge ferries)."""
        comp_zones = [[] for _ in range(self.num_comps)]
        inf = 10**18
        for c_idx in range(self.num_comps):
            if not self.comp_packages[c_idx] or not self.comp_ferries[c_idx]:
                continue
            if comp_nb_road_cnt[c_idx] <= comp_br_road_cnt[c_idx]:
                continue

            sea_bridge_ferries = set()
            for bundle_ferries, _, _ in self.comp_ferry_bridges[c_idx]:
                sea_bridge_ferries.update(bundle_ferries)
            non_sea_bridge_ferries = [
                f_idx
                for f_idx in self.comp_ferries[c_idx]
                if f_idx not in sea_bridge_ferries
            ]
            if not non_sea_bridge_ferries:
                continue
            # Only useful when some non-sea-bridge ferry also spans multiple ports on an island.
            if not any(
                len(self.ferry_served_ports[f_idx]) > len(ferry_island_sets[f_idx])
                for f_idx in non_sea_bridge_ferries
            ):
                continue

            locs = comp_locs[c_idx]
            set3_adj = {u: set() for u in locs}
            # Collect Set-3 edges: non-bridge roads plus all-pairs cliques of non-sea-bridge ferries.
            for u in locs:
                for v in self.road_neighbors[u]:
                    if (u, v) not in bridge_edges:
                        set3_adj[u].add(v)
            for f_idx in non_sea_bridge_ferries:
                served_ports = tuple(self.ferry_served_ports[f_idx])
                for i in range(len(served_ports)):
                    port_a = served_ports[i]
                    for j in range(i + 1, len(served_ports)):
                        port_b = served_ports[j]
                        set3_adj[port_a].add(port_b)
                        set3_adj[port_b].add(port_a)

            # Group connected Set-3 subgraphs into independent integer-scaled cut zones.
            visited = set()
            zones = []
            for start_u in locs:
                if start_u in visited or not set3_adj[start_u]:
                    continue
                zone_nodes = set()
                stack = [start_u]
                visited.add(start_u)
                zone_nodes.add(start_u)
                while stack:
                    cur_node = stack.pop()
                    for nbr_node in set3_adj[cur_node]:
                        if nbr_node not in visited:
                            visited.add(nbr_node)
                            zone_nodes.add(nbr_node)
                            stack.append(nbr_node)
                zones.append(zone_nodes)

            all_comp_ferries = self.comp_ferries[c_idx]
            # For each Set-3 zone, scale weights to exact integers via LCM of ferry capacities.
            for zone_nodes in zones:
                zone_ferries = frozenset(
                    f_idx
                    for f_idx in non_sea_bridge_ferries
                    if any(p in zone_nodes for p in self.ferry_served_ports[f_idx])
                )
                scale = 1
                for f_idx in zone_ferries:
                    ferry_cap = self.ferry_max_trucks[f_idx]
                    scale = scale * ferry_cap // math.gcd(scale, ferry_cap)

                adj = {u: {} for u in locs}

                def add_edge(a, b, w):
                    """Record the lightest undirected edge weight w between nodes a and b."""
                    if w < adj[a].get(b, inf):
                        adj[a][b] = w
                        adj[b][a] = w

                # Assign scaled weights to intra-zone Set-3 edges and 0 to everything outside.
                for u in locs:
                    for v in self.road_neighbors[u]:
                        if u < v:
                            in_zone = (
                                u in zone_nodes
                                and v in zone_nodes
                                and (u, v) not in bridge_edges
                            )
                            add_edge(u, v, scale if in_zone else 0)
                for f_idx in all_comp_ferries:
                    in_zone = f_idx in zone_ferries
                    ferry_weight = (
                        (2 * scale + (3 * scale) // self.ferry_max_trucks[f_idx])
                        if in_zone
                        else 0
                    )
                    served_ports = tuple(self.ferry_served_ports[f_idx])
                    for i in range(len(served_ports)):
                        port_a = served_ports[i]
                        for j in range(i + 1, len(served_ports)):
                            add_edge(port_a, served_ports[j], ferry_weight)

                def dijkstra(src):
                    """Compute integer scaled shortest-path potentials from src."""
                    dists = {src: 0}
                    heap = [(0, src)]
                    while heap:
                        cur_dist, u = heapq.heappop(heap)
                        if cur_dist > dists[u]:
                            continue
                        for v, w in adj[u].items():
                            next_dist = cur_dist + w
                            if next_dist < dists.get(v, inf):
                                dists[v] = next_dist
                                heapq.heappush(heap, (next_dist, v))
                    return dists

                zone_nodes_sorted = sorted(zone_nodes)
                _, dist_a, _, dist_b = self._diameter_sweep(zone_nodes_sorted, dijkstra)

                seen_families = set()
                zone_families = []
                # Convert each endpoint's sorted distance thresholds into weighted (delta, cut_mask) layers.
                for dists in (dist_a, dist_b):
                    levels = sorted(set(dists.values()))
                    if len(levels) < 2:
                        continue
                    weighted_cuts = []
                    for i in range(len(levels) - 1):
                        threshold = levels[i]
                        delta = levels[i + 1] - threshold
                        mask_b = 0
                        for v, dv in dists.items():
                            if dv > threshold:
                                mask_b |= 1 << v
                        if mask_b:
                            weighted_cuts.append((delta, mask_b))
                    family_key = tuple(weighted_cuts)
                    if family_key and family_key not in seen_families:
                        seen_families.add(family_key)
                        zone_families.append(family_key)
                if zone_families:
                    comp_zones[c_idx].append((zone_ferries, scale, tuple(zone_families)))
        return tuple(tuple(zones) for zones in comp_zones)

    def _build_island_layer_families(
        self, ferry_island_sets, island_loc_masks, comp_all_masks, comp_min_loc
    ):
        """Build disjoint ferry cut families from island-graph BFS layers when no sea bridge exists."""
        comp_families = [[] for _ in range(self.num_comps)]
        # Build families only for >=3-island components lacking sea-bridges.
        for c_idx in range(self.num_comps):
            comp_islands = self.comp_islands[c_idx]
            if (
                not self.comp_packages[c_idx]
                or len(comp_islands) < 3
                or self.comp_ferry_bridges[c_idx]
            ):
                continue

            island_adj = self._build_island_adjacency(
                comp_islands, self.comp_ferries[c_idx], ferry_island_sets
            )

            def island_bfs(start_island):
                """Unweighted BFS over contracted islands."""
                dists = {start_island: 0}
                queue = deque([start_island])
                while queue:
                    cur = queue.popleft()
                    next_dist = dists[cur] + 1
                    for nbr in island_adj[cur]:
                        if nbr not in dists:
                            dists[nbr] = next_dist
                            queue.append(nbr)
                return dists

            _, dist_a, _, dist_b = self._diameter_sweep(comp_islands, island_bfs)

            seen_families = set()
            families = []
            c_all_mask = comp_all_masks[c_idx]
            c_min_bit = 1 << comp_min_loc[c_idx]
            # Extract disjoint ferry cut bundles between consecutive BFS island rings.
            for dists in (dist_a, dist_b):
                max_layer_dist = max(dists.values())
                if max_layer_dist < 2:
                    continue
                layer_bundles = []
                for threshold in range(max_layer_dist):
                    side_b_islands = {isl for isl, d in dists.items() if d > threshold}
                    layer_ferries = [
                        f_idx
                        for f_idx in self.comp_ferries[c_idx]
                        if (ferry_island_sets[f_idx] & side_b_islands)
                        and not ferry_island_sets[f_idx].issubset(side_b_islands)
                    ]
                    if layer_ferries:
                        mask_b = 0
                        for isl in side_b_islands:
                            mask_b |= island_loc_masks[isl]
                        # Normalize cut orientation so comp_min_loc stays on side A.
                        if mask_b & c_min_bit:
                            mask_b = c_all_mask ^ mask_b
                        max_k = max(self.ferry_max_trucks[f] for f in layer_ferries)
                        layer_bundles.append((frozenset(layer_ferries), mask_b, max_k))
                layer_bundles.sort(key=lambda item: (item[1], item[2]))
                family_key = tuple(layer_bundles)
                if family_key and family_key not in seen_families:
                    seen_families.add(family_key)
                    families.append(family_key)
            comp_families[c_idx] = tuple(families)
        return tuple(tuple(fams) for fams in comp_families)

    def __init__(self, initial):
        """Preprocess graph structure, symmetries, cuts, and distance tables for A*."""
        # Keep sorted lists of original IDs so we can refer to entities by index
        # while outputting original IDs in action strings.
        self.truck_ids = tuple(sorted(initial["Trucks"].keys()))
        self.package_ids = tuple(sorted(initial["Packages"].keys()))

        # Static entity properties aligned with the sorted ID tuples above.
        self.truck_max_weights = tuple(
            initial["Trucks"][truck_id][1] for truck_id in self.truck_ids
        )
        self.package_weights = tuple(
            initial["Packages"][package_id][1] for package_id in self.package_ids
        )

        # Hard-code the goal package state for O(1) equality check in goal_test.
        self.goal_packages = tuple(
            (initial["Packages"][package_id][2], None) for package_id in self.package_ids
        )

        # Build two-way road adjacency before pruning road-dominated ferries.
        num_locations = initial["Locations"]
        roads = tuple(initial["Roads"])
        road_adj = [set() for _ in range(num_locations)]
        for loc_a, loc_b in roads:
            road_adj[loc_a].add(loc_b)
            road_adj[loc_b].add(loc_a)
        self.road_neighbors = tuple(
            tuple(sorted(road_adj[loc])) for loc in range(num_locations)
        )
        road_edges_1 = [(a, b, 1) for a, b in roads]

        # Drop ferries strictly dominated by driving on roads (or unusable/single-port).
        raw_ferries = initial["Ferries"]
        active_ferry_ids = []
        active_ferry_ports = set()
        if raw_ferries:
            road_dist = self._floyd_warshall(num_locations, road_edges_1, is_float=False)
            # Check each ferry's port pairs: if road distance <= 2 + 3 // k_max, roads never lose.
            for ferry_id in sorted(raw_ferries.keys()):
                start_port, served, k_max = raw_ferries[ferry_id]
                f_ports = set(served)
                f_ports.add(start_port)
                if k_max <= 0 or len(f_ports) <= 1:
                    continue
                thresh = 2 + 3 // k_max
                if all(road_dist[u][v] <= thresh for u in f_ports for v in f_ports):
                    continue
                active_ferry_ids.append(ferry_id)
                active_ferry_ports.update(f_ports)

        self.ferry_ids = tuple(active_ferry_ids)
        self.ferry_served_ports = tuple(
            frozenset(raw_ferries[ferry_id][1]) for ferry_id in self.ferry_ids
        )
        self.ferry_max_trucks = tuple(
            raw_ferries[ferry_id][2] for ferry_id in self.ferry_ids
        )
        self.ports = frozenset(initial["Ports"]) & active_ferry_ports

        # Connect all served ports of each active ferry as a clique in the combined graph.
        ferry_adj = [set() for _ in range(num_locations)]
        for served_ports in self.ferry_served_ports:
            for port_a in served_ports:
                for port_b in served_ports:
                    if port_a != port_b:
                        ferry_adj[port_a].add(port_b)

        combined_neighbors = tuple(
            tuple(sorted(road_adj[loc] | ferry_adj[loc]))
            for loc in range(num_locations)
        )

        # Global dead-end leaves in the combined (road + ferry) graph.
        self.is_dead_end = tuple(
            len(combined_neighbors[loc]) <= 1 for loc in range(num_locations)
        )

        # Label road-only islands and combined (road + ferry) connected components.
        self.island_id, num_islands = self._connected_components(
            num_locations, self.road_neighbors
        )
        comp_id, num_comps = self._connected_components(
            num_locations, combined_neighbors
        )
        self.num_comps = num_comps

        # Group trucks, ferries, packages, and islands by connected component.
        comp_trucks = [[] for _ in range(num_comps)]
        for t_idx, truck_id in enumerate(self.truck_ids):
            start_loc = initial["Trucks"][truck_id][0]
            comp_trucks[comp_id[start_loc]].append(t_idx)
        self.comp_trucks = tuple(tuple(lst) for lst in comp_trucks)

        comp_ferries = [[] for _ in range(num_comps)]
        for f_idx, ferry_id in enumerate(self.ferry_ids):
            start_port = initial["Ferries"][ferry_id][0]
            comp_ferries[comp_id[start_port]].append(f_idx)
        self.comp_ferries = tuple(tuple(lst) for lst in comp_ferries)

        comp_packages = [[] for _ in range(num_comps)]
        for p_idx, pkg_id in enumerate(self.package_ids):
            start_loc = initial["Packages"][pkg_id][0]
            comp_packages[comp_id[start_loc]].append(p_idx)
        self.comp_packages = tuple(tuple(lst) for lst in comp_packages)

        comp_islands = [set() for _ in range(num_comps)]
        island_loc_masks = [0] * num_islands
        for loc in range(num_locations):
            isl = self.island_id[loc]
            comp_islands[comp_id[loc]].add(isl)
            island_loc_masks[isl] |= 1 << loc
        self.comp_islands = tuple(tuple(sorted(s)) for s in comp_islands)

        # Precompute max truck capacity among ferries serving each island.
        island_max_ferry_cap = [1] * num_islands
        for f_idx, served_ports in enumerate(self.ferry_served_ports):
            k_cap = self.ferry_max_trucks[f_idx]
            for port in served_ports:
                isl = self.island_id[port]
                if k_cap > island_max_ferry_cap[isl]:
                    island_max_ferry_cap[isl] = k_cap
        self.island_max_ferry_cap = tuple(island_max_ferry_cap)

        # Precompute disjoint sea-bridge ferry bundles connecting separated island sets.
        ferry_island_sets = [
            frozenset(self.island_id[p] for p in served_ports)
            for served_ports in self.ferry_served_ports
        ]
        pair_bundles = {}
        for f_idx, isl_set in enumerate(ferry_island_sets):
            if len(isl_set) == 2:
                pair_bundles.setdefault(isl_set, []).append(f_idx)

        comp_ferry_bridges = [[] for _ in range(num_comps)]
        # For each parallel 2-island ferry bundle, test via island DFS if removing it separates them.
        for isl_pair, bundle_ferries in pair_bundles.items():
            isl_a, isl_b = tuple(sorted(isl_pair))
            bundle_set = frozenset(bundle_ferries)
            isl_adj = self._build_island_adjacency(
                range(num_islands),
                range(len(self.ferry_ids)),
                ferry_island_sets,
                skip_ferries=bundle_set,
            )
            visited_isls = {isl_b}
            stack = [isl_b]
            is_sea_bridge = True
            while stack:
                curr = stack.pop()
                for nbr in isl_adj[curr]:
                    if nbr == isl_a:
                        is_sea_bridge = False
                        break
                    if nbr not in visited_isls:
                        visited_isls.add(nbr)
                        stack.append(nbr)
                if not is_sea_bridge:
                    break
            if is_sea_bridge:
                mask_b = 0
                for isl in visited_isls:
                    mask_b |= island_loc_masks[isl]
                max_k = max(self.ferry_max_trucks[f] for f in bundle_ferries)
                c_idx = comp_id[initial["Ferries"][self.ferry_ids[bundle_ferries[0]]][0]]
                comp_ferry_bridges[c_idx].append(
                    (frozenset(bundle_ferries), mask_b, max_k)
                )
        self.comp_ferry_bridges = tuple(tuple(lst) for lst in comp_ferry_bridges)

        # Bridge detection in the combined (road + ferry) multigraph:
        # Removing ONLY the road edge {u, v} (preserving any parallel ferry between
        # u and v) must disconnect v from u for {u, v} to be a true road bridge.
        comp_all_masks = [0] * num_comps
        comp_min_loc = [num_locations] * num_comps
        for loc in range(num_locations):
            c_idx = comp_id[loc]
            comp_all_masks[c_idx] |= 1 << loc
            if loc < comp_min_loc[c_idx]:
                comp_min_loc[c_idx] = loc

        self.bridge_side = {}
        bridge_edges = set()
        comp_bridge_masks = [[] for _ in range(num_comps)]
        # Outer loops check every directed road edge (u, v); inner DFS tests reachability without {u, v}.
        for u in range(num_locations):
            for v in self.road_neighbors[u]:
                visited = {v}
                stack = [v]
                is_bridge = True
                while stack:
                    curr = stack.pop()
                    for nbr in self.road_neighbors[curr]:
                        if (curr == v and nbr == u) or (curr == u and nbr == v):
                            continue
                        if nbr == u:
                            is_bridge = False
                            break
                        if nbr not in visited:
                            visited.add(nbr)
                            stack.append(nbr)
                    if not is_bridge:
                        break
                    for nbr in ferry_adj[curr]:
                        if nbr == u:
                            is_bridge = False
                            break
                        if nbr not in visited:
                            visited.add(nbr)
                            stack.append(nbr)
                    if not is_bridge:
                        break
                if is_bridge:
                    bridge_edges.add((u, v))
                    if u < v:
                        c_idx = comp_id[u]
                        mask_b = 0
                        for w in visited:
                            mask_b |= 1 << w
                        # Fix cut orientation so comp_min_loc always sits in side A.
                        if mask_b & (1 << comp_min_loc[c_idx]):
                            mask_b = comp_all_masks[c_idx] ^ mask_b
                        comp_bridge_masks[c_idx].append(mask_b)
                    if visited.isdisjoint(self.ports):
                        self.bridge_side[(u, v)] = frozenset(visited)
        # Sort largest-side masks first to improve duplicate-mask skipping in _h_bridge_flow_comp.
        self.comp_bridge_masks = tuple(
            tuple(sorted(masks, key=lambda m: bin(m).count("1"), reverse=True))
            for masks in comp_bridge_masks
        )

        # Precompute per-component max truck capacity and total package weight.
        comp_max_cap = [
            max((self.truck_max_weights[t] for t in self.comp_trucks[c_idx]), default=1)
            for c_idx in range(num_comps)
        ]
        self.comp_max_truck_cap = tuple(comp_max_cap)

        comp_total_pkg_weight = [
            sum(self.package_weights[p_idx] for p_idx in self.comp_packages[c_idx])
            for c_idx in range(num_comps)
        ]

        # Non-goal UNLOAD is only needed where a handoff or capacity swap is useful:
        # never at dead-ends, pure degree-2 corridor nodes, or 1-truck components
        # whose total package weight fits in the single truck.
        important_locs = set(self.ports)
        for truck_id in self.truck_ids:
            important_locs.add(initial["Trucks"][truck_id][0])
        for pkg_id in self.package_ids:
            important_locs.add(initial["Packages"][pkg_id][0])
            important_locs.add(initial["Packages"][pkg_id][2])

        can_unload_non_goal = []
        pure_corridor = []
        for loc in range(num_locations):
            c_idx = comp_id[loc]
            is_pure_corr = (
                len(self.road_neighbors[loc]) == 2 and loc not in important_locs
            )
            pure_corridor.append(is_pure_corr)
            can_need_dropoff = (
                len(self.comp_trucks[c_idx]) > 1
                or comp_total_pkg_weight[c_idx] > comp_max_cap[c_idx]
            )
            allowed = (
                can_need_dropoff
                and not self.is_dead_end[loc]
                and not is_pure_corr
            )
            can_unload_non_goal.append(allowed)
        self.is_pure_corridor = tuple(pure_corridor)
        self.can_unload_non_goal_at = tuple(can_unload_non_goal)

        # Precompute all-pairs shortest movement costs and ferry lookup tables.
        # shared_hop amortizes a cost-3 sail over up to k_max trucks alongside 1 board + 1 disembark.
        ferry_hops_5 = []
        ferry_hops_shared = []
        for f_idx, served_ports in enumerate(self.ferry_served_ports):
            k_max = self.ferry_max_trucks[f_idx]
            shared_hop = 2.0 + (3.0 / k_max)
            ports_list = tuple(served_ports)
            for i in range(len(ports_list)):
                pa = ports_list[i]
                for j in range(i + 1, len(ports_list)):
                    pb = ports_list[j]
                    ferry_hops_5.append((pa, pb, 5))
                    ferry_hops_shared.append((pa, pb, shared_hop))

        self.dist = self._floyd_warshall(
            num_locations, road_edges_1 + ferry_hops_5, is_float=False
        )
        self.ferry_dist = self._build_ferry_dist_tables(
            num_locations, self.dist, self.ferry_served_ports, self.ferry_max_trucks, shared=False
        )

        road_edges_1f = [(a, b, 1.0) for a, b in roads]
        self.shared_dist = self._floyd_warshall(
            num_locations, road_edges_1f + ferry_hops_shared, is_float=True
        )
        self.shared_ferry_dist = self._build_ferry_dist_tables(
            num_locations, self.shared_dist, self.ferry_served_ports, self.ferry_max_trucks, shared=True
        )

        # Non-bridge shared distances zero out bridge roads because bridges are charged in h_bridge.
        nb_road_edges_f = [
            (a, b, 0.0 if (a, b) in bridge_edges else 1.0) for a, b in roads
        ]
        self.nb_shared_dist = self._floyd_warshall(
            num_locations, nb_road_edges_f + ferry_hops_shared, is_float=True
        )
        self.nb_shared_ferry_dist = self._build_ferry_dist_tables(
            num_locations, self.nb_shared_dist, self.ferry_served_ports, self.ferry_max_trucks, shared=True
        )

        # Effective package weights: packages that cannot share a truck with even
        # the lightest other package in their component require a full truckload.
        effective_weights = [0] * len(self.package_ids)
        for c_idx in range(num_comps):
            p_indices = self.comp_packages[c_idx]
            max_c = self.comp_max_truck_cap[c_idx]
            c_weights = sorted(self.package_weights[p] for p in p_indices)
            for p_idx in p_indices:
                w = self.package_weights[p_idx]
                min_other = (
                    c_weights[1]
                    if len(c_weights) > 1 and w == c_weights[0]
                    else (c_weights[0] if len(c_weights) > 1 else 0)
                )
                if len(c_weights) > 1 and w + min_other > max_c:
                    effective_weights[p_idx] = max_c
                else:
                    effective_weights[p_idx] = w
        self.effective_pkg_weights = tuple(effective_weights)

        # Guard for 1D bin packing and heterogeneous capacity conservation cuts.
        comp_needs_bp = [False] * num_comps
        for c_idx in range(num_comps):
            max_c = self.comp_max_truck_cap[c_idx]
            for p_idx in self.comp_packages[c_idx]:
                w = self.package_weights[p_idx]
                if 2 * w > max_c and self.effective_pkg_weights[p_idx] < max_c:
                    comp_needs_bp[c_idx] = True
                    break
        self.comp_needs_bp = tuple(comp_needs_bp)

        self.comp_has_hetero = tuple(
            len({self.truck_max_weights[t] for t in self.comp_trucks[c_idx]}) > 1
            for c_idx in range(num_comps)
        )
        self.comp_cap_thresholds = tuple(
            tuple(
                sorted(
                    {
                        self.truck_max_weights[t]
                        for t in self.comp_trucks[c_idx]
                        if self.truck_max_weights[t] < self.comp_max_truck_cap[c_idx]
                    }
                )
            )
            for c_idx in range(num_comps)
        )

        # Identify pure road trees and components with non-bridge roads.
        comp_is_pure_tree = [len(self.comp_ferries[c_idx]) == 0 for c_idx in range(num_comps)]
        comp_has_nb_roads = [False] * num_comps
        comp_nb_road_cnt = [0] * num_comps
        comp_br_road_cnt = [0] * num_comps
        island_has_nb = set()
        for loc_a, loc_b in roads:
            c_idx = comp_id[loc_a]
            if (loc_a, loc_b) in bridge_edges:
                comp_br_road_cnt[c_idx] += 1
            else:
                comp_is_pure_tree[c_idx] = False
                comp_has_nb_roads[c_idx] = True
                comp_nb_road_cnt[c_idx] += 1
                island_has_nb.add(self.island_id[loc_a])
        self.comp_is_pure_tree = tuple(comp_is_pure_tree)
        self.comp_has_nb_roads = tuple(comp_has_nb_roads)

        comp_locs = [[] for _ in range(num_comps)]
        island_locs = [[] for _ in range(num_islands)]
        for loc in range(num_locations):
            comp_locs[comp_id[loc]].append(loc)
            island_locs[self.island_id[loc]].append(loc)

        # Precompute non-bridge-road distance matrix (bridge roads and ferries cost 0)
        # plus a bitmask of locations outside the largest 0-distance equivalence class.
        comp_nb_road_nonzero_mask = [0] * num_comps
        if any(self.comp_has_nb_roads):
            nb_edges = [
                (a, b, 0 if (a, b) in bridge_edges else 1) for a, b in roads
            ] + [(pa, pb, 0) for pa, pb, _ in ferry_hops_5]
            self.nb_road_dist = self._floyd_warshall(
                num_locations, nb_edges, is_float=False
            )
            # Group nodes by 0-distance equivalence class so we can skip h_nb_road when all entities sit in it.
            for c_idx in range(num_comps):
                if not self.comp_has_nb_roads[c_idx]:
                    continue
                best_cls_mask = 0
                best_cls_cnt = -1
                seen_locs = set()
                for u in comp_locs[c_idx]:
                    if u in seen_locs:
                        continue
                    row = self.nb_road_dist[u]
                    cls_mask = 0
                    cls_cnt = 0
                    for v in comp_locs[c_idx]:
                        if row[v] == 0:
                            seen_locs.add(v)
                            cls_mask |= 1 << v
                            cls_cnt += 1
                    if cls_cnt > best_cls_cnt:
                        best_cls_cnt = cls_cnt
                        best_cls_mask = cls_mask
                comp_nb_road_nonzero_mask[c_idx] = comp_all_masks[c_idx] ^ best_cls_mask
        else:
            self.nb_road_dist = None
        self.comp_nb_road_nonzero_mask = tuple(comp_nb_road_nonzero_mask)

        self.comp_nb_road_zones = self._build_nb_road_zones(
            comp_nb_road_cnt,
            comp_br_road_cnt,
            island_has_nb,
            island_locs,
            active_ferry_ports,
            bridge_edges,
            important_locs,
        )
        self.comp_set3_zones = self._build_set3_zones(
            comp_nb_road_cnt,
            comp_br_road_cnt,
            comp_locs,
            bridge_edges,
            ferry_island_sets,
        )
        self.comp_island_layer_families = self._build_island_layer_families(
            ferry_island_sets, island_loc_masks, comp_all_masks, comp_min_loc
        )

        # Map each global truck index to its position inside comp_trucks[comp].
        truck_local_idx = [0] * len(self.truck_ids)
        for c_trucks in self.comp_trucks:
            for local_idx, t_idx in enumerate(c_trucks):
                truck_local_idx[t_idx] = local_idx
        self.truck_local_idx = tuple(truck_local_idx)

        self._h_cache = {}
        self._comp_h_cache = [{} for _ in range(num_comps)]

        # Precompute canonicalization metadata for symmetric entities.
        self.ferry_type_ids, num_ferry_types = self._assign_type_ids(
            (self.ferry_served_ports[f_idx], self.ferry_max_trucks[f_idx])
            for f_idx in range(len(self.ferry_ids))
        )
        self.pkg_type_ids, num_pkg_types = self._assign_type_ids(
            (self.package_weights[p_idx], self.goal_packages[p_idx][0])
            for p_idx in range(len(self.package_ids))
        )
        # Number of low bits reserved for pkg_type_id when bit-packing (pkg_loc, type_id).
        self.pkg_type_shift = max(1, num_pkg_types.bit_length())

        self.has_truck_symmetry = len(set(self.truck_max_weights)) < len(self.truck_ids)
        self.has_ferry_symmetry = num_ferry_types < len(self.ferry_ids)
        self.has_pkg_symmetry = num_pkg_types < len(self.package_ids)
        self.has_symmetry = (
            self.has_truck_symmetry or self.has_ferry_symmetry or self.has_pkg_symmetry
        )

        # Initial hashable state wrapped with canonical symmetry key.
        initial_trucks = tuple(
            (initial["Trucks"][truck_id][0], None) for truck_id in self.truck_ids
        )
        initial_ferries = tuple(
            initial["Ferries"][ferry_id][0] for ferry_id in self.ferry_ids
        )
        initial_packages = tuple(
            (initial["Packages"][package_id][0], None) for package_id in self.package_ids
        )

        initial_state = self._make_state(initial_trucks, initial_ferries, initial_packages)
        search.Problem.__init__(self, initial_state)

    def _make_state(self, trucks, ferries, packages):
        """Wrap (trucks, ferries, packages) in _LogisticsState with canonical symmetry key."""
        if not self.has_symmetry:
            return _LogisticsState(trucks, ferries, packages, (trucks, ferries, packages))

        n_trucks = len(trucks)
        n_ferries = len(ferries)
        pkg_type_ids = self.pkg_type_ids
        pkg_shift = self.pkg_type_shift
        truck_caps = self.truck_max_weights

        # Store single loads directly as an int before promoting to a list to avoid tiny list allocations.
        truck_loads = [None] * n_trucks
        ground_pkgs = []
        for p_idx, (pkg_loc, pkg_truck) in enumerate(packages):
            sig = pkg_type_ids[p_idx]
            if pkg_truck is not None:
                cur = truck_loads[pkg_truck]
                if cur is None:
                    truck_loads[pkg_truck] = sig
                elif type(cur) is int:
                    truck_loads[pkg_truck] = [cur, sig]
                else:
                    cur.append(sig)
            else:
                # Pack (pkg_loc, type_id) into one integer so canonical sorting is a single int sort.
                ground_pkgs.append((pkg_loc << pkg_shift) | sig)
        if len(ground_pkgs) > 1 and self.has_pkg_symmetry:
            ground_pkgs.sort()

        ferry_aboard = [None] * n_ferries if n_ferries else None
        ground_trucks = []
        for t_idx, (t_loc, t_ferry) in enumerate(trucks):
            load = truck_loads[t_idx]
            if load is None:
                load_sig = ()
            elif type(load) is int:
                load_sig = (load,)
            else:
                load.sort()
                load_sig = tuple(load)
            cap = truck_caps[t_idx]
            if t_ferry is not None:
                item = (cap, load_sig)
                cur = ferry_aboard[t_ferry]
                if cur is None:
                    ferry_aboard[t_ferry] = item
                elif type(cur) is tuple:
                    ferry_aboard[t_ferry] = [cur, item]
                else:
                    cur.append(item)
            else:
                ground_trucks.append((t_loc, cap, load_sig))
        if len(ground_trucks) > 1 and self.has_truck_symmetry:
            ground_trucks.sort()

        if n_ferries:
            has_ferry_sym = self.has_ferry_symmetry
            ferry_types = self.ferry_type_ids
            ferry_canon_list = []
            for f_idx, f_port in enumerate(ferries):
                aboard = ferry_aboard[f_idx]
                if aboard is None:
                    aboard_sig = ()
                elif type(aboard) is tuple:
                    aboard_sig = (aboard,)
                else:
                    aboard.sort()
                    aboard_sig = tuple(aboard)
                if has_ferry_sym:
                    ferry_canon_list.append((f_port, ferry_types[f_idx], aboard_sig))
                else:
                    ferry_canon_list.append((f_port, aboard_sig))
            if has_ferry_sym and n_ferries > 1:
                ferry_canon_list.sort()
            ferry_canon = tuple(ferry_canon_list)
        else:
            ferry_canon = ()

        canon = (tuple(ground_trucks), ferry_canon, tuple(ground_pkgs))
        return _LogisticsState(trucks, ferries, packages, canon)

    def path_cost(self, c, state1, action, state2):
        """ Do not change this. Returns the cost of reaching state2 from state1 via action,
        given cost c to reach state1: SAIL costs 3, every other action costs 1"""
        return c + (3 if action.startswith("SAIL") else 1)

    def _forced_goal_unload(self, trucks, ferries, packages, c_pkgs):
        """If any truck on the ground stands at the destination of a carried package,
        immediately return only that UNLOAD transition.
        """
        for p_idx in c_pkgs:
            _, pkg_truck = packages[p_idx]
            if pkg_truck is not None:
                truck_loc, _ = trucks[pkg_truck]
                goal_loc = self.goal_packages[p_idx][0]
                if truck_loc == goal_loc:
                    pkg_id = self.package_ids[p_idx]
                    truck_id = self.truck_ids[pkg_truck]
                    action = f"UNLOAD{{{pkg_id},{truck_id}}}"
                    next_packages = packages[:p_idx] + ((truck_loc, None),) + packages[p_idx + 1:]
                    return [(action, self._make_state(trucks, ferries, next_packages))]
        return None

    def _can_visit_dead_end(self, t_idx, next_loc, truck_weight, packages):
        """Do not move a truck into a global dead-end leaf unless it carries a
        package destined there or a loadable undelivered package waits there.

        Kept separate from _can_drive_to so dead-end checks avoid allocating a 1-element set.
        """
        if not self.is_dead_end[next_loc]:
            return True

        rem_cap = self.truck_max_weights[t_idx] - truck_weight
        for p_idx, (pkg_loc, pkg_truck) in enumerate(packages):
            goal_loc = self.goal_packages[p_idx][0]
            if pkg_truck == t_idx and goal_loc == next_loc:
                return True
            if pkg_loc == next_loc and pkg_loc != goal_loc and self.package_weights[p_idx] <= rem_cap:
                return True

        return False

    def _can_drive_to(self, t_idx, truck_loc, next_loc, truck_weight, packages):
        """If road (truck_loc, next_loc) is a bridge into a port-free side R, only
        enter R if carrying a package with goal in R or a loadable ground package waits in R.

        Kept separate from _can_visit_dead_end so hot DRIVE/SAIL dead-end checks stay an int comparison.
        """
        side = self.bridge_side.get((truck_loc, next_loc))
        if side is None:
            return self._can_visit_dead_end(t_idx, next_loc, truck_weight, packages)

        rem_cap = self.truck_max_weights[t_idx] - truck_weight
        for p_idx, (pkg_loc, pkg_truck) in enumerate(packages):
            goal_loc = self.goal_packages[p_idx][0]
            if pkg_truck == t_idx and goal_loc in side:
                return True
            if pkg_loc in side and pkg_loc != goal_loc and self.package_weights[p_idx] <= rem_cap:
                return True

        return False

    def _get_active_indices(
        self,
        trucks,
        ferries,
        packages,
        truck_weights,
        ferry_counts,
        c_trucks,
        c_ferries,
        c_pkgs,
    ):
        """Symmetry breaking: keep only the lowest index per group of identical
        empty trucks, identical empty ferries, and identical packages.
        """
        seen_empty_trucks = set()
        active_trucks = []
        for t_idx in c_trucks:
            truck_pos = trucks[t_idx]
            if truck_weights[t_idx] == 0:
                signature = (truck_pos, self.truck_max_weights[t_idx])
                if signature in seen_empty_trucks:
                    continue
                seen_empty_trucks.add(signature)
            active_trucks.append(t_idx)

        seen_empty_ferries = set()
        active_ferries = []
        for f_idx in c_ferries:
            ferry_port = ferries[f_idx]
            if ferry_counts[f_idx] == 0:
                signature = (
                    ferry_port,
                    self.ferry_served_ports[f_idx],
                    self.ferry_max_trucks[f_idx],
                )
                if signature in seen_empty_ferries:
                    continue
                seen_empty_ferries.add(signature)
            active_ferries.append(f_idx)

        seen_packages = set()
        active_packages = []
        for p_idx in c_pkgs:
            pkg_pos = packages[p_idx]
            signature = (
                pkg_pos,
                self.package_weights[p_idx],
                self.goal_packages[p_idx][0],
            )
            if signature in seen_packages:
                continue
            seen_packages.add(signature)
            active_packages.append(p_idx)

        return active_trucks, active_ferries, active_packages

    def successor(self, state):
        """Generate legal, pruned (action, next_state) pairs from the current state."""
        trucks, ferries, packages = state.trucks, state.ferries, state.packages
        make_state = self._make_state

        # Independent-component focusing: expand only the first unfinished component.
        if self.num_comps == 1:
            c_idx = 0
        else:
            c_idx = None
            goal_packages = self.goal_packages
            # Scan components in order until finding one with an undelivered package.
            for idx in range(self.num_comps):
                for p_idx in self.comp_packages[idx]:
                    if packages[p_idx][0] != goal_packages[p_idx][0]:
                        c_idx = idx
                        break
                if c_idx is not None:
                    break
            if c_idx is None:
                return []

        c_trucks = self.comp_trucks[c_idx]
        c_ferries = self.comp_ferries[c_idx]
        c_pkgs = self.comp_packages[c_idx]

        forced = self._forced_goal_unload(trucks, ferries, packages, c_pkgs)
        if forced is not None:
            return forced

        truck_current_weights = [0] * len(trucks)
        for pkg_idx in c_pkgs:
            _, pkg_truck = packages[pkg_idx]
            if pkg_truck is not None:
                truck_current_weights[pkg_truck] += self.package_weights[pkg_idx]

        ferry_truck_counts = [0] * len(ferries)
        locs_with_trucks = set()
        for t_idx in c_trucks:
            truck_loc, ferry_idx = trucks[t_idx]
            if ferry_idx is not None:
                ferry_truck_counts[ferry_idx] += 1
            else:
                locs_with_trucks.add(truck_loc)

        active_trucks, active_ferries, active_packages = self._get_active_indices(
            trucks,
            ferries,
            packages,
            truck_current_weights,
            ferry_truck_counts,
            c_trucks,
            c_ferries,
            c_pkgs,
        )

        # Full-ferry partial-order focusing: SAIL/DISEMBARK on a full ferry commute
        # with all actions outside that ferry.
        for f_idx in c_ferries:
            if ferry_truck_counts[f_idx] == self.ferry_max_trucks[f_idx]:
                focused = []
                current_port = ferries[f_idx]
                ferry_id = self.ferry_ids[f_idx]
                trucks_aboard = [
                    t_idx for t_idx in c_trucks if trucks[t_idx][1] == f_idx
                ]
                # Generate valid SAIL destinations for this full ferry, pruning empty dead-ends.
                for next_port in self.ferry_served_ports[f_idx]:
                    if next_port == current_port:
                        continue
                    if (
                        self.is_dead_end[next_port]
                        and next_port not in locs_with_trucks
                        and not any(
                            self._can_visit_dead_end(
                                t_idx, next_port, truck_current_weights[t_idx], packages
                            )
                            for t_idx in trucks_aboard
                        )
                    ):
                        continue
                    action = f"SAIL{{{ferry_id},{current_port},{next_port}}}"
                    next_ferries = ferries[:f_idx] + (next_port,) + ferries[f_idx + 1:]
                    focused.append((action, make_state(trucks, next_ferries, packages)))

                active_truck_set = set(active_trucks)
                for t_idx in trucks_aboard:
                    if t_idx in active_truck_set:
                        truck_id = self.truck_ids[t_idx]
                        action = f"DISEMBARK{{{truck_id},{ferry_id}}}"
                        next_trucks = trucks[:t_idx] + ((current_port, None),) + trucks[t_idx + 1:]
                        focused.append((action, make_state(next_trucks, ferries, packages)))

                return focused

        # Pure-corridor partial-order focusing: a truck on a pure degree-2 corridor node
        # cannot load, unload, or board, so stepping it commutes with everything else.
        for t_idx in active_trucks:
            truck_loc, _ = trucks[t_idx]
            if truck_loc is not None and self.is_pure_corridor[truck_loc]:
                focused = []
                truck_weight = truck_current_weights[t_idx]
                truck_id = self.truck_ids[t_idx]
                # Try both road neighbors of this corridor truck; also allow re-entering a bridge side with another truck.
                for next_loc in self.road_neighbors[truck_loc]:
                    side = self.bridge_side.get((truck_loc, next_loc))
                    if self._can_drive_to(t_idx, truck_loc, next_loc, truck_weight, packages) or (
                        side is not None
                        and any(trucks[o][0] in side for o in c_trucks if o != t_idx)
                    ):
                        action = f"DRIVE{{{truck_id},{truck_loc},{next_loc}}}"
                        next_trucks = trucks[:t_idx] + ((next_loc, None),) + trucks[t_idx + 1:]
                        focused.append((action, make_state(next_trucks, ferries, packages)))
                if focused:
                    return focused

        successors = []

        # 1. DRIVE{truck_id,loc1,loc2}: try every adjacent road for each grounded active truck.
        for t_idx in active_trucks:
            truck_loc, _ = trucks[t_idx]
            if truck_loc is not None:
                truck_id = self.truck_ids[t_idx]
                truck_weight = truck_current_weights[t_idx]
                for next_loc in self.road_neighbors[truck_loc]:
                    if not self._can_drive_to(t_idx, truck_loc, next_loc, truck_weight, packages):
                        continue
                    action = f"DRIVE{{{truck_id},{truck_loc},{next_loc}}}"
                    next_trucks = trucks[:t_idx] + ((next_loc, None),) + trucks[t_idx + 1:]
                    successors.append((action, make_state(next_trucks, ferries, packages)))

        # 2. LOAD{pkg_id,truck_id}: match each undelivered ground package with co-located trucks that have capacity.
        for p_idx in active_packages:
            pkg_loc, _ = packages[p_idx]
            goal_loc = self.goal_packages[p_idx][0]
            if pkg_loc is not None and pkg_loc != goal_loc:
                pkg_id = self.package_ids[p_idx]
                pkg_weight = self.package_weights[p_idx]
                for t_idx in active_trucks:
                    truck_loc, _ = trucks[t_idx]
                    if (
                        truck_loc == pkg_loc
                        and truck_current_weights[t_idx] + pkg_weight <= self.truck_max_weights[t_idx]
                    ):
                        truck_id = self.truck_ids[t_idx]
                        action = f"LOAD{{{pkg_id},{truck_id}}}"
                        next_packages = packages[:p_idx] + ((None, t_idx),) + packages[p_idx + 1:]
                        successors.append((action, make_state(trucks, ferries, next_packages)))

        # 3. UNLOAD{pkg_id,truck_id} (goal unloads are handled by _forced_goal_unload)
        for p_idx in active_packages:
            _, pkg_truck = packages[p_idx]
            if pkg_truck is not None:
                truck_loc, _ = trucks[pkg_truck]
                if truck_loc is not None and self.can_unload_non_goal_at[truck_loc]:
                    pkg_id = self.package_ids[p_idx]
                    truck_id = self.truck_ids[pkg_truck]
                    action = f"UNLOAD{{{pkg_id},{truck_id}}}"
                    next_packages = packages[:p_idx] + ((truck_loc, None),) + packages[p_idx + 1:]
                    successors.append((action, make_state(trucks, ferries, next_packages)))

        # 4. BOARD{truck_id,ferry_id}: board trucks waiting at a port onto co-located ferries with spare slots.
        for t_idx in active_trucks:
            truck_loc, _ = trucks[t_idx]
            if truck_loc is not None and truck_loc in self.ports:
                truck_weight = truck_current_weights[t_idx]
                truck_id = self.truck_ids[t_idx]
                for f_idx in active_ferries:
                    if (
                        ferries[f_idx] == truck_loc
                        and ferry_truck_counts[f_idx] < self.ferry_max_trucks[f_idx]
                    ):
                        has_valid_dest = any(
                            dest_port != truck_loc
                            and self._can_visit_dead_end(t_idx, dest_port, truck_weight, packages)
                            for dest_port in self.ferry_served_ports[f_idx]
                        )
                        if not has_valid_dest:
                            continue
                        ferry_id = self.ferry_ids[f_idx]
                        action = f"BOARD{{{truck_id},{ferry_id}}}"
                        next_trucks = trucks[:t_idx] + ((None, f_idx),) + trucks[t_idx + 1:]
                        successors.append((action, make_state(next_trucks, ferries, packages)))

        # 5. SAIL{ferry_id,port1,port2}: move each ferry to another served port if an onboard or awaiting truck benefits.
        for f_idx in active_ferries:
            current_port = ferries[f_idx]
            ferry_id = self.ferry_ids[f_idx]
            is_empty_ferry = ferry_truck_counts[f_idx] == 0
            trucks_aboard = (
                [t_idx for t_idx in c_trucks if trucks[t_idx][1] == f_idx]
                if not is_empty_ferry
                else []
            )
            for next_port in self.ferry_served_ports[f_idx]:
                if next_port == current_port:
                    continue
                if is_empty_ferry and next_port not in locs_with_trucks:
                    continue
                if (
                    not is_empty_ferry
                    and self.is_dead_end[next_port]
                    and next_port not in locs_with_trucks
                    and not any(
                        self._can_visit_dead_end(
                            t_idx, next_port, truck_current_weights[t_idx], packages
                        )
                        for t_idx in trucks_aboard
                    )
                ):
                    continue
                action = f"SAIL{{{ferry_id},{current_port},{next_port}}}"
                next_ferries = ferries[:f_idx] + (next_port,) + ferries[f_idx + 1:]
                successors.append((action, make_state(trucks, next_ferries, packages)))

        # 6. DISEMBARK{truck_id,ferry_id}
        for t_idx in active_trucks:
            _, ferry_idx = trucks[t_idx]
            if ferry_idx is not None:
                truck_id = self.truck_ids[t_idx]
                ferry_id = self.ferry_ids[ferry_idx]
                docked_port = ferries[ferry_idx]
                action = f"DISEMBARK{{{truck_id},{ferry_id}}}"
                next_trucks = trucks[:t_idx] + ((docked_port, None),) + trucks[t_idx + 1:]
                successors.append((action, make_state(next_trucks, ferries, packages)))

        return successors

    def goal_test(self, state):
        """Return True iff every package sits unloaded at its goal location."""
        return state.packages == self.goal_packages

    @staticmethod
    def _min_trucks_bp(weights, max_cap):
        """1D bin-packing lower bound for minimum truckloads of capacity max_cap."""
        if not weights:
            return 0
        if len(weights) == 1:
            return 1
        total = sum(weights)
        if total <= max_cap:
            return 1

        min_w = min(weights)
        n_dedicated = 0
        rem_sum = 0
        n_big_rem = 0
        for w in weights:
            if w + min_w > max_cap:
                # Items unable to pair with even the lightest item each occupy a whole truck.
                n_dedicated += 1
            else:
                rem_sum += w
                if w + w > max_cap:
                    # Items strictly larger than half capacity cannot share a truck with each other.
                    n_big_rem += 1

        k_rem = (rem_sum + max_cap - 1) // max_cap
        if n_big_rem > k_rem:
            k_rem = n_big_rem
        return n_dedicated + k_rem

    @staticmethod
    def _min_trucks_needed(eff_weight_sum, raw_weights, max_cap, needs_bp):
        """Combine effective-weight ceiling with optional 1D bin-packing bound."""
        k = (eff_weight_sum + max_cap - 1) // max_cap
        if needs_bp and eff_weight_sum > max_cap and raw_weights:
            bp = LogisticsProblem._min_trucks_bp(raw_weights, max_cap)
            if bp > k:
                return bp
        return k

    @staticmethod
    def _apply_hetero_cut_bounds(
        max_cap,
        root_truck_caps,
        cap_thresholds,
        root_truck_bits,
        mask_b,
        undelivered_pkg_info,
        w_real_ab,
        w_real_ba,
        cap_sum_a,
        cap_sum_b,
        n_a_to_b,
        n_b_to_a,
    ):
        """Tighten cut crossing counts when component trucks have heterogeneous capacities."""
        # If local truck capacity on side A cannot hold outgoing A->B cargo, extra trucks must arrive B->A.
        if w_real_ab > cap_sum_a:
            min_extra_trips = (w_real_ab - cap_sum_a + max_cap - 1) // max_cap
            if min_extra_trips > n_b_to_a:
                n_b_to_a = min_extra_trips
        if w_real_ba > cap_sum_b:
            min_extra_trips = (w_real_ba - cap_sum_b + max_cap - 1) // max_cap
            if min_extra_trips > n_a_to_b:
                n_a_to_b = min_extra_trips

        # Repeat conservation for every truck-capacity threshold: only heavy trucks (> cap_limit) can carry heavy cargo.
        for cap_limit in cap_thresholds:
            heavy_w_ab = 0
            heavy_w_ba = 0
            for curr_bit, goal_bit, _, pkg_w, _ in undelivered_pkg_info:
                if pkg_w > cap_limit:
                    curr_in_b = bool(curr_bit & mask_b)
                    goal_in_b = bool(goal_bit & mask_b)
                    if not curr_in_b and goal_in_b:
                        heavy_w_ab += pkg_w
                    elif curr_in_b and not goal_in_b:
                        heavy_w_ba += pkg_w
            if heavy_w_ab > 0:
                heavy_cap_a = sum(
                    cap
                    for idx, cap in enumerate(root_truck_caps)
                    if not (root_truck_bits[idx] & mask_b) and cap > cap_limit
                )
                if heavy_w_ab > heavy_cap_a:
                    min_extra_trips = (heavy_w_ab - heavy_cap_a + max_cap - 1) // max_cap
                    if min_extra_trips > n_b_to_a:
                        n_b_to_a = min_extra_trips
            if heavy_w_ba > 0:
                heavy_cap_b = sum(
                    cap
                    for idx, cap in enumerate(root_truck_caps)
                    if (root_truck_bits[idx] & mask_b) and cap > cap_limit
                )
                if heavy_w_ba > heavy_cap_b:
                    min_extra_trips = (heavy_w_ba - heavy_cap_b + max_cap - 1) // max_cap
                    if min_extra_trips > n_a_to_b:
                        n_a_to_b = min_extra_trips

        return n_a_to_b, n_b_to_a

    def _eval_cut_crossings(
        self,
        masked_b,
        max_cap,
        num_trucks,
        root_truck_caps,
        cap_thresholds,
        root_truck_bits,
        undelivered_pkg_info,
        ground_pkg_mask,
        needs_bp,
        has_hetero,
    ):
        """Minimum required truck crossings (A->B plus B->A) across cut masked_b."""
        t_in_b = 0
        cap_sum_a = 0
        cap_sum_b = 0
        if has_hetero:
            for idx, t_bit in enumerate(root_truck_bits):
                cap = root_truck_caps[idx]
                if t_bit & masked_b:
                    t_in_b += 1
                    cap_sum_b += cap
                else:
                    cap_sum_a += cap
        else:
            for t_bit in root_truck_bits:
                if t_bit & masked_b:
                    t_in_b += 1
        t_in_a = num_trucks - t_in_b

        w_a_to_b = 0
        w_b_to_a = 0
        w_real_ab = 0
        w_real_ba = 0
        ws_ab = [] if needs_bp else None
        ws_ba = [] if needs_bp else None
        for curr_bit, goal_bit, eff_w, pkg_w, _ in undelivered_pkg_info:
            curr_in_b = bool(curr_bit & masked_b)
            goal_in_b = bool(goal_bit & masked_b)
            if not curr_in_b and goal_in_b:
                w_a_to_b += eff_w
                w_real_ab += pkg_w
                if needs_bp:
                    ws_ab.append(pkg_w)
            elif curr_in_b and not goal_in_b:
                w_b_to_a += eff_w
                w_real_ba += pkg_w
                if needs_bp:
                    ws_ba.append(pkg_w)

        min_trucks_needed = self._min_trucks_needed
        k_a_to_b = min_trucks_needed(w_a_to_b, ws_ab, max_cap, needs_bp)
        k_b_to_a = min_trucks_needed(w_b_to_a, ws_ba, max_cap, needs_bp)

        # Even if a ground package delivers locally, a side with zero trucks requires one truck to cross into it.
        if k_a_to_b == 0 and t_in_b == 0 and (ground_pkg_mask & masked_b):
            k_a_to_b = 1
        if k_b_to_a == 0 and t_in_a == 0 and (ground_pkg_mask & ~masked_b):
            k_b_to_a = 1

        # Flow conservation: outgoing trips k_b_to_a can exceed local trucks t_in_b only via incoming trips.
        n_a_to_b = k_a_to_b if k_a_to_b >= k_b_to_a - t_in_b else k_b_to_a - t_in_b
        n_b_to_a = k_b_to_a if k_b_to_a >= k_a_to_b - t_in_a else k_a_to_b - t_in_a

        if has_hetero:
            n_a_to_b, n_b_to_a = self._apply_hetero_cut_bounds(
                max_cap,
                root_truck_caps,
                cap_thresholds,
                root_truck_bits,
                masked_b,
                undelivered_pkg_info,
                w_real_ab,
                w_real_ba,
                cap_sum_a,
                cap_sum_b,
                n_a_to_b,
                n_b_to_a,
            )

        return n_a_to_b + n_b_to_a

    def _h_bridge_flow_comp(
        self,
        c_idx,
        max_cap,
        root_trucks,
        root_truck_bits,
        undelivered_pkg_info,
        ground_pkg_mask,
        active_mask,
    ):
        """Integer Bridge-Flow lower bound across all bridge road edges in component c_idx."""
        bridge_masks = self.comp_bridge_masks[c_idx]
        if not bridge_masks:
            return 0

        num_trucks = len(root_truck_bits)
        total_crossings = 0
        prev_masked = -1
        prev_crossings = 0
        needs_bp = self.comp_needs_bp[c_idx]
        has_hetero = self.comp_has_hetero[c_idx]
        root_truck_caps = (
            [self.truck_max_weights[t] for t in root_trucks] if has_hetero else None
        )
        cap_thresholds = self.comp_cap_thresholds[c_idx]
        min_trucks_needed = self._min_trucks_needed

        # Note: cut evaluation below is intentionally kept inline rather than calling _eval_cut_crossings
        # because this hot inner loop executes across every bridge mask on every expanded state.
        for mask_b in bridge_masks:
            masked_b = mask_b & active_mask
            # Reuse the previous crossing count when inactive bridge subtrees induce the same active cut.
            if masked_b == prev_masked:
                total_crossings += prev_crossings
                continue

            t_in_b = 0
            cap_sum_a = 0
            cap_sum_b = 0
            if has_hetero:
                for idx, t_bit in enumerate(root_truck_bits):
                    cap = root_truck_caps[idx]
                    if t_bit & masked_b:
                        t_in_b += 1
                        cap_sum_b += cap
                    else:
                        cap_sum_a += cap
            else:
                for t_bit in root_truck_bits:
                    if t_bit & masked_b:
                        t_in_b += 1
            t_in_a = num_trucks - t_in_b

            w_a_to_b = 0
            w_b_to_a = 0
            w_real_ab = 0
            w_real_ba = 0
            ws_ab = [] if needs_bp else None
            ws_ba = [] if needs_bp else None
            for curr_bit, goal_bit, eff_w, pkg_w, _ in undelivered_pkg_info:
                curr_in_b = bool(curr_bit & masked_b)
                goal_in_b = bool(goal_bit & masked_b)
                if not curr_in_b and goal_in_b:
                    w_a_to_b += eff_w
                    w_real_ab += pkg_w
                    if needs_bp:
                        ws_ab.append(pkg_w)
                elif curr_in_b and not goal_in_b:
                    w_b_to_a += eff_w
                    w_real_ba += pkg_w
                    if needs_bp:
                        ws_ba.append(pkg_w)

            k_a_to_b = min_trucks_needed(w_a_to_b, ws_ab, max_cap, needs_bp)
            k_b_to_a = min_trucks_needed(w_b_to_a, ws_ba, max_cap, needs_bp)

            if k_a_to_b == 0 and t_in_b == 0 and (ground_pkg_mask & masked_b):
                k_a_to_b = 1
            if k_b_to_a == 0 and t_in_a == 0 and (ground_pkg_mask & ~masked_b):
                k_b_to_a = 1

            n_a_to_b = k_a_to_b if k_a_to_b >= k_b_to_a - t_in_b else k_b_to_a - t_in_b
            n_b_to_a = k_b_to_a if k_b_to_a >= k_a_to_b - t_in_a else k_a_to_b - t_in_a

            if has_hetero:
                n_a_to_b, n_b_to_a = self._apply_hetero_cut_bounds(
                    max_cap,
                    root_truck_caps,
                    cap_thresholds,
                    root_truck_bits,
                    masked_b,
                    undelivered_pkg_info,
                    w_real_ab,
                    w_real_ba,
                    cap_sum_a,
                    cap_sum_b,
                    n_a_to_b,
                    n_b_to_a,
                )

            prev_masked = masked_b
            prev_crossings = n_a_to_b + n_b_to_a
            total_crossings += prev_crossings

        return total_crossings

    def _h_island_ferry_comp(
        self, c_idx, max_cap, root_trucks, trucks, ferries, packages
    ):
        """Integer Island-Cut / Ferry-Flow lower bound for multi-island components."""
        comp_islands = self.comp_islands[c_idx]
        if len(comp_islands) < 2:
            return 0

        island_id = self.island_id
        effective_pkg_weights = self.effective_pkg_weights
        package_weights = self.package_weights
        truck_max_weights = self.truck_max_weights
        needs_bp = self.comp_needs_bp[c_idx]
        # Skip hetero bounds when sea-bridges exist so _eval_ferry_bundles_comp covers exact cut capacity.
        has_hetero = self.comp_has_hetero[c_idx] and not self.comp_ferry_bridges[c_idx]
        cap_thresholds = self.comp_cap_thresholds[c_idx]
        min_trucks_needed = self._min_trucks_needed

        # Track both grounded trucks on each island and trucks physically at the island (ground + docked ferry).
        ground_trucks_by_island = {}
        phys_trucks_by_island = {}
        t_aboard_total = 0
        if has_hetero:
            cap_on = {}
            cap_phys = {}
            ground_caps_by_island = {}
            phys_caps_by_island = {}
        for t_idx in root_trucks:
            t_loc, t_ferry = trucks[t_idx]
            if t_loc is not None:
                island = island_id[t_loc]
                ground_trucks_by_island[island] = ground_trucks_by_island.get(island, 0) + 1
                phys_trucks_by_island[island] = phys_trucks_by_island.get(island, 0) + 1
                if has_hetero:
                    cap = truck_max_weights[t_idx]
                    cap_on[island] = cap_on.get(island, 0) + cap
                    cap_phys[island] = cap_phys.get(island, 0) + cap
                    ground_caps_by_island.setdefault(island, []).append(cap)
                    phys_caps_by_island.setdefault(island, []).append(cap)
            else:
                t_aboard_total += 1
                island = island_id[ferries[t_ferry]]
                phys_trucks_by_island[island] = phys_trucks_by_island.get(island, 0) + 1
                if has_hetero:
                    cap = truck_max_weights[t_idx]
                    cap_phys[island] = cap_phys.get(island, 0) + cap
                    phys_caps_by_island.setdefault(island, []).append(cap)

        ferries_by_island = {}
        for f_idx in self.comp_ferries[c_idx]:
            island = island_id[ferries[f_idx]]
            ferries_by_island[island] = ferries_by_island.get(island, 0) + 1

        w_out_ground = {}
        w_out_phys = {}
        w_in_disembark = {}
        w_in_sail = {}
        if needs_bp:
            ws_out_ground = {}
            ws_out_phys = {}
            ws_in_disembark = {}
            ws_in_sail = {}
        if has_hetero:
            w_real_out_ground = {}
            w_real_out_phys = {}
            out_pkgs_by_island = {}
        has_ground_pkg = set()

        for p_idx in self.comp_packages[c_idx]:
            pkg_loc, pkg_truck = packages[p_idx]
            goal_loc = self.goal_packages[p_idx][0]
            if pkg_loc == goal_loc:
                continue

            eff_w = effective_pkg_weights[p_idx]
            pkg_w = package_weights[p_idx]
            goal_isl = island_id[goal_loc]

            if pkg_loc is not None:
                curr_isl = island_id[pkg_loc]
                has_ground_pkg.add(curr_isl)
                on_ferry = False
            else:
                t_loc, t_ferry = trucks[pkg_truck]
                if t_loc is not None:
                    curr_isl = island_id[t_loc]
                    on_ferry = False
                else:
                    curr_isl = island_id[ferries[t_ferry]]
                    on_ferry = True

            if on_ferry:
                # Even if docked at its destination island, an aboard package must still disembark.
                w_in_disembark[goal_isl] = w_in_disembark.get(goal_isl, 0) + eff_w
                if needs_bp:
                    ws_in_disembark.setdefault(goal_isl, []).append(pkg_w)
                if curr_isl != goal_isl:
                    w_out_phys[curr_isl] = w_out_phys.get(curr_isl, 0) + eff_w
                    w_in_sail[goal_isl] = w_in_sail.get(goal_isl, 0) + eff_w
                    if needs_bp:
                        ws_out_phys.setdefault(curr_isl, []).append(pkg_w)
                        ws_in_sail.setdefault(goal_isl, []).append(pkg_w)
                    if has_hetero:
                        w_real_out_phys[curr_isl] = w_real_out_phys.get(curr_isl, 0) + pkg_w
                        out_pkgs_by_island.setdefault(curr_isl, []).append((pkg_w, True))
            elif curr_isl != goal_isl:
                w_out_ground[curr_isl] = w_out_ground.get(curr_isl, 0) + eff_w
                w_out_phys[curr_isl] = w_out_phys.get(curr_isl, 0) + eff_w
                w_in_disembark[goal_isl] = w_in_disembark.get(goal_isl, 0) + eff_w
                w_in_sail[goal_isl] = w_in_sail.get(goal_isl, 0) + eff_w
                if needs_bp:
                    ws_out_ground.setdefault(curr_isl, []).append(pkg_w)
                    ws_out_phys.setdefault(curr_isl, []).append(pkg_w)
                    ws_in_disembark.setdefault(goal_isl, []).append(pkg_w)
                    ws_in_sail.setdefault(goal_isl, []).append(pkg_w)
                if has_hetero:
                    w_real_out_ground[curr_isl] = w_real_out_ground.get(curr_isl, 0) + pkg_w
                    w_real_out_phys[curr_isl] = w_real_out_phys.get(curr_isl, 0) + pkg_w
                    out_pkgs_by_island.setdefault(curr_isl, []).append((pkg_w, False))

        sum_k_leave = 0
        sum_n_enter = 0
        sum_s_out = 0
        sum_s_arrive = 0

        # Sum required truck boards/disembarks and ferry sails across every island cut.
        for island in comp_islands:
            k_leave = min_trucks_needed(
                w_out_ground.get(island, 0),
                ws_out_ground.get(island) if needs_bp else None,
                max_cap,
                needs_bp,
            )
            k_enter = min_trucks_needed(
                w_in_disembark.get(island, 0),
                ws_in_disembark.get(island) if needs_bp else None,
                max_cap,
                needs_bp,
            )
            ground_trucks_here = ground_trucks_by_island.get(island, 0)
            if k_enter == 0 and ground_trucks_here == 0 and island in has_ground_pkg:
                k_enter = 1
            n_enter = (
                k_enter
                if k_enter >= k_leave - ground_trucks_here
                else k_leave - ground_trucks_here
            )

            k_sail_out = min_trucks_needed(
                w_out_phys.get(island, 0),
                ws_out_phys.get(island) if needs_bp else None,
                max_cap,
                needs_bp,
            )
            k_sail_in = min_trucks_needed(
                w_in_sail.get(island, 0),
                ws_in_sail.get(island) if needs_bp else None,
                max_cap,
                needs_bp,
            )
            phys_trucks_here = phys_trucks_by_island.get(island, 0)
            if k_sail_in == 0 and phys_trucks_here == 0 and island in has_ground_pkg:
                k_sail_in = 1
            n_sail_in = (
                k_sail_in
                if k_sail_in >= k_sail_out - phys_trucks_here
                else k_sail_out - phys_trucks_here
            )

            if has_hetero:
                cap_on_isl = cap_on.get(island, 0)
                raw_out_ground = w_real_out_ground.get(island, 0)
                if raw_out_ground > cap_on_isl:
                    min_extra_trips = (raw_out_ground - cap_on_isl + max_cap - 1) // max_cap
                    if min_extra_trips > n_enter:
                        n_enter = min_extra_trips
                cap_phys_isl = cap_phys.get(island, 0)
                raw_out_phys = w_real_out_phys.get(island, 0)
                if raw_out_phys > cap_phys_isl:
                    min_extra_trips = (raw_out_phys - cap_phys_isl + max_cap - 1) // max_cap
                    if min_extra_trips > n_sail_in:
                        n_sail_in = min_extra_trips
                island_out_pkgs = out_pkgs_by_island.get(island)
                if island_out_pkgs:
                    ground_caps_here = ground_caps_by_island.get(island, ())
                    phys_caps_here = phys_caps_by_island.get(island, ())
                    # Nested threshold scan: verify local heavy-truck capacity meets outgoing heavy cargo.
                    for cap_limit in cap_thresholds:
                        heavy_out_ground = 0
                        heavy_out_phys = 0
                        for pkg_w, pkg_on_ferry in island_out_pkgs:
                            if pkg_w > cap_limit:
                                heavy_out_phys += pkg_w
                                if not pkg_on_ferry:
                                    heavy_out_ground += pkg_w
                        if heavy_out_ground > 0:
                            heavy_cap_ground = sum(c for c in ground_caps_here if c > cap_limit)
                            if heavy_out_ground > heavy_cap_ground:
                                min_extra_trips = (
                                    heavy_out_ground - heavy_cap_ground + max_cap - 1
                                ) // max_cap
                                if min_extra_trips > n_enter:
                                    n_enter = min_extra_trips
                        if heavy_out_phys > 0:
                            heavy_cap_phys = sum(c for c in phys_caps_here if c > cap_limit)
                            if heavy_out_phys > heavy_cap_phys:
                                min_extra_trips = (
                                    heavy_out_phys - heavy_cap_phys + max_cap - 1
                                ) // max_cap
                                if min_extra_trips > n_sail_in:
                                    n_sail_in = min_extra_trips

            sum_k_leave += k_leave
            sum_n_enter += n_enter

            max_ferry_cap = self.island_max_ferry_cap[island]
            sails_out = (k_sail_out + max_ferry_cap - 1) // max_ferry_cap
            sails_in = (n_sail_in + max_ferry_cap - 1) // max_ferry_cap
            sails_needed_for_out = sails_out - ferries_by_island.get(island, 0)
            sails_arrive = (
                sails_in if sails_in >= sails_needed_for_out else sails_needed_for_out
            )
            sum_s_out += sails_out
            sum_s_arrive += sails_arrive

        min_disembarks = sum_n_enter
        min_boards = sum_k_leave
        if sum_n_enter - t_aboard_total > min_boards:
            min_boards = sum_n_enter - t_aboard_total
        min_sails = sum_s_out if sum_s_out >= sum_s_arrive else sum_s_arrive

        return min_boards + min_disembarks + 3 * min_sails

    def _eval_ferry_bundles_comp(
        self,
        c_idx,
        bundles,
        max_cap,
        root_trucks,
        root_truck_bits,
        undelivered_pkg_info,
        ground_pkg_mask,
        trucks,
        ferries,
    ):
        """Integer Ferry-Cut lower bound summed over a family of disjoint ferry
        cut bundles in component c_idx (counts BOARD, DISEMBARK, and SAIL).
        """
        if not bundles:
            return 0

        num_trucks = len(root_trucks)
        total_ferry_cost = 0
        needs_bp = self.comp_needs_bp[c_idx]
        has_hetero = self.comp_has_hetero[c_idx]
        root_truck_caps = (
            [self.truck_max_weights[t] for t in root_trucks] if has_hetero else None
        )
        cap_thresholds = self.comp_cap_thresholds[c_idx]
        min_trucks_needed = self._min_trucks_needed

        # For each disjoint ferry cut (bundle_ferries across A|B), tally ferries, trucks, and cargo crossing it.
        for bundle_ferries, mask_b, max_k in bundles:
            ferries_in_b = 0
            for f_idx in bundle_ferries:
                if (1 << ferries[f_idx]) & mask_b:
                    ferries_in_b += 1
            ferries_in_a = len(bundle_ferries) - ferries_in_b

            t_phys_b = 0
            t_ground_b = 0
            t_ground_a = 0
            t_aboard_bundle = 0
            cap_sum_a = 0
            cap_sum_b = 0
            for idx, t_idx in enumerate(root_trucks):
                in_b = bool(root_truck_bits[idx] & mask_b)
                if in_b:
                    t_phys_b += 1
                    if has_hetero:
                        cap_sum_b += root_truck_caps[idx]
                elif has_hetero:
                    cap_sum_a += root_truck_caps[idx]
                t_ferry = trucks[t_idx][1]
                if t_ferry is not None and t_ferry in bundle_ferries:
                    t_aboard_bundle += 1
                elif in_b:
                    t_ground_b += 1
                else:
                    t_ground_a += 1
            t_phys_a = num_trucks - t_phys_b

            w_sail_ab = 0
            w_sail_ba = 0
            w_real_ab = 0
            w_real_ba = 0
            w_board_ab = 0
            w_board_ba = 0
            w_dis_b = 0
            w_dis_a = 0
            if needs_bp:
                raw_sail_ab, raw_sail_ba, raw_board_ab, raw_board_ba, raw_dis_b, raw_dis_a = (
                    [],
                    [],
                    [],
                    [],
                    [],
                    [],
                )
            else:
                raw_sail_ab = raw_sail_ba = raw_board_ab = raw_board_ba = raw_dis_b = raw_dis_a = None

            for curr_bit, goal_bit, eff_w, pkg_w, pkg_ferry in undelivered_pkg_info:
                curr_in_b = bool(curr_bit & mask_b)
                goal_in_b = bool(goal_bit & mask_b)
                on_bundle = pkg_ferry is not None and pkg_ferry in bundle_ferries
                if not curr_in_b and goal_in_b:
                    w_sail_ab += eff_w
                    w_real_ab += pkg_w
                    w_dis_b += eff_w
                    if needs_bp:
                        raw_sail_ab.append(pkg_w)
                        raw_dis_b.append(pkg_w)
                    if not on_bundle:
                        w_board_ab += eff_w
                        if needs_bp:
                            raw_board_ab.append(pkg_w)
                elif curr_in_b and not goal_in_b:
                    w_sail_ba += eff_w
                    w_real_ba += pkg_w
                    w_dis_a += eff_w
                    if needs_bp:
                        raw_sail_ba.append(pkg_w)
                        raw_dis_a.append(pkg_w)
                    if not on_bundle:
                        w_board_ba += eff_w
                        if needs_bp:
                            raw_board_ba.append(pkg_w)
                elif on_bundle:
                    # A package already aboard this ferry bundle must still disembark on its destination side.
                    if goal_in_b:
                        w_dis_b += eff_w
                        if needs_bp:
                            raw_dis_b.append(pkg_w)
                    else:
                        w_dis_a += eff_w
                        if needs_bp:
                            raw_dis_a.append(pkg_w)

            k_sail_ab = min_trucks_needed(w_sail_ab, raw_sail_ab, max_cap, needs_bp)
            k_sail_ba = min_trucks_needed(w_sail_ba, raw_sail_ba, max_cap, needs_bp)
            k_board_ab = min_trucks_needed(w_board_ab, raw_board_ab, max_cap, needs_bp)
            k_board_ba = min_trucks_needed(w_board_ba, raw_board_ba, max_cap, needs_bp)
            k_dis_b = min_trucks_needed(w_dis_b, raw_dis_b, max_cap, needs_bp)
            k_dis_a = min_trucks_needed(w_dis_a, raw_dis_a, max_cap, needs_bp)

            if k_sail_ab == 0 and t_phys_b == 0 and (ground_pkg_mask & mask_b):
                k_sail_ab = 1
            if k_sail_ba == 0 and t_phys_a == 0 and (ground_pkg_mask & ~mask_b):
                k_sail_ba = 1

            n_sail_ab = k_sail_ab if k_sail_ab >= k_sail_ba - t_phys_b else k_sail_ba - t_phys_b
            n_sail_ba = k_sail_ba if k_sail_ba >= k_sail_ab - t_phys_a else k_sail_ab - t_phys_a

            if has_hetero:
                n_sail_ab, n_sail_ba = self._apply_hetero_cut_bounds(
                    max_cap,
                    root_truck_caps,
                    cap_thresholds,
                    root_truck_bits,
                    mask_b,
                    undelivered_pkg_info,
                    w_real_ab,
                    w_real_ba,
                    cap_sum_a,
                    cap_sum_b,
                    n_sail_ab,
                    n_sail_ba,
                )

            raw_sails_ab = (n_sail_ab + max_k - 1) // max_k
            raw_sails_ba = (n_sail_ba + max_k - 1) // max_k
            sails_a_to_b = (
                raw_sails_ab if raw_sails_ab >= raw_sails_ba - ferries_in_b else raw_sails_ba - ferries_in_b
            )
            sails_b_to_a = (
                raw_sails_ba if raw_sails_ba >= raw_sails_ab - ferries_in_a else raw_sails_ab - ferries_in_a
            )
            min_sails = sails_a_to_b + sails_b_to_a

            if k_dis_b == 0 and t_ground_b == 0 and (ground_pkg_mask & mask_b):
                k_dis_b = 1
            if k_dis_a == 0 and t_ground_a == 0 and (ground_pkg_mask & ~mask_b):
                k_dis_a = 1
            disembarks_b = k_dis_b if k_dis_b >= k_board_ba - t_ground_b else k_board_ba - t_ground_b
            disembarks_a = k_dis_a if k_dis_a >= k_board_ab - t_ground_a else k_board_ab - t_ground_a
            min_disembarks = disembarks_a + disembarks_b
            if n_sail_ab + n_sail_ba > min_disembarks:
                min_disembarks = n_sail_ab + n_sail_ba

            min_boards = k_board_ab + k_board_ba
            if min_disembarks - t_aboard_bundle > min_boards:
                min_boards = min_disembarks - t_aboard_bundle

            total_ferry_cost += min_boards + min_disembarks + 3 * min_sails

        return total_ferry_cost

    def _h_mst_comp(self, to_visit, root_trucks, trucks, ferries):
        """Minimum Spanning Forest cost connecting all must-visit locations in a
        component to capable truck positions via Prim's algorithm over shared_dist.
        """
        if not to_visit or not root_trucks:
            return 0

        shared_dist = self.shared_dist
        shared_ferry_dist = self.shared_ferry_dist
        root_rows = []
        for t_idx in root_trucks:
            t_loc, t_ferry = trucks[t_idx]
            if t_loc is not None:
                root_rows.append(shared_dist[t_loc])
            else:
                root_rows.append(shared_ferry_dist[t_ferry][ferries[t_ferry]])

        # Seed Prim's key array with the shortest distance from any capable truck to each required stop.
        remaining = list(to_visit)
        min_dist_to_reached = {}
        for stop in remaining:
            best = float("inf")
            for row in root_rows:
                d = row[stop]
                if d < best:
                    best = d
            min_dist_to_reached[stop] = best

        mst_cost = 0.0
        inf = float("inf")
        # Prim's main loop: repeatedly pick the closest unreached stop, swap-pop it out, and relax neighbors.
        while remaining:
            best_idx = 0
            closest_stop = remaining[0]
            best_d = min_dist_to_reached[closest_stop]
            for i in range(1, len(remaining)):
                stop = remaining[i]
                d = min_dist_to_reached[stop]
                if d < best_d:
                    best_d = d
                    closest_stop = stop
                    best_idx = i

            if best_d == inf:
                break

            mst_cost += best_d
            remaining[best_idx] = remaining[-1]
            remaining.pop()

            row = shared_dist[closest_stop]
            for stop in remaining:
                step_dist = row[stop]
                if step_dist < min_dist_to_reached[stop]:
                    min_dist_to_reached[stop] = step_dist

        return int(mst_cost)

    def _eval_comp_h(self, c_idx, trucks, ferries, packages):
        """Evaluate (comp_load_unload, comp_move_lb) for connected component c_idx."""
        c_pkgs = self.comp_packages[c_idx]
        if not c_pkgs:
            return 0, 0

        c_trucks = self.comp_trucks[c_idx]
        max_cap = self.comp_max_truck_cap[c_idx]
        has_bridges = bool(self.comp_bridge_masks[c_idx])
        inf = float("inf")

        dist = self.dist
        shared_dist = self.shared_dist
        ferry_dist = self.ferry_dist
        shared_ferry_dist = self.shared_ferry_dist
        if has_bridges:
            nb_shared_dist = self.nb_shared_dist
            nb_shared_ferry_dist = self.nb_shared_ferry_dist
        goal_packages = self.goal_packages
        package_weights = self.package_weights
        effective_pkg_weights = self.effective_pkg_weights
        truck_max_weights = self.truck_max_weights
        truck_local_idx = self.truck_local_idx

        num_c_trucks = len(c_trucks)
        t_curr_locs = [0] * num_c_trucks
        t_dist_rows = [None] * num_c_trucks
        t_shared_rows = [None] * num_c_trucks
        t_nb_shared_rows = [None] * num_c_trucks if has_bridges else None
        t_loaded_eff = [0] * num_c_trucks

        for local_t, t_idx in enumerate(c_trucks):
            t_loc, t_ferry = trucks[t_idx]
            if t_loc is not None:
                t_curr_locs[local_t] = t_loc
                t_dist_rows[local_t] = dist[t_loc]
                t_shared_rows[local_t] = shared_dist[t_loc]
                if has_bridges:
                    t_nb_shared_rows[local_t] = nb_shared_dist[t_loc]
            else:
                cur_p = ferries[t_ferry]
                t_curr_locs[local_t] = cur_p
                t_dist_rows[local_t] = ferry_dist[t_ferry][cur_p]
                t_shared_rows[local_t] = shared_ferry_dist[t_ferry][cur_p]
                if has_bridges:
                    t_nb_shared_rows[local_t] = nb_shared_ferry_dist[t_ferry][cur_p]

        for p_idx in c_pkgs:
            pkg_truck = packages[p_idx][1]
            if pkg_truck is not None:
                t_loaded_eff[truck_local_idx[pkg_truck]] += effective_pkg_weights[p_idx]

        comp_load_unload = 0
        max_single_pkg_move = 0
        weighted_dist_sum = 0.0
        nb_weighted_dist_sum = 0.0
        to_visit = set()
        min_active_weight = inf

        out_weight_by_loc = {}
        in_weight_by_loc = {}
        undelivered_goals = set()
        undelivered_pkg_info = []
        ground_pkg_mask = 0
        active_mask = 0

        # Scan undelivered packages to tally LOAD/UNLOAD counts, single-package bottlenecks, and weighted flow sums.
        for p_idx in c_pkgs:
            pkg_loc, pkg_truck = packages[p_idx]
            goal_loc = goal_packages[p_idx][0]

            if pkg_loc == goal_loc:
                continue

            pkg_w = package_weights[p_idx]
            if pkg_w < min_active_weight:
                min_active_weight = pkg_w
            eff_w = effective_pkg_weights[p_idx]
            goal_bit = 1 << goal_loc
            to_visit.add(goal_loc)
            undelivered_goals.add(goal_loc)
            in_weight_by_loc[goal_loc] = in_weight_by_loc.get(goal_loc, 0) + eff_w

            if pkg_truck is not None:
                comp_load_unload += 1
                local_t = truck_local_idx[pkg_truck]
                move_cost = t_dist_rows[local_t][goal_loc]
                shared_move = t_shared_rows[local_t][goal_loc]
                if shared_move < inf:
                    weighted_dist_sum += eff_w * shared_move
                if has_bridges:
                    nb_shared_move = t_nb_shared_rows[local_t][goal_loc]
                    if nb_shared_move < inf:
                        nb_weighted_dist_sum += eff_w * nb_shared_move

                curr_loc = t_curr_locs[local_t]
                pkg_ferry = trucks[pkg_truck][1]
            else:
                comp_load_unload += 2
                to_visit.add(pkg_loc)
                out_weight_by_loc[pkg_loc] = out_weight_by_loc.get(pkg_loc, 0) + eff_w

                # Inner scan finds the nearest capable truck that can pick up this ground package.
                closest_truck_to_pkg = inf
                for local_t, t_idx in enumerate(c_trucks):
                    if truck_max_weights[t_idx] >= pkg_w:
                        d = t_dist_rows[local_t][pkg_loc]
                        if d < closest_truck_to_pkg:
                            closest_truck_to_pkg = d
                move_cost = closest_truck_to_pkg + dist[pkg_loc][goal_loc]
                d_shared = shared_dist[pkg_loc][goal_loc]
                if d_shared < inf:
                    weighted_dist_sum += eff_w * d_shared
                if has_bridges:
                    d_nb_shared = nb_shared_dist[pkg_loc][goal_loc]
                    if d_nb_shared < inf:
                        nb_weighted_dist_sum += eff_w * d_nb_shared

                curr_loc = pkg_loc
                pkg_ferry = None
                ground_pkg_mask |= 1 << pkg_loc

            curr_bit = 1 << curr_loc
            active_mask |= curr_bit | goal_bit
            undelivered_pkg_info.append((curr_bit, goal_bit, eff_w, pkg_w, pkg_ferry))

            if move_cost < inf and move_cost > max_single_pkg_move:
                max_single_pkg_move = move_cost

        if not to_visit:
            return comp_load_unload, 0

        # Empty-capacity repositioning lower bound at pickup locations:
        # whenever outgoing demand exceeds incoming packages + local spare capacity, empty truck capacity must drive in.
        deficits = []
        if out_weight_by_loc:
            empty_by_loc = {}
            for local_t, t_idx in enumerate(c_trucks):
                t_loc = trucks[t_idx][0]
                if t_loc is not None:
                    empty_by_loc[t_loc] = empty_by_loc.get(t_loc, 0) + (
                        max_cap - t_loaded_eff[local_t]
                    )
            for u, w_out in out_weight_by_loc.items():
                deficit = w_out - in_weight_by_loc.get(u, 0) - empty_by_loc.get(u, 0)
                if deficit > 0:
                    deficits.append((u, deficit))
                    min_in_dist = inf
                    min_nb_in_dist = inf
                    # Check nearest arriving spare capacity from other trucks or post-delivery stops.
                    for local_t, t_idx in enumerate(c_trucks):
                        if trucks[t_idx][0] != u:
                            d = t_shared_rows[local_t][u]
                            if d < min_in_dist:
                                min_in_dist = d
                            if has_bridges:
                                nb_d = t_nb_shared_rows[local_t][u]
                                if nb_d < min_nb_in_dist:
                                    min_nb_in_dist = nb_d
                    for g in undelivered_goals:
                        if g != u:
                            d = shared_dist[g][u]
                            if d < min_in_dist:
                                min_in_dist = d
                            if has_bridges:
                                nb_d = nb_shared_dist[g][u]
                                if nb_d < min_nb_in_dist:
                                    min_nb_in_dist = nb_d
                    if min_in_dist < inf:
                        weighted_dist_sum += deficit * min_in_dist
                    if has_bridges and min_nb_in_dist < inf:
                        nb_weighted_dist_sum += deficit * min_nb_in_dist

        h_cap = int(weighted_dist_sum // max_cap)
        h_nb_cap = int(nb_weighted_dist_sum // max_cap) if has_bridges else h_cap

        # Filter out empty trucks that cannot carry even the lightest active package.
        root_trucks = []
        root_truck_bits = []
        for local_t, t_idx in enumerate(c_trucks):
            if t_loaded_eff[local_t] > 0 or truck_max_weights[t_idx] >= min_active_weight:
                root_trucks.append(t_idx)
                t_bit = 1 << t_curr_locs[local_t]
                root_truck_bits.append(t_bit)
                active_mask |= t_bit

        h_mst = 0 if self.comp_is_pure_tree[c_idx] else self._h_mst_comp(
            to_visit, root_trucks, trucks, ferries
        )

        # Edge-disjoint partition Split 1: bridge roads (charged in h_bridge).
        h_bridge = (
            self._h_bridge_flow_comp(
                c_idx,
                max_cap,
                root_trucks,
                root_truck_bits,
                undelivered_pkg_info,
                ground_pkg_mask,
                active_mask,
            )
            if has_bridges
            else 0
        )

        # Edge-disjoint partition Split 2: ferries (island cuts, sea-bridge cuts, and BFS island layers).
        h_island_ferry = self._h_island_ferry_comp(
            c_idx, max_cap, root_trucks, trucks, ferries, packages
        )
        ferry_bridges = self.comp_ferry_bridges[c_idx]
        h_ferry_bridge = (
            self._eval_ferry_bundles_comp(
                c_idx,
                ferry_bridges,
                max_cap,
                root_trucks,
                root_truck_bits,
                undelivered_pkg_info,
                ground_pkg_mask,
                trucks,
                ferries,
            )
            if ferry_bridges
            else 0
        )
        h_island_layer_ferry = 0
        island_layer_families = self.comp_island_layer_families[c_idx]
        if island_layer_families:
            for fam in island_layer_families:
                cand_island_layer = self._eval_ferry_bundles_comp(
                    c_idx,
                    fam,
                    max_cap,
                    root_trucks,
                    root_truck_bits,
                    undelivered_pkg_info,
                    ground_pkg_mask,
                    trucks,
                    ferries,
                )
                if cand_island_layer > h_island_layer_ferry:
                    h_island_layer_ferry = cand_island_layer

        ferry_part = h_island_ferry if h_island_ferry >= h_ferry_bridge else h_ferry_bridge
        if h_island_layer_ferry > ferry_part:
            ferry_part = h_island_layer_ferry

        # Edge-disjoint partition Split 3: non-bridge roads (additive with bridge and ferry bounds).
        h_nb_road = 0
        if (
            self.comp_has_nb_roads[c_idx]
            and ferry_part > 0
            and (active_mask & self.comp_nb_road_nonzero_mask[c_idx])
        ):
            nb_road_dist = self.nb_road_dist
            nb_road_single = 0
            nb_road_weighted_sum = 0
            # Sum non-bridge-road distance lower bounds across packages (matching loaded vs ground cases).
            for p_idx in c_pkgs:
                pkg_loc, pkg_truck = packages[p_idx]
                goal_loc = goal_packages[p_idx][0]
                if pkg_loc == goal_loc:
                    continue
                eff_w = effective_pkg_weights[p_idx]
                if pkg_truck is not None:
                    curr_loc = t_curr_locs[truck_local_idx[pkg_truck]]
                    d_pkg = nb_road_dist[curr_loc][goal_loc]
                    if d_pkg < inf:
                        nb_road_weighted_sum += eff_w * d_pkg
                else:
                    pkg_w = package_weights[p_idx]
                    best_t = inf
                    for local_t, t_idx in enumerate(c_trucks):
                        if truck_max_weights[t_idx] >= pkg_w:
                            d = nb_road_dist[t_curr_locs[local_t]][pkg_loc]
                            if d < best_t:
                                best_t = d
                    d_road = nb_road_dist[pkg_loc][goal_loc]
                    if d_road < inf:
                        nb_road_weighted_sum += eff_w * d_road
                    d_pkg = best_t + d_road
                if d_pkg < inf and d_pkg > nb_road_single:
                    nb_road_single = d_pkg

            # Add non-bridge-road incoming movement needed to cover pickup capacity deficits.
            for u, deficit in deficits:
                min_nb_road_in = inf
                for local_t, t_idx in enumerate(c_trucks):
                    if trucks[t_idx][0] != u:
                        d = nb_road_dist[t_curr_locs[local_t]][u]
                        if d < min_nb_road_in:
                            min_nb_road_in = d
                for g in undelivered_goals:
                    if g != u:
                        d = nb_road_dist[g][u]
                        if d < min_nb_road_in:
                            min_nb_road_in = d
                if min_nb_road_in < inf:
                    nb_road_weighted_sum += deficit * min_nb_road_in

            nb_road_cap = int(nb_road_weighted_sum // max_cap)
            h_nb_road = nb_road_single if nb_road_single >= nb_road_cap else nb_road_cap

        nb_road_zones = self.comp_nb_road_zones[c_idx]
        set3_zones = self.comp_set3_zones[c_idx]
        h_set3_layers = 0
        if nb_road_zones or set3_zones:
            num_root_trucks = len(root_trucks)
            needs_bp = self.comp_needs_bp[c_idx]
            has_hetero = self.comp_has_hetero[c_idx]
            root_truck_caps = (
                [truck_max_weights[t] for t in root_trucks] if has_hetero else None
            )
            cap_thresholds = self.comp_cap_thresholds[c_idx]
            eval_cut = self._eval_cut_crossings
            cut_cache = {}

            def get_cut(mask_b):
                """Return memoized crossing count across active subset of cut mask_b."""
                masked_b = mask_b & active_mask
                val = cut_cache.get(masked_b)
                if val is None:
                    val = eval_cut(
                        masked_b,
                        max_cap,
                        num_root_trucks,
                        root_truck_caps,
                        cap_thresholds,
                        root_truck_bits,
                        undelivered_pkg_info,
                        ground_pkg_mask,
                        needs_bp,
                        has_hetero,
                    )
                    cut_cache[masked_b] = val
                return val

            if nb_road_zones:
                h_nb_road_layers = 0
                # Sum across disjoint islands: each island takes its strongest disjoint cut-layer family.
                for island_fam_group in nb_road_zones:
                    best_island_bound = 0
                    for fam in island_fam_group:
                        family_sum = 0
                        for cut_mask in fam:
                            family_sum += get_cut(cut_mask)
                        if family_sum > best_island_bound:
                            best_island_bound = family_sum
                    h_nb_road_layers += best_island_bound
                if h_nb_road_layers > h_nb_road:
                    h_nb_road = h_nb_road_layers

            if set3_zones:
                # Sum across disjoint Set-3 zones; subtracting trucks currently aboard zone ferries keeps the bound admissible.
                for zone_ferries, scale, zone_families in set3_zones:
                    trucks_aboard_zone = 0
                    for t_idx in root_trucks:
                        t_ferry = trucks[t_idx][1]
                        if t_ferry is not None and t_ferry in zone_ferries:
                            trucks_aboard_zone += 1
                    best_zone_bound = 0
                    for fam in zone_families:
                        weighted_sum = 0
                        for delta, cut_mask in fam:
                            weighted_sum += delta * get_cut(cut_mask)
                        lb = (weighted_sum // scale) - trucks_aboard_zone
                        if lb > best_zone_bound:
                            best_zone_bound = lb
                    h_set3_layers += best_zone_bound

        # Combine disjoint partitions after subtracting bridge costs:
        # choose the strongest admissible bound over non-bridge edges and add h_bridge back.
        h_best_nb = h_nb_cap
        h_ferry_road = ferry_part + h_nb_road
        if h_ferry_road > h_best_nb:
            h_best_nb = h_ferry_road
        if h_set3_layers > 0:
            cand_set3 = h_ferry_bridge + h_set3_layers
            if cand_set3 > h_best_nb:
                h_best_nb = cand_set3
        h_split = h_bridge + h_best_nb
        comp_move_lb = max(max_single_pkg_move, h_mst, h_cap, h_split)
        return comp_load_unload, comp_move_lb

    def h_astar(self, node):
        """Admissible heuristic decomposed additively across connected components."""
        state = node.state
        cached = self._h_cache.get(state)
        if cached is not None:
            return cached

        trucks, ferries, packages = state.trucks, state.ferries, state.packages
        h_load_unload = 0
        total_move_lower_bound = 0

        if self.num_comps == 1:
            h_load_unload, total_move_lower_bound = self._eval_comp_h(
                0, trucks, ferries, packages
            )
        else:
            for c_idx in range(self.num_comps):
                c_pkgs = self.comp_packages[c_idx]
                if not c_pkgs:
                    continue
                comp_cache = self._comp_h_cache[c_idx]
                comp_key = (
                    tuple(trucks[t] for t in self.comp_trucks[c_idx]),
                    tuple(ferries[f] for f in self.comp_ferries[c_idx]),
                    tuple(packages[p] for p in c_pkgs),
                )
                comp_val = comp_cache.get(comp_key)
                if comp_val is None:
                    comp_val = self._eval_comp_h(c_idx, trucks, ferries, packages)
                    comp_cache[comp_key] = comp_val
                h_load_unload += comp_val[0]
                total_move_lower_bound += comp_val[1]

        total_h = h_load_unload + total_move_lower_bound
        self._h_cache[state] = total_h
        return total_h


def create_logistics_problem(game):
    """Create a LogisticsProblem instance from the input problem dictionary."""
    print("<<create_logistics_problem")
    return LogisticsProblem(game)


