# Optimal Multi-Agent Logistics Planner (A* Search)

An optimal **A\*** search solver for multi-agent island logistics (trucks, capacity-constrained ferries, and weighted packages), engineered to solve heavily symmetric, multi-island bottleneck graphs in milliseconds.

![Island Logistics Domain and A* Benchmark](assets/island_logistics_overview.png)


## Algorithmic Highlights

- **Bit-Packed Canonical Symmetry Breaking (`_LogisticsState`):** Identical trucks, ferries, and package types are canonicalized via bit-packed integer keys and sorted tuple signatures inside `__hash__` / `__eq__`, collapsing exponential permutation symmetries in the A* open/closed sets.
- **Graph Decomposition & Preprocessing (`LogisticsProblem.__init__`):**
  - Eliminates dominated ferry routes where road shortest paths outperform ferry boarding/sailing costs.
  - Labels island components (`road`-connected) and full transit components (`road + ferry`), solving independent components cleanly.
  - Identifies land **bridge edges** and **ferry bridge cuts** using graph connectivity analysis, paired with precomputed **Floyd-Warshall** all-pairs distance tables (`dist`, `shared_dist`, `nb_shared_dist`, `ferry_dist`).
- **Admissible Additive Heuristic (`h_astar`):** Combines minimum load/unload steps with edge-disjoint graph cut lower bounds, minimum spanning tree / Steiner connectivity bounds, and capacity-aware package weight inflation (`effective_pkg_weights`).
- **Sound Successor Pruning:** Eliminates dominated action sequences (empty ferry sails, redundant truck backtracks, suboptimal unload-reload cycles) without sacrificing optimality.

> A detailed algorithmic breakdown (Hebrew) is available in [`EXPLANATION.md`](EXPLANATION.md).

## Quick Start

Requires Python 3.9+ (standard library only):

```bash
python demo_benchmark.py
```

## Files
- [`logistics_solver.py`](logistics_solver.py) — Canonical state representation, preprocessing, sound pruning, and admissible `h_astar` heuristic.
- [`search.py`](search.py) & [`utils.py`](utils.py) — AIMA-style search framework (`astar_search`).
- [`demo_benchmark.py`](demo_benchmark.py) — Self-contained benchmark across multi-island ferry scenarios.
