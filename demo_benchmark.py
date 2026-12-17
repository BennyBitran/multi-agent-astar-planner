"""Standalone benchmark demo for the optimal A* multi-agent logistics solver."""

import time

import logistics_solver
import search


SCENARIOS = [
    (
        "Two-Island Ferry Transfer (3 Trucks/Packages)",
        {
            "Locations": 6,
            "Roads": {(0, 1), (1, 2), (3, 4), (4, 5)},
            "Ports": {2, 3},
            "Trucks": {10: (0, 10), 11: (5, 6)},
            "Ferries": {20: (2, (2, 3), 1)},
            "Packages": {30: (0, 7, 5), 31: (1, 4, 2), 32: (4, 5, 0)},
        },
        26,
    ),
    (
        "Multi-Island Ferry Ring (4 Ferries, Symmetric Capacities)",
        {
            "Locations": 8,
            "Roads": {(0, 1), (2, 3), (4, 5), (6, 7)},
            "Ports": {0, 1, 2, 3, 4, 5, 6, 7},
            "Trucks": {10: (0, 5), 11: (2, 5), 12: (4, 5)},
            "Ferries": {
                20: (1, (1, 2), 1),
                21: (3, (3, 4), 1),
                22: (5, (5, 6), 1),
                23: (7, (7, 0), 1),
            },
            "Packages": {30: (0, 5, 4), 31: (2, 5, 6), 32: (4, 5, 0)},
        },
        42,
    ),
    (
        "Multi-Ferry Hub Bottleneck (17 Locations, 4 Trucks)",
        {
            "Locations": 17,
            "Roads": {
                (0, 1), (0, 4), (0, 7), (0, 10),
                (1, 2), (2, 3), (4, 5), (5, 6),
                (7, 8), (8, 9), (10, 11), (11, 12),
                (13, 14), (15, 16),
            },
            "Ports": {0, 13, 14, 15},
            "Trucks": {10: (3, 4), 11: (6, 4), 12: (9, 4), 13: (12, 4)},
            "Ferries": {20: (0, (0, 13), 1), 21: (14, (14, 15), 1)},
            "Packages": {
                30: (3, 1, 16),
                31: (6, 1, 16),
                32: (9, 1, 16),
                33: (12, 1, 16),
            },
        },
        38,
    ),
]


def main():
    print(f"{'Scenario':<54} | {'Cost':>4} | {'Opt':>4} | {'Expanded':>8} | {'Time (s)':>8}")
    print("-" * 90)
    for name, game, expected_opt in SCENARIOS:
        t0 = time.perf_counter()
        problem = logistics_solver.LogisticsProblem(game)
        node, expanded = search.astar_search(problem, problem.h_astar)
        dt = time.perf_counter() - t0
        assert node.path_cost == expected_opt, f"{name}: got {node.path_cost}, expected {expected_opt}"
        print(f"{name:<54} | {node.path_cost:>4} | {expected_opt:>4} | {expanded:>8} | {dt:>8.4f}")


if __name__ == "__main__":
    main()
