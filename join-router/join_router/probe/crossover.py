"""Permutation crossover operators."""

import random
from typing import Dict, List, Set

def edge_recombination_crossover(
    p1: List[int], p2: List[int], rng: random.Random
) -> List[int]:
    """PostgreSQL GEQO-style Edge-Recombination Crossover (ERX)."""
    n = len(p1)
    edge_map: Dict[int, Set[int]] = {node: set() for node in p1}

    for parent in (p1, p2):
        for i in range(n):
            u = parent[i]
            left = parent[(i - 1) % n]
            right = parent[(i + 1) % n]
            edge_map[u].add(left)
            edge_map[u].add(right)

    unvisited = set(p1)
    curr = rng.choice([p1[0], p2[0]])
    child = []

    while unvisited:
        child.append(curr)
        unvisited.remove(curr)
        for neighbors in edge_map.values():
            neighbors.discard(curr)

        if not unvisited:
            break

        if edge_map[curr]:
            # Pick neighbor with fewest remaining edges (break ties randomly)
            min_deg = min(len(edge_map[nb]) for nb in edge_map[curr])
            candidates = [nb for nb in edge_map[curr] if len(edge_map[nb]) == min_deg]
            curr = rng.choice(candidates)
        else:
            curr = rng.choice(list(unvisited))

    return child
