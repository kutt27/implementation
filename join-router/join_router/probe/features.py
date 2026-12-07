"""Online probe feature estimation."""

import math
import random
from typing import Dict, List, Set, Tuple

import numpy as np

from .crossover import edge_recombination_crossover
from .scoring import score_left_deep_order

def compute_probe_features(
    cardinalities: List[float],
    edges: List[Tuple[int, int]],
    seed: int = 42
) -> Tuple[int, float, float]:
    """
    Computes (n, alpha_hat_p, theta_hat_p) for a query before join enumeration.
    """
    rng = random.Random(seed)
    n = len(cardinalities)
    adj: Dict[int, Set[int]] = {i: set() for i in range(n)}
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)

    R = max(2 * n, 8)
    base_perm = list(range(n))
    orders = []
    scores = []

    for _ in range(R):
        perm = base_perm[:]
        rng.shuffle(perm)
        orders.append(perm)
        scores.append(score_left_deep_order(perm, cardinalities, adj))

    # --- Tail Spacing (alpha_hat_p, Eq. 4) ---
    sorted_scores = sorted(scores)
    f1 = sorted_scores[0]
    k = int(math.isqrt(R))
    fk1 = sorted_scores[k]  # 0-indexed k corresponds to f_{(k+1)}

    denom_logs = []
    for i in range(1, k + 1):  # i in {2..k+1} in 1-based indexing
        fi = sorted_scores[i]
        if fi > f1 and fk1 > fi:
            denom_logs.append(math.log((fk1 - f1) / (fi - f1)))

    alpha_hat = (len(denom_logs) / sum(denom_logs)) if denom_logs else 0.0

    # --- Crossover Surprise (theta_hat_p, Eq. 6) ---
    P = 2 * n
    surprises = []
    for _ in range(P):
        idx_a, idx_b = rng.sample(range(R), 2)
        child = edge_recombination_crossover(orders[idx_a], orders[idx_b], rng)
        f_child = score_left_deep_order(child, cardinalities, adj)
        surprise = f_child - 0.5 * (scores[idx_a] + scores[idx_b])
        surprises.append(surprise)

    var_f = np.var(scores, ddof=1) if R > 1 else 0.0
    var_s = np.var(surprises, ddof=1) if P > 1 else 0.0
    theta_hat = float((2.0 * var_s) / var_f) if var_f > 1e-12 else 0.0

    return n, alpha_hat, theta_hat
