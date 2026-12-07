"""Join-order cost scoring."""

import math
from typing import Dict, List, Set

def score_left_deep_order(
    perm: List[int],
    cardinalities: List[float],
    adj: Dict[int, Set[int]],
    selectivity: float = 0.1
) -> float:
    """Computes log-space C_out cost proxy f(pi) (Eq. 2 & 3)."""
    log_s = math.log(selectivity)
    seen = set()
    edges = 0
    log_card_sum = 0.0
    l_values = []

    for step, rel in enumerate(perm):
        log_card_sum += math.log(max(cardinalities[rel], 1.0))
        # Count new join edges connecting `rel` to already-joined relations
        for neighbor in adj.get(rel, ()):
            if neighbor in seen:
                edges += 1
        seen.add(rel)

        if step >= 1:  # k = 2..n
            l_values.append(log_card_sum + edges * log_s)

    # Log-sum-exp for numerical stability
    max_l = max(l_values)
    return max_l + math.log(sum(math.exp(l - max_l) for l in l_values))
