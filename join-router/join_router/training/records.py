"""Training data structures."""

from dataclasses import dataclass
from typing import Dict

class QueryRecord:
    query_id: str
    template_group: str
    n: int
    alpha_hat: float
    theta_hat: float
    times: Dict[str, float]  # e.g., {"DP": 1.2, "GEQO": 0.9, "MCTS": 0.8}
