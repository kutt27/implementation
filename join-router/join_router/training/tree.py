"""Decision-tree node used by the cost-sensitive router."""

from typing import Optional

import numpy as np

class CostSensitiveTreeNode:
    def __init__(self, cluster_id: int):
        self.cluster_id = cluster_id
        self.feature_idx: Optional[int] = None
        self.threshold: Optional[float] = None
        self.left: Optional["CostSensitiveTreeNode"] = None
        self.right: Optional["CostSensitiveTreeNode"] = None

    def predict(self, x: np.ndarray) -> int:
        if self.feature_idx is None:
            return self.cluster_id
        if x[self.feature_idx] <= self.threshold:
            return self.left.predict(x)
        return self.right.predict(x)
