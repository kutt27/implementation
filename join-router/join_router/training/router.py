"""Offline training pipeline and online solver selection."""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.cluster import KMeans

from .records import QueryRecord
from .tree import CostSensitiveTreeNode

class ProbeRouter:
    SOLVER_TIE_ORDER = ["DP", "GEQO", "MCTS"]

    def __init__(
        self,
        k: int = 4,
        delta: float = 0.0,
        support_threshold: int = 5,
        max_depth: int = 2,
        feature_names: Tuple[str, ...] = ("n", "log_alpha"),
        seed: int = 42,
    ):
        self.k = k
        self.delta = delta
        self.support_threshold = support_threshold
        self.max_depth = max_depth
        self.feature_names = feature_names
        self.seed = seed

        self.medians_: Optional[np.ndarray] = None
        self.iqrs_: Optional[np.ndarray] = None
        self.active_cols_: List[int] = []
        self.cluster_actions_: Dict[int, Optional[str]] = {}
        self.tree_: Optional[CostSensitiveTreeNode] = None

    @staticmethod
    def default_pg_rule(n: int) -> str:
        return "DP" if n < 12 else "GEQO"

    def _extract_raw_matrix(self, records: List[QueryRecord]) -> np.ndarray:
        cols = []
        for r in records:
            feat_map = {
                "n": float(r.n),
                "log_alpha": math.log1p(r.alpha_hat),
                "theta": float(r.theta_hat),
            }
            cols.append([feat_map[name] for name in self.feature_names])
        return np.array(cols, dtype=float)

    def _scale(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        if fit:
            variances = np.var(X, axis=0)
            self.active_cols_ = [i for i, v in enumerate(variances) if v > 1e-12]
            X_sub = X[:, self.active_cols_]
            self.medians_ = np.median(X_sub, axis=0)
            q75, q25 = np.percentile(X_sub, [75, 25], axis=0)
            self.iqrs_ = np.where((q75 - q25) > 1e-12, q75 - q25, 1.0)
        return (X[:, self.active_cols_] - self.medians_) / self.iqrs_

    def fit(self, records: List[QueryRecord]):
        X_raw = self._extract_raw_matrix(records)
        X_scaled = self._scale(X_raw, fit=True)

        # 1. K-Means Clustering (Section 3.3)
        km = KMeans(n_clusters=self.k, n_init=20, random_state=self.seed)
        cluster_ids = km.fit_predict(X_scaled)

        # 2. Dominance Test (Eq. 7)
        solvers = [s for s in self.SOLVER_TIE_ORDER if s in records[0].times]
        for c in range(self.k):
            idx = [i for i, cid in enumerate(cluster_ids) if cid == c]
            if not idx:
                self.cluster_actions_[c] = None
                continue

            templates = {records[i].template_group for i in idx}
            totals = {
                m: sum(records[i].times[m] for i in idx) for m in solvers
            }
            ranked = sorted(solvers, key=lambda m: (totals[m], self.SOLVER_TIE_ORDER.index(m)))
            best_m, second_m = ranked[0], ranked[1]

            margin = 1.0 - (totals[best_m] / totals[second_m]) if totals[second_m] > 0 else 0.0
            if margin >= self.delta and len(templates) >= self.support_threshold:
                self.cluster_actions_[c] = best_m
            else:
                self.cluster_actions_[c] = None  # Mixed -> fallback to pi_PG

        # 3. Positive-Excess Loss Matrix L[i, c] (Section 3.4)
        N = len(records)
        loss_matrix = np.zeros((N, self.k), dtype=float)
        for i, rec in enumerate(records):
            true_c = cluster_ids[i]
            true_solver = self.cluster_actions_[true_c] or self.default_pg_rule(rec.n)
            true_time = rec.times[true_solver]

            for cand_c in range(self.k):
                cand_solver = self.cluster_actions_[cand_c] or self.default_pg_rule(rec.n)
                cand_time = rec.times[cand_solver]
                loss_matrix[i, cand_c] = max(0.0, cand_time - true_time)

        # 4. Fit Shallow Cost-Sensitive Tree
        min_leaf = max(2, int(0.05 * N))
        self.tree_ = self._build_tree(X_scaled, cluster_ids, loss_matrix, depth=0, min_leaf=min_leaf)

    def _best_leaf_cluster(
        self, indices: np.ndarray, cluster_ids: np.ndarray, loss_matrix: np.ndarray
    ) -> int:
        best_c = 0
        best_key = (float("inf"), float("inf"), 0)
        for c in range(self.k):
            total_loss = float(np.sum(loss_matrix[indices, c]))
            cluster_errors = int(np.sum(cluster_ids[indices] != c))
            key = (total_loss, cluster_errors, c)
            if key < best_key:
                best_key = key
                best_c = c
        return best_c

    def _build_tree(
        self,
        X: np.ndarray,
        cluster_ids: np.ndarray,
        loss_matrix: np.ndarray,
        depth: int,
        min_leaf: int,
        indices: Optional[np.ndarray] = None,
    ) -> CostSensitiveTreeNode:
        if indices is None:
            indices = np.arange(len(X))

        leaf_c = self._best_leaf_cluster(indices, cluster_ids, loss_matrix)
        node = CostSensitiveTreeNode(cluster_id=leaf_c)

        if depth >= self.max_depth or len(indices) < 2 * min_leaf:
            return node

        best_split = None
        best_split_loss = float("inf")

        for f_idx in range(X.shape[1]):
            vals = np.sort(np.unique(X[indices, f_idx]))
            if len(vals) < 2:
                continue
            # Test at most 8 rank-spaced split points
            quantiles = np.linspace(0.1, 0.9, min(8, len(vals) - 1))
            thresholds = np.unique(np.quantile(vals, quantiles))

            for thresh in thresholds:
                left_idx = indices[X[indices, f_idx] <= thresh]
                right_idx = indices[X[indices, f_idx] > thresh]
                if len(left_idx) < min_leaf or len(right_idx) < min_leaf:
                    continue

                lc = self._best_leaf_cluster(left_idx, cluster_ids, loss_matrix)
                rc = self._best_leaf_cluster(right_idx, cluster_ids, loss_matrix)
                split_loss = float(
                    np.sum(loss_matrix[left_idx, lc]) + np.sum(loss_matrix[right_idx, rc])
                )
                if split_loss < best_split_loss:
                    best_split_loss = split_loss
                    best_split = (f_idx, float(thresh), left_idx, right_idx)

        if best_split is not None:
            f_idx, thresh, left_idx, right_idx = best_split
            node.feature_idx = f_idx
            node.threshold = thresh
            node.left = self._build_tree(X, cluster_ids, loss_matrix, depth + 1, min_leaf, left_idx)
            node.right = self._build_tree(X, cluster_ids, loss_matrix, depth + 1, min_leaf, right_idx)

        return node

    def route(self, n: int, alpha_hat: float, theta_hat: float) -> str:
        """Online routing decision (Eq. 8)."""
        dummy = QueryRecord("", "", n, alpha_hat, theta_hat, {})
        X_scaled = self._scale(self._extract_raw_matrix([dummy]), fit=False)
        pred_cluster = self.tree_.predict(X_scaled[0])
        winner = self.cluster_actions_.get(pred_cluster)
        return winner if winner is not None else self.default_pg_rule(n)
