"""
smote.py - Leakage-Safe Optional SMOTE / SMOTENC Wrapper for CleanML V2
Designed to sit inside imblearn.pipeline.Pipeline between feature_selector and model
so resampling runs ONLY on training folds, never on validation or test data.
"""

from collections import Counter
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from imblearn.base import BaseSampler
from imblearn.over_sampling import SMOTE, SMOTENC


class SafeSMOTE(BaseSampler):
    """
    Leakage-safe binary over-sampler:
    - Uses SMOTENC when both categorical-like (binary one-hot / low-cardinality discrete)
      and continuous numeric features are present, avoiding fractional synthetic categories.
    - Uses plain SMOTE when all features are numeric.
    - Raises a clear ValueError if all features are categorical, multiclass, or minority < 2.
    - Automatically lowers k_neighbors to (minority_count - 1) when minority <= k_neighbors.
    - Skips resampling cleanly if minority already meets or exceeds sampling_strategy.
    """

    _sampling_type = "over-sampling"

    def __init__(
        self,
        sampling_strategy: float = 0.3,
        k_neighbors: int = 5,
        random_state: int = 42,
    ):
        super().__init__(sampling_strategy=sampling_strategy)
        self.k_neighbors = k_neighbors
        self.random_state = random_state

    def _detect_categorical_indices(self, X_df: pd.DataFrame) -> List[int]:
        """
        Identifies binary {0, 1} one-hot / indicator columns so SMOTENC treats them
        as categorical instead of interpolating fractional values like 0.37.
        """
        cat_indices: List[int] = []
        for idx, col in enumerate(X_df.columns):
            vals = pd.to_numeric(X_df[col], errors="coerce").dropna().unique()
            if len(vals) <= 2 and set(np.round(vals, 8)).issubset({0.0, 1.0}):
                cat_indices.append(idx)
        return cat_indices

    def _fit_resample(self, X, y):
        self.warnings_: List[str] = []
        ratio = float(self.sampling_strategy)
        if ratio <= 0.0 or ratio > 1.0:
            raise ValueError(f"smote_ratio must be in (0, 1.0] (got {ratio}).")

        y_arr = np.asarray(y)
        counts = Counter(y_arr.tolist())
        self.before_counts_: Dict[str, int] = {str(k): int(v) for k, v in counts.items()}

        if len(counts) != 2:
            raise ValueError(
                f"Optional SMOTE currently supports binary classification only (found {len(counts)} classes)."
            )

        min_class, min_count = min(counts.items(), key=lambda kv: kv[1])
        maj_count = max(counts.values())

        if min_count / max(1, maj_count) >= ratio:
            self.after_counts_ = dict(self.before_counts_)
            self.sampler_used_ = "skipped"
            self.effective_k_neighbors_ = 0
            self.warnings_.append(
                f"SMOTE skipped: minority class ratio ({min_count / maj_count:.2%}) already meets or exceeds target ({ratio:.0%})."
            )
            return X, y

        if min_count < 2:
            raise ValueError(
                f"SMOTE requires at least 2 samples of minority class '{min_class}' in each training fold (found {min_count})."
            )

        eff_k = int(self.k_neighbors)
        if min_count <= eff_k:
            eff_k = max(1, min_count - 1)
            self.warnings_.append(
                f"SMOTE k_neighbors reduced from {self.k_neighbors} to {eff_k} due to small minority count ({min_count}) in training fold."
            )

        is_df = isinstance(X, pd.DataFrame)
        X_df = X if is_df else pd.DataFrame(X)
        cat_indices = self._detect_categorical_indices(X_df)

        if len(cat_indices) == X_df.shape[1]:
            raise ValueError(
                "SMOTE requires at least one numeric feature to synthesize new samples; all selected features are categorical/binary."
            )

        if cat_indices:
            sampler = SMOTENC(
                categorical_features=cat_indices,
                sampling_strategy=ratio,
                k_neighbors=eff_k,
                random_state=self.random_state,
            )
            self.sampler_used_ = "SMOTENC"
        else:
            sampler = SMOTE(
                sampling_strategy=ratio,
                k_neighbors=eff_k,
                random_state=self.random_state,
            )
            self.sampler_used_ = "SMOTE"

        self.effective_k_neighbors_ = eff_k
        X_res, y_res = sampler.fit_resample(X, y_arr)

        after_counts = Counter(np.asarray(y_res).tolist())
        self.after_counts_ = {str(k): int(v) for k, v in after_counts.items()}
        return X_res, y_res
