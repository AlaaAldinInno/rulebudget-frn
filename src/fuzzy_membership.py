"""Quantile-based fuzzy membership construction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


TERMS: tuple[str, str, str] = ("low", "medium", "high")


@dataclass(frozen=True)
class FeatureFuzzyPartition:
    """Quantile anchors and metadata for one numerical feature."""

    feature_name: str
    q0: float
    q25: float
    q50: float
    q75: float
    q100: float
    is_scaled: bool = True


@dataclass(frozen=True)
class FuzzyPartitions:
    """Fitted fuzzy partitions for a tabular feature matrix."""

    terms: tuple[str, str, str]
    feature_partitions: dict[str, FeatureFuzzyPartition]


def fit_fuzzy_partitions(
    X_train: pd.DataFrame,
    n_terms: int = 3,
    is_scaled: bool = True,
) -> FuzzyPartitions:
    """Fit three-term quantile-based fuzzy partitions from training data only."""
    if n_terms != 3:
        raise NotImplementedError("Only n_terms=3 is supported in version 1.")
    if X_train.empty:
        raise ValueError("X_train must contain at least one row and one column.")

    quantiles = X_train.quantile([0.0, 0.25, 0.5, 0.75, 1.0])
    feature_partitions: dict[str, FeatureFuzzyPartition] = {}

    for feature_name in X_train.columns:
        feature_partitions[str(feature_name)] = FeatureFuzzyPartition(
            feature_name=str(feature_name),
            q0=float(quantiles.loc[0.0, feature_name]),
            q25=float(quantiles.loc[0.25, feature_name]),
            q50=float(quantiles.loc[0.5, feature_name]),
            q75=float(quantiles.loc[0.75, feature_name]),
            q100=float(quantiles.loc[1.0, feature_name]),
            is_scaled=is_scaled,
        )

    return FuzzyPartitions(terms=TERMS, feature_partitions=feature_partitions)


def transform_fuzzy_memberships(
    X: pd.DataFrame,
    partitions: FuzzyPartitions,
) -> pd.DataFrame:
    """Transform features into low, medium, and high fuzzy memberships."""
    missing_features = [
        feature
        for feature in partitions.feature_partitions
        if feature not in X.columns
    ]
    if missing_features:
        raise ValueError(f"X is missing fitted partition features: {missing_features}")

    membership_columns: dict[str, np.ndarray] = {}

    for feature_name, partition in partitions.feature_partitions.items():
        values = X[feature_name].to_numpy(dtype=float)
        low, medium, high = _compute_three_term_memberships(values, partition)

        membership_columns[f"{feature_name}_low"] = low
        membership_columns[f"{feature_name}_medium"] = medium
        membership_columns[f"{feature_name}_high"] = high

    return pd.DataFrame(membership_columns, index=X.index)


def fit_transform_fuzzy_memberships(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    n_terms: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, FuzzyPartitions]:
    """Fit fuzzy partitions on train data and transform all splits."""
    partitions = fit_fuzzy_partitions(X_train=X_train, n_terms=n_terms)
    U_train = transform_fuzzy_memberships(X_train, partitions)
    U_val = transform_fuzzy_memberships(X_val, partitions)
    U_test = transform_fuzzy_memberships(X_test, partitions)

    return U_train, U_val, U_test, partitions


def _compute_three_term_memberships(
    values: np.ndarray,
    partition: FeatureFuzzyPartition,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute left-shoulder, triangular, and right-shoulder memberships."""
    if _is_nearly_constant_partition(partition):
        low = np.zeros_like(values, dtype=float)
        medium = np.ones_like(values, dtype=float)
        high = np.zeros_like(values, dtype=float)
        return low, medium, high

    q25 = partition.q25
    q50 = partition.q50
    q75 = partition.q75

    low = np.where(values <= q25, 1.0, _linear_down(values, q25, q50))

    medium_left = _linear_up(values, q25, q50)
    medium_right = _linear_down(values, q50, q75)
    medium = np.where(values <= q50, medium_left, medium_right)

    high = np.where(values >= q75, 1.0, _linear_up(values, q50, q75))

    return (
        np.clip(low, 0.0, 1.0),
        np.clip(medium, 0.0, 1.0),
        np.clip(high, 0.0, 1.0),
    )


def _is_nearly_constant_partition(partition: FeatureFuzzyPartition) -> bool:
    """Return True when central quantile anchors have no useful separation."""
    return bool(
        np.isclose(partition.q25, partition.q50)
        and np.isclose(partition.q50, partition.q75)
    )


def _linear_up(values: np.ndarray, start: float, end: float) -> np.ndarray:
    """Linearly increase from 0 at start to 1 at end."""
    if np.isclose(start, end):
        return np.where(values >= end, 1.0, 0.0)
    return (values - start) / (end - start)


def _linear_down(values: np.ndarray, start: float, end: float) -> np.ndarray:
    """Linearly decrease from 1 at start to 0 at end."""
    if np.isclose(start, end):
        return np.where(values <= start, 1.0, 0.0)
    return (end - values) / (end - start)
