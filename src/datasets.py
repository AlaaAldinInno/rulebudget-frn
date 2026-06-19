"""Dataset loading utilities for RuleBudget-FGNN."""

from __future__ import annotations

from sklearn.datasets import load_breast_cancer
import pandas as pd


def _readable_feature_name(name: str) -> str:
    """Convert sklearn feature names into stable, readable column names."""
    return name.strip().lower().replace(" ", "_")


def load_breast_cancer_dataset() -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    """Load the Breast Cancer Wisconsin dataset as pandas objects.

    Returns:
        X: Feature matrix with readable column names.
        y: Target labels as a pandas Series.
        feature_names: Feature names matching ``X.columns``.
        class_names: Class names from sklearn.
    """
    dataset = load_breast_cancer()
    feature_names = [_readable_feature_name(name) for name in dataset.feature_names]

    X = pd.DataFrame(dataset.data, columns=feature_names)
    y = pd.Series(dataset.target, name="target")
    class_names = [str(name) for name in dataset.target_names]

    return X, y, feature_names, class_names
