from __future__ import annotations

import pandas as pd

from src.mixed_fuzzy_membership import build_mixed_fuzzy_memberships


def test_mixed_fuzzy_membership_builds_numeric_binary_and_categorical_terms() -> None:
    X_train = pd.DataFrame({"age": [10.0, 20.0, 30.0, 40.0], "flag": [0, 1, 0, 1], "color": ["red", "blue", "red", "green"]})
    X_val = pd.DataFrame({"age": [15.0, 35.0], "flag": [1, 0], "color": ["blue", "red"]})
    X_test = pd.DataFrame({"age": [25.0, 45.0], "flag": [0, 1], "color": ["green", "red"]})
    metadata = {
        "numeric_columns": ["age", "flag"],
        "categorical_columns": ["color"],
        "numeric_impute_values": {"age": 25.0, "flag": 0.0},
        "categorical_impute_values": {"color": "red"},
        "categorical_categories": {"color": ["blue", "green", "red"]},
    }
    result = build_mixed_fuzzy_memberships(X_train, X_val, X_test, metadata)
    assert {"age_low", "age_medium", "age_high", "flag_is_1", "color_is_blue"}.issubset(result.train_memberships.columns)
    assert result.train_memberships.shape[0] == 4
    assert result.val_memberships.columns.tolist() == result.train_memberships.columns.tolist()
    assert result.test_memberships.columns.tolist() == result.train_memberships.columns.tolist()
    assert result.train_memberships.min().min() >= 0.0
    assert result.train_memberships.max().max() <= 1.0
