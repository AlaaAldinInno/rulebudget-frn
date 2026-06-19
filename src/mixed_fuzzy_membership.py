"""Mixed numeric/categorical fuzzy membership construction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.fuzzy_membership import (
    TERMS,
    fit_fuzzy_partitions,
    transform_fuzzy_memberships,
)


@dataclass(frozen=True)
class MixedFuzzyMembershipResult:
    """Mixed-type fuzzy membership matrices and term metadata."""

    train_memberships: pd.DataFrame
    val_memberships: pd.DataFrame
    test_memberships: pd.DataFrame
    term_metadata: pd.DataFrame
    preprocessing_metadata: dict[str, Any]


def build_mixed_fuzzy_memberships(
    X_train_raw: pd.DataFrame,
    X_val_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
    preprocessing_metadata: dict[str, Any],
    numeric_fuzzy_sets: Sequence[str] = TERMS,
) -> MixedFuzzyMembershipResult:
    """Build leakage-safe fuzzy memberships for mixed tabular data.

    Continuous numeric columns receive train-fitted quantile fuzzy terms.
    Categorical columns receive crisp one-hot indicator terms using categories
    learned by the registry preprocessor. Numeric 0/1 columns receive one
    binary indicator term.
    """
    numeric_labels = tuple(str(label) for label in numeric_fuzzy_sets)
    if len(numeric_labels) != 3:
        raise NotImplementedError("Exactly three numeric fuzzy sets are supported.")

    X_train = pd.DataFrame(X_train_raw).copy()
    X_val = pd.DataFrame(X_val_raw).copy()
    X_test = pd.DataFrame(X_test_raw).copy()

    numeric_columns = _metadata_list(preprocessing_metadata, "numeric_columns")
    categorical_columns = _metadata_list(preprocessing_metadata, "categorical_columns")
    numeric_impute_values = _metadata_dict(
        preprocessing_metadata,
        "numeric_impute_values",
    )
    categorical_impute_values = _metadata_dict(
        preprocessing_metadata,
        "categorical_impute_values",
    )
    categorical_categories = _metadata_dict(
        preprocessing_metadata,
        "categorical_categories",
    )
    _validate_input_columns(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        expected_columns=[*numeric_columns, *categorical_columns],
    )

    train_numeric = _impute_numeric_frame(X_train, numeric_columns, numeric_impute_values)
    val_numeric = _impute_numeric_frame(X_val, numeric_columns, numeric_impute_values)
    test_numeric = _impute_numeric_frame(X_test, numeric_columns, numeric_impute_values)

    binary_numeric_columns = [
        column
        for column in numeric_columns
        if _is_binary_numeric_column(train_numeric[column])
    ]
    continuous_numeric_columns = [
        column for column in numeric_columns if column not in set(binary_numeric_columns)
    ]
    continuous_memberships = _build_continuous_memberships(
        train_numeric=train_numeric,
        val_numeric=val_numeric,
        test_numeric=test_numeric,
        continuous_numeric_columns=continuous_numeric_columns,
        numeric_labels=numeric_labels,
    )
    categorical_memberships = _build_categorical_memberships(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        categorical_columns=categorical_columns,
        categorical_impute_values=categorical_impute_values,
        categorical_categories=categorical_categories,
    )

    used_names: set[str] = set()
    train_columns: dict[str, np.ndarray] = {}
    val_columns: dict[str, np.ndarray] = {}
    test_columns: dict[str, np.ndarray] = {}
    term_rows: list[dict[str, Any]] = []

    known_columns = set(numeric_columns) | set(categorical_columns)
    ordered_source_columns = [column for column in X_train.columns if column in known_columns]
    trailing_metadata_columns = [
        column for column in [*numeric_columns, *categorical_columns] if column not in X_train.columns
    ]
    for source_feature in [*ordered_source_columns, *trailing_metadata_columns]:
        if source_feature in continuous_numeric_columns:
            for old_label, fuzzy_label in zip(TERMS, numeric_labels):
                base_term_name = f"{source_feature}_{fuzzy_label}"
                term_name = _unique_term_name(base_term_name, used_names)
                source_column = f"{source_feature}_{fuzzy_label}"
                train_columns[term_name] = continuous_memberships["train"][source_column]
                val_columns[term_name] = continuous_memberships["val"][source_column]
                test_columns[term_name] = continuous_memberships["test"][source_column]
                term_rows.append(
                    _term_metadata_row(
                        term_name=term_name,
                        source_feature=source_feature,
                        term_type="numeric_fuzzy",
                        category_value=None,
                        fuzzy_label=fuzzy_label,
                    )
                )
        elif source_feature in categorical_columns:
            categories = [str(value) for value in categorical_categories.get(source_feature, [])]
            if not categories:
                raise ValueError(
                    f"Missing categorical_categories for categorical column {source_feature!r}."
                )
            for category_value in categories:
                base_term_name = (
                    f"{source_feature}_is_{_sanitize_term_component(category_value)}"
                )
                term_name = _unique_term_name(base_term_name, used_names)
                raw_term_name = _categorical_raw_term_name(source_feature, category_value)
                train_columns[term_name] = categorical_memberships["train"][raw_term_name]
                val_columns[term_name] = categorical_memberships["val"][raw_term_name]
                test_columns[term_name] = categorical_memberships["test"][raw_term_name]
                term_rows.append(
                    _term_metadata_row(
                        term_name=term_name,
                        source_feature=source_feature,
                        term_type="categorical_indicator",
                        category_value=category_value,
                        fuzzy_label=None,
                    )
                )
        elif source_feature in binary_numeric_columns:
            base_term_name = f"{source_feature}_is_1"
            term_name = _unique_term_name(base_term_name, used_names)
            train_columns[term_name] = np.clip(
                train_numeric[source_feature].to_numpy(dtype=float),
                0.0,
                1.0,
            )
            val_columns[term_name] = np.clip(
                val_numeric[source_feature].to_numpy(dtype=float),
                0.0,
                1.0,
            )
            test_columns[term_name] = np.clip(
                test_numeric[source_feature].to_numpy(dtype=float),
                0.0,
                1.0,
            )
            term_rows.append(
                _term_metadata_row(
                    term_name=term_name,
                    source_feature=source_feature,
                    term_type="binary_indicator",
                    category_value="1",
                    fuzzy_label=None,
                )
            )

    train_memberships = pd.DataFrame(train_columns, index=X_train.index)
    val_memberships = pd.DataFrame(val_columns, index=X_val.index)
    test_memberships = pd.DataFrame(test_columns, index=X_test.index)
    term_metadata = pd.DataFrame(
        term_rows,
        columns=[
            "term_name",
            "source_feature",
            "term_type",
            "category_value",
            "fuzzy_label",
        ],
    )

    if train_memberships.empty:
        raise ValueError("Mixed fuzzy membership construction produced no terms.")
    _validate_membership_frame(train_memberships, "train_memberships")
    _validate_membership_frame(val_memberships, "val_memberships")
    _validate_membership_frame(test_memberships, "test_memberships")
    if list(train_memberships.columns) != term_metadata["term_name"].tolist():
        raise AssertionError("term_metadata term order does not match membership columns.")
    if list(val_memberships.columns) != list(train_memberships.columns):
        raise AssertionError("Validation memberships do not match training columns.")
    if list(test_memberships.columns) != list(train_memberships.columns):
        raise AssertionError("Test memberships do not match training columns.")

    enriched_metadata = dict(preprocessing_metadata)
    enriched_metadata.update(
        {
            "num_mixed_terms": int(train_memberships.shape[1]),
            "num_numeric_fuzzy_terms": int(
                (term_metadata["term_type"] == "numeric_fuzzy").sum()
            ),
            "num_categorical_indicator_terms": int(
                (term_metadata["term_type"] == "categorical_indicator").sum()
            ),
            "num_binary_indicator_terms": int(
                (term_metadata["term_type"] == "binary_indicator").sum()
            ),
            "binary_numeric_columns": binary_numeric_columns,
            "continuous_numeric_columns": continuous_numeric_columns,
        }
    )
    return MixedFuzzyMembershipResult(
        train_memberships=train_memberships,
        val_memberships=val_memberships,
        test_memberships=test_memberships,
        term_metadata=term_metadata,
        preprocessing_metadata=enriched_metadata,
    )


def _metadata_list(metadata: dict[str, Any], key: str) -> list[str]:
    """Return a string list from preprocessing metadata."""
    values = metadata.get(key)
    if values is None:
        raise ValueError(f"preprocessing_metadata is missing {key!r}.")
    return [str(value) for value in values]


def _metadata_dict(metadata: dict[str, Any], key: str) -> dict[str, Any]:
    """Return a string-keyed dict from preprocessing metadata."""
    values = metadata.get(key)
    if values is None:
        raise ValueError(f"preprocessing_metadata is missing {key!r}.")
    if not isinstance(values, dict):
        raise TypeError(f"preprocessing_metadata[{key!r}] must be a dictionary.")
    return {str(key_item): value for key_item, value in values.items()}


def _validate_input_columns(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    expected_columns: list[str],
) -> None:
    """Validate that raw split frames contain preprocessing metadata columns."""
    for split_name, frame in (
        ("X_train_raw", X_train),
        ("X_val_raw", X_val),
        ("X_test_raw", X_test),
    ):
        missing_columns = [column for column in expected_columns if column not in frame.columns]
        if missing_columns:
            raise ValueError(f"{split_name} is missing columns: {missing_columns}")


def _impute_numeric_frame(
    frame: pd.DataFrame,
    numeric_columns: list[str],
    numeric_impute_values: dict[str, Any],
) -> pd.DataFrame:
    """Apply train-fitted numeric imputation values to raw numeric columns."""
    imputed_columns: dict[str, pd.Series] = {}
    for column in numeric_columns:
        if column not in numeric_impute_values:
            raise ValueError(f"Missing numeric impute value for {column!r}.")
        values = pd.to_numeric(frame[column], errors="coerce")
        imputed_columns[column] = values.fillna(float(numeric_impute_values[column]))
    return pd.DataFrame(imputed_columns, index=frame.index)


def _is_binary_numeric_column(values: pd.Series) -> bool:
    """Return True when train-imputed numeric values are only 0/1."""
    unique_values = set(values.dropna().astype(float).unique().tolist())
    if not unique_values:
        return False
    return unique_values.issubset({0.0, 1.0})


def _build_continuous_memberships(
    train_numeric: pd.DataFrame,
    val_numeric: pd.DataFrame,
    test_numeric: pd.DataFrame,
    continuous_numeric_columns: list[str],
    numeric_labels: tuple[str, str, str],
) -> dict[str, pd.DataFrame]:
    """Fit and transform fuzzy memberships for continuous numeric columns."""
    if not continuous_numeric_columns:
        return {
            "train": pd.DataFrame(index=train_numeric.index),
            "val": pd.DataFrame(index=val_numeric.index),
            "test": pd.DataFrame(index=test_numeric.index),
        }

    partitions = fit_fuzzy_partitions(
        train_numeric[continuous_numeric_columns],
        n_terms=3,
        is_scaled=False,
    )
    train_memberships = transform_fuzzy_memberships(
        train_numeric[continuous_numeric_columns],
        partitions,
    )
    val_memberships = transform_fuzzy_memberships(
        val_numeric[continuous_numeric_columns],
        partitions,
    )
    test_memberships = transform_fuzzy_memberships(
        test_numeric[continuous_numeric_columns],
        partitions,
    )
    if numeric_labels != TERMS:
        rename_map: dict[str, str] = {}
        for column in continuous_numeric_columns:
            for old_label, new_label in zip(TERMS, numeric_labels):
                rename_map[f"{column}_{old_label}"] = f"{column}_{new_label}"
        train_memberships = train_memberships.rename(columns=rename_map)
        val_memberships = val_memberships.rename(columns=rename_map)
        test_memberships = test_memberships.rename(columns=rename_map)
    return {
        "train": train_memberships,
        "val": val_memberships,
        "test": test_memberships,
    }


def _build_categorical_memberships(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    categorical_columns: list[str],
    categorical_impute_values: dict[str, Any],
    categorical_categories: dict[str, Any],
) -> dict[str, dict[str, np.ndarray]]:
    """Build crisp categorical indicator membership arrays."""
    memberships = {"train": {}, "val": {}, "test": {}}
    for column in categorical_columns:
        if column not in categorical_impute_values:
            raise ValueError(f"Missing categorical impute value for {column!r}.")
        if column not in categorical_categories:
            raise ValueError(f"Missing categorical categories for {column!r}.")
        categories = [str(value) for value in categorical_categories[column]]
        impute_value = str(categorical_impute_values[column])
        split_values = {
            "train": _impute_categorical_series(X_train[column], impute_value),
            "val": _impute_categorical_series(X_val[column], impute_value),
            "test": _impute_categorical_series(X_test[column], impute_value),
        }
        for category in categories:
            raw_term_name = _categorical_raw_term_name(column, category)
            for split_name, values in split_values.items():
                memberships[split_name][raw_term_name] = (
                    values.astype(str).to_numpy() == category
                ).astype(float)
    return memberships


def _impute_categorical_series(values: pd.Series, impute_value: str) -> pd.Series:
    """Apply train-fitted categorical imputation and stringify categories."""
    series = values.astype("object")
    return series.where(~series.isna(), impute_value).astype(str)


def _categorical_raw_term_name(source_feature: str, category_value: str) -> str:
    """Return an internal categorical term key before collision handling."""
    return f"{source_feature}::{category_value}"


def _term_metadata_row(
    term_name: str,
    source_feature: str,
    term_type: str,
    category_value: str | None,
    fuzzy_label: str | None,
) -> dict[str, Any]:
    """Create one term metadata row."""
    return {
        "term_name": term_name,
        "source_feature": source_feature,
        "term_type": term_type,
        "category_value": category_value,
        "fuzzy_label": fuzzy_label,
    }


def _sanitize_term_component(value: str) -> str:
    """Return a stable, readable term-name component."""
    text = str(value).strip()
    text = (
        text.replace("<=", "le_")
        .replace(">=", "ge_")
        .replace("<", "lt_")
        .replace(">", "gt_")
        .replace("=", "eq_")
    )
    characters = [
        character if character.isalnum() else "_"
        for character in text
    ]
    sanitized = "".join(characters).strip("_")
    while "__" in sanitized:
        sanitized = sanitized.replace("__", "_")
    return sanitized or "missing"


def _unique_term_name(base_term_name: str, used_names: set[str]) -> str:
    """Return a globally unique membership column name."""
    term_name = base_term_name
    suffix = 2
    while term_name in used_names:
        term_name = f"{base_term_name}__{suffix}"
        suffix += 1
    used_names.add(term_name)
    return term_name


def _validate_membership_frame(frame: pd.DataFrame, name: str) -> None:
    """Validate finite numeric memberships in [0, 1]."""
    values = frame.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains non-finite values.")
    if (values < 0.0).any() or (values > 1.0).any():
        raise ValueError(f"{name} contains values outside [0, 1].")
