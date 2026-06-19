"""Dataset registry and preprocessing for tabular benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from inspect import signature
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.datasets import load_breast_cancer_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_DATASET_DIR = PROJECT_ROOT / "data" / "local_datasets"


@dataclass(frozen=True)
class TabularDatasetSpec:
    """Specification for one tabular classification benchmark dataset."""

    name: str
    source: str
    openml_name: str | None
    openml_id: int | None
    target_column: str | None
    task_type: str
    notes: str
    max_rows: int | None
    enabled: bool


def get_benchmark_dataset_specs() -> list[TabularDatasetSpec]:
    """Return the first tabular benchmark pack."""
    return [
        TabularDatasetSpec(
            name="breast_cancer",
            source="sklearn",
            openml_name=None,
            openml_id=None,
            target_column=None,
            task_type="binary_classification",
            notes="Guaranteed sklearn built-in Breast Cancer Wisconsin dataset.",
            max_rows=None,
            enabled=True,
        ),
        TabularDatasetSpec(
            name="diabetes_pima",
            source="openml",
            openml_name="diabetes",
            openml_id=37,
            target_column=None,
            task_type="binary_classification",
            notes="Pima Indians diabetes benchmark.",
            max_rows=None,
            enabled=True,
        ),
        TabularDatasetSpec(
            name="heart",
            source="openml",
            openml_name="heart-statlog",
            openml_id=53,
            target_column=None,
            task_type="binary_classification",
            notes="Heart disease/statlog benchmark.",
            max_rows=None,
            enabled=True,
        ),
        TabularDatasetSpec(
            name="ionosphere",
            source="openml",
            openml_name="ionosphere",
            openml_id=59,
            target_column=None,
            task_type="binary_classification",
            notes="Radar signal classification benchmark.",
            max_rows=None,
            enabled=True,
        ),
        TabularDatasetSpec(
            name="sonar",
            source="openml",
            openml_name="sonar",
            openml_id=40,
            target_column=None,
            task_type="binary_classification",
            notes="Sonar mine/rock benchmark.",
            max_rows=None,
            enabled=True,
        ),
        TabularDatasetSpec(
            name="spambase",
            source="openml",
            openml_name="spambase",
            openml_id=44,
            target_column=None,
            task_type="binary_classification",
            notes="Email spam classification benchmark.",
            max_rows=None,
            enabled=True,
        ),
        TabularDatasetSpec(
            name="banknote_authentication",
            source="openml",
            openml_name="banknote-authentication",
            openml_id=1462,
            target_column=None,
            task_type="binary_classification",
            notes="Banknote authentication from image-derived numeric features.",
            max_rows=None,
            enabled=True,
        ),
        TabularDatasetSpec(
            name="german_credit",
            source="openml",
            openml_name="credit-g",
            openml_id=31,
            target_column=None,
            task_type="binary_classification",
            notes="German credit risk benchmark with mixed feature types.",
            max_rows=None,
            enabled=True,
        ),
        TabularDatasetSpec(
            name="adult",
            source="openml",
            openml_name="adult",
            openml_id=1590,
            target_column=None,
            task_type="binary_classification",
            notes="Adult income benchmark; capped for smoke-check availability.",
            max_rows=5000,
            enabled=True,
        ),
        TabularDatasetSpec(
            name="wine_quality",
            source="openml",
            openml_name="wine-quality-white",
            openml_id=40498,
            target_column=None,
            task_type="multiclass_classification",
            notes="Wine quality classification benchmark.",
            max_rows=None,
            enabled=True,
        ),
        TabularDatasetSpec(
            name="mushroom",
            source="openml",
            openml_name="mushroom",
            openml_id=24,
            target_column=None,
            task_type="binary_classification",
            notes="Mushroom edibility benchmark with categorical features.",
            max_rows=5000,
            enabled=True,
        ),
        TabularDatasetSpec(
            name="australian_credit",
            source="openml",
            openml_name="Australian",
            openml_id=40981,
            target_column=None,
            task_type="binary_classification",
            notes="Australian credit approval benchmark.",
            max_rows=None,
            enabled=True,
        ),
    ]


def load_tabular_dataset(spec: TabularDatasetSpec) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    """Load a tabular classification dataset and return X, y, and metadata."""
    local_path = LOCAL_DATASET_DIR / f"{spec.name}.csv"
    if local_path.exists():
        X, y = _load_local_csv(spec, local_path)
    elif spec.name == "breast_cancer" or spec.source == "sklearn":
        X, y, _, _ = load_breast_cancer_dataset()
    elif spec.source == "openml":
        X, y = _load_openml_dataset(spec)
    else:
        raise ValueError(f"Unsupported dataset source for {spec.name!r}: {spec.source!r}.")

    X, y = _clean_loaded_frame(X, y)
    X, y = _apply_max_rows(X, y, spec.max_rows)
    metadata = _build_metadata(spec, X, y)
    return X, y, metadata


def preprocess_tabular_dataset(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Impute, scale, and one-hot encode a tabular dataset using train-fitted state."""
    numeric_columns = [
        column
        for column in X_train.columns
        if pd.api.types.is_numeric_dtype(X_train[column])
    ]
    categorical_columns = [
        column
        for column in X_train.columns
        if column not in numeric_columns
    ]
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_columns:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_columns))
    if categorical_columns:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("one_hot", _make_dense_one_hot_encoder()),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical_columns))
    if not transformers:
        raise ValueError("X_train must contain at least one feature column.")

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    train_array = preprocessor.fit_transform(X_train)
    val_array = preprocessor.transform(X_val)
    test_array = preprocessor.transform(X_test)
    train_array = _as_dense_float_array(train_array)
    val_array = _as_dense_float_array(val_array)
    test_array = _as_dense_float_array(test_array)

    feature_names = [str(name) for name in preprocessor.get_feature_names_out()]
    X_train_processed = pd.DataFrame(train_array, columns=feature_names, index=X_train.index)
    X_val_processed = pd.DataFrame(val_array, columns=feature_names, index=X_val.index)
    X_test_processed = pd.DataFrame(test_array, columns=feature_names, index=X_test.index)
    metadata = {
        "numeric_columns": [str(column) for column in numeric_columns],
        "categorical_columns": [str(column) for column in categorical_columns],
        "processed_feature_names": feature_names,
        "num_features_processed": len(feature_names),
    }
    metadata.update(
        _extract_preprocessing_fit_metadata(
            preprocessor=preprocessor,
            numeric_columns=numeric_columns,
            categorical_columns=categorical_columns,
        )
    )
    return X_train_processed, X_val_processed, X_test_processed, metadata


def make_stratified_splits(
    X: pd.DataFrame,
    y: pd.Series,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Create 60/20/20 train/validation/test splits, stratified when possible."""
    class_counts = y.value_counts(dropna=False)
    num_classes = int(class_counts.shape[0])
    if class_counts.min() < 3:
        raise ValueError(
            "Cannot create stratified 60/20/20 split because at least one class "
            f"has fewer than 3 samples: {class_counts.to_dict()}."
        )
    if int(round(len(y) * 0.2)) < num_classes:
        raise ValueError(
            "Cannot create stratified test split because the 20% split would have "
            f"fewer rows than classes: rows={len(y)}, classes={num_classes}."
        )

    try:
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            stratify=y,
            random_state=seed,
        )
        relative_val_size = 0.2 / 0.8
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val,
            y_train_val,
            test_size=relative_val_size,
            stratify=y_train_val,
            random_state=seed,
        )
    except ValueError as error:
        raise ValueError(f"Could not create stratified split: {error}") from error

    return X_train, X_val, X_test, y_train, y_val, y_test


def _load_local_csv(spec: TabularDatasetSpec, path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load a local CSV fallback dataset."""
    if spec.target_column is None:
        raise ValueError(
            f"Local CSV fallback for {spec.name!r} requires target_column in the spec."
        )
    frame = pd.read_csv(path)
    if spec.target_column not in frame.columns:
        raise ValueError(
            f"Target column {spec.target_column!r} not found in local CSV {path}."
        )
    y = frame[spec.target_column].rename("target")
    X = frame.drop(columns=[spec.target_column])
    return X, y


def _load_openml_dataset(spec: TabularDatasetSpec) -> tuple[pd.DataFrame, pd.Series]:
    """Load an OpenML dataset by id when available, then by name."""
    fetch_kwargs: dict[str, Any] = {"as_frame": True}
    if spec.openml_id is not None:
        dataset = fetch_openml(data_id=spec.openml_id, **fetch_kwargs)
    elif spec.openml_name is not None:
        dataset = fetch_openml(name=spec.openml_name, **fetch_kwargs)
    else:
        raise ValueError(f"OpenML spec {spec.name!r} needs openml_id or openml_name.")

    X = dataset.data
    y = dataset.target
    if y is None and spec.target_column is not None and spec.target_column in X.columns:
        y = X[spec.target_column]
        X = X.drop(columns=[spec.target_column])
    if y is None:
        raise ValueError(
            f"OpenML dataset {spec.name!r} did not expose a target column. "
            "Set target_column or choose another OpenML task."
        )
    return pd.DataFrame(X), pd.Series(y, name="target")


def _clean_loaded_frame(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Normalize loaded X/y objects and drop rows with missing targets."""
    X = pd.DataFrame(X).copy()
    X.columns = [str(column).strip().replace(" ", "_") for column in X.columns]
    y = pd.Series(y, name="target")
    valid_target_mask = ~y.isna()
    X = X.loc[valid_target_mask].reset_index(drop=True)
    y = y.loc[valid_target_mask].reset_index(drop=True)
    return X, y


def _apply_max_rows(
    X: pd.DataFrame,
    y: pd.Series,
    max_rows: int | None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Subsample large datasets deterministically when max_rows is set."""
    if max_rows is None or len(X) <= max_rows:
        return X, y
    combined = X.copy()
    combined["__target__"] = y.to_numpy()
    sampled = combined.sample(n=max_rows, random_state=42)
    y_sampled = sampled["__target__"].rename("target").reset_index(drop=True)
    X_sampled = sampled.drop(columns=["__target__"]).reset_index(drop=True)
    return X_sampled, y_sampled


def _build_metadata(
    spec: TabularDatasetSpec,
    X: pd.DataFrame,
    y: pd.Series,
) -> dict[str, Any]:
    """Build dataset metadata used by availability reports."""
    numeric_columns = [
        str(column)
        for column in X.columns
        if pd.api.types.is_numeric_dtype(X[column])
    ]
    categorical_columns = [
        str(column)
        for column in X.columns
        if str(column) not in set(numeric_columns)
    ]
    class_names = [str(value) for value in sorted(y.dropna().unique(), key=lambda item: str(item))]
    return {
        "dataset_name": spec.name,
        "source": spec.source,
        "num_samples": int(X.shape[0]),
        "num_features_raw": int(X.shape[1]),
        "num_classes": int(y.nunique(dropna=True)),
        "class_names": class_names,
        "num_missing_values": int(X.isna().sum().sum()),
        "categorical_columns": categorical_columns,
        "numeric_columns": numeric_columns,
    }


def _make_dense_one_hot_encoder() -> OneHotEncoder:
    """Create a dense OneHotEncoder across sklearn versions."""
    parameters = signature(OneHotEncoder).parameters
    if "sparse_output" in parameters:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _extract_preprocessing_fit_metadata(
    preprocessor: ColumnTransformer,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> dict[str, Any]:
    """Return fitted imputer and one-hot category metadata for later reuse."""
    numeric_impute_values: dict[str, float] = {}
    categorical_impute_values: dict[str, str] = {}
    categorical_categories: dict[str, list[str]] = {}

    if numeric_columns:
        numeric_pipeline = preprocessor.named_transformers_["numeric"]
        numeric_imputer = numeric_pipeline.named_steps["imputer"]
        numeric_impute_values = {
            str(column): float(value)
            for column, value in zip(numeric_columns, numeric_imputer.statistics_)
        }

    if categorical_columns:
        categorical_pipeline = preprocessor.named_transformers_["categorical"]
        categorical_imputer = categorical_pipeline.named_steps["imputer"]
        one_hot_encoder = categorical_pipeline.named_steps["one_hot"]
        categorical_impute_values = {
            str(column): str(_metadata_scalar(value))
            for column, value in zip(categorical_columns, categorical_imputer.statistics_)
        }
        categorical_categories = {
            str(column): [str(_metadata_scalar(value)) for value in categories]
            for column, categories in zip(categorical_columns, one_hot_encoder.categories_)
        }

    return {
        "numeric_impute_values": numeric_impute_values,
        "categorical_impute_values": categorical_impute_values,
        "categorical_categories": categorical_categories,
    }


def _metadata_scalar(value: Any) -> Any:
    """Convert numpy scalar metadata to plain Python scalar values."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def _as_dense_float_array(values: Any) -> np.ndarray:
    """Convert transformer output to a dense finite-compatible float array."""
    if hasattr(values, "toarray"):
        values = values.toarray()
    return np.asarray(values, dtype=float)
