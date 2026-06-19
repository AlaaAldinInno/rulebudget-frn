"""Run compact interpretable tabular baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

from _benchmark_common import DATASET_NAMES, PROJECT_ROOT, SEEDS, ensure_dir, metric_row, prepare_dataset, save_rows, summarize_metrics, write_report


def validation_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return validation macro-F1 for model selection."""
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def fit_compact_tree(prepared, seed: int) -> tuple[DecisionTreeClassifier, dict[str, object]]:
    """Select a compact tree by validation macro-F1 and complexity tie-breaks."""
    best_model: DecisionTreeClassifier | None = None
    best_info: dict[str, object] | None = None
    best_key: tuple[float, int, int] | None = None
    for max_depth in [2, 3, 4, 5, None]:
        for min_samples_leaf in [1, 5, 10]:
            model = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=seed)
            model.fit(prepared.X_train_processed, prepared.y_train.numpy())
            score = validation_macro_f1(prepared.y_val.numpy(), model.predict(prepared.X_val_processed))
            leaves = int(model.get_n_leaves())
            depth = int(model.get_depth())
            key = (score, -leaves, -depth)
            if best_key is None or key > best_key:
                best_key = key
                best_model = model
                best_info = {
                    "selected_max_depth": max_depth if max_depth is not None else "None",
                    "selected_min_samples_leaf": min_samples_leaf,
                    "num_leaves": leaves,
                    "fitted_depth": depth,
                    "selection_validation_macro_f1": score,
                }
    if best_model is None or best_info is None:
        raise RuntimeError("No compact tree candidate was fitted.")
    return best_model, best_info


def fit_oner(prepared) -> dict[str, object]:
    """Select OneR using train-only quantile thresholds and validation macro-F1."""
    X_train = prepared.X_train_processed
    X_val = prepared.X_val_processed
    y_train = prepared.y_train.numpy()
    y_val = prepared.y_val.numpy()
    classes = sorted(np.unique(y_train).tolist())
    if len(classes) != 2:
        raise ValueError("OneR implementation expects binary encoded labels.")
    best: dict[str, object] | None = None
    best_score = -1.0
    for column in X_train.columns:
        values_train = X_train[column].to_numpy(dtype=float)
        thresholds = np.quantile(values_train, [0.25, 0.5, 0.75])
        for threshold in sorted(set(float(value) for value in thresholds)):
            for high_class, low_class in [(classes[1], classes[0]), (classes[0], classes[1])]:
                pred_val = np.where(X_val[column].to_numpy(dtype=float) >= threshold, high_class, low_class)
                score = validation_macro_f1(y_val, pred_val)
                if score > best_score:
                    best_score = score
                    best = {
                        "selected_feature": str(column),
                        "selected_threshold": float(threshold),
                        "selected_high_class": int(high_class),
                        "selected_low_class": int(low_class),
                        "selection_validation_macro_f1": float(score),
                    }
    if best is None:
        raise RuntimeError("No OneR candidate was fitted.")
    return best


def predict_oner(X: pd.DataFrame, model_info: dict[str, object]) -> np.ndarray:
    """Predict with selected OneR rule."""
    column = str(model_info["selected_feature"])
    threshold = float(model_info["selected_threshold"])
    high_class = int(model_info["selected_high_class"])
    low_class = int(model_info["selected_low_class"])
    return np.where(X[column].to_numpy(dtype=float) >= threshold, high_class, low_class)


def main() -> None:
    """Run compact tree, fixed shallow tree, and OneR baselines."""
    output_dir = ensure_dir(PROJECT_ROOT / "results" / "experiments" / "interpretable_baselines")
    rows: list[dict[str, object]] = []
    for dataset_name in DATASET_NAMES:
        for seed in SEEDS:
            prepared = prepare_dataset(dataset_name, seed=seed)
            compact_tree, compact_info = fit_compact_tree(prepared, seed)
            shallow_tree = DecisionTreeClassifier(max_depth=3, random_state=seed)
            shallow_tree.fit(prepared.X_train_processed, prepared.y_train.numpy())
            oner_info = fit_oner(prepared)
            for split, X, y in [("validation", prepared.X_val_processed, prepared.y_val), ("test", prepared.X_test_processed, prepared.y_test)]:
                rows.append(metric_row(dataset_name, seed, "Compact Decision Tree", split, y.numpy(), compact_tree.predict(X), **compact_info))
                rows.append(metric_row(dataset_name, seed, "Shallow Decision Tree", split, y.numpy(), shallow_tree.predict(X), selected_max_depth=3, selected_min_samples_leaf=1, num_leaves=int(shallow_tree.get_n_leaves()), fitted_depth=int(shallow_tree.get_depth())))
                rows.append(metric_row(dataset_name, seed, "OneR", split, y.numpy(), predict_oner(X, oner_info), **oner_info))
    metrics = save_rows(rows, output_dir / "interpretable_baseline_metrics.csv")
    summarize_metrics(metrics, ["model", "split"]).to_csv(output_dir / "interpretable_baseline_summary.csv", index=False)
    summarize_metrics(metrics, ["dataset", "model", "split"]).to_csv(output_dir / "interpretable_baseline_statistical_tests.csv", index=False)
    write_report(output_dir / "interpretable_baseline_report.md", "Interpretable Baseline Report", ["Compact tree and OneR model choices are selected by validation macro-F1 using training-fitted candidates only."])
    print("Interpretable baselines completed.")


if __name__ == "__main__":
    main()
