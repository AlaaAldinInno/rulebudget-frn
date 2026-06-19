"""Aggregate benchmark outputs into dataset-level summaries and tests."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

from _benchmark_common import PROJECT_ROOT, ensure_dir, write_report


def holm_adjust(p_values: list[float]) -> list[float]:
    """Return Holm-adjusted p-values in original order."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (m - rank) * float(p_values[index]))
        running_max = max(running_max, value)
        adjusted[index] = running_max
    return adjusted


def main() -> None:
    """Analyze validation macro-F1 after averaging seeds within each dataset."""
    input_path = PROJECT_ROOT / "results" / "experiments" / "benchmark" / "repeated_seed_metrics.csv"
    if not input_path.exists():
        raise FileNotFoundError("Run scripts/run_benchmark.py before analysis.")
    output_dir = ensure_dir(PROJECT_ROOT / "results" / "experiments" / "analysis")
    metrics = pd.read_csv(input_path)
    validation = metrics[metrics["split"] == "validation"].copy()
    if validation.empty:
        raise ValueError("No validation rows found in benchmark metrics.")

    dataset_means = validation.groupby(["dataset", "model"], dropna=False)["macro_f1"].mean().reset_index()
    model_summary = dataset_means.groupby("model", dropna=False)["macro_f1"].agg(["mean", "std", "count"]).reset_index()
    model_summary.to_csv(output_dir / "model_summary.csv", index=False)

    matrix = dataset_means.pivot(index="dataset", columns="model", values="macro_f1").dropna(axis=0, how="any")
    if matrix.empty:
        raise ValueError("Dataset-level model matrix is empty after dropping incomplete rows.")

    ranks = matrix.rank(axis=1, ascending=False, method="average")
    average_ranks = ranks.mean(axis=0).sort_values().reset_index()
    average_ranks.columns = ["model", "average_rank"]
    average_ranks.to_csv(output_dir / "average_ranks.csv", index=False)

    winners = []
    for dataset, row in matrix.iterrows():
        best_value = row.max()
        for model in row.index[row == best_value].tolist():
            winners.append({"dataset": dataset, "model": model, "win_fraction": 1.0 / int((row == best_value).sum())})
    win_counts = pd.DataFrame(winners).groupby("model", dropna=False)["win_fraction"].sum().reset_index()
    win_counts = win_counts.rename(columns={"win_fraction": "dataset_win_count"}).sort_values("dataset_win_count", ascending=False)
    win_counts.to_csv(output_dir / "dataset_win_counts.csv", index=False)

    if matrix.shape[1] >= 3 and matrix.shape[0] >= 2:
        statistic, p_value = friedmanchisquare(*[matrix[column].to_numpy() for column in matrix.columns])
        friedman = pd.DataFrame([{"friedman_statistic": float(statistic), "p_value": float(p_value), "num_datasets": int(matrix.shape[0]), "num_models": int(matrix.shape[1])}])
    else:
        friedman = pd.DataFrame([{"friedman_statistic": np.nan, "p_value": np.nan, "num_datasets": int(matrix.shape[0]), "num_models": int(matrix.shape[1])}])
    friedman.to_csv(output_dir / "friedman_test.csv", index=False)

    pair_rows: list[dict[str, object]] = []
    raw_p_values: list[float] = []
    for left, right in combinations(matrix.columns, 2):
        paired = matrix[[left, right]].dropna()
        if len(paired) >= 2:
            try:
                statistic, p_value = wilcoxon(paired[left], paired[right], zero_method="wilcox")
            except ValueError:
                statistic, p_value = 0.0, 1.0
        else:
            statistic, p_value = np.nan, np.nan
        raw_p_values.append(float(p_value) if np.isfinite(p_value) else 1.0)
        pair_rows.append({"model_a": left, "model_b": right, "wilcoxon_statistic": statistic, "p_value": p_value, "num_datasets": len(paired)})
    adjusted = holm_adjust(raw_p_values)
    for row, adjusted_p in zip(pair_rows, adjusted):
        row["holm_p_value"] = adjusted_p
    pd.DataFrame(pair_rows).to_csv(output_dir / "pairwise_wilcoxon_holm.csv", index=False)

    fidelity_cols = [
        "dataset",
        "model",
        "rule_to_hybrid_macro_f1",
        "rule_to_hybrid_agreement",
        "rule_budget",
        "selected_rule_count",
        "num_candidate_rules",
        "mean_rule_support",
        "mean_rule_score_proxy",
        "num_mixed_terms",
        "rule_generation_mode",
    ]
    available = [column for column in fidelity_cols if column in validation.columns]
    rule_rows = validation[validation["model"].astype(str).str.contains("RuleBudget-FRN")]
    rule_rows[available].to_csv(output_dir / "rulebudget_fidelity_summary.csv", index=False)

    write_report(
        output_dir / "analysis_report.md",
        "Benchmark Analysis Report",
        [
            "Statistical tests are computed on dataset-level mean validation macro-F1 values.",
            f"Datasets in complete model matrix: {matrix.shape[0]}",
            f"Models in complete model matrix: {matrix.shape[1]}",
            "Average ranks, dataset win counts, Friedman test, and Holm-adjusted pairwise Wilcoxon tests were generated.",
        ],
    )
    print("Benchmark analysis completed.")


if __name__ == "__main__":
    main()
