"""Run the repeated-seed RuleBudget-FRN benchmark."""

from __future__ import annotations

import pandas as pd

from _benchmark_common import (
    DATASET_NAMES,
    PROJECT_ROOT,
    SEEDS,
    assert_finite_metrics,
    ensure_dir,
    evaluate_basic_rows,
    evaluate_rulebudget_rows,
    evaluate_sklearn_rows,
    prepare_dataset,
    save_rows,
    summarize_metrics,
    train_basic_model,
    train_rulebudget_model,
    write_report,
)


def summarize_rulebudget(frame: pd.DataFrame) -> pd.DataFrame:
    """Summarize RuleBudget-FRN predictive and diagnostic metrics."""
    rule_frame = frame[frame["model"].str.contains("RuleBudget-FRN")].copy()
    columns = [
        "accuracy",
        "macro_f1",
        "balanced_accuracy",
        "rule_to_hybrid_macro_f1",
        "rule_to_hybrid_agreement",
        "selected_rule_count",
        "num_candidate_rules",
        "mean_rule_support",
        "mean_rule_score_proxy",
        "num_mixed_terms",
    ]
    present = [column for column in columns if column in rule_frame.columns]
    return rule_frame.groupby(["model", "split"], dropna=False)[present].agg(["mean", "std"]).reset_index()


def main() -> None:
    """Run all public benchmark datasets and seeds."""
    output_dir = ensure_dir(PROJECT_ROOT / "results" / "experiments" / "benchmark")
    rows: list[dict[str, object]] = []
    failures: list[str] = []
    for dataset_name in DATASET_NAMES:
        for seed in SEEDS:
            try:
                prepared = prepare_dataset(dataset_name, seed=seed)
                rows.extend(evaluate_sklearn_rows(prepared))
                basic = train_basic_model(prepared, epochs=50)
                rows.extend(evaluate_basic_rows(prepared, basic))
                rulebudget = train_rulebudget_model(prepared, epochs=50)
                rows.extend(evaluate_rulebudget_rows(prepared, rulebudget))
                print(f"completed {dataset_name} seed {seed}")
            except Exception as error:  # noqa: BLE001
                failures.append(f"{dataset_name} seed {seed}: {error}")
                print(f"failed {dataset_name} seed {seed}: {error}")
    metrics = save_rows(rows, output_dir / "repeated_seed_metrics.csv")
    if metrics.empty:
        raise RuntimeError("No benchmark rows were produced.")
    assert_finite_metrics(metrics[["accuracy", "macro_f1", "balanced_accuracy"]])
    summary = summarize_metrics(metrics, ["model", "split"])
    summary.to_csv(output_dir / "repeated_seed_summary.csv", index=False)
    summarize_rulebudget(metrics).to_csv(output_dir / "repeated_seed_rulebudget_summary.csv", index=False)
    write_report(
        output_dir / "repeated_seed_report.md",
        "Repeated-Seed Benchmark Report",
        [
            "Validation macro-F1 is the primary interpretation metric.",
            "Test metrics are confirmation only.",
            "RuleBudget-FRN rows include rule-to-hybrid fidelity, support, score-proxy, budget, and rule-count diagnostics.",
            f"Metric rows: {len(metrics)}",
            f"Failures: {len(failures)}",
            *[f"- {failure}" for failure in failures],
        ],
    )
    print("Benchmark completed.")


if __name__ == "__main__":
    main()
