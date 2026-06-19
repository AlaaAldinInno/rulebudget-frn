"""Run the RIPPER crisp rule-set baseline with wittgenstein."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from _benchmark_common import DATASET_NAMES, PROJECT_ROOT, SEEDS, ensure_dir, metric_row, prepare_dataset, save_rows, summarize_metrics, tensor_from_frame, train_rulebudget_model, write_report
from _compact_selector_common import agreement_score, macro_f1_score


def hybrid_predictions(model, U, A) -> np.ndarray:
    """Return frozen hybrid predictions for one split."""
    components = model.compute_logits_components(tensor_from_frame(U), A)
    return components["total_logits"].argmax(dim=1).detach().cpu().numpy()


def write_ripper_pairwise_tests(ripper_metrics: pd.DataFrame, output_dir) -> bool:
    """Write paired dataset-level tests against benchmark outputs when available."""
    benchmark_path = PROJECT_ROOT / "results" / "experiments" / "benchmark" / "repeated_seed_metrics.csv"
    if not benchmark_path.exists():
        return False
    benchmark = pd.read_csv(benchmark_path)
    benchmark_validation = benchmark[benchmark["split"] == "validation"]
    ripper_validation = ripper_metrics[ripper_metrics["split"] == "validation"]
    ripper_means = ripper_validation.groupby("dataset")["macro_f1"].mean().rename("RIPPER")
    benchmark_means = benchmark_validation.groupby(["dataset", "model"])["macro_f1"].mean().reset_index()
    rows: list[dict[str, object]] = []
    for model_name, model_frame in benchmark_means.groupby("model"):
        comparator = model_frame.set_index("dataset")["macro_f1"].rename(str(model_name))
        paired = pd.concat([ripper_means, comparator], axis=1).dropna()
        if len(paired) >= 2:
            try:
                statistic, p_value = wilcoxon(paired["RIPPER"], paired[str(model_name)], zero_method="wilcox")
            except ValueError:
                statistic, p_value = 0.0, 1.0
            rows.append({"model_a": "RIPPER", "model_b": str(model_name), "wilcoxon_statistic": statistic, "p_value": p_value, "num_datasets": len(paired)})
    if not rows:
        return False
    pd.DataFrame(rows).to_csv(output_dir / "ripper_statistical_tests.csv", index=False)
    return True


def main() -> None:
    """Run RIPPER true-label and surrogate baselines."""
    try:
        import wittgenstein as lw
    except ImportError as error:
        raise SystemExit("Install optional dependency with: pip install wittgenstein==0.3.5") from error
    output_dir = ensure_dir(PROJECT_ROOT / "results" / "experiments" / "ripper")
    rows: list[dict[str, object]] = []
    complexity_rows: list[dict[str, object]] = []
    surrogate_rows: list[dict[str, object]] = []
    for dataset_name in DATASET_NAMES:
        for seed in SEEDS:
            prepared = prepare_dataset(dataset_name, seed=seed)
            model = lw.RIPPER(random_state=seed)
            model.fit(prepared.X_train_processed, prepared.y_train.numpy())
            ruleset_text = str(model.ruleset_)
            rule_count = ruleset_text.count("[")
            condition_count = ruleset_text.count("^") + rule_count
            complexity_rows.append({"dataset": dataset_name, "seed": seed, "num_rules": rule_count, "total_conditions": condition_count, "average_rule_length": condition_count / max(rule_count, 1)})
            for split, X, y in [("validation", prepared.X_val_processed, prepared.y_val), ("test", prepared.X_test_processed, prepared.y_test)]:
                rows.append(metric_row(dataset_name, seed, "RIPPER", split, y.numpy(), model.predict(X)))

            teacher = train_rulebudget_model(prepared, epochs=50)
            teacher_train = hybrid_predictions(teacher, prepared.U_train, prepared.A_train)
            teacher_val = hybrid_predictions(teacher, prepared.U_val, prepared.A_val)
            teacher_test = hybrid_predictions(teacher, prepared.U_test, prepared.A_test)
            surrogate = lw.RIPPER(random_state=seed)
            surrogate.fit(prepared.X_train_processed, teacher_train)
            for split, X, teacher_pred in [("validation", prepared.X_val_processed, teacher_val), ("test", prepared.X_test_processed, teacher_test)]:
                pred = surrogate.predict(X)
                surrogate_rows.append({"dataset": dataset_name, "seed": seed, "split": split, "fidelity_macro_f1": macro_f1_score(teacher_pred, pred), "agreement": agreement_score(teacher_pred, pred)})

    metrics = save_rows(rows, output_dir / "ripper_baseline_metrics.csv")
    summarize_metrics(metrics, ["model", "split"]).to_csv(output_dir / "ripper_baseline_summary.csv", index=False)
    dataset_summary = metrics.groupby(["dataset", "split"])[["accuracy", "macro_f1", "balanced_accuracy"]].agg(["mean", "std"]).reset_index()
    dataset_summary.to_csv(output_dir / "ripper_dataset_summary.csv", index=False)
    pd.DataFrame(complexity_rows).to_csv(output_dir / "ripper_complexity_summary.csv", index=False)
    pd.DataFrame(surrogate_rows).to_csv(output_dir / "ripper_surrogate_fidelity.csv", index=False)
    wrote_tests = write_ripper_pairwise_tests(metrics, output_dir)
    report_lines = ["RIPPER true-label metrics and surrogate fidelity to the frozen hybrid are computed separately."]
    if wrote_tests:
        report_lines.append("Paired dataset-level statistical tests were written because benchmark outputs were available.")
    else:
        report_lines.append("No statistical-test file was written because comparator benchmark outputs were unavailable.")
    write_report(output_dir / "ripper_report.md", "RIPPER Baseline Report", report_lines)
    print("RIPPER baseline completed.")


if __name__ == "__main__":
    main()
