"""Fast one-dataset sanity check for RuleBudget-FRN."""

from __future__ import annotations

from _benchmark_common import (
    PROJECT_ROOT,
    ensure_dir,
    evaluate_rulebudget_rows,
    extract_top_rules,
    prepare_dataset,
    save_rows,
    train_rulebudget_model,
    write_report,
)
from _compact_selector_common import candidate_pool_by_prescore, class_weight_margins, gate_top_b, training_supports


def main() -> None:
    """Run a quick breast_cancer training and extraction check."""
    output_dir = ensure_dir(PROJECT_ROOT / "results" / "smoke")
    prepared = prepare_dataset("breast_cancer", seed=0)
    model = train_rulebudget_model(prepared, budget=20, hidden_dim=8, epochs=2)
    rows = evaluate_rulebudget_rows(prepared, model)
    metrics_path = output_dir / "smoke_metrics.csv"
    save_rows(rows, metrics_path)
    gate_values = model.compute_effective_rule_gates().detach().cpu().numpy()
    rule_scores = model.rule_class_weights.detach().cpu().numpy()
    pool, _ = candidate_pool_by_prescore(
        gate_values,
        class_weight_margins(rule_scores),
        training_supports(prepared.A_train.numpy()),
        max_pool_size=300,
    )
    selected = gate_top_b(gate_values, pool, budget=min(20, len(pool)))
    rules = extract_top_rules(model, prepared, top_b=min(5, len(prepared.candidate_rules)))
    report_path = output_dir / "smoke_test_report.md"
    write_report(
        report_path,
        "Smoke Test Report",
        [
            f"Dataset: {prepared.name}",
            f"Candidate rules: {len(prepared.candidate_rules)}",
            f"Selected compact rules: {len(selected)}",
            f"Metrics file: {metrics_path.relative_to(PROJECT_ROOT)}",
            "",
            "Top readable rules:",
            *[f"- {rule}" for rule in rules],
        ],
    )
    if not metrics_path.exists():
        raise AssertionError("Smoke metrics were not created.")
    if not report_path.exists():
        raise AssertionError("Smoke report was not created.")
    print("Smoke test passed.")


if __name__ == "__main__":
    main()
