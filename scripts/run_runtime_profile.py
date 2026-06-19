"""Reproduce runtime and complexity profile."""

from __future__ import annotations

import time

import pandas as pd

from _benchmark_common import (
    DATASET_NAMES,
    PROJECT_ROOT,
    PreparedDataset,
    encode_labels,
    ensure_dir,
    train_basic_model,
    train_rulebudget_model,
)
from src.dataset_registry import get_benchmark_dataset_specs, load_tabular_dataset, make_stratified_splits, preprocess_tabular_dataset
from src.mixed_fuzzy_membership import build_mixed_fuzzy_memberships
from src.rule_extraction import build_candidate_rules, compute_rule_activations

MAX_CANDIDATE_RULES_GUARDRAIL = 20000


def main() -> None:
    """Measure one deterministic CPU run per dataset with seed 0."""
    output_dir = ensure_dir(PROJECT_ROOT / "results" / "experiments" / "runtime_profile")
    specs = {spec.name: spec for spec in get_benchmark_dataset_specs()}
    rows: list[dict[str, object]] = []
    seed = 0
    for dataset_name in DATASET_NAMES:
        total_start = time.perf_counter()
        X, y, _ = load_tabular_dataset(specs[dataset_name])
        X_train_raw, X_val_raw, X_test_raw, y_train_raw, y_val_raw, y_test_raw = make_stratified_splits(X, y, seed=seed)

        start = time.perf_counter()
        X_train_processed, X_val_processed, X_test_processed, preprocessing_metadata = preprocess_tabular_dataset(X_train_raw, X_val_raw, X_test_raw)
        preprocessing_seconds = time.perf_counter() - start

        start = time.perf_counter()
        mixed = build_mixed_fuzzy_memberships(X_train_raw, X_val_raw, X_test_raw, preprocessing_metadata)
        membership_seconds = time.perf_counter() - start

        start = time.perf_counter()
        candidate_rules = build_candidate_rules(
            fuzzy_term_names=list(mixed.train_memberships.columns),
            max_rule_length=2,
            include_length_1=True,
            include_length_2=True,
            allow_same_feature_pairs=False,
        )
        rule_generation_mode = "length_1_and_2"
        if len(candidate_rules) > MAX_CANDIDATE_RULES_GUARDRAIL:
            candidate_rules = build_candidate_rules(
                fuzzy_term_names=list(mixed.train_memberships.columns),
                max_rule_length=1,
                include_length_1=True,
                include_length_2=False,
                allow_same_feature_pairs=False,
            )
            rule_generation_mode = "length_1_only_fallback"
        candidate_rule_seconds = time.perf_counter() - start

        start = time.perf_counter()
        A_train = compute_rule_activations(mixed.train_memberships, candidate_rules)
        A_val = compute_rule_activations(mixed.val_memberships, candidate_rules)
        A_test = compute_rule_activations(mixed.test_memberships, candidate_rules)
        rule_activation_seconds = time.perf_counter() - start

        y_train, y_val, y_test, class_names = encode_labels(y_train_raw, y_val_raw, y_test_raw)
        prepared = PreparedDataset(
            name=dataset_name,
            seed=seed,
            X_train_processed=X_train_processed,
            X_val_processed=X_val_processed,
            X_test_processed=X_test_processed,
            y_train=y_train,
            y_val=y_val,
            y_test=y_test,
            class_names=class_names,
            U_train=mixed.train_memberships,
            U_val=mixed.val_memberships,
            U_test=mixed.test_memberships,
            A_train=A_train,
            A_val=A_val,
            A_test=A_test,
            candidate_rules=candidate_rules,
            rule_generation_mode=rule_generation_mode,
            preprocessing_metadata=preprocessing_metadata,
            mixed_metadata=mixed.preprocessing_metadata,
        )

        start = time.perf_counter()
        train_basic_model(prepared, epochs=50)
        basic_fuzzy_train_seconds = time.perf_counter() - start

        start = time.perf_counter()
        train_rulebudget_model(prepared, epochs=50)
        rulebudget_train_seconds = time.perf_counter() - start

        total_runtime_seconds = time.perf_counter() - total_start
        rows.append(
            {
                "dataset": dataset_name,
                "seed": seed,
                "total_runtime_seconds": total_runtime_seconds,
                "preprocessing_seconds": preprocessing_seconds,
                "membership_seconds": membership_seconds,
                "candidate_rule_seconds": candidate_rule_seconds,
                "rule_activation_seconds": rule_activation_seconds,
                "basic_fuzzy_train_seconds": basic_fuzzy_train_seconds,
                "rulebudget_train_seconds": rulebudget_train_seconds,
                "train_time_ratio_rulebudget_to_basic": rulebudget_train_seconds / max(basic_fuzzy_train_seconds, 1e-12),
                "num_mixed_terms": int(mixed.train_memberships.shape[1]),
                "num_candidate_rules": len(candidate_rules),
                "max_candidate_rules_guardrail": MAX_CANDIDATE_RULES_GUARDRAIL,
                "rule_generation_mode": rule_generation_mode,
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "runtime_complexity_metrics.csv", index=False)
    numeric_cols = [column for column in frame.columns if column not in {"dataset", "rule_generation_mode"}]
    frame[numeric_cols].mean(numeric_only=True).to_frame("mean").to_csv(output_dir / "runtime_complexity_summary.csv")
    report_lines = [
        "Timings are environment-specific and are not hardware-independent scalability evidence.",
        "One deterministic CPU run is recorded per dataset with seed 0.",
        "The profile separates preprocessing, mixed memberships, candidate rules, activations, basic branch training, and RuleBudget-FRN training.",
    ]
    (output_dir / "runtime_complexity_report.md").write_text("# Runtime Profile Report\n\n" + "\n".join(report_lines) + "\n", encoding="utf-8")
    print("Runtime profile completed.")


if __name__ == "__main__":
    main()
