"""Run the leakage-safe RuleBudget-FRN-CS compact selector."""

from __future__ import annotations

import numpy as np
import pandas as pd

from _benchmark_common import DATASET_NAMES, PROJECT_ROOT, SEEDS, ensure_dir, prepare_dataset, tensor_from_frame, train_rulebudget_model, write_report
from _compact_selector_common import (
    candidate_pool_by_prescore,
    class_weight_margins,
    compact_selector_metrics,
    fidelity_greedy,
    gate_top_b,
    training_supports,
)


def hybrid_predictions(model, U, A) -> np.ndarray:
    """Return frozen hybrid predictions for one split."""
    components = model.compute_logits_components(tensor_from_frame(U), A)
    return np.argmax(components["total_logits"].detach().cpu().numpy(), axis=1)


def main() -> None:
    """Evaluate GateTopB and FidelityGreedy with train-only selection."""
    output_dir = ensure_dir(PROJECT_ROOT / "results" / "experiments" / "compact_selector")
    rows: list[dict[str, object]] = []
    budgets = [20, 50]
    for dataset_name in DATASET_NAMES:
        for seed in SEEDS:
            prepared = prepare_dataset(dataset_name, seed=seed)
            model = train_rulebudget_model(prepared, epochs=50)
            teacher_train = hybrid_predictions(model, prepared.U_train, prepared.A_train)
            teacher_val = hybrid_predictions(model, prepared.U_val, prepared.A_val)
            teacher_test = hybrid_predictions(model, prepared.U_test, prepared.A_test)
            rule_scores = model.rule_class_weights.detach().cpu().numpy()
            gates = model.compute_effective_rule_gates().detach().cpu().numpy()
            margins = class_weight_margins(rule_scores)
            supports = training_supports(prepared.A_train.numpy())
            pool, pre_scores = candidate_pool_by_prescore(gates, margins, supports, max_pool_size=300)
            del pre_scores
            fallback = int(np.bincount(prepared.y_train.numpy()).argmax())
            split_payloads = [
                ("validation", prepared.A_val.numpy(), prepared.y_val.numpy(), teacher_val),
                ("test", prepared.A_test.numpy(), prepared.y_test.numpy(), teacher_test),
            ]
            for budget in budgets:
                effective_budget = min(budget, len(pool))
                selections = {
                    "GateTopB": [item.rule_index for item in gate_top_b(gates, pool, effective_budget)],
                    "FidelityGreedy": [
                        item.rule_index
                        for item in fidelity_greedy(
                            prepared.A_train.numpy(),
                            rule_scores,
                            teacher_train,
                            gates,
                            pool,
                            effective_budget,
                            fallback,
                            prepared.candidate_rules,
                        )
                    ],
                }
                for selector, selected in selections.items():
                    for split, A_split, y_split, teacher_split in split_payloads:
                        metrics = compact_selector_metrics(
                            A_split,
                            rule_scores,
                            selected,
                            y_split,
                            teacher_split,
                            fallback,
                            prepared.candidate_rules,
                        )
                        rows.append(
                            {
                                "dataset": dataset_name,
                                "seed": seed,
                                "selector": selector,
                                "budget": budget,
                                "split": split,
                                "candidate_rules": len(prepared.candidate_rules),
                                "candidate_pool_size": len(pool),
                                "selected_rule_count": len(selected),
                                "selection_split": "train",
                                **metrics,
                            }
                        )
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "compact_selector_metrics.csv", index=False)
    frame.groupby(["selector", "split"])[["fidelity_macro_f1", "agreement", "true_macro_f1", "coverage", "redundancy"]].agg(["mean", "std"]).reset_index().to_csv(output_dir / "compact_selector_summary.csv", index=False)
    frame.groupby(["dataset", "selector", "split"])[["fidelity_macro_f1", "agreement", "true_macro_f1"]].mean().reset_index().to_csv(output_dir / "compact_selector_by_dataset.csv", index=False)
    frame.groupby(["budget", "selector", "split"])[["fidelity_macro_f1", "agreement", "true_macro_f1", "coverage", "redundancy"]].mean().reset_index().to_csv(output_dir / "compact_selector_by_budget.csv", index=False)
    frame[frame["split"] == "test"].to_csv(output_dir / "compact_selector_test_confirmation.csv", index=False)
    write_report(
        output_dir / "compact_selector_report.md",
        "Compact Selector Report",
        [
            "Selection is performed on the training split only.",
            "Validation is the main reporting split.",
            "Test is confirmation only.",
            "B=20 and B=50 are compact inspection budgets.",
            "B=200 is not evaluated here as a human-audit list.",
            "The candidate pool uses the original pre-score based on gate, class-weight margin, and training support.",
            "GateTopB orders the candidate pool by learned teacher gate value.",
        ],
    )
    print("Compact selector completed.")


if __name__ == "__main__":
    main()
