"""Reproduce rule-stability metrics across seeds."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
import torch

from _benchmark_common import DATASET_NAMES, PROJECT_ROOT, SEEDS, ensure_dir, prepare_dataset, train_rulebudget_model, write_report

TOP_N_VALUES = [10, 20, 50]


def rule_signature(rule) -> tuple[str, ...]:
    """Return ordered antecedent fuzzy-term identity for a rule."""
    return tuple(str(term) for term in rule.antecedent_terms)


def top_rule_maps(model, candidate_rules, top_n: int) -> dict[tuple[str, ...], int]:
    """Return top-N rule signatures mapped to predicted class index."""
    gates = model.compute_effective_rule_gates().detach().cpu().numpy()
    order = np.argsort(-gates, kind="mergesort")[: min(top_n, len(candidate_rules))]
    class_weights = model.rule_class_weights.detach().cpu()
    predicted_classes = torch.argmax(class_weights, dim=1).numpy()
    return {rule_signature(candidate_rules[int(index)]): int(predicted_classes[int(index)]) for index in order}


def class_consistency(left: dict[tuple[str, ...], int], right: dict[tuple[str, ...], int], overlap: set[tuple[str, ...]]) -> float:
    """Return agreement of predicted class assignments on overlapping rule identities."""
    if not overlap:
        return 0.0
    return float(np.mean([left[item] == right[item] for item in overlap]))


def main() -> None:
    """Train seed-specific models and compare top-N rule overlap."""
    output_dir = ensure_dir(PROJECT_ROOT / "results" / "experiments" / "rule_stability")
    rule_maps: dict[tuple[str, int, int], dict[tuple[str, ...], int]] = {}
    for dataset_name in DATASET_NAMES:
        for seed in SEEDS:
            prepared = prepare_dataset(dataset_name, seed=seed)
            model = train_rulebudget_model(prepared, epochs=50)
            for top_n in TOP_N_VALUES:
                rule_maps[(dataset_name, seed, top_n)] = top_rule_maps(model, prepared.candidate_rules, top_n)

    rows: list[dict[str, object]] = []
    for dataset_name in DATASET_NAMES:
        for top_n in TOP_N_VALUES:
            for seed_a, seed_b in combinations(SEEDS, 2):
                left = rule_maps[(dataset_name, seed_a, top_n)]
                right = rule_maps[(dataset_name, seed_b, top_n)]
                left_set = set(left)
                right_set = set(right)
                union = left_set | right_set
                overlap = left_set & right_set
                rows.append(
                    {
                        "dataset": dataset_name,
                        "seed_a": seed_a,
                        "seed_b": seed_b,
                        "top_n": top_n,
                        "jaccard": 1.0 if not union else len(overlap) / len(union),
                        "overlap_count": len(overlap),
                        "overlap_fraction": len(overlap) / max(top_n, 1),
                        "class_consistency_on_overlap": class_consistency(left, right, overlap),
                    }
                )
    pairwise = pd.DataFrame(rows)
    pairwise.to_csv(output_dir / "rule_stability_pairwise.csv", index=False)
    by_top = pairwise.groupby("top_n")[["jaccard", "overlap_count", "overlap_fraction", "class_consistency_on_overlap"]].agg(["mean", "std"]).reset_index()
    by_top.insert(0, "summary_level", "top_n")
    by_dataset_top = pairwise.groupby(["dataset", "top_n"])[["jaccard", "overlap_count", "overlap_fraction", "class_consistency_on_overlap"]].agg(["mean", "std"]).reset_index()
    by_dataset_top.insert(0, "summary_level", "dataset_top_n")
    summary = pd.concat([by_top, by_dataset_top], ignore_index=True, sort=False)
    summary.to_csv(output_dir / "rule_stability_summary.csv", index=False)
    write_report(
        output_dir / "rule_stability_report.md",
        "Rule Stability Report",
        [
            "Rule identity is the ordered antecedent fuzzy-term signature.",
            "Top-10, top-20, and top-50 overlaps are reported across seed pairs.",
            "Gate values, rank, support, score, and predicted class are excluded from identity matching.",
        ],
    )
    print("Rule stability analysis completed.")


if __name__ == "__main__":
    main()
