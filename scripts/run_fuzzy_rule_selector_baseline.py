"""Run same-rule-space FuzzyRuleSelector-B200 baselines."""

from __future__ import annotations

import numpy as np

from _benchmark_common import DATASET_NAMES, PROJECT_ROOT, SEEDS, ensure_dir, metric_row, prepare_dataset, save_rows, summarize_metrics, write_report


def score_rules(A_train: np.ndarray, y_train: np.ndarray, num_classes: int, threshold: float = 0.5) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Compute train-only support-confidence scores for every rule and class."""
    scores = np.zeros((A_train.shape[1], num_classes), dtype=float)
    stats: list[dict[str, float]] = []
    for rule_index in range(A_train.shape[1]):
        active = A_train[:, rule_index] >= threshold
        support = float(np.mean(active))
        best_confidence = 0.0
        best_score = 0.0
        best_class = 0
        if active.sum() > 0:
            for class_id in range(num_classes):
                confidence = float(np.mean(y_train[active] == class_id))
                score = support * confidence
                scores[rule_index, class_id] = score
                if score > best_score:
                    best_score = score
                    best_confidence = confidence
                    best_class = class_id
        stats.append({"support": support, "confidence": best_confidence, "score": best_score, "predicted_class": float(best_class)})
    return scores, stats


def select_support_confidence(scores: np.ndarray, budget: int) -> list[int]:
    """Select top rules by their best support-confidence score."""
    strength = scores.max(axis=1)
    order = np.argsort(-strength, kind="mergesort")
    return [int(index) for index in order[: min(budget, len(order))]]


def select_class_balanced(scores: np.ndarray, budget: int) -> list[int]:
    """Select a class-balanced set, then fill remaining slots globally."""
    num_rules, num_classes = scores.shape
    per_class = max(1, budget // max(num_classes, 1))
    selected: list[int] = []
    selected_set: set[int] = set()
    for class_id in range(num_classes):
        order = np.argsort(-scores[:, class_id], kind="mergesort")
        for index in order:
            if len([item for item in selected if int(np.argmax(scores[item])) == class_id]) >= per_class:
                break
            if int(index) not in selected_set and scores[index, class_id] > 0.0:
                selected.append(int(index))
                selected_set.add(int(index))
            if len(selected) >= budget:
                return selected
    for index in select_support_confidence(scores, num_rules):
        if index not in selected_set:
            selected.append(index)
            selected_set.add(index)
        if len(selected) >= budget:
            break
    return selected


def predict(A: np.ndarray, selected: list[int], scores: np.ndarray, fallback: int, threshold: float = 0.5) -> np.ndarray:
    """Predict with selected fuzzy rules."""
    if not selected:
        return np.full(A.shape[0], fallback, dtype=int)
    logits = A[:, selected] @ scores[selected]
    pred = np.argmax(logits, axis=1).astype(int)
    inactive = np.max(A[:, selected], axis=1) < threshold
    pred[inactive] = fallback
    return pred


def selected_stats(selected: list[int], rule_stats: list[dict[str, float]], rule_lengths: list[int]) -> dict[str, float]:
    """Return aggregate selected-rule statistics."""
    if not selected:
        return {"selected_rule_count": 0, "mean_support": 0.0, "mean_selector_score": 0.0, "mean_rule_length": 0.0}
    return {
        "selected_rule_count": len(selected),
        "mean_support": float(np.mean([rule_stats[index]["support"] for index in selected])),
        "mean_selector_score": float(np.mean([rule_stats[index]["score"] for index in selected])),
        "mean_rule_length": float(np.mean([rule_lengths[index] for index in selected])),
    }


def main() -> None:
    """Run support-confidence and class-balanced selectors."""
    output_dir = ensure_dir(PROJECT_ROOT / "results" / "experiments" / "fuzzy_rule_selector")
    rows: list[dict[str, object]] = []
    for dataset_name in DATASET_NAMES:
        for seed in SEEDS:
            prepared = prepare_dataset(dataset_name, seed=seed)
            budget = min(200, len(prepared.candidate_rules))
            scores, rule_stats = score_rules(prepared.A_train.numpy(), prepared.y_train.numpy(), len(prepared.class_names))
            fallback = int(np.bincount(prepared.y_train.numpy()).argmax())
            rule_lengths = [int(rule.rule_length) for rule in prepared.candidate_rules]
            selectors = {
                "FuzzyRuleSelector-B200 support-confidence": select_support_confidence(scores, budget),
                "FuzzyRuleSelector-B200 class-balanced": select_class_balanced(scores, budget),
            }
            for model_name, selected in selectors.items():
                stats = selected_stats(selected, rule_stats, rule_lengths)
                for split, A, y in [("validation", prepared.A_val, prepared.y_val), ("test", prepared.A_test, prepared.y_test)]:
                    y_pred = predict(A.numpy(), selected, scores, fallback)
                    rows.append(metric_row(dataset_name, seed, model_name, split, y.numpy(), y_pred, **stats))
    metrics = save_rows(rows, output_dir / "fuzzy_rule_selector_metrics.csv")
    summarize_metrics(metrics, ["model", "split"]).to_csv(output_dir / "fuzzy_rule_selector_summary.csv", index=False)
    summarize_metrics(metrics, ["dataset", "model", "split"]).to_csv(output_dir / "fuzzy_rule_selector_statistical_tests.csv", index=False)
    write_report(output_dir / "fuzzy_rule_selector_report.md", "FuzzyRuleSelector Report", ["Both selectors use the same mixed fuzzy-rule universe and train-only rule scoring."])
    print("FuzzyRuleSelector baseline completed.")


if __name__ == "__main__":
    main()
