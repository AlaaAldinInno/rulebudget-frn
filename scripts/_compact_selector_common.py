"""Compact selector utilities for RuleBudget-FRN-CS."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.metrics import f1_score


@dataclass(frozen=True)
class SelectedRule:
    """A selected rule index and score."""

    rule_index: int
    score: float


def macro_f1_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return macro-F1 with zero-division handling."""
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def agreement_score(y_left: np.ndarray, y_right: np.ndarray) -> float:
    """Return exact prediction agreement."""
    return float(np.mean(np.asarray(y_left) == np.asarray(y_right)))


def normalize(values: np.ndarray) -> np.ndarray:
    """Min-max normalize a vector with zero fallback for constants."""
    values = np.asarray(values, dtype=np.float32)
    min_value = float(np.min(values))
    max_value = float(np.max(values))
    if math.isclose(min_value, max_value):
        return np.zeros_like(values, dtype=np.float32)
    return (values - min_value) / (max_value - min_value)


def class_weight_margins(rule_class_scores: np.ndarray) -> np.ndarray:
    """Return largest-minus-second-largest class-score margin per rule."""
    scores = np.asarray(rule_class_scores, dtype=np.float32)
    if scores.ndim != 2:
        raise ValueError("rule_class_scores must have shape [num_rules, num_classes].")
    if scores.shape[1] == 1:
        return np.zeros(scores.shape[0], dtype=np.float32)
    sorted_scores = np.sort(scores, axis=1)
    return (sorted_scores[:, -1] - sorted_scores[:, -2]).astype(np.float32)


def training_supports(rule_activations_train: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Return train-split rule supports at the activation threshold."""
    activations = np.asarray(rule_activations_train, dtype=np.float32)
    if activations.ndim != 2:
        raise ValueError("rule_activations_train must have shape [num_samples, num_rules].")
    return (activations >= threshold).mean(axis=0).astype(np.float32)


def candidate_pool_by_prescore(
    gate_values: np.ndarray,
    margins: np.ndarray,
    supports: np.ndarray,
    max_pool_size: int = 300,
) -> tuple[list[int], np.ndarray]:
    """Return top candidates by the original gate+margin+train-support pre-score."""
    if max_pool_size <= 0:
        raise ValueError("max_pool_size must be positive.")
    gates = np.asarray(gate_values, dtype=np.float32)
    margins = np.asarray(margins, dtype=np.float32)
    supports = np.asarray(supports, dtype=np.float32)
    if not (len(gates) == len(margins) == len(supports)):
        raise ValueError("gate_values, margins, and supports must have the same length.")
    pre_score = normalize(gates) + normalize(margins) + normalize(supports)
    ranked = sorted(range(pre_score.shape[0]), key=lambda rule_id: (-float(pre_score[rule_id]), int(rule_id)))
    return [int(index) for index in ranked[: min(max_pool_size, len(ranked))]], pre_score


def coverage_score(rule_activations: np.ndarray, selected_indices: list[int], threshold: float = 0.5) -> float:
    """Return fraction of samples covered by at least one selected rule."""
    if not selected_indices:
        return 0.0
    selected = rule_activations[:, selected_indices]
    return float(np.mean(np.max(selected, axis=1) >= threshold))


def _source_feature_redundancy(candidate_rules: Sequence[object], selected_indices: list[int]) -> float:
    """Return mean pairwise source-feature Jaccard overlap."""
    if len(selected_indices) < 2:
        return 0.0
    feature_sets: list[set[str]] = []
    for rule_id in selected_indices:
        features = getattr(candidate_rules[int(rule_id)], "antecedent_features", None)
        if features is None:
            return float("nan")
        feature_sets.append(set(str(feature) for feature in features))
    overlaps: list[float] = []
    for left in range(len(feature_sets)):
        for right in range(left + 1, len(feature_sets)):
            union = feature_sets[left] | feature_sets[right]
            overlaps.append(0.0 if not union else len(feature_sets[left] & feature_sets[right]) / len(union))
    return float(np.mean(overlaps)) if overlaps else 0.0


def _activation_correlation_redundancy(rule_activations: np.ndarray, selected_indices: list[int]) -> float:
    """Return mean absolute pairwise activation correlation when metadata is unavailable."""
    if len(selected_indices) < 2:
        return 0.0
    selected = rule_activations[:, selected_indices]
    corr = np.corrcoef(selected.T)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    upper = corr[np.triu_indices_from(corr, k=1)]
    return float(np.mean(np.abs(upper))) if upper.size else 0.0


def redundancy_index(
    rule_activations: np.ndarray,
    selected_indices: list[int],
    candidate_rules: Sequence[object] | None = None,
) -> float:
    """Return original metadata redundancy, or activation-correlation fallback."""
    if candidate_rules is not None:
        value = _source_feature_redundancy(candidate_rules, selected_indices)
        if np.isfinite(value):
            return value
    return _activation_correlation_redundancy(rule_activations, selected_indices)


def max_source_feature_overlap(candidate_rule: object, selected_rules: Sequence[object]) -> float:
    """Return maximum source-feature overlap against already selected rules."""
    if not selected_rules:
        return 0.0
    current = set(str(feature) for feature in getattr(candidate_rule, "antecedent_features", []))
    overlaps: list[float] = []
    for selected_rule in selected_rules:
        other = set(str(feature) for feature in getattr(selected_rule, "antecedent_features", []))
        union = current | other
        overlaps.append(0.0 if not union else len(current & other) / len(union))
    return float(max(overlaps)) if overlaps else 0.0


def selected_rule_prediction(
    rule_activations: np.ndarray,
    rule_class_scores: np.ndarray,
    selected_indices: list[int],
    fallback_class: int = 0,
    activation_threshold: float = 1e-12,
) -> np.ndarray:
    """Predict from selected rules using activation-weighted class scores."""
    if not selected_indices:
        return np.full(rule_activations.shape[0], fallback_class, dtype=int)
    selected_activations = rule_activations[:, selected_indices]
    logits = selected_activations @ rule_class_scores[selected_indices]
    predictions = np.argmax(logits, axis=1).astype(int)
    inactive = np.max(selected_activations, axis=1) <= activation_threshold
    predictions[inactive] = fallback_class
    return predictions


def gate_top_b(gate_values: np.ndarray, candidate_pool: list[int], budget: int) -> list[SelectedRule]:
    """Select top-B rules by learned gate value inside the candidate pool."""
    if budget <= 0:
        raise ValueError("budget must be positive.")
    gates = np.asarray(gate_values, dtype=float)
    ordered = sorted(candidate_pool, key=lambda index: (-float(gates[index]), int(index)))
    return [SelectedRule(int(index), float(gates[index])) for index in ordered[: min(budget, len(ordered))]]


def fidelity_greedy(
    rule_activations_train: np.ndarray,
    rule_class_scores: np.ndarray,
    teacher_predictions_train: np.ndarray,
    gate_values: np.ndarray,
    candidate_pool: list[int],
    budget: int,
    fallback_class: int = 0,
    candidate_rules: Sequence[object] | None = None,
) -> list[SelectedRule]:
    """Greedily select rules using only training-split teacher predictions."""
    if budget <= 0:
        raise ValueError("budget must be positive.")
    selected: list[int] = []
    selected_rules: list[object] = []
    remaining = list(candidate_pool)
    gates = np.asarray(gate_values, dtype=float)
    current_scores = np.zeros((rule_activations_train.shape[0], rule_class_scores.shape[1]), dtype=np.float32)
    current_max_activation = np.zeros(rule_activations_train.shape[0], dtype=np.float32)
    for _ in range(min(budget, len(candidate_pool))):
        best_index: int | None = None
        best_key: tuple[float, ...] | None = None
        for index in remaining:
            candidate_scores = current_scores + rule_activations_train[:, [index]] * rule_class_scores[[index], :]
            pred = np.argmax(candidate_scores, axis=1).astype(int)
            candidate_max_activation = np.maximum(current_max_activation, rule_activations_train[:, index])
            pred[candidate_max_activation <= 1e-12] = fallback_class
            redundancy = 0.0
            if candidate_rules is not None:
                redundancy = max_source_feature_overlap(candidate_rules[int(index)], selected_rules)
            key = (
                macro_f1_score(teacher_predictions_train, pred),
                agreement_score(teacher_predictions_train, pred),
                float(np.mean(candidate_max_activation >= 0.5)),
                -redundancy,
                float(gates[index]),
                -int(index),
            )
            if best_key is None or key > best_key:
                best_key = key
                best_index = int(index)
        if best_index is None:
            break
        selected.append(best_index)
        if candidate_rules is not None:
            selected_rules.append(candidate_rules[best_index])
        current_scores = current_scores + rule_activations_train[:, [best_index]] * rule_class_scores[[best_index], :]
        current_max_activation = np.maximum(current_max_activation, rule_activations_train[:, best_index])
        remaining.remove(best_index)
    return [SelectedRule(index, float(gates[index])) for index in selected]


def compact_selector_metrics(
    rule_activations: np.ndarray,
    rule_class_scores: np.ndarray,
    selected_indices: list[int],
    y_true: np.ndarray,
    teacher_predictions: np.ndarray,
    fallback_class: int = 0,
    candidate_rules: Sequence[object] | None = None,
) -> dict[str, float]:
    """Return compact selector fidelity and true-label metrics."""
    pred = selected_rule_prediction(rule_activations, rule_class_scores, selected_indices, fallback_class)
    return {
        "fidelity_macro_f1": macro_f1_score(teacher_predictions, pred),
        "agreement": agreement_score(teacher_predictions, pred),
        "true_macro_f1": macro_f1_score(y_true, pred),
        "coverage": coverage_score(rule_activations, selected_indices),
        "redundancy": redundancy_index(rule_activations, selected_indices, candidate_rules),
    }
