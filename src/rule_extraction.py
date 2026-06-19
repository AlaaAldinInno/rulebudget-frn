"""Candidate fuzzy-rule construction and activation utilities."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import pandas as pd
import torch


@dataclass(frozen=True)
class CandidateRule:
    """A candidate fuzzy rule antecedent.

    This object represents only the antecedent side of a candidate rule. Class
    consequents and final rule extraction are intentionally left for later.
    """

    rule_id: int
    antecedent_terms: tuple[str, ...]
    antecedent_indices: tuple[int, ...]
    rule_length: int
    antecedent_features: tuple[str, ...]
    antecedent_labels: tuple[str, ...]


@dataclass(frozen=True)
class ExtractedRule:
    """A readable fuzzy rule selected from learned candidate-rule gates."""

    rank: int
    rule_id: int
    antecedent_terms: tuple[str, ...]
    antecedent_features: tuple[str, ...]
    antecedent_labels: tuple[str, ...]
    rule_length: int
    gate_value: float
    predicted_class_index: int
    predicted_class_name: str | None
    class_weight: float
    class_weight_margin: float
    support: float
    mean_activation: float
    confidence_proxy: float


def parse_fuzzy_term_name(term_name: str) -> tuple[str, str]:
    """Split a fuzzy-term name into base feature name and fuzzy label."""
    if "_" not in term_name:
        raise ValueError(
            "Fuzzy term names must contain at least one underscore, "
            f"got {term_name!r}."
        )
    feature_name, fuzzy_label = term_name.rsplit("_", maxsplit=1)
    if not feature_name or not fuzzy_label:
        raise ValueError(f"Invalid fuzzy term name: {term_name!r}.")
    return feature_name, fuzzy_label


def build_candidate_rules(
    fuzzy_term_names: list[str],
    max_rule_length: int = 2,
    include_length_1: bool = True,
    include_length_2: bool = True,
    allow_same_feature_pairs: bool = False,
) -> list[CandidateRule]:
    """Build length-1 and length-2 fuzzy rule antecedent candidates."""
    if max_rule_length < 1:
        raise ValueError("max_rule_length must be at least 1.")
    if max_rule_length > 2:
        raise NotImplementedError("Only candidate rules of length 1 and 2 are supported.")

    parsed_terms = [parse_fuzzy_term_name(term_name) for term_name in fuzzy_term_names]
    candidate_rules: list[CandidateRule] = []

    if include_length_1:
        for term_index, term_name in enumerate(fuzzy_term_names):
            feature_name, fuzzy_label = parsed_terms[term_index]
            candidate_rules.append(
                CandidateRule(
                    rule_id=len(candidate_rules),
                    antecedent_terms=(term_name,),
                    antecedent_indices=(term_index,),
                    rule_length=1,
                    antecedent_features=(feature_name,),
                    antecedent_labels=(fuzzy_label,),
                )
            )

    if include_length_2 and max_rule_length >= 2:
        for left_index, right_index in combinations(range(len(fuzzy_term_names)), 2):
            left_feature, left_label = parsed_terms[left_index]
            right_feature, right_label = parsed_terms[right_index]
            if not allow_same_feature_pairs and left_feature == right_feature:
                continue

            candidate_rules.append(
                CandidateRule(
                    rule_id=len(candidate_rules),
                    antecedent_terms=(
                        fuzzy_term_names[left_index],
                        fuzzy_term_names[right_index],
                    ),
                    antecedent_indices=(left_index, right_index),
                    rule_length=2,
                    antecedent_features=(left_feature, right_feature),
                    antecedent_labels=(left_label, right_label),
                )
            )

    return candidate_rules


def compute_rule_activations(
    membership_matrix: pd.DataFrame | torch.Tensor,
    candidate_rules: list[CandidateRule],
    fuzzy_and: str = "product",
) -> torch.FloatTensor:
    """Compute candidate-rule activation values for each sample."""
    if fuzzy_and != "product":
        raise ValueError(f"Unsupported fuzzy_and: {fuzzy_and}")

    memberships = _as_float_tensor(membership_matrix)
    _validate_membership_tensor(memberships)

    if not candidate_rules:
        return torch.empty(
            (memberships.shape[0], 0),
            dtype=torch.float32,
            device=memberships.device,
        )

    num_terms = memberships.shape[1]
    activations: list[torch.Tensor] = []
    for rule in candidate_rules:
        _validate_rule_indices(rule, num_terms)
        if rule.rule_length == 1:
            activations.append(memberships[:, rule.antecedent_indices[0]])
        elif rule.rule_length == 2:
            left_index, right_index = rule.antecedent_indices
            activations.append(memberships[:, left_index] * memberships[:, right_index])
        else:
            raise ValueError(f"Unsupported rule_length: {rule.rule_length}")

    return torch.stack(activations, dim=1)


def summarize_candidate_rules(candidate_rules: list[CandidateRule]) -> dict[str, int]:
    """Return counts for a candidate rule set."""
    num_length_1_rules = sum(rule.rule_length == 1 for rule in candidate_rules)
    num_length_2_rules = sum(rule.rule_length == 2 for rule in candidate_rules)
    max_rule_length = max((rule.rule_length for rule in candidate_rules), default=0)

    return {
        "num_rules": len(candidate_rules),
        "num_length_1_rules": num_length_1_rules,
        "num_length_2_rules": num_length_2_rules,
        "max_rule_length": max_rule_length,
    }


def extract_top_b_rules(
    candidate_rules: list[CandidateRule],
    rule_gates: torch.Tensor,
    rule_class_weights: torch.Tensor,
    rule_activations: torch.Tensor,
    top_b: int,
    class_names: list[str] | None = None,
    activation_threshold: float = 0.5,
) -> list[ExtractedRule]:
    """Extract the top-B readable fuzzy rules from learned rule gates."""
    _validate_extraction_inputs(
        candidate_rules=candidate_rules,
        rule_gates=rule_gates,
        rule_class_weights=rule_class_weights,
        rule_activations=rule_activations,
        top_b=top_b,
        class_names=class_names,
        activation_threshold=activation_threshold,
    )

    if top_b == 0 or not candidate_rules:
        return []

    class_weight_values, predicted_class_indices = torch.max(rule_class_weights, dim=1)
    if rule_class_weights.shape[1] == 1:
        class_weight_margins = torch.zeros_like(class_weight_values)
    else:
        top_two_class_weights = torch.topk(rule_class_weights, k=2, dim=1).values
        class_weight_margins = top_two_class_weights[:, 0] - top_two_class_weights[:, 1]

    supports = (rule_activations >= activation_threshold).to(dtype=torch.float32).mean(dim=0)
    mean_activations = rule_activations.mean(dim=0)
    confidence_proxies = rule_gates * class_weight_margins

    selected_count = min(top_b, len(candidate_rules))
    gate_values_for_sort = rule_gates.detach().cpu().tolist()
    selected_rule_ids = sorted(
        range(len(candidate_rules)),
        key=lambda rule_id: (-float(gate_values_for_sort[rule_id]), rule_id),
    )[:selected_count]

    extracted_rules: list[ExtractedRule] = []
    for rank, rule_id in enumerate(selected_rule_ids, start=1):
        candidate_rule = candidate_rules[rule_id]
        predicted_index = int(predicted_class_indices[rule_id].detach().cpu().item())
        predicted_name = class_names[predicted_index] if class_names is not None else None
        extracted_rules.append(
            ExtractedRule(
                rank=rank,
                rule_id=int(candidate_rule.rule_id),
                antecedent_terms=candidate_rule.antecedent_terms,
                antecedent_features=candidate_rule.antecedent_features,
                antecedent_labels=candidate_rule.antecedent_labels,
                rule_length=int(candidate_rule.rule_length),
                gate_value=float(rule_gates[rule_id].detach().cpu().item()),
                predicted_class_index=predicted_index,
                predicted_class_name=predicted_name,
                class_weight=float(class_weight_values[rule_id].detach().cpu().item()),
                class_weight_margin=float(class_weight_margins[rule_id].detach().cpu().item()),
                support=float(supports[rule_id].detach().cpu().item()),
                mean_activation=float(mean_activations[rule_id].detach().cpu().item()),
                confidence_proxy=float(confidence_proxies[rule_id].detach().cpu().item()),
            )
        )

    return extracted_rules


def format_extracted_rule(rule: ExtractedRule) -> str:
    """Format an extracted fuzzy rule as a readable IF-THEN string."""
    antecedents = [
        f"{feature_name} is {fuzzy_label}"
        for feature_name, fuzzy_label in zip(rule.antecedent_features, rule.antecedent_labels)
    ]
    class_label = (
        rule.predicted_class_name
        if rule.predicted_class_name is not None
        else str(rule.predicted_class_index)
    )
    return (
        f"IF {' AND '.join(antecedents)} THEN class = {class_label} "
        f"[gate={rule.gate_value:.4f}, support={rule.support:.3f}, "
        f"margin={rule.class_weight_margin:.3f}]"
    )


def summarize_extracted_rules(extracted_rules: list[ExtractedRule]) -> dict[str, float | int]:
    """Return compact summary statistics for extracted fuzzy rules."""
    num_rules = len(extracted_rules)
    num_length_1_rules = sum(rule.rule_length == 1 for rule in extracted_rules)
    num_length_2_rules = sum(rule.rule_length == 2 for rule in extracted_rules)

    if num_rules == 0:
        mean_gate_value = 0.0
        mean_support = 0.0
        mean_confidence_proxy = 0.0
    else:
        mean_gate_value = sum(rule.gate_value for rule in extracted_rules) / num_rules
        mean_support = sum(rule.support for rule in extracted_rules) / num_rules
        mean_confidence_proxy = (
            sum(rule.confidence_proxy for rule in extracted_rules) / num_rules
        )

    return {
        "num_rules": num_rules,
        "num_length_1_rules": num_length_1_rules,
        "num_length_2_rules": num_length_2_rules,
        "mean_gate_value": float(mean_gate_value),
        "mean_support": float(mean_support),
        "mean_confidence_proxy": float(mean_confidence_proxy),
    }


def _as_float_tensor(membership_matrix: pd.DataFrame | torch.Tensor) -> torch.FloatTensor:
    """Convert a membership matrix into a float32 tensor."""
    if isinstance(membership_matrix, pd.DataFrame):
        try:
            values = membership_matrix.to_numpy(dtype="float32")
        except ValueError as error:
            raise ValueError("membership_matrix must contain numeric values only.") from error
        return torch.as_tensor(values, dtype=torch.float32)

    if isinstance(membership_matrix, torch.Tensor):
        if membership_matrix.ndim != 2:
            raise ValueError("membership_matrix must have shape [num_samples, num_fuzzy_terms].")
        return membership_matrix.to(dtype=torch.float32)

    raise TypeError(
        "membership_matrix must be a pandas DataFrame or torch Tensor, "
        f"got {type(membership_matrix)!r}."
    )


def _validate_membership_tensor(memberships: torch.Tensor) -> None:
    """Validate membership tensor shape and values."""
    if memberships.ndim != 2:
        raise ValueError("membership_matrix must have shape [num_samples, num_fuzzy_terms].")
    if not bool(torch.isfinite(memberships).all().item()):
        raise ValueError("All fuzzy membership values must be finite.")
    invalid_mask = (memberships < 0.0) | (memberships > 1.0)
    if bool(invalid_mask.any().item()):
        first_invalid = torch.nonzero(invalid_mask, as_tuple=False)[0]
        row_index = int(first_invalid[0].item())
        column_index = int(first_invalid[1].item())
        invalid_value = float(memberships[row_index, column_index].item())
        raise ValueError(
            "All fuzzy membership values must be in [0, 1]. "
            f"Found {invalid_value} at row {row_index}, column {column_index}."
        )


def _validate_rule_indices(rule: CandidateRule, num_terms: int) -> None:
    """Validate that a candidate rule references existing fuzzy-term columns."""
    for index in rule.antecedent_indices:
        if index < 0 or index >= num_terms:
            raise ValueError(
                f"Candidate rule {rule.rule_id} references fuzzy term index {index}, "
                f"but membership_matrix has {num_terms} columns."
            )


def _validate_extraction_inputs(
    candidate_rules: list[CandidateRule],
    rule_gates: torch.Tensor,
    rule_class_weights: torch.Tensor,
    rule_activations: torch.Tensor,
    top_b: int,
    class_names: list[str] | None,
    activation_threshold: float,
) -> None:
    """Validate tensors and metadata used for top-B rule extraction."""
    if top_b < 0:
        raise ValueError("top_b must be non-negative.")
    if not 0.0 <= activation_threshold <= 1.0:
        raise ValueError("activation_threshold must be in [0, 1].")
    if rule_gates.ndim != 1:
        raise ValueError("rule_gates must have shape [num_rules].")
    if rule_class_weights.ndim != 2:
        raise ValueError("rule_class_weights must have shape [num_rules, num_classes].")
    if rule_activations.ndim != 2:
        raise ValueError("rule_activations must have shape [num_samples, num_rules].")
    if rule_activations.shape[0] == 0:
        raise ValueError("rule_activations must contain at least one sample.")
    if rule_class_weights.shape[1] == 0:
        raise ValueError("rule_class_weights must contain at least one class.")

    num_rules = len(candidate_rules)
    if rule_gates.shape[0] != num_rules:
        raise ValueError(
            "rule_gates length must match candidate_rules length: "
            f"got {rule_gates.shape[0]} gates and {num_rules} rules."
        )
    if rule_class_weights.shape[0] != num_rules:
        raise ValueError(
            "rule_class_weights rows must match candidate_rules length: "
            f"got {rule_class_weights.shape[0]} rows and {num_rules} rules."
        )
    if rule_activations.shape[1] != num_rules:
        raise ValueError(
            "rule_activations columns must match candidate_rules length: "
            f"got {rule_activations.shape[1]} columns and {num_rules} rules."
        )
    if class_names is not None and len(class_names) != rule_class_weights.shape[1]:
        raise ValueError(
            "class_names length must match number of classes: "
            f"got {len(class_names)} names and {rule_class_weights.shape[1]} classes."
        )
    if not bool(torch.isfinite(rule_gates).all().item()):
        raise ValueError("All rule gate values must be finite.")
    if not bool(torch.isfinite(rule_class_weights).all().item()):
        raise ValueError("All rule class weights must be finite.")
    if not bool(torch.isfinite(rule_activations).all().item()):
        raise ValueError("All rule activation values must be finite.")
