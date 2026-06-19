"""Budget and sparsity penalties for gated fuzzy models."""

from __future__ import annotations

from typing import Any

import torch


def compute_budget_penalty(
    gates: torch.Tensor,
    budget: int | None,
    penalty_type: str = "squared_hinge",
) -> torch.Tensor:
    """Return a penalty for exceeding a user-defined fuzzy-term budget."""
    if budget is None:
        return torch.zeros((), dtype=gates.dtype, device=gates.device)
    if budget < 0:
        raise ValueError("budget must be non-negative or None.")
    if penalty_type != "squared_hinge":
        raise ValueError(f"Unsupported penalty_type: {penalty_type}")

    over_budget = torch.relu(gates.sum() - float(budget))
    return over_budget.pow(2)


def compute_sparsity_penalty(gates: torch.Tensor) -> torch.Tensor:
    """Return an L1-style soft count penalty over fuzzy-term gates."""
    return gates.sum()


def compute_rule_gates(
    rule_gate_logits: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Return differentiable sigmoid gates for candidate fuzzy rules."""
    if temperature <= 0.0:
        raise ValueError("temperature must be positive.")
    return torch.sigmoid(rule_gate_logits / temperature)


def compute_rule_logits(
    rule_activations: torch.Tensor,
    rule_gates: torch.Tensor,
    rule_class_weights: torch.Tensor,
) -> torch.Tensor:
    """Compute class logits from gated candidate-rule activations."""
    if rule_activations.ndim != 2:
        raise ValueError("rule_activations must have shape [num_samples, num_rules].")
    if rule_gates.ndim != 1:
        raise ValueError("rule_gates must have shape [num_rules].")
    if rule_class_weights.ndim != 2:
        raise ValueError("rule_class_weights must have shape [num_rules, num_classes].")
    if rule_activations.shape[1] != rule_gates.shape[0]:
        raise ValueError(
            "rule_gates length must match rule_activations columns: "
            f"got {rule_gates.shape[0]} gates and {rule_activations.shape[1]} rules."
        )
    if rule_class_weights.shape[0] != rule_gates.shape[0]:
        raise ValueError(
            "rule_class_weights rows must match rule_gates length: "
            f"got {rule_class_weights.shape[0]} rows and {rule_gates.shape[0]} gates."
        )

    gated_rule_activations = rule_activations * rule_gates
    return gated_rule_activations @ rule_class_weights


def expected_active_rules(
    rule_gates: torch.Tensor,
    threshold: float = 0.5,
) -> int:
    """Count candidate-rule gates at or above ``threshold``."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1].")
    return int((rule_gates >= threshold).sum().item())


def top_gated_rules(
    candidate_rules: list[Any],
    rule_gates: torch.Tensor,
    top_k: int,
) -> list[tuple[Any, float]]:
    """Return the top-k candidate rules sorted by gate value descending."""
    if rule_gates.ndim != 1:
        raise ValueError("rule_gates must have shape [num_rules].")
    if len(candidate_rules) != rule_gates.shape[0]:
        raise ValueError(
            "candidate_rules length must match rule_gates length: "
            f"got {len(candidate_rules)} rules and {rule_gates.shape[0]} gates."
        )
    if top_k <= 0:
        raise ValueError("top_k must be positive.")
    if not candidate_rules:
        return []

    selected_k = min(top_k, len(candidate_rules))
    values, indices = torch.topk(rule_gates.detach().cpu(), k=selected_k)
    return [
        (candidate_rules[int(index.item())], float(value.item()))
        for value, index in zip(values, indices)
    ]
