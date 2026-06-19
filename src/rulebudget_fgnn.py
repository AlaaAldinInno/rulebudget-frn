"""Basic fuzzy graph neural network models."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from src.rule_budget import (
    compute_budget_penalty,
    compute_rule_gates,
    compute_rule_logits,
    compute_sparsity_penalty,
    expected_active_rules,
    top_gated_rules as select_top_gated_rules,
)


@dataclass(frozen=True)
class EvaluationMetrics:
    """Classification metrics for an FGNN split."""

    loss: float
    accuracy: float
    macro_f1: float


class BasicFGNN(nn.Module):
    """One-layer weighted fuzzy-term aggregation classifier.

    Given a fuzzy membership matrix ``U`` and learnable fuzzy-term embeddings
    ``E``, the model computes sample embeddings as ``H = U @ E`` before a
    small classifier. This is the unbudgeted FGNN baseline.
    """

    def __init__(
        self,
        num_fuzzy_terms: int,
        hidden_dim: int,
        num_classes: int,
        dropout: float = 0.1,
    ) -> None:
        """Initialize the BasicFGNN model."""
        super().__init__()
        if num_fuzzy_terms <= 0:
            raise ValueError("num_fuzzy_terms must be positive.")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if num_classes <= 0:
            raise ValueError("num_classes must be positive.")

        self.num_fuzzy_terms = num_fuzzy_terms
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.fuzzy_term_embeddings = nn.Embedding(num_fuzzy_terms, hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, membership_matrix: torch.FloatTensor) -> torch.FloatTensor:
        """Return class logits for a fuzzy membership matrix."""
        sample_embeddings = self.compute_sample_embeddings(membership_matrix)
        return self.classifier(sample_embeddings)

    def compute_sample_embeddings(
        self,
        membership_matrix: torch.FloatTensor,
    ) -> torch.FloatTensor:
        """Return normalized sample embeddings before classification."""
        if membership_matrix.ndim != 2:
            raise ValueError("membership_matrix must have shape [num_samples, num_fuzzy_terms].")
        if membership_matrix.shape[1] != self.num_fuzzy_terms:
            raise ValueError(
                "membership_matrix has the wrong number of fuzzy terms: "
                f"expected {self.num_fuzzy_terms}, got {membership_matrix.shape[1]}."
            )

        sample_embeddings = membership_matrix @ self.fuzzy_term_embeddings.weight
        membership_sums = membership_matrix.sum(dim=1, keepdim=True).clamp_min(1e-6)
        sample_embeddings = sample_embeddings / membership_sums
        return sample_embeddings


class BudgetedTermFGNN(nn.Module):
    """Fuzzy-term gated FGNN baseline.

    This intermediate baseline learns gates over individual fuzzy terms. A
    fuzzy term is an antecedent component, not a complete fuzzy rule.
    """

    def __init__(
        self,
        num_fuzzy_terms: int,
        hidden_dim: int,
        num_classes: int,
        dropout: float = 0.1,
        temperature: float = 1.0,
    ) -> None:
        """Initialize the budgeted fuzzy-term gate baseline."""
        super().__init__()
        if num_fuzzy_terms <= 0:
            raise ValueError("num_fuzzy_terms must be positive.")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if num_classes <= 0:
            raise ValueError("num_classes must be positive.")
        if temperature <= 0.0:
            raise ValueError("temperature must be positive.")

        self.num_fuzzy_terms = num_fuzzy_terms
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.temperature = temperature
        self.fuzzy_term_embeddings = nn.Embedding(num_fuzzy_terms, hidden_dim)
        self.gate_logits = nn.Parameter(torch.zeros(num_fuzzy_terms))
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def compute_gates(self) -> torch.Tensor:
        """Return sigmoid fuzzy-term gate values in [0, 1]."""
        return torch.sigmoid(self.gate_logits / self.temperature)

    def compute_sample_embeddings(
        self,
        membership_matrix: torch.FloatTensor,
    ) -> torch.FloatTensor:
        """Return normalized gated sample embeddings before classification."""
        if membership_matrix.ndim != 2:
            raise ValueError("membership_matrix must have shape [num_samples, num_fuzzy_terms].")
        if membership_matrix.shape[1] != self.num_fuzzy_terms:
            raise ValueError(
                "membership_matrix has the wrong number of fuzzy terms: "
                f"expected {self.num_fuzzy_terms}, got {membership_matrix.shape[1]}."
            )

        gates = self.compute_gates().unsqueeze(0)
        gated_membership = membership_matrix * gates
        sample_embeddings = gated_membership @ self.fuzzy_term_embeddings.weight
        membership_mass = gated_membership.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return sample_embeddings / membership_mass

    def forward(self, membership_matrix: torch.FloatTensor) -> torch.FloatTensor:
        """Return class logits for a fuzzy membership matrix."""
        sample_embeddings = self.compute_sample_embeddings(membership_matrix)
        return self.classifier(sample_embeddings)

    @torch.no_grad()
    def expected_active_terms(self, threshold: float = 0.5) -> int:
        """Return the number of fuzzy-term gates at or above ``threshold``."""
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1].")
        gates = self.compute_gates()
        return int((gates >= threshold).sum().item())

    @torch.no_grad()
    def top_gated_terms(
        self,
        fuzzy_term_names: list[str],
        top_k: int,
    ) -> list[tuple[str, float]]:
        """Return the top-k fuzzy terms sorted by learned gate value."""
        if len(fuzzy_term_names) != self.num_fuzzy_terms:
            raise ValueError(
                "fuzzy_term_names length must match num_fuzzy_terms: "
                f"expected {self.num_fuzzy_terms}, got {len(fuzzy_term_names)}."
            )
        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        gates = self.compute_gates().detach().cpu()
        selected_k = min(top_k, self.num_fuzzy_terms)
        values, indices = torch.topk(gates, k=selected_k)
        return [
            (fuzzy_term_names[int(index.item())], float(value.item()))
            for value, index in zip(values, indices)
        ]


class RuleBudgetFGNN(nn.Module):
    """Rule-gated FGNN with learnable gates over candidate fuzzy rules."""

    def __init__(
        self,
        num_fuzzy_terms: int,
        num_rules: int,
        hidden_dim: int,
        num_classes: int,
        dropout: float = 0.1,
        temperature: float = 1.0,
        alpha: float = 1.0,
        gate_logit_init: float = 0.0,
        rule_selection_mode: str = "soft",
        top_k_rules: int | None = None,
    ) -> None:
        """Initialize the first trainable rule-budgeted FGNN model."""
        super().__init__()
        if num_fuzzy_terms <= 0:
            raise ValueError("num_fuzzy_terms must be positive.")
        if num_rules <= 0:
            raise ValueError("num_rules must be positive.")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if num_classes <= 0:
            raise ValueError("num_classes must be positive.")
        if temperature <= 0.0:
            raise ValueError("temperature must be positive.")
        if rule_selection_mode not in {"soft", "topk"}:
            raise ValueError("rule_selection_mode must be either 'soft' or 'topk'.")
        if rule_selection_mode == "topk":
            if top_k_rules is None:
                raise ValueError("top_k_rules must be provided when rule_selection_mode='topk'.")
            if top_k_rules <= 0:
                raise ValueError("top_k_rules must be positive.")

        self.num_fuzzy_terms = num_fuzzy_terms
        self.num_rules = num_rules
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.temperature = temperature
        self.alpha = alpha
        self.gate_logit_init = gate_logit_init
        self.rule_selection_mode = rule_selection_mode
        self.top_k_rules = top_k_rules
        self.fuzzy_term_embeddings = nn.Embedding(num_fuzzy_terms, hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self.rule_gate_logits = nn.Parameter(torch.full((num_rules,), float(gate_logit_init)))
        self.rule_class_weights = nn.Parameter(torch.zeros(num_rules, num_classes))

    def compute_sample_embeddings(
        self,
        membership_matrix: torch.FloatTensor,
    ) -> torch.FloatTensor:
        """Return normalized FGNN sample embeddings before classification."""
        if membership_matrix.ndim != 2:
            raise ValueError("membership_matrix must have shape [num_samples, num_fuzzy_terms].")
        if membership_matrix.shape[1] != self.num_fuzzy_terms:
            raise ValueError(
                "membership_matrix has the wrong number of fuzzy terms: "
                f"expected {self.num_fuzzy_terms}, got {membership_matrix.shape[1]}."
            )

        sample_embeddings = membership_matrix @ self.fuzzy_term_embeddings.weight
        membership_sums = membership_matrix.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return sample_embeddings / membership_sums

    def compute_rule_gates(self) -> torch.Tensor:
        """Return sigmoid gates over candidate fuzzy rules."""
        return compute_rule_gates(self.rule_gate_logits, temperature=self.temperature)

    def compute_effective_rule_gates(self) -> torch.Tensor:
        """Return the rule gates that contribute to the rule branch."""
        rule_gates = self.compute_rule_gates()
        if self.rule_selection_mode == "soft":
            return rule_gates
        if self.rule_selection_mode != "topk":
            raise ValueError("rule_selection_mode must be either 'soft' or 'topk'.")
        if self.top_k_rules is None:
            raise ValueError("top_k_rules must be provided when rule_selection_mode='topk'.")

        selected_k = min(self.top_k_rules, self.num_rules)
        _, selected_indices = torch.topk(rule_gates, k=selected_k)
        mask = torch.zeros_like(rule_gates)
        mask.scatter_(0, selected_indices, 1.0)
        return rule_gates * mask

    def compute_rule_logits(self, rule_activations: torch.FloatTensor) -> torch.FloatTensor:
        """Return class logits from selected gated candidate-rule activations."""
        return compute_rule_logits(
            rule_activations=rule_activations,
            rule_gates=self.compute_effective_rule_gates(),
            rule_class_weights=self.rule_class_weights,
        )

    def compute_fgnn_logits(self, membership_matrix: torch.FloatTensor) -> torch.FloatTensor:
        """Return class logits from the fuzzy-term aggregation branch."""
        sample_embeddings = self.compute_sample_embeddings(membership_matrix)
        return self.classifier(sample_embeddings)

    def forward(
        self,
        membership_matrix: torch.FloatTensor,
        rule_activations: torch.FloatTensor,
    ) -> torch.FloatTensor:
        """Return combined FGNN and rule-gated class logits."""
        return self.compute_logits_components(membership_matrix, rule_activations)["total_logits"]

    def compute_logits_components(
        self,
        membership_matrix: torch.FloatTensor,
        rule_activations: torch.FloatTensor,
    ) -> dict[str, torch.Tensor]:
        """Return separate FGNN, rule, and total logits for diagnostics."""
        if membership_matrix.ndim != 2:
            raise ValueError("membership_matrix must have shape [num_samples, num_fuzzy_terms].")
        if rule_activations.ndim != 2:
            raise ValueError("rule_activations must have shape [num_samples, num_rules].")
        if membership_matrix.shape[0] != rule_activations.shape[0]:
            raise ValueError(
                "membership_matrix and rule_activations must have the same number of samples: "
                f"got {membership_matrix.shape[0]} and {rule_activations.shape[0]}."
            )

        fgnn_logits = self.compute_fgnn_logits(membership_matrix)
        rule_logits = self.compute_rule_logits(rule_activations)
        total_logits = fgnn_logits + (self.alpha * rule_logits)
        return {
            "fgnn_logits": fgnn_logits,
            "rule_logits": rule_logits,
            "total_logits": total_logits,
        }

    @torch.no_grad()
    def expected_active_rules(self, threshold: float = 0.5) -> int:
        """Return the number of candidate-rule gates at or above ``threshold``."""
        return expected_active_rules(self.compute_rule_gates(), threshold=threshold)

    @torch.no_grad()
    def top_gated_rules(
        self,
        candidate_rules: list[object],
        top_k: int,
    ) -> list[tuple[object, float]]:
        """Return top-k candidate rules sorted by gate value descending."""
        return select_top_gated_rules(candidate_rules, self.compute_rule_gates(), top_k)


def set_torch_seed(seed: int = 42) -> None:
    """Set deterministic torch seeds for small CPU experiments."""
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def train_basic_fgnn_epoch(
    model: BasicFGNN,
    membership_matrix: torch.FloatTensor,
    labels: torch.LongTensor,
    optimizer: torch.optim.Optimizer,
    device: torch.device | str = "cpu",
) -> float:
    """Train ``model`` for one full-batch epoch and return cross-entropy loss."""
    device = torch.device(device)
    model.to(device)
    model.train()

    membership_matrix = membership_matrix.to(device)
    labels = labels.to(device)

    optimizer.zero_grad()
    logits = model(membership_matrix)
    loss = nn.functional.cross_entropy(logits, labels)
    loss.backward()
    optimizer.step()

    return float(loss.detach().cpu().item())


def train_budgeted_term_fgnn_epoch(
    model: BudgetedTermFGNN,
    membership_matrix: torch.FloatTensor,
    labels: torch.LongTensor,
    optimizer: torch.optim.Optimizer,
    budget: int | None,
    lambda_budget: float = 0.01,
    lambda_sparse: float = 0.001,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Train ``BudgetedTermFGNN`` for one full-batch epoch."""
    device = torch.device(device)
    model.to(device)
    model.train()

    membership_matrix = membership_matrix.to(device)
    labels = labels.to(device)

    optimizer.zero_grad()
    logits = model(membership_matrix)
    classification_loss = nn.functional.cross_entropy(logits, labels)
    gates = model.compute_gates()
    budget_penalty = compute_budget_penalty(gates, budget)
    sparsity_penalty = compute_sparsity_penalty(gates)
    total_loss = (
        classification_loss
        + (lambda_budget * budget_penalty)
        + (lambda_sparse * sparsity_penalty)
    )
    total_loss.backward()
    optimizer.step()

    hard_active_terms = (gates.detach() >= 0.5).sum()
    return {
        "total_loss": float(total_loss.detach().cpu().item()),
        "classification_loss": float(classification_loss.detach().cpu().item()),
        "budget_penalty": float(budget_penalty.detach().cpu().item()),
        "sparsity_penalty": float(sparsity_penalty.detach().cpu().item()),
        "active_terms_soft": float(gates.detach().sum().cpu().item()),
        "active_terms_hard_0_5": float(hard_active_terms.cpu().item()),
    }


def train_rulebudget_fgnn_epoch(
    model: RuleBudgetFGNN,
    membership_matrix: torch.FloatTensor,
    rule_activations: torch.FloatTensor,
    labels: torch.LongTensor,
    optimizer: torch.optim.Optimizer,
    budget: int | None,
    lambda_budget: float = 0.01,
    lambda_sparse: float = 0.001,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Train ``RuleBudgetFGNN`` for one full-batch epoch."""
    device = torch.device(device)
    model.to(device)
    model.train()

    membership_matrix = membership_matrix.to(device)
    rule_activations = rule_activations.to(device)
    labels = labels.to(device)

    optimizer.zero_grad()
    logits = model(membership_matrix, rule_activations)
    classification_loss = nn.functional.cross_entropy(logits, labels)
    rule_gates = model.compute_rule_gates()
    effective_rule_gates = model.compute_effective_rule_gates()
    rule_budget_penalty = compute_budget_penalty(rule_gates, budget)
    rule_sparsity_penalty = compute_sparsity_penalty(rule_gates)
    total_loss = (
        classification_loss
        + (lambda_budget * rule_budget_penalty)
        + (lambda_sparse * rule_sparsity_penalty)
    )
    total_loss.backward()
    optimizer.step()

    hard_active_rules_raw = (rule_gates.detach() >= 0.5).sum()
    hard_active_rules_effective = (effective_rule_gates.detach() >= 0.5).sum()
    return {
        "total_loss": float(total_loss.detach().cpu().item()),
        "classification_loss": float(classification_loss.detach().cpu().item()),
        "rule_budget_penalty": float(rule_budget_penalty.detach().cpu().item()),
        "rule_sparsity_penalty": float(rule_sparsity_penalty.detach().cpu().item()),
        "active_rules_soft": float(rule_gates.detach().sum().cpu().item()),
        "active_rules_hard_0_5": float(hard_active_rules_raw.cpu().item()),
        "active_rules_soft_raw": float(rule_gates.detach().sum().cpu().item()),
        "active_rules_soft_effective": float(
            effective_rule_gates.detach().sum().cpu().item()
        ),
        "active_rules_hard_0_5_raw": float(hard_active_rules_raw.cpu().item()),
        "active_rules_hard_0_5_effective": float(
            hard_active_rules_effective.cpu().item()
        ),
    }


def train_rulebudget_fgnn_epoch_with_distillation(
    model: RuleBudgetFGNN,
    membership_matrix: torch.FloatTensor,
    rule_activations: torch.FloatTensor,
    labels: torch.LongTensor,
    optimizer: torch.optim.Optimizer,
    budget: int | None,
    lambda_budget: float = 0.001,
    lambda_sparse: float = 0.0001,
    lambda_rule_cls: float = 0.5,
    lambda_distill: float = 0.5,
    distill_temperature: float = 2.0,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Train ``RuleBudgetFGNN`` with an auxiliary rule-branch distillation loss."""
    if distill_temperature <= 0.0:
        raise ValueError("distill_temperature must be positive.")

    device = torch.device(device)
    model.to(device)
    model.train()

    membership_matrix = membership_matrix.to(device)
    rule_activations = rule_activations.to(device)
    labels = labels.to(device)

    optimizer.zero_grad()
    components = model.compute_logits_components(membership_matrix, rule_activations)
    hybrid_logits = components["total_logits"]
    fgnn_logits = components["fgnn_logits"].detach()
    rule_logits = components["rule_logits"]

    classification_loss = nn.functional.cross_entropy(hybrid_logits, labels)
    rule_classification_loss = nn.functional.cross_entropy(rule_logits, labels)
    teacher_probs = nn.functional.softmax(
        fgnn_logits / distill_temperature,
        dim=1,
    )
    student_log_probs = nn.functional.log_softmax(
        rule_logits / distill_temperature,
        dim=1,
    )
    distillation_loss = (
        nn.functional.kl_div(
            student_log_probs,
            teacher_probs,
            reduction="batchmean",
        )
        * (distill_temperature**2)
    )

    rule_gates = model.compute_rule_gates()
    effective_rule_gates = model.compute_effective_rule_gates()
    rule_budget_penalty = compute_budget_penalty(rule_gates, budget)
    rule_sparsity_penalty = compute_sparsity_penalty(rule_gates)
    total_loss = (
        classification_loss
        + (lambda_rule_cls * rule_classification_loss)
        + (lambda_distill * distillation_loss)
        + (lambda_budget * rule_budget_penalty)
        + (lambda_sparse * rule_sparsity_penalty)
    )
    total_loss.backward()
    optimizer.step()

    hard_active_rules_raw = (rule_gates.detach() >= 0.5).sum()
    hard_active_rules_effective = (effective_rule_gates.detach() >= 0.5).sum()
    return {
        "total_loss": float(total_loss.detach().cpu().item()),
        "classification_loss": float(classification_loss.detach().cpu().item()),
        "rule_classification_loss": float(
            rule_classification_loss.detach().cpu().item()
        ),
        "distillation_loss": float(distillation_loss.detach().cpu().item()),
        "rule_budget_penalty": float(rule_budget_penalty.detach().cpu().item()),
        "rule_sparsity_penalty": float(rule_sparsity_penalty.detach().cpu().item()),
        "active_rules_soft_raw": float(rule_gates.detach().sum().cpu().item()),
        "active_rules_soft_effective": float(
            effective_rule_gates.detach().sum().cpu().item()
        ),
        "active_rules_hard_0_5_raw": float(hard_active_rules_raw.cpu().item()),
        "active_rules_hard_0_5_effective": float(
            hard_active_rules_effective.cpu().item()
        ),
    }


@torch.no_grad()
def evaluate_logits(
    logits: torch.FloatTensor,
    labels: torch.LongTensor,
) -> EvaluationMetrics:
    """Evaluate precomputed logits and return loss, accuracy, and macro-F1."""
    if logits.ndim != 2:
        raise ValueError("logits must have shape [num_samples, num_classes].")
    if labels.ndim != 1:
        raise ValueError("labels must have shape [num_samples].")
    if logits.shape[0] != labels.shape[0]:
        raise ValueError(
            "logits and labels must have the same number of samples: "
            f"got {logits.shape[0]} and {labels.shape[0]}."
        )

    loss = nn.functional.cross_entropy(logits, labels)
    predictions = torch.argmax(logits, dim=1)
    accuracy = (predictions == labels).float().mean().item()
    macro_f1 = _macro_f1(predictions.cpu(), labels.cpu(), logits.shape[1])

    return EvaluationMetrics(
        loss=float(loss.detach().cpu().item()),
        accuracy=float(accuracy),
        macro_f1=macro_f1,
    )


@torch.no_grad()
def evaluate_basic_fgnn(
    model: BasicFGNN,
    membership_matrix: torch.FloatTensor,
    labels: torch.LongTensor,
    device: torch.device | str = "cpu",
) -> EvaluationMetrics:
    """Evaluate ``model`` and return loss, accuracy, and macro-F1."""
    device = torch.device(device)
    model.to(device)
    model.eval()

    membership_matrix = membership_matrix.to(device)
    labels = labels.to(device)

    logits = model(membership_matrix)
    return evaluate_logits(logits, labels)


@torch.no_grad()
def evaluate_rulebudget_fgnn(
    model: RuleBudgetFGNN,
    membership_matrix: torch.FloatTensor,
    rule_activations: torch.FloatTensor,
    labels: torch.LongTensor,
    device: torch.device | str = "cpu",
) -> EvaluationMetrics:
    """Evaluate ``RuleBudgetFGNN`` and return loss, accuracy, and macro-F1."""
    device = torch.device(device)
    model.to(device)
    model.eval()

    membership_matrix = membership_matrix.to(device)
    rule_activations = rule_activations.to(device)
    labels = labels.to(device)

    logits = model(membership_matrix, rule_activations)
    return evaluate_logits(logits, labels)


def _macro_f1(
    predictions: torch.LongTensor,
    labels: torch.LongTensor,
    num_classes: int,
) -> float:
    """Compute macro-F1 without adding another metric dependency."""
    f1_scores: list[float] = []
    for class_id in range(num_classes):
        predicted_positive = predictions == class_id
        actual_positive = labels == class_id
        true_positive = torch.logical_and(predicted_positive, actual_positive).sum().item()
        false_positive = torch.logical_and(predicted_positive, ~actual_positive).sum().item()
        false_negative = torch.logical_and(~predicted_positive, actual_positive).sum().item()

        denominator = (2 * true_positive) + false_positive + false_negative
        f1_scores.append(0.0 if denominator == 0 else (2 * true_positive) / denominator)

    return float(sum(f1_scores) / len(f1_scores))
