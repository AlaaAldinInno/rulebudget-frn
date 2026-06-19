from __future__ import annotations

import torch

from src.rulebudget_fgnn import RuleBudgetFGNN


def test_rulebudget_forward_components_are_finite_and_consistent() -> None:
    model = RuleBudgetFGNN(num_fuzzy_terms=3, num_rules=2, hidden_dim=2, num_classes=2, dropout=0.0, alpha=0.5, temperature=1.0)
    U = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]], dtype=torch.float32)
    A = torch.tensor([[1.0, 0.0], [0.0, 0.5]], dtype=torch.float32)
    with torch.no_grad():
        model.fuzzy_term_embeddings.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 2.0], [2.0, 2.0]]))
        model.rule_gate_logits.copy_(torch.tensor([0.0, 2.0]))
        model.rule_class_weights.copy_(torch.tensor([[1.0, 0.0], [0.0, 2.0]]))
    embeddings = model.compute_sample_embeddings(U)
    assert torch.allclose(embeddings, torch.tensor([[1.0, 0.0], [1.0, 2.0]]), atol=1e-6)
    components = model.compute_logits_components(U, A)
    assert components["total_logits"].shape == (2, 2)
    assert torch.isfinite(components["total_logits"]).all()
    assert torch.allclose(components["total_logits"], components["fgnn_logits"] + 0.5 * components["rule_logits"])
