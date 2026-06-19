from __future__ import annotations

import pandas as pd
import torch

from src.rule_extraction import build_candidate_rules, compute_rule_activations, extract_top_b_rules


def test_candidate_rules_and_extraction_on_tiny_memberships() -> None:
    U = pd.DataFrame({"age_low": [0.8, 0.0], "age_medium": [0.2, 0.6], "income_high": [0.0, 0.9]})
    rules = build_candidate_rules(U.columns.tolist(), max_rule_length=2, include_length_1=True, include_length_2=True, allow_same_feature_pairs=False)
    assert len(rules) == 5
    activations = compute_rule_activations(U, rules)
    expected = torch.tensor([[0.8, 0.2, 0.0, 0.0, 0.0], [0.0, 0.6, 0.9, 0.0, 0.54]], dtype=torch.float32)
    assert torch.allclose(activations, expected)
    gates = torch.tensor([0.5, 0.9, 0.1, 0.2, 0.8], dtype=torch.float32)
    weights = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [0.2, 0.1], [0.0, 2.0]], dtype=torch.float32)
    extracted = extract_top_b_rules(rules, gates, weights, activations, top_b=2, class_names=["negative", "positive"])
    assert len(extracted) == 2
    assert extracted[0].rule_id == 1
    assert extracted[1].rule_id == 4
