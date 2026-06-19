"""Shared utilities for public RuleBudget-FRN experiments."""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_registry import (  # noqa: E402
    TabularDatasetSpec,
    get_benchmark_dataset_specs,
    load_tabular_dataset,
    make_stratified_splits,
    preprocess_tabular_dataset,
)
from src.mixed_fuzzy_membership import build_mixed_fuzzy_memberships  # noqa: E402
from src.rule_extraction import (  # noqa: E402
    CandidateRule,
    build_candidate_rules,
    compute_rule_activations,
    extract_top_b_rules,
    format_extracted_rule,
)
from src.rulebudget_fgnn import (  # noqa: E402
    BasicFGNN,
    RuleBudgetFGNN,
    set_torch_seed,
    train_basic_fgnn_epoch,
    train_rulebudget_fgnn_epoch_with_distillation,
)

DATASET_NAMES = [
    "breast_cancer",
    "diabetes_pima",
    "heart",
    "ionosphere",
    "sonar",
    "spambase",
    "banknote_authentication",
    "german_credit",
    "mushroom",
    "australian_credit",
]
SEEDS = [0, 1, 2, 3, 4]


@dataclass
class PreparedDataset:
    """Prepared split data, memberships, rules, and activations."""

    name: str
    seed: int
    X_train_processed: pd.DataFrame
    X_val_processed: pd.DataFrame
    X_test_processed: pd.DataFrame
    y_train: torch.LongTensor
    y_val: torch.LongTensor
    y_test: torch.LongTensor
    class_names: list[str]
    U_train: pd.DataFrame
    U_val: pd.DataFrame
    U_test: pd.DataFrame
    A_train: torch.FloatTensor
    A_val: torch.FloatTensor
    A_test: torch.FloatTensor
    candidate_rules: list[CandidateRule]
    rule_generation_mode: str
    preprocessing_metadata: dict
    mixed_metadata: dict


def set_global_seed(seed: int) -> None:
    """Set deterministic seeds for Python, NumPy, and torch."""
    random.seed(seed)
    np.random.seed(seed)
    set_torch_seed(seed)


def ensure_dir(path: Path) -> Path:
    """Create and return a directory."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def benchmark_specs(dataset_names: Iterable[str] = DATASET_NAMES) -> list[TabularDatasetSpec]:
    """Return enabled benchmark specs filtered to public benchmark names."""
    wanted = set(dataset_names)
    return [spec for spec in get_benchmark_dataset_specs() if spec.enabled and spec.name in wanted]


def encode_labels(
    y_train: pd.Series,
    y_val: pd.Series,
    y_test: pd.Series,
) -> tuple[torch.LongTensor, torch.LongTensor, torch.LongTensor, list[str]]:
    """Encode labels consistently across train, validation, and test."""
    values = pd.concat([y_train, y_val, y_test], axis=0)
    class_values = sorted(values.dropna().unique().tolist(), key=lambda item: str(item))
    mapping = {value: index for index, value in enumerate(class_values)}

    def encode(series: pd.Series) -> torch.LongTensor:
        return torch.as_tensor([mapping[value] for value in series.tolist()], dtype=torch.long)

    return encode(y_train), encode(y_val), encode(y_test), [str(value) for value in class_values]


def prepare_dataset(dataset_name: str, seed: int = 0, max_candidate_rules: int = 20000) -> PreparedDataset:
    """Load, split, preprocess, fuzzify, and construct rule activations."""
    specs = {spec.name: spec for spec in get_benchmark_dataset_specs()}
    if dataset_name not in specs:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    set_global_seed(seed)
    X, y, _ = load_tabular_dataset(specs[dataset_name])
    X_train_raw, X_val_raw, X_test_raw, y_train_raw, y_val_raw, y_test_raw = make_stratified_splits(X, y, seed=seed)
    X_train_processed, X_val_processed, X_test_processed, preprocessing_metadata = preprocess_tabular_dataset(
        X_train_raw,
        X_val_raw,
        X_test_raw,
    )
    mixed = build_mixed_fuzzy_memberships(
        X_train_raw,
        X_val_raw,
        X_test_raw,
        preprocessing_metadata,
    )
    candidate_rules = build_candidate_rules(
        fuzzy_term_names=list(mixed.train_memberships.columns),
        max_rule_length=2,
        include_length_1=True,
        include_length_2=True,
        allow_same_feature_pairs=False,
    )
    rule_generation_mode = "length_1_and_2"
    if len(candidate_rules) > max_candidate_rules:
        candidate_rules = build_candidate_rules(
            fuzzy_term_names=list(mixed.train_memberships.columns),
            max_rule_length=1,
            include_length_1=True,
            include_length_2=False,
            allow_same_feature_pairs=False,
        )
        rule_generation_mode = "length_1_only_fallback"
    y_train, y_val, y_test, class_names = encode_labels(y_train_raw, y_val_raw, y_test_raw)
    return PreparedDataset(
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
        A_train=compute_rule_activations(mixed.train_memberships, candidate_rules),
        A_val=compute_rule_activations(mixed.val_memberships, candidate_rules),
        A_test=compute_rule_activations(mixed.test_memberships, candidate_rules),
        candidate_rules=candidate_rules,
        rule_generation_mode=rule_generation_mode,
        preprocessing_metadata=preprocessing_metadata,
        mixed_metadata=mixed.preprocessing_metadata,
    )


def tensor_from_frame(frame: pd.DataFrame) -> torch.FloatTensor:
    """Convert a membership frame to a float32 tensor."""
    return torch.as_tensor(frame.to_numpy(dtype="float32"), dtype=torch.float32)


def metric_row(
    dataset: str,
    seed: int,
    model: str,
    split: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    score: np.ndarray | None = None,
    **extra: object,
) -> dict[str, object]:
    """Return standard classification metrics for one model and split."""
    row: dict[str, object] = {
        "dataset": dataset,
        "seed": seed,
        "model": model,
        "split": split,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "roc_auc": None,
    }
    if score is not None and len(np.unique(y_true)) == 2:
        try:
            row["roc_auc"] = float(roc_auc_score(y_true, score))
        except ValueError:
            row["roc_auc"] = None
    row.update(extra)
    return row


def train_basic_model(
    prepared: PreparedDataset,
    hidden_dim: int = 32,
    epochs: int = 50,
    learning_rate: float = 0.01,
    weight_decay: float = 0.0001,
) -> BasicFGNN:
    """Train the unbudgeted fuzzy neural branch."""
    set_global_seed(prepared.seed)
    model = BasicFGNN(prepared.U_train.shape[1], hidden_dim, len(prepared.class_names), dropout=0.1)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    U_train = tensor_from_frame(prepared.U_train)
    for _ in range(epochs):
        train_basic_fgnn_epoch(model, U_train, prepared.y_train, optimizer)
    return model


def train_rulebudget_model(
    prepared: PreparedDataset,
    budget: int | None = None,
    hidden_dim: int = 32,
    epochs: int = 50,
    learning_rate: float = 0.01,
    weight_decay: float = 0.0001,
    alpha: float = 2.0,
) -> RuleBudgetFGNN:
    """Train the RuleBudget-FRN hybrid model with top-k rule gates."""
    set_global_seed(prepared.seed)
    selected_budget = min(200, len(prepared.candidate_rules)) if budget is None else min(budget, len(prepared.candidate_rules))
    model = RuleBudgetFGNN(
        num_fuzzy_terms=prepared.U_train.shape[1],
        num_rules=len(prepared.candidate_rules),
        hidden_dim=hidden_dim,
        num_classes=len(prepared.class_names),
        dropout=0.1,
        temperature=1.0,
        alpha=alpha,
        gate_logit_init=-2.0,
        rule_selection_mode="topk",
        top_k_rules=selected_budget,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    U_train = tensor_from_frame(prepared.U_train)
    for _ in range(epochs):
        train_rulebudget_fgnn_epoch_with_distillation(
            model,
            U_train,
            prepared.A_train,
            prepared.y_train,
            optimizer,
            budget=selected_budget,
            lambda_budget=0.001,
            lambda_sparse=0.0001,
            lambda_rule_cls=0.5,
            lambda_distill=0.5,
            distill_temperature=1.0,
        )
    return model


@torch.no_grad()
def evaluate_basic_rows(prepared: PreparedDataset, model: BasicFGNN) -> list[dict[str, object]]:
    """Evaluate the basic fuzzy neural branch."""
    rows: list[dict[str, object]] = []
    for split, U, y in [
        ("train", prepared.U_train, prepared.y_train),
        ("validation", prepared.U_val, prepared.y_val),
        ("test", prepared.U_test, prepared.y_test),
    ]:
        logits = model(tensor_from_frame(U))
        pred = torch.argmax(logits, dim=1).cpu().numpy()
        rows.append(metric_row(prepared.name, prepared.seed, "Basic fuzzy neural branch", split, y.cpu().numpy(), pred))
    return rows


def _class_weight_margin(rule_class_weights: torch.Tensor) -> torch.Tensor:
    """Return top-one minus top-two class weight margin for each rule."""
    if rule_class_weights.shape[1] == 1:
        return torch.zeros(rule_class_weights.shape[0], dtype=rule_class_weights.dtype, device=rule_class_weights.device)
    top_two = torch.topk(rule_class_weights, k=2, dim=1).values
    return top_two[:, 0] - top_two[:, 1]


def _rule_diagnostics(
    prepared: PreparedDataset,
    model: RuleBudgetFGNN,
    split_activations: torch.Tensor,
    hybrid_pred: np.ndarray,
    rule_pred: np.ndarray,
) -> dict[str, object]:
    """Compute fidelity and selected-rule diagnostics for one split."""
    effective_gates = model.compute_effective_rule_gates().detach().cpu()
    selected_indices = torch.nonzero(effective_gates > 0.0, as_tuple=False).flatten()
    selected_list = [int(index.item()) for index in selected_indices]
    margins = _class_weight_margin(model.rule_class_weights.detach().cpu())
    if selected_list:
        supports = (split_activations[:, selected_list].detach().cpu() >= 0.5).to(torch.float32).mean(dim=0)
        mean_support = float(supports.mean().item())
        score_proxy = effective_gates[selected_indices] * margins[selected_indices]
        mean_score_proxy = float(score_proxy.mean().item())
    else:
        mean_support = 0.0
        mean_score_proxy = 0.0
    return {
        "rule_to_hybrid_macro_f1": float(f1_score(hybrid_pred, rule_pred, average="macro", zero_division=0)),
        "rule_to_hybrid_agreement": float(np.mean(hybrid_pred == rule_pred)),
        "rule_budget": int(model.top_k_rules or len(prepared.candidate_rules)),
        "selected_rule_count": len(selected_list),
        "num_candidate_rules": len(prepared.candidate_rules),
        "mean_rule_support": mean_support,
        "mean_rule_score_proxy": mean_score_proxy,
        "num_mixed_terms": int(prepared.U_train.shape[1]),
        "rule_generation_mode": prepared.rule_generation_mode,
    }


@torch.no_grad()
def evaluate_rulebudget_rows(prepared: PreparedDataset, model: RuleBudgetFGNN) -> list[dict[str, object]]:
    """Evaluate the public hybrid and rule-only branches with diagnostics."""
    rows: list[dict[str, object]] = []
    for split, U, A, y in [
        ("train", prepared.U_train, prepared.A_train, prepared.y_train),
        ("validation", prepared.U_val, prepared.A_val, prepared.y_val),
        ("test", prepared.U_test, prepared.A_test, prepared.y_test),
    ]:
        components = model.compute_logits_components(tensor_from_frame(U), A)
        hybrid_pred = torch.argmax(components["total_logits"], dim=1).cpu().numpy()
        rule_pred = torch.argmax(components["rule_logits"], dim=1).cpu().numpy()
        diagnostics = _rule_diagnostics(prepared, model, A, hybrid_pred, rule_pred)
        rows.append(metric_row(prepared.name, prepared.seed, "RuleBudget-FRN Hybrid", split, y.cpu().numpy(), hybrid_pred, **diagnostics))
        rows.append(metric_row(prepared.name, prepared.seed, "RuleBudget-FRN Rule-only", split, y.cpu().numpy(), rule_pred, **diagnostics))
    return rows


def evaluate_sklearn_rows(prepared: PreparedDataset) -> list[dict[str, object]]:
    """Train and evaluate the main classical baselines."""
    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=prepared.seed),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=prepared.seed, n_jobs=-1),
    }
    rows: list[dict[str, object]] = []
    y_train_np = prepared.y_train.numpy()
    for model_name, clf in classifiers.items():
        clf.fit(prepared.X_train_processed, y_train_np)
        for split, X, y in [
            ("train", prepared.X_train_processed, prepared.y_train),
            ("validation", prepared.X_val_processed, prepared.y_val),
            ("test", prepared.X_test_processed, prepared.y_test),
        ]:
            y_pred = clf.predict(X)
            score = None
            if hasattr(clf, "predict_proba"):
                proba = clf.predict_proba(X)
                if proba.ndim == 2 and proba.shape[1] == 2:
                    score = proba[:, 1]
            rows.append(metric_row(prepared.name, prepared.seed, model_name, split, y.numpy(), y_pred, score))
    return rows


def extract_top_rules(model: RuleBudgetFGNN, prepared: PreparedDataset, top_b: int) -> list[str]:
    """Return readable top rules from the trained model."""
    rules = extract_top_b_rules(
        candidate_rules=prepared.candidate_rules,
        rule_gates=model.compute_effective_rule_gates().detach().cpu(),
        rule_class_weights=model.rule_class_weights.detach().cpu(),
        rule_activations=prepared.A_train.detach().cpu(),
        top_b=min(top_b, len(prepared.candidate_rules)),
        class_names=prepared.class_names,
    )
    return [format_extracted_rule(rule) for rule in rules]


def save_rows(rows: list[dict[str, object]], path: Path) -> pd.DataFrame:
    """Save row dictionaries as CSV and return the frame."""
    ensure_dir(path.parent)
    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False)
    return frame


def summarize_metrics(frame: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Summarize numeric metrics by groups."""
    metric_cols = [column for column in ["accuracy", "macro_f1", "balanced_accuracy", "roc_auc"] if column in frame.columns]
    return frame.groupby(group_cols, dropna=False)[metric_cols].agg(["mean", "std"]).reset_index()


def assert_finite_metrics(frame: pd.DataFrame) -> None:
    """Assert all numeric values in a metric frame are finite."""
    numeric = frame.select_dtypes(include=["number"])
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise AssertionError("A numeric metric is not finite.")


def write_report(path: Path, title: str, lines: list[str]) -> None:
    """Write a compact Markdown report."""
    ensure_dir(path.parent)
    content = [f"# {title}", "", *lines]
    path.write_text("\n".join(content) + "\n", encoding="utf-8")
