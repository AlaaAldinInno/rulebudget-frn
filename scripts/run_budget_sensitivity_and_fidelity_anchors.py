"""Reproduce budget-sensitivity and anchored fidelity summaries."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from _benchmark_common import DATASET_NAMES, PROJECT_ROOT, SEEDS, ensure_dir, prepare_dataset, tensor_from_frame, train_rulebudget_model, write_report
from _compact_selector_common import agreement_score, coverage_score, macro_f1_score, redundancy_index, selected_rule_prediction

BUDGETS = [10, 20, 50, 100, 200]


def hybrid_predictions(model, U, A) -> np.ndarray:
    """Return frozen hybrid predictions for one split."""
    components = model.compute_logits_components(tensor_from_frame(U), A)
    return np.argmax(components["total_logits"].detach().cpu().numpy(), axis=1)


def selected_logits(A: np.ndarray, gates: np.ndarray, weights: np.ndarray, selected: list[int]) -> np.ndarray:
    """Compute manual selected-rule logits for one top-B subset."""
    if not selected:
        return np.zeros((A.shape[0], weights.shape[1]), dtype=float)
    return (A[:, selected] * gates[selected]) @ weights[selected]


def selected_predictions(A: np.ndarray, gates: np.ndarray, weights: np.ndarray, selected: list[int], fallback: int) -> np.ndarray:
    """Predict from selected gated rules with fallback for uncovered rows."""
    logits = selected_logits(A, gates, weights, selected)
    pred = np.argmax(logits, axis=1).astype(int)
    if selected:
        inactive = np.max(A[:, selected], axis=1) < 0.5
        pred[inactive] = fallback
    else:
        pred[:] = fallback
    return pred


def budget_row(
    dataset: str,
    seed: int,
    budget: int,
    split: str,
    selected: list[int],
    A: np.ndarray,
    y_true: np.ndarray,
    teacher_pred: np.ndarray,
    gates: np.ndarray,
    weights: np.ndarray,
    fallback: int,
    candidate_rules: list[object],
) -> dict[str, object]:
    """Return one budget-sweep metric row."""
    pred = selected_predictions(A, gates, weights, selected, fallback)
    return {
        "dataset": dataset,
        "seed": seed,
        "requested_budget": budget,
        "selected_rules": len(selected),
        "split": split,
        "true_macro_f1": macro_f1_score(y_true, pred),
        "fidelity_macro_f1": macro_f1_score(teacher_pred, pred),
        "agreement": agreement_score(teacher_pred, pred),
        "coverage": coverage_score(A, selected),
        "redundancy": redundancy_index(A, selected, candidate_rules),
    }


def anchor_row(dataset: str, seed: int, anchor_model: str, split: str, teacher_pred: np.ndarray, anchor_pred: np.ndarray) -> dict[str, object]:
    """Return one anchored fidelity row."""
    return {
        "dataset": dataset,
        "seed": seed,
        "anchor_model": anchor_model,
        "split": split,
        "fidelity_macro_f1": macro_f1_score(teacher_pred, anchor_pred),
        "agreement": agreement_score(teacher_pred, anchor_pred),
    }


def main() -> None:
    """Compute post-hoc budgets and fidelity anchors."""
    budget_dir = ensure_dir(PROJECT_ROOT / "results" / "experiments" / "budget_sensitivity")
    anchor_dir = ensure_dir(PROJECT_ROOT / "results" / "experiments" / "fidelity_anchors")
    budget_rows: list[dict[str, object]] = []
    anchor_rows: list[dict[str, object]] = []
    notes: list[str] = []
    try:
        import wittgenstein as lw
    except ImportError:
        lw = None
        notes.append("RIPPER surrogate skipped because optional wittgenstein is unavailable.")
    for dataset_name in DATASET_NAMES:
        for seed in SEEDS:
            prepared = prepare_dataset(dataset_name, seed=seed)
            model = train_rulebudget_model(prepared, epochs=50)
            teacher_train = hybrid_predictions(model, prepared.U_train, prepared.A_train)
            teacher_val = hybrid_predictions(model, prepared.U_val, prepared.A_val)
            teacher_test = hybrid_predictions(model, prepared.U_test, prepared.A_test)
            gates = model.compute_effective_rule_gates().detach().cpu().numpy()
            weights = model.rule_class_weights.detach().cpu().numpy()
            order = np.argsort(-gates, kind="mergesort")
            fallback = int(np.bincount(prepared.y_train.numpy()).argmax())
            for budget in BUDGETS:
                selected = [int(index) for index in order[: min(budget, len(order))]]
                for split, A, y_true, teacher_pred in [
                    ("validation", prepared.A_val.numpy(), prepared.y_val.numpy(), teacher_val),
                    ("test", prepared.A_test.numpy(), prepared.y_test.numpy(), teacher_test),
                ]:
                    budget_rows.append(
                        budget_row(
                            dataset_name,
                            seed,
                            budget,
                            split,
                            selected,
                            A,
                            y_true,
                            teacher_pred,
                            gates,
                            weights,
                            fallback,
                            prepared.candidate_rules,
                        )
                    )
            majority_teacher = int(np.bincount(teacher_train).argmax())
            for split, A, teacher_pred in [
                ("validation", prepared.A_val.numpy(), teacher_val),
                ("test", prepared.A_test.numpy(), teacher_test),
            ]:
                majority_pred = np.full(A.shape[0], majority_teacher, dtype=int)
                anchor_rows.append(anchor_row(dataset_name, seed, "majority hybrid-label predictor", split, teacher_pred, majority_pred))
                rng = np.random.default_rng(seed)
                random_selected = rng.choice(len(order), size=min(200, len(order)), replace=False).astype(int).tolist()
                random_pred = selected_predictions(A, gates, weights, random_selected, fallback)
                anchor_rows.append(anchor_row(dataset_name, seed, "random 200-rule subset", split, teacher_pred, random_pred))
                top200 = [int(index) for index in order[: min(200, len(order))]]
                top200_pred = selected_predictions(A, gates, weights, top200, fallback)
                anchor_rows.append(anchor_row(dataset_name, seed, "RuleBudget-FRN Rule-only B=200", split, teacher_pred, top200_pred))
            tree = DecisionTreeClassifier(max_depth=3, random_state=seed)
            tree.fit(prepared.X_train_processed, teacher_train)
            for split, X, teacher_pred in [
                ("validation", prepared.X_val_processed, teacher_val),
                ("test", prepared.X_test_processed, teacher_test),
            ]:
                anchor_rows.append(anchor_row(dataset_name, seed, "shallow Decision Tree surrogate", split, teacher_pred, tree.predict(X)))
            if lw is not None:
                ripper = lw.RIPPER(random_state=seed)
                ripper.fit(prepared.X_train_processed, teacher_train)
                for split, X, teacher_pred in [
                    ("validation", prepared.X_val_processed, teacher_val),
                    ("test", prepared.X_test_processed, teacher_test),
                ]:
                    anchor_rows.append(anchor_row(dataset_name, seed, "RIPPER surrogate", split, teacher_pred, ripper.predict(X)))
    budget_frame = pd.DataFrame(budget_rows)
    budget_frame.to_csv(budget_dir / "budget_sweep_metrics.csv", index=False)
    budget_frame.groupby(["requested_budget", "split"])[["true_macro_f1", "fidelity_macro_f1", "agreement", "coverage", "redundancy"]].agg(["mean", "std"]).reset_index().to_csv(budget_dir / "budget_sweep_summary.csv", index=False)
    anchor_frame = pd.DataFrame(anchor_rows)
    anchor_frame.to_csv(anchor_dir / "anchored_fidelity_metrics.csv", index=False)
    anchor_frame.groupby(["anchor_model", "split"])[["fidelity_macro_f1", "agreement"]].agg(["mean", "std"]).reset_index().to_csv(anchor_dir / "anchored_fidelity_summary.csv", index=False)
    write_report(anchor_dir / "fidelity_anchor_report.md", "Fidelity Anchor Report", ["Post-hoc top-B budgets and anchored fidelity baselines are computed from trained models.", *notes])
    print("Budget sensitivity and fidelity anchors completed.")


if __name__ == "__main__":
    main()
