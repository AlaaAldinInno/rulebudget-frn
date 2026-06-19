"""Regenerate figures from reproduced outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from _benchmark_common import PROJECT_ROOT, ensure_dir, write_report


def save_bar(labels: list[str], values: list[float], path: Path, title: str, ylabel: str) -> None:
    """Save a compact bar chart."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(labels, values, color="#4C78A8")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def require_file(path: Path, message: str) -> None:
    """Raise a clear error when a required source CSV is absent."""
    if not path.exists():
        raise FileNotFoundError(message)


def make_average_rank(figure_dir: Path) -> None:
    """Create average rank comparison from analysis output."""
    path = PROJECT_ROOT / "results" / "experiments" / "analysis" / "average_ranks.csv"
    require_file(path, "Run python scripts/analyze_benchmark.py before figure generation.")
    ranks = pd.read_csv(path)
    required = {"model", "average_rank"}
    if not required.issubset(ranks.columns):
        raise ValueError("average_ranks.csv must contain model and average_rank columns.")
    save_bar(ranks["model"].astype(str).tolist(), ranks["average_rank"].astype(float).tolist(), figure_dir / "average_rank_comparison.png", "Average validation rank", "Average rank")


def make_mean_validation(figure_dir: Path) -> None:
    """Create mean validation macro-F1 comparison from benchmark metrics."""
    path = PROJECT_ROOT / "results" / "experiments" / "benchmark" / "repeated_seed_metrics.csv"
    require_file(path, "Run python scripts/run_benchmark.py before figure generation.")
    metrics = pd.read_csv(path)
    required = {"split", "model", "macro_f1"}
    if not required.issubset(metrics.columns):
        raise ValueError("repeated_seed_metrics.csv must contain split, model, and macro_f1 columns.")
    validation = metrics[metrics["split"] == "validation"]
    summary = validation.groupby("model", dropna=False)["macro_f1"].mean().sort_values(ascending=False).reset_index()
    save_bar(summary["model"].astype(str).tolist(), summary["macro_f1"].astype(float).tolist(), figure_dir / "mean_validation_macro_f1_by_model.png", "Mean validation macro-F1", "Macro-F1")


def make_compact_selector(figure_dir: Path) -> None:
    """Create compact selector fidelity figure from compact selector output."""
    path = PROJECT_ROOT / "results" / "experiments" / "compact_selector" / "compact_selector_by_budget.csv"
    require_file(path, "Run python scripts/run_compact_selector.py before compact selector figure generation.")
    frame = pd.read_csv(path)
    required = {"split", "selector", "budget", "fidelity_macro_f1"}
    if not required.issubset(frame.columns):
        raise ValueError("compact_selector_by_budget.csv must contain split, selector, budget, and fidelity_macro_f1 columns.")
    validation = frame[frame["split"] == "validation"].copy()
    bars: list[tuple[str, float]] = []
    for budget in [20, 50]:
        for selector in ["GateTopB", "FidelityGreedy"]:
            row = validation[(validation["selector"] == selector) & (validation["budget"] == budget)]
            if row.empty:
                raise ValueError(f"Missing compact selector row for {selector} B={budget}.")
            label = f"RuleBudget-FRN-CS FidelityGreedy B={budget}" if selector == "FidelityGreedy" else f"GateTopB B={budget}"
            bars.append((label, float(row["fidelity_macro_f1"].iloc[0])))
    save_bar([label for label, _ in bars], [value for _, value in bars], figure_dir / "compact_selector_fidelity_gain.png", "Compact selector fidelity", "Fidelity macro-F1")


def make_optional_figures(figure_dir: Path) -> list[str]:
    """Create optional figures only when faithful source CSVs exist."""
    messages: list[str] = []
    breast_path = PROJECT_ROOT / "results" / "experiments" / "breast_cancer_paper_table" / "breast_cancer_paper_table.csv"
    if breast_path.exists():
        frame = pd.read_csv(breast_path)
        if {"split", "model", "macro_f1"}.issubset(frame.columns):
            validation = frame[frame["split"] == "validation"]
            summary = validation.groupby("model", dropna=False)["macro_f1"].mean().sort_values(ascending=False).reset_index()
            save_bar(summary["model"].astype(str).tolist(), summary["macro_f1"].astype(float).tolist(), figure_dir / "validation_macro_f1_comparison.png", "Breast Cancer validation macro-F1", "Macro-F1")
        else:
            messages.append("Skipped Breast Cancer optional figure because source columns were not present.")
    else:
        messages.append("Skipped Breast Cancer optional figure because its source CSV was absent.")

    distill_path = PROJECT_ROOT / "results" / "experiments" / "rule_distillation_ablation_b200" / "rule_distillation_ablation_b200_summary.csv"
    if distill_path.exists():
        frame = pd.read_csv(distill_path)
        numeric = frame.select_dtypes("number")
        if not numeric.empty:
            save_bar(frame.iloc[:, 0].astype(str).tolist(), numeric.iloc[:, 0].astype(float).tolist(), figure_dir / "rule_only_distillation_improvement.png", "Rule-only distillation summary", numeric.columns[0])
        else:
            messages.append("Skipped distillation optional figure because no numeric metric column was present.")
    else:
        messages.append("Skipped distillation optional figure because its source CSV was absent.")
    return messages


def main() -> None:
    """Create figures from reproduced CSV outputs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="Create clearly labeled demo figures if source CSVs are absent.")
    args = parser.parse_args()
    figure_dir = ensure_dir(PROJECT_ROOT / "results" / "figures")
    messages: list[str] = []
    try:
        make_average_rank(figure_dir)
        make_mean_validation(figure_dir)
        make_compact_selector(figure_dir)
    except FileNotFoundError:
        if not args.demo:
            raise
        save_bar(["Demo A", "Demo B"], [0.5, 0.7], figure_dir / "average_rank_comparison.png", "Demo average rank", "Demo value")
        save_bar(["Demo A", "Demo B"], [0.5, 0.7], figure_dir / "mean_validation_macro_f1_by_model.png", "Demo validation macro-F1", "Demo value")
        save_bar(["Demo GateTopB B=20", "Demo RuleBudget-FRN-CS B=20", "Demo GateTopB B=50", "Demo RuleBudget-FRN-CS B=50"], [0.5, 0.6, 0.7, 0.8], figure_dir / "compact_selector_fidelity_gain.png", "Demo compact selector fidelity", "Demo fidelity macro-F1")
        messages.append("Demo mode used because at least one required source CSV was absent.")
    messages.extend(make_optional_figures(figure_dir))
    for message in messages:
        print(message)
    write_report(figure_dir / "figure_report.md", "Figure Generation Report", ["Figures are generated from reproduced CSV outputs.", *messages])
    print("Figures created.")


if __name__ == "__main__":
    main()
