# RuleBudget-FRN

Reproducibility package for budgeted fuzzy-rule distillation in explainable tabular classification.

Repository: https://github.com/AlaaAldinInno/rulebudget-frn

## Overview

RuleBudget-FRN is a Rule-Budgeted Fuzzy Rule Network for explainable tabular classification. It builds mixed-type fuzzy memberships, constructs length-1 and length-2 candidate fuzzy rules, trains a hybrid fuzzy-term/rule model, and extracts budgeted fuzzy IF-THEN rules. The repository reproduces the computational experiments for the associated RuleBudget-FRN manuscript.

## What Is Included

- Source code for mixed fuzzy memberships.
- Candidate fuzzy-rule construction.
- RuleBudget-FRN model code.
- Repeated-seed benchmark scripts.
- Compact selector RuleBudget-FRN-CS.
- Classical and rule baseline scripts.
- Figure and table generation scripts.

## What Is Not Included

- Draft paper files and PDFs are not included.
- Private development logs are not included.
- Generated experiment outputs are not versioned.
- Datasets are downloaded from scikit-learn/OpenML or documented local fallbacks.

## Installation

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

For Linux or macOS activation:

```bash
source .venv/bin/activate
```

`wittgenstein` is required only for the RIPPER baseline.

PyTorch installation can be platform-specific. If the default package does not match your hardware, use the official PyTorch install selector and then install the remaining dependencies from `requirements.txt`.

## Quick Smoke Test

```bash
python scripts/smoke_test.py
```

## Reproduce Main Experiments

The full 10-dataset, five-seed reproduction can take time and may require network access for OpenML datasets. Run `python scripts/smoke_test.py` first.

Run the commands below from the repository root:

```bash
python scripts/run_benchmark.py
python scripts/analyze_benchmark.py
python scripts/run_interpretable_baselines.py
python scripts/run_fuzzy_rule_selector_baseline.py
python scripts/run_ripper_baseline.py
python scripts/run_budget_sensitivity_and_fidelity_anchors.py
python scripts/run_compact_selector.py
python scripts/run_rule_stability.py
python scripts/run_runtime_profile.py
python scripts/make_figures.py
```

## Outputs

Generated files are written under:

- `results/experiments/`
- `results/figures/`

## Dataset Protocol

- All preprocessing is fitted on the training split only.
- Validation is primary for interpretation.
- Test is confirmation only.
- Train/validation/test split is approximately 60/20/20.
- Seeds are 0-4.

## Method Naming Note

The manuscript-facing method name is RuleBudget-FRN. Some internal class names may retain the historical identifier `RuleBudgetFGNN` for backward compatibility with experiment scripts.

## Citation

See `CITATION.cff`.

## License

See `LICENSE`.
