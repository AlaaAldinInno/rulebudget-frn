# Release Audit

## Inspection Summary

- Public release files after correction: 39.
- Public package target: `rulebudget-frn/`.
- The public repository contains code, configs, tests, and documentation needed for reproducibility.
- A local archive was removed from the release tree.

## Files Selected for Release

Core source files:

- `src/__init__.py`
- `src/datasets.py`
- `src/dataset_registry.py`
- `src/fuzzy_membership.py`
- `src/mixed_fuzzy_membership.py`
- `src/preprocessing.py`
- `src/rule_budget.py`
- `src/rule_extraction.py`
- `src/rulebudget_fgnn.py`

Public scripts:

- `scripts/__init__.py`
- `scripts/_benchmark_common.py`
- `scripts/_compact_selector_common.py`
- `scripts/run_benchmark.py`
- `scripts/analyze_benchmark.py`
- `scripts/run_interpretable_baselines.py`
- `scripts/run_fuzzy_rule_selector_baseline.py`
- `scripts/run_ripper_baseline.py`
- `scripts/run_budget_sensitivity_and_fidelity_anchors.py`
- `scripts/run_compact_selector.py`
- `scripts/run_rule_stability.py`
- `scripts/run_runtime_profile.py`
- `scripts/make_figures.py`
- `scripts/smoke_test.py`

Tests and metadata:

- `tests/test_mixed_fuzzy_membership.py`
- `tests/test_rule_extraction.py`
- `tests/test_rulebudget_forward.py`
- `pytest.ini`
- `README.md`
- `LICENSE`
- `CITATION.cff`
- `requirements.txt`
- `environment.yml`
- `.gitignore`
- `configs/benchmark.yaml`
- `configs/compact_selector.yaml`
- `data/README.md`
- `results/README.md`
- `results/.gitkeep`

## Excluded Artifact Categories

The package intentionally excludes draft-writing materials, private planning notes, local run logs, generated experiment outputs, local caches, archives, compiled documents, TeX build artifacts, notebooks without essential reproducibility code, and local machine paths.

These exclusions keep the release focused on reproducible code, configs, tests, and public documentation.

## Protocol Corrections

- The repeated-seed benchmark includes Logistic Regression, Random Forest, Basic fuzzy neural branch, RuleBudget-FRN Hybrid, and RuleBudget-FRN Rule-only over the ten public benchmark datasets and five seeds.
- Benchmark diagnostics include rule-to-hybrid macro-F1, rule-to-hybrid agreement, adaptive rule budget, selected rule count, candidate-rule count, mixed-term count, mean selected-rule support, mean gate-margin score proxy, and rule generation mode.
- The main repeated-seed benchmark excludes the Breast Cancer case-study-only SVM-RBF and MLP rows.
- Compact selector selection is performed on the training split only.
- Compact selector candidate pools use the original pre-score based on normalized gate value, normalized class-weight margin, and normalized training support.
- GateTopB orders the candidate pool by learned gate value.
- FidelityGreedy maximizes train-split macro-F1 against frozen hybrid teacher predictions, with agreement, coverage, source-feature redundancy, gate value, and rule id tie-breaks.
- Budget sensitivity computes real post-hoc top-B selected-rule predictions for each requested budget.
- Statistical analysis uses dataset-level mean validation macro-F1 values.
- Rule stability reports top-10, top-20, and top-50 seed-pair overlaps using ordered antecedent fuzzy-term identity.
- Runtime profiling uses seed 0 only and records detailed wall-clock timings.
- Figure generation reads reproduced CSV files and uses demo values only under an explicit demo flag.
- RIPPER support uses the optional `wittgenstein==0.3.5` dependency and fails gracefully when unavailable.

## Hygiene Scan

- Forbidden public-facing token scan: passed.
- README contains the GitHub repository URL: yes.
- CITATION.cff contains the GitHub repository URL: yes.
- `requirements.txt` pins `numpy<2.0`.
- `environment.yml` also pins `numpy<2.0`.
- Local archive scan: passed after removing the archive found in the release tree.

## Semantic Script Checks

- Compact selector does not pass validation activations or validation teacher labels into FidelityGreedy: passed.
- Compact selector uses training activations and training teacher labels for FidelityGreedy: passed.
- Compact selector uses original pre-score candidate pool: passed.
- Benchmark analysis avoids seed-level ranking and builds the statistical matrix at dataset level: passed.
- Runtime profile does not loop over all seeds: passed.
- Figure generation reads reproduced CSV files for non-demo figures: passed.
- Budget sensitivity computes predictions for each requested budget: passed.

## Verification Commands

Compilation command requested:

```bash
python -m py_compile src/*.py scripts/*.py
```

Status: failed in the active shell because the wildcard arguments were passed literally to Python.

Relevant console output:

```text
OSError: [Errno 22] Invalid argument: 'src/*.py'
```

Expanded-file compilation check:

```bash
python -m py_compile <all source and script Python files>
```

Status: passed.

Smoke test command requested:

```bash
python scripts/smoke_test.py
```

Status: failed before project code executed because the active base Python environment has a NumPy 2 ABI mismatch with compiled pandas/scikit-learn/SciPy/torch extensions.

Relevant console output:

```text
A module that was compiled using NumPy 1.x cannot be run in NumPy 2.0.2
AttributeError: _ARRAY_API not found
ImportError: numpy.core.multiarray failed to import
```

Smoke test with the project environment:

```bash
python scripts/smoke_test.py
```

Status in the project environment: passed.

Important console output:

```text
Smoke test passed.
```

Plain unit tests:

```bash
pytest -q
```

Status: passed in the available environment with pytest installed.

Important console output:

```text
3 passed, 1 warning
```

## Remaining Issues

- The active base Python environment is not suitable for the smoke test because compiled scientific packages are inconsistent with NumPy 2.0.2.
- A clean environment created from `requirements.txt` or `environment.yml`, or the project environment used above, is needed for the smoke command to pass with `python`.
- The project environment used for the passing smoke test does not currently have pytest installed, while the available base environment does have pytest and passes the public unit tests.
- Full benchmark scripts can require network access for OpenML datasets unless local fallback CSV files are supplied.
- Full ten-dataset five-seed reproduction can take time.
- Runtime measurements are environment-specific.
- Some internal Python class names are retained for backward compatibility.


