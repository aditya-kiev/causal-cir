# Audit fixes

| Task | Status | Files | Tests |
|---|---|---|---|
| A1–A4 | done | data/synthetic_scm.py, experiments/train.py, experiments/configs.py | test_cir, test_renderer_determinism, test_train |
| A5 | done | diagnostics/acs.py, experiments/train.py | test_audit_metrics |
| B1–B3 | done | losses/hsic.py, losses/cir.py, baselines | test_hsic, test_rff, test_cir |
| B4–B5 | done | losses/cir.py, baselines/resid_cov.py, experiments/train.py | test_cir, test_train |
| B6 | done | tests/test_cir.py, tests/test_hsic.py | test_cir, test_hsic |
| C1–C3 | done | experiments/train.py, experiments/configs.py, models | test_train |
| D1–D5 | done | data, models/backbones.py, setup.py | test_d_colored_mnist, test_waterbirds |
| E1–E2 | done | diagnostics/itg.py | test_itg |
| F1–F2 | done | experiments/run_table1.py | test_table1 |
| F3 | partial | experiments/make_tables.py | smoke_verify |
| F4 | partial | experiments/train_ablation.py, experiments/plot_pareto.py | no full sweep |
| F5 | done | experiments/evaluate_checkpoint.py, experiments/significance_test.py | checkpoint CLI smoke |
| G1–G4 | done | setup.py, requirements.txt, pytest.ini, .github, README.md, docs | CPU pytest |
| H | partial | experiments/scaling_test.py, notebooks, imports | pyflakes |
| I | done | experiments/smoke_verify.py, docs/smoke_test_report.md | smoke_verify |

## Additional findings

Validation images previously also appeared in the MNIST training subset.
The marginal baseline lacked a torch import. The earlier runner treated any
metrics file as complete and mixed datasets in its summary.

## Decisions

The headline ACS uses encoder coordinates and the product of concentration
and selectivity. Best held-out loss selects the reported checkpoint by default.
The confounded pair remains aligned with causal parents. The existing
stacked residual definition is retained.

## Real experiments

On a Colab T4, install the project and optional Waterbirds dependency, prepare
the datasets, mount persistent storage, and run

~~~bash
pip install -e ".[waterbirds]"
python experiments/run_table1.py --budget full --output-dir /content/drive/MyDrive/cir/results --ckpt-root /content/drive/MyDrive/cir/checkpoints
~~~

GPU hours per budget remain unmeasured. CPU smoke timings cannot establish
T4 throughput. Use timing.csv from a T4 pilot for a defensible estimate.

## Paper and README impact

Discard the old Table 1 values. Re-tune lambda after correcting bandwidths.
Describe fixed tints and independent versus anti environments, held-out
two-view selection, seeded rendering, per-dataset seed statistics and the
new ACS definition. Waterbirds uses 128px pretrained ResNet-18. No paper
source was present in the repository to connect generated table inputs.

CPU proxy estimates for smoke, small and full budgets are in the smoke report. They cover two datasets and two methods only. Full T4 timing remains unmeasured.

## Verification

The CPU suite passed with 65 tests and 5 opt-in skips. The local MNIST worker suite passed separately. Pyflakes passed on project source. Checkpoint evaluation, table generation and Pareto plotting were exercised using smoke outputs.

The paper source is absent, so table inputs could not be connected. P2 DFR and augmentation-strength experiments were left unimplemented. The ablation ladder is available through `train_ablation.py --ladder`; full sweeps were not run.
