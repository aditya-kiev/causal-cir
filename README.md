# Conditional Independence Regularization for Contrastive Representation Learning

CIR adds pairwise HSIC on paired-view residual coordinates to NT-Xent.
The default residual stack contains a view's deviation from the pair mean
and its negative. The single-residual variant is available for comparison.

## Install

Use Python 3.10 or newer. Install the appropriate PyTorch and torchvision
builds for your hardware, then run

~~~bash
pip install -e ".[dev]"
pip install -e ".[waterbirds]"
pytest -q -m "not slow"
~~~

Waterbirds requires the optional WILDS package and locally prepared data.
MNIST is downloaded on first use.

## Data and evaluation

The three synthetic benchmarks share a seeded frozen renderer. Paired views
preserve causal parents and resample nuisance noise. The default nuisance
distribution is unit-variance Laplace. ACS matches causal latents to
representation coordinates using sensitivities over all latents. It averages
the products of concentration and selectivity. Encoder and projection scores
and calibration references are recorded at final evaluation. Chain scores
also include propagated interventions.

Colored MNIST uses ten fixed hues. Each image receives a seeded tint once.
The training set is partitioned into training and held-out validation images.
The test environments use correlated tints, independent uniform tints and
opposite-class tints respectively. The probability of the class tint is
p_corr + (1 - p_corr)/10. All encoder inputs use ImageNet normalization.

Waterbirds probes are trained on the training split and evaluated on the test
split. Majority examples have label equal to background. Minority examples
have different labels and backgrounds. Metrics include average and worst-group
accuracy and the relative majority-to-minority accuracy drop.

ITG is 100 * (acc_corr - acc_interv) / max(acc_corr, 1e-8).
The probe standardizes features using training statistics. Test data is
reserved for evaluation. Model selection uses held-out two-view total loss.

## Commands

~~~bash
python experiments/train.py --config config_cir_scm_c --device cpu
python experiments/run_table1.py --budget smoke --datasets scm_confounded --methods simclr cir --seeds 0 --output-dir outputs/smoke
python experiments/run_table1.py --budget full --dry-run
python experiments/run_table1.py --budget full
python experiments/evaluate_checkpoint.py --run_dir outputs/RUN_NAME --rep encoder
python experiments/make_tables.py --results-dir outputs/paper --out-dir paper/tables
python experiments/train_ablation.py --config config_cir_cmnist --ladder --values 0.01,0.05 --seeds 0 1 2
python experiments/plot_pareto.py --csv outputs/ablations/ablation.csv --output pareto.pdf
~~~

The full matrix defaults to six methods, five datasets and seeds 0, 1, 2.
Completed runs are skipped. Use separate output directories for different
budgets. Results are aggregated per dataset with sample standard deviations
over seeds. Table generation emits TODO cells when inputs are absent.

## Known deviations

Waterbirds uses 128-pixel inputs and ImageNet-pretrained ResNet-18 in the
standard configuration. This reduced resolution limits compute. The CPU smoke
checks use small CNNs and tiny budgets. No full experiment seeds have been
run in this audit. The default lambda requires re-tuning after the bandwidth
correction. The confounded pair overlaps the causal parents by default.

## Status

Results are produced by run_table1.py and kept outside git. Previous results
from identical views, incorrect bandwidths or mismatched environments are
invalid for the corrected protocol. Smoke checks verify the pipeline only.
See docs/AUDIT_FIXES.md and docs/smoke_test_report.md.
