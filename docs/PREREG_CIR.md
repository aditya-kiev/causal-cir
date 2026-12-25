# Pre-registered analysis plan

**Draft — not frozen.** The experiment and reporting pipeline is incomplete;
this document is not an approved or completed preregistration.

This plan is prospective. Smoke tests are pipeline checks, not evidence for
the hypotheses. No test outcome will be used to choose a hyperparameter.

## Hypotheses and predictions

- P1 (primary): CIR improves nuisance ACS relative to SimCLR on the SCMs.
  The linear theory motivates this prediction only under its stated model,
  non-Gaussianity, independence and rank assumptions; it does not guarantee
  improvement for a learned nonlinear representation.
- P2 (secondary): CIR improves causal-parent ACS relative to SimCLR. This is
  an empirical prediction, not a consequence of the residual-independence
  result.
- Linear check: after residual whitening, CIR should recover non-Gaussian
  sources better than chance, while Gaussian sources remain rotationally
  ambiguous. Residual covariance is rotation-invariant after whitening;
  marginal HSIC need not isolate the nuisance subspace of full embeddings.

## Selection and evaluation

Use seeds 0–4 on each SCM, 0–2 on Colored MNIST and 0–1 on Waterbirds.
The benchmark generator is fixed across seeds; seeds change initialization
and data draws. Use validation data only to select regularization strength:
SCM nuisance ACS, Colored MNIST interventional validation probe accuracy,
and Waterbirds validation worst-group accuracy. The Colored MNIST choice is
oracle-style because it assumes access to an interventional validation set.
CIR, residual covariance and marginal HSIC use the grid
{0.005, 0.01, 0.05, 0.1, 0.5}. For Barlow Twins sweep `bt_lambd`, and for
VICReg sweep `vicreg_cov_coeff`; each uses the default multiplied by
{0.01, 0.1, 1, 10, 100}. All other coefficients remain at their defaults.
Select the highest validation metric; break ties by the smaller coefficient.
SimCLR has no regularization coefficient. Epoch selection uses the same
held-out unregularized NT-Xent statistic for every method, including methods
whose training objective differs, with temperature 0.1. This is a common
selection criterion, not the training loss for Barlow Twins or VICReg.

Use seed-paired CIR-minus-baseline differences and two-sided 95% Student-t
intervals with n−1 degrees of freedom. Report per-seed values and Cohen's
paired d. Do not calculate a confidence interval for fewer than three
pairs; Waterbirds' two seeds are descriptive only.

G1 passes for P1 or P2 if the corresponding CIR-minus-SimCLR interval is
strictly positive on at least two of the three SCMs. G2 passes if the paired
CIR-minus-SimCLR Colored MNIST ITG interval is strictly negative at the
validation-selected setting. Record kernel-versus-covariance and linear
checks separately. Scenarios use the specified precedence A, B, C, D:
A: G1 and G2 pass; B: P1 passes and P2 fails; C: CIR does not beat residual
covariance; D: nothing beats SimCLR. These predicates can overlap and do not
cover every possible outcome; a mechanical selector must report an explicit
unclassified outcome rather than invent a category in an uncovered case.

Exclude a run only for a documented execution or data-integrity failure,
before inspecting its test outcome. Keep failure logs; report missing seeds
and do not replace them based on their results.

## Deviations
