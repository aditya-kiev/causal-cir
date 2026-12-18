# Paper-impact log

- Table 1 ITG is now computed as the ratio of aggregated ID/OOD accuracies,
  rather than an average of per-seed ratios. Update the Table 1 methodology if
  it describes the former calculation differently.
- The fixed-epoch paper protocol disables plateau early stopping; any paper
  wording that states or implies validation-loss early stopping must be removed.
- Dataset C defaults to a confounded pair identical to its causal-parent pair.
  This is retained for reproducibility but needs an author decision before final
  claims about nuisance confounding.
