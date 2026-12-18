# Engineering decisions

- CIR is applied to raw projection-head outputs. The NT-Xent loss performs its
  own normalization; the projection passed into CIR is not L2-normalized.
- ACS originally read the encoder output (`h`, 512 dimensions for ResNet-18).
  This must be reported separately from the projection output before paper runs.
- The residual stack is exactly antisymmetric: for every pair, `r2 == -r1`.
  CIR therefore regularizes the symmetrized view difference.
- SCM A/B/C currently use causal parents `[0, 1]`. Dataset C's default
  confounded pair is also `[0, 1]`, so it overlaps the causal parents fully.
  The default remains unchanged pending the author's benchmark decision.
