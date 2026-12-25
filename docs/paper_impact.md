# Paper Impact

See [implementation notes](ground_truth_code_notes.md) and [audit fixes](AUDIT_FIXES.md) for the current protocol and decisions.
# Colored MNIST anti-colored environment

- The previously ignored `mode="anti"` now assigns a uniformly selected
  non-label tint. Earlier anti-environment values instead used independent
  tints and must not be described as anti-correlated results.
