PIPELINE VERIFICATION, NOT RESULTS

scm_confounded simclr: completed 3 epoch(s), held-out two-view loss

SCM CIR penalty 0.578941; gradient L1 103.577

scm_confounded cir: completed 3 epoch(s), held-out two-view loss

colored_mnist simclr: completed 1 epoch(s), held-out two-view loss

colored_mnist cir: completed 1 epoch(s), held-out two-view loss

Fake Waterbirds group probe completed.

Runner completed and skipped on repeat; missing-data tables generated.
## Verification details

Normalization parameters match, tint is fixed on repeated access, and validation yields distinct views.
The local MNIST worker test and CPU pytest suite passed.
Historical A2 failed on ee49ef4 with differing renderer hashes. B6 failed on d75a030^ with insufficient nonlinear separation. Both pass on current code.

CPU timing extrapolation only. These estimates assume T4 throughput equals small-CNN CPU throughput and scales linearly with sample count. They exclude Waterbirds, probes and diagnostics and do not predict actual ResNet T4 runtime.
- smoke, two methods and two datasets, one seed: 0.002 GPU-hours under that assumption.
- small, two methods and two datasets, one seed: 0.228 GPU-hours under that assumption.
- full, two methods and two datasets, one seed: 39.368 GPU-hours under that assumption.
