# Handoff: work in progress

The TMLR package is **not ready**. No non-smoke experiments have been run as
part of this work. Do not submit or treat existing draft numbers as verified.

1. Complete the code, tests and pre-registration in the master brief before
   running experiments. The new selection protocol, nuisance ACS, linear
   experiment, scenario and findings generators do not yet exist.
2. Prepare a CUDA-enabled PyTorch environment and validate GPU memory before
   any GPU pilot. This machine detects an RTX 3050 with 4 GiB VRAM, but the
   current virtual environment has CPU-only PyTorch. Otherwise use Colab.
3. Create and validate the missing LaTeX project from the supplied draft and
   verify every citation against its source. Generate all results from runs.
4. Complete the anonymous and arXiv builds, review claims and limitations,
   and fill the author information and acknowledgments for the named build.
5. Only after all checks pass, prepare the anonymous supplement and have the
   author submit to OpenReview and upload the arXiv revision. No submission
   has been made.

The starting audit is in `docs/STATE_AT_START.md`. The release branch is
`release/tmlr-2026-12`. Commands for the remaining experiments cannot yet be
provided reliably because their requested scripts have not been implemented.

The supplied ZIP is reference material, not an already validated implementation:
its scenario list adds an E scenario and defines C differently from the master
brief, and its linear check reports a concentration/selectivity score rather
than the requested Amari index. These differences must be resolved and tested
before adopting the scripts or freezing the analysis plan.

The branch includes nuisance-target ACS, removal of repeated test-set
evaluation during training, a common held-out NT-Xent epoch-selection
criterion, paired statistics and a validation-only sweep selector. The suite
passes for these components, but selection data generation and end-to-end
validation are not implemented. The preregistration draft is not frozen or committed.
Selection data generation,
scenario handling, the linear experiment, manuscript completion and its build remain open.
In particular, checkpoints produced under the old total-loss selection rule
must not be resumed as though their recorded best loss used the new criterion.

A qualitative draft and official TMLR style files are in `paper/`. The draft
contains no experimental results and is not submission-ready. The proof,
additional citations, results-generation contracts, anonymity checks and
both PDF builds still need verification. Only the two references listed in
`docs/citation_audit.md` have been checked.

