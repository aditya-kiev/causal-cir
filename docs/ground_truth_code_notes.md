# Implementation notes

The synthetic SCMs have eight latents by default. The first two are causal
parents. The renderer is frozen and depends on scm_seed. Interventions shift
a latent by delta or set it to a value. Chain propagation recomputes descendants
using stored noise. Independent and confounded observed nodes have no directed
descendants.

ACS uses standardized mean absolute representation changes for every latent.
Hungarian matching uses causal rows. Concentration divides a matched response
by its row sum and selectivity divides it by its column sum. The headline
averages their products across causal latents. Direct effects are the headline.

CIR stacks antisymmetric residuals by default. Per-column median bandwidths
are detached and floored at 1e-6. The RFF module uses independent seeded
features per column. HSIC is summed over ordered unequal pairs.

Colored MNIST uses fixed seeded tints, a held-out training validation subset,
and correlated, independent and anti-colored test environments. Waterbirds
uses official train, validation and test splits. Probes use train features
and evaluate test environments. ITG is the relative accuracy drop in percent.

The default runner uses seeds 0, 1, 2. Summaries are per dataset with sample
standard deviations. Single-seed standard deviations are undefined.
