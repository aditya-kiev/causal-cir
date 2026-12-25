"""Select hyperparameters from validation-only sweep rows."""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

FIELDS = ("dataset", "method", "coefficient", "seed", "val_metric")
_SCM_DATASETS = {"scm_independent", "scm_causal_chain", "scm_confounded"}


def validate_complete_sweep(rows):
    """Reject final selection unless every preregistered coefficient and seed exists."""
    from experiments.configs import get_config

    groups = defaultdict(list)
    for row in rows:
        if any(field not in row for field in FIELDS):
            raise ValueError("sweep is missing required validation fields")
        groups[(row["dataset"], row["method"])].append(row)
    if not groups:
        raise ValueError("cannot select from an empty sweep")
    defaults = get_config("config_cir_cmnist")
    for (dataset, method), group in groups.items():
        if dataset in _SCM_DATASETS:
            seeds = set(range(5))
        elif dataset == "colored_mnist":
            seeds = set(range(3))
        elif dataset == "waterbirds":
            seeds = set(range(2))
        else:
            raise ValueError(f"Unknown preregistered dataset {dataset!r}")
        if method in ("cir", "resid_cov", "simclr_marginal"):
            grid = (0.005, 0.01, 0.05, 0.1, 0.5)
        elif method in ("barlow_twins", "vicreg"):
            center = defaults.bt_lambd if method == "barlow_twins" else defaults.vicreg_cov_coeff
            grid = tuple(center * multiplier for multiplier in (0.01, 0.1, 1, 10, 100))
        else:
            raise ValueError(f"No registered coefficient sweep for {method!r}")
        observed = defaultdict(list)
        for row in group:
            coefficient, seed = float(row["coefficient"]), int(row["seed"])
            matches = [value for value in grid if math.isclose(coefficient, value, rel_tol=1e-12, abs_tol=1e-14)]
            if len(matches) != 1:
                raise ValueError(f"Unexpected coefficient outside registered grid for {dataset}/{method}")
            observed[matches[0]].append(seed)
        if any(set(observed[value]) != seeds or len(observed[value]) != len(seeds) for value in grid):
            raise ValueError(f"Incomplete grid or seed set for {dataset}/{method}")


def select(rows):
    """Return the highest mean validation score; resolve exact ties downward.

    Requiring an identical complete seed set avoids comparing one fortunate
    run to a full sweep. Non-finite or missing scores fail closed.
    """
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        if any(field not in row for field in FIELDS):
            raise ValueError("sweep must contain dataset, method, coefficient, seed, val_metric")
        key = (row["dataset"], row["method"])
        coefficient = float(row["coefficient"])
        seed = int(row["seed"])
        score = float(row["val_metric"])
        if not math.isfinite(score) or not math.isfinite(coefficient):
            raise ValueError("selection inputs must be finite")
        if seed in groups[key][coefficient]:
            raise ValueError("duplicate sweep seed")
        groups[key][coefficient][seed] = score
    result = {}
    for (dataset, method), candidates in sorted(groups.items()):
        seed_sets = [set(values) for values in candidates.values()]
        if not seed_sets or any(seeds != seed_sets[0] for seeds in seed_sets):
            raise ValueError(f"incomplete paired sweep for {dataset}/{method}")
        ranked = [(-sum(values.values()) / len(values), coefficient)
                  for coefficient, values in candidates.items()]
        result.setdefault(dataset, {})[method] = min(ranked)[1]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", required=True)
    parser.add_argument("--output", default="selected_hparams.json")
    args = parser.parse_args()
    # DictReader loads only the declared validation fields into selection;
    # test columns are never consumed.
    with open(args.sweep, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            raise ValueError("missing required validation columns")
        rows = [{key: row[key] for key in FIELDS} for row in reader]
    validate_complete_sweep(rows)
    selected = select(rows)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(selected, handle, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
