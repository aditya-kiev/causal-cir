"""Select hyperparameters from validation-only sweep rows."""

import argparse
import csv
import json
import math
from collections import defaultdict

FIELDS = ("dataset", "method", "coefficient", "seed", "val_metric")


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
        selected = select([{key: row[key] for key in FIELDS} for row in reader])
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(selected, handle, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
