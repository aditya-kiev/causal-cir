"""Waterbirds dataset wrapper for the CIR evaluation.

Uses the WILDS Waterbirds dataset (Sagawa et al., 2020):
  - Task: classify bird vs. waterbird (target).
  - Spurious correlation: landbird co-occurs with land background (confounder).
  - Standard splits: train (mostly correlated), val (balanced), test (balanced).

We follow the exact preprocessing from Sagawa et al.:
  - Input size: 224x224
  - Normalization: ImageNet stats
  - Augmentation: RandomResizedCrop, RandomHorizontalFlip for training.

Group metrics (audit D3): accuracy alone hides failures on the minority
(label, background) combinations, so ``group_metrics(y_true, y_pred, group)``
reports per-group counts/accuracies plus the worst-group accuracy — the
headline number for Waterbirds. ``WaterbirdsWrapper.group_labels()`` exposes
the (y, g) arrays of a split straight from WILDS metadata (y = true label,
g = spurious background) without loading any images.

WILDS import (audit D4): ``wilds`` is imported lazily inside
``WaterbirdsWrapper.__init__`` (and only when no dataset is injected), so
``import data.waterbirds`` works on machines without the package and never
triggers a download. Real-dataset tests are gated behind RUN_DATA_TESTS=1.

Reference: https://wilds.stanford.edu/datasets/#waterbirds
"""

import numpy as np
from torch.utils.data import Dataset
from torchvision import transforms as T


def group_metrics(y_true, y_pred, group) -> dict:
    """Per-group (true label x spurious) and worst-group accuracy.

    This is the metric reported for Waterbirds / Group-DRO style benchmarks:
    mean accuracy alone can hide a model that fails on the minority
    (y, g) combinations, so the worst-group accuracy is returned alongside.

    Args:
        y_true: ground-truth labels, array-like shape (N,) — WILDS ``y``.
        y_pred: predicted labels, array-like shape (N,).
        group: spurious-attribute values, array-like shape (N,) — for WILDS
            Waterbirds this is the metadata 'background' column (land/water).

    Returns:
        {
          "overall":     mean accuracy over all N samples (float),
          "worst_group": lowest accuracy among the groups PRESENT (float),
          "groups":      {(y, g): {"n": int, "acc": float}, ...},
        }
        Keys ``(y, g)`` are plain ``int`` tuples; only observed groups appear.

    Raises:
        ValueError: on length mismatch or empty inputs.
    """
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    group = np.asarray(group).reshape(-1)
    if not (len(y_true) == len(y_pred) == len(group)):
        raise ValueError(
            "length mismatch: "
            f"y_true={len(y_true)}, y_pred={len(y_pred)}, group={len(group)}"
        )
    if len(y_true) == 0:
        raise ValueError("group_metrics requires at least one sample")

    correct = y_true == y_pred
    pairs = np.stack([y_true, group], axis=1)
    groups = {}
    # np.unique over rows -> deterministic, sorted group enumeration.
    for y, g in np.unique(pairs, axis=0):
        mask = (y_true == y) & (group == g)
        n = int(mask.sum())
        groups[(int(y), int(g))] = {"n": n, "acc": float(correct[mask].mean())}

    return {
        "overall": float(correct.mean()),
        "worst_group": min(entry["acc"] for entry in groups.values()),
        "groups": groups,
    }


def _spurious_column(dataset) -> int:
    """Index of the spurious attribute in the WILDS metadata array.

    WILDS 2.x Waterbirds advertises ``metadata_fields == ['background', 'y']``
    (column 0 = background = spurious attribute, column 1 = true label), so
    the spurious attribute must be read from column 0 — grouping by the wrong
    column would make every group degenerate. Falls back to column 0 for
    test fakes that do not advertise ``metadata_fields``.
    """
    fields = getattr(dataset, "metadata_fields", None)
    if fields is None:
        return 0
    for name in ("background", "place"):
        if name in fields:
            return list(fields).index(name)
    return 0


def _waterbird_transform_train(resolution: int):
    return T.Compose([
        T.RandomResizedCrop(resolution, scale=(0.7, 1.0)),
        T.RandomHorizontalFlip(p=0.5),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def _waterbird_transform_eval(resolution: int):
    return T.Compose([
        T.Resize(int(resolution * 256 / 224)),
        T.CenterCrop(resolution),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


class WaterbirdsWrapper(Dataset):
    """Wraps WILDS Waterbirds into a standard PyTorch Dataset.

    Args:
        root: Path to store WILDS data.
        split: 'train', 'val', or 'test'.
        augment: Whether to apply training augmentations.
        resolution: Input resolution in px (default 224; use 128 for lower compute).
        dataset: Optional pre-built WILDS dataset (used by tests to inject a
            WILDS-compatible fake without downloading the real data).
    """

    def __init__(
        self,
        root: str = "./data/waterbirds",
        split: str = "train",
        augment: bool = True,
        resolution: int = 224,
        dataset=None,
    ):
        if dataset is None:
            try:
                from wilds import get_dataset
            except ImportError as exc:
                raise ImportError("Waterbirds requires the optional WILDS package.") from exc
            # Downloading is an explicit data-preparation action, never an
            # import-time side effect and never exercised by unit tests.
            self._dataset = get_dataset(dataset="waterbirds", root_dir=root, download=False)
        else:
            self._dataset = dataset
        self._split = split
        self.resolution = resolution
        self._augment = augment
        # Which metadata column holds the spurious attribute (background).
        self._spurious_col = _spurious_column(self._dataset)

        split_map = {"train": "train", "val": "val", "test": "test"}
        self._split_name = split_map[split]
        if hasattr(self._dataset, "get_split_indices"):
            self._indices = self._dataset.get_split_indices(self._split_name)
        else:
            split_id = self._dataset.split_dict[self._split_name]
            self._indices = np.flatnonzero(np.asarray(self._dataset.split_array) == split_id).tolist()

        if augment:
            self.transform = _waterbird_transform_train(resolution)
        elif augment is False:
            self.transform = _waterbird_transform_eval(resolution)
        else:
            self.transform = None  # return raw PIL image

        # Caches, built lazily on first access:
        #  - augment=False (eval): fully decoded+resized+normalized tensor per
        #    index — fully deterministic, so it only ever needs computing once.
        #  - augment=True / None (train): decoded PIL image per index, BEFORE
        #    augmentation. RandomResizedCrop/RandomHorizontalFlip are still
        #    applied fresh on every access so augmentation randomness is kept.
        self._eval_cache = None   # list of tensors (augment=False)
        self._pil_cache = None    # list of PIL images (augment True/None)

    def __len__(self):
        return len(self._indices)

    def _build_eval_cache(self):
        n = len(self._indices)
        cache = [None] * n
        for i, real_idx in enumerate(self._indices):
            x, y, metadata = self._dataset[real_idx]
            cache[i] = (self.transform(x), y, metadata)
        return cache

    def _build_pil_cache(self):
        n = len(self._indices)
        cache = [None] * n
        for i, real_idx in enumerate(self._indices):
            x, y, metadata = self._dataset[real_idx]
            cache[i] = (x, y, metadata)
        return cache

    def __getitem__(self, idx):
        if self._augment is False:
            # Eval path (augment=False): cache the fully-transformed tensor.
            if self._eval_cache is None:
                self._eval_cache = self._build_eval_cache()
            x, y, metadata = self._eval_cache[idx]
        else:
            # Train path (augment True/None): cache decoded PIL, augment fresh.
            if self._pil_cache is None:
                self._pil_cache = self._build_pil_cache()
            x, y, metadata = self._pil_cache[idx]
            if self.transform:
                x = self.transform(x)

        spurious_label = metadata[self._spurious_col].item()  # background type
        return x, y, spurious_label

    def group_labels(self):
        """True label (y) and spurious background (g) for every sample.

        Read straight from WILDS metadata without loading any images, so it
        is cheap to call for building group metrics::

            y, g = ds.group_labels()
            metrics = group_metrics(y, preds, g)

        Returns:
            (y, g): two np.int64 arrays of length ``len(self)``.
        """
        idx = np.asarray(self._indices)
        y = np.asarray(self._dataset.y_array[idx]).reshape(-1)
        metadata = self._dataset.metadata_array
        g = np.asarray(metadata[idx, self._spurious_col]).reshape(-1)
        return y, g

    @property
    def n_classes(self):
        return self._dataset.n_classes

    @property
    def n_spurious(self):
        return 2  # land / water background
