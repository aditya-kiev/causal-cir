"""Colored MNIST with configurable spurious correlation strength.

Protocol (from Bahng et al., 2020; modified for contrastive learning):
  1. Load MNIST (digits 0-9) as PIL images (grayscale).
  2. Convert to 3-channel RGB: repeat the grayscale channel.
  3. Tint each sample with ONE color drawn from a FIXED table of 10 RGB
     tints, ``TINT_COLORS`` (hue wheel; row i = tint for spurious label i):
       - With probability p_corr: the spurious label equals the digit label
         (the "correlated" / class-default tint).
       - With probability (1 - p_corr): the spurious label is drawn uniformly
         from {0..9} (it may still coincide with the digit, so the achieved
         match rate is p_corr + (1 - p_corr)/10).
  4. Return the tinted image as a (3, 32, 32) float32 tensor in [0, 1].
  5. The *contrastive pipeline* (external) adds: RandomResizedCrop(32),
     RandomHorizontalFlip, ColorJitter, and ImageNet normalization.

Roles: the LABEL is the digit (0-9); the SPURIOUS ATTRIBUTE is the tint color,
identified by its index in ``TINT_COLORS`` (0-9).

Determinism (audit D1): the spurious label for sample ``i`` is precomputed
ONCE at construction by ``assign_spurious_labels``, drawing in index order
from ``np.random.RandomState(effective_seed)``. The tint therefore depends
only on ``(seed, split, index)`` — never on the order ``__getitem__`` is
called, on DataLoader shuffling/worker count, or on process boundaries. (The
previous implementation drew from a live RNG inside ``__getitem__``, so any
re-ordering or multi-worker loading silently changed which image received
which color.) The tint TABLE itself is a module-level constant computed with
no RNG at all, so it is bit-identical across runs and processes.

Environments (audit D2): the train/eval structure is described explicitly by
``ENVIRONMENTS``:

    environment        split    p_corr            seed (base = seed)
    -----------------  -------  ----------------  --------------------
    train              train    p_corr            seed + 0
    test_correlated    test     p_corr            seed + 1
    test_uncorrelated  test     0        seed + 2

``environment_kwargs(...)`` returns the matching ``ColoredMNIST`` constructor
kwargs, reproducing the protocol that ``experiments/train.py`` uses
(train: seed; correlated test: seed + 1; uncorrelated test: seed + 2). On top
of the per-environment seed offsets, each split has a distinct
``SPLIT_SEED_OFFSETS`` entry, so reusing one seed across splits can never
reproduce the same per-index assignment.

This matches the spurious-correlation setup used in the CIR paper.
"""

from dataclasses import dataclass

import torch
import numpy as np
from torch.utils.data import Dataset
from torchvision.datasets import MNIST
from torchvision import transforms as T


def _build_tint_table() -> torch.Tensor:
    """Build the fixed 10x3 RGB tint table (digit d -> hue d/10).

    Pure hue-wheel mapping with no saturation/value variation and NO RNG:
    the same table is produced in every process, run, and machine. Row ``d``
    is the tint applied when the spurious label is ``d``. Every row has at
    least one channel equal to 1.0, so tinting never destroys the digit
    (the grayscale structure survives in the unzeroed channels).
    """
    tints = []
    for digit in range(10):
        hue = digit / 10.0
        # Simple hue-to-RGB mapping (no saturation/value variation)
        h = hue * 6.0
        i = int(h)
        f = h - i
        q = 1.0 - f
        t = 1.0 - (1.0 - f)
        if i % 6 == 0:
            r, g, b = 1.0, t, 0.0
        elif i % 6 == 1:
            r, g, b = q, 1.0, 0.0
        elif i % 6 == 2:
            r, g, b = 0.0, 1.0, t
        elif i % 6 == 3:
            r, g, b = 0.0, q, 1.0
        elif i % 6 == 4:
            r, g, b = t, 0.0, 1.0
        else:
            r, g, b = 1.0, 0.0, q
        tints.append([r, g, b])
    return torch.tensor(tints, dtype=torch.float32)  # (10, 3)


# Fixed, documented set of tint colors: one per spurious label (0-9).
# Shared read-only across instances; do not mutate.
TINT_COLORS: torch.Tensor = _build_tint_table()

# Number of digits / spurious tint labels.
NUM_CLASSES = 10

# Effective RNG seed = seed + SPLIT_SEED_OFFSETS[split]. "train" keeps offset 0
# so the historical train-split assignments (pinned in tests/test_colored_mnist.py)
# are unchanged; the non-zero "test" offset guarantees train/test assignments
# differ even if a caller reuses the same base seed for both splits (D2:
# distinct, documented seeds per split).
SPLIT_SEED_OFFSETS = {"train": 0, "test": 1000}


def assign_spurious_labels(labels, p_corr: float, seed: int) -> np.ndarray:
    """Deterministically assign one spurious tint index per sample.

    Draws are vectorized from a seeded RNG at construction, so the result
    depends only on ``(seed, labels, p_corr)`` — never on how the dataset is
    later iterated, shuffled, or parallelized.

    For each label ``y``:
      * with probability ``p_corr``: spurious = y (correlated), else
      * spurious ~ Uniform{0, ..., NUM_CLASSES-1} (independent of y).

    Args:
        labels: ground-truth digit labels, iterable of ints, length N.
        p_corr: correlation strength in [0, 1].
        seed: RNG seed for the assignment.

    Returns:
        np.ndarray of shape (N,), dtype int64; entry i is the spurious tint
        index (== TINT_COLORS row) for sample i.
    """
    if not 0.0 <= p_corr <= 1.0:
        raise ValueError(f"p_corr must be in [0, 1], got {p_corr}")
    rng = np.random.RandomState(int(seed))
    labels = np.asarray(labels, dtype=np.int64)
    correlated = rng.random_sample(len(labels)) < p_corr
    random_tints = rng.randint(NUM_CLASSES, size=len(labels))
    return np.where(correlated, labels, random_tints).astype(np.int64)



@dataclass(frozen=True)
class Environment:
    """One data environment: split + correlation mode + seed offset.

    Makes the train/eval structure explicit (audit D2):
      * ``train``:             split 'train', correlated (p_corr)
      * ``test_correlated``:   split 'test',  correlated (p_corr) — the same
        correlation strength as train, on held-out digits
      * ``test_uncorrelated``: split 'test',  anti-correlated (1 - p_corr)

    ``seed_offset`` is added to the caller's base seed so every environment
    uses a distinct, documented seed (0 / 1 / 2 — the exact offsets
    experiments/train.py passes as seed, seed+1, seed+2).
    """

    name: str
    split: str
    corr: str  # "correlated" | "uncorrelated"
    seed_offset: int

    def p_corr(self, base_p_corr: float) -> float:
        """Effective p_corr for this environment given the base strength."""
        if self.corr == "correlated":
            return float(base_p_corr)
        if self.corr == "uncorrelated":
            return 0.0
        raise ValueError(f"unknown correlation mode {self.corr!r}")


ENVIRONMENTS = {
    "train": Environment("train", "train", "correlated", 0),
    "test_correlated": Environment("test_correlated", "test", "correlated", 1),
    "test_uncorrelated": Environment(
        "test_uncorrelated", "test", "uncorrelated", 2
    ),
}


def environment_kwargs(
    env_name: str,
    *,
    seed: int,
    p_corr: float = 0.9,
    root: str = "./data",
    download: bool = True,
) -> dict:
    """Constructor kwargs for ``ColoredMNIST`` in the named environment.

    Mirrors the protocol in experiments/train.py's build_dataloaders::

        environment_kwargs("train", seed=s, p_corr=p)
            -> ColoredMNIST(split="train", p_corr=p,     seed=s)
        environment_kwargs("test_correlated", seed=s, p_corr=p)
            -> ColoredMNIST(split="test",  p_corr=p,     seed=s + 1)
        environment_kwargs("test_uncorrelated", seed=s, p_corr=p)
            -> ColoredMNIST(split="test",  p_corr=0, seed=s + 2)

    Args:
        env_name: key of ``ENVIRONMENTS``.
        seed: base seed; the environment's seed_offset is added to it.
        p_corr: base correlation strength (the uncorrelated env flips it).
        root, download: forwarded to the ColoredMNIST constructor.

    Raises:
        KeyError: if env_name is not a known environment.
    """
    env = ENVIRONMENTS[env_name]
    return {
        "root": root,
        "split": env.split,
        "p_corr": env.p_corr(p_corr),
        "seed": seed + env.seed_offset,
        "download": download,
    }


class ColoredMNIST(Dataset):
    """Colored MNIST with controllable spurious correlation.

    Returns (img_tensor, label, spurious_label) where:
      - img_tensor: (3, 32, 32) float32 tensor in [0,1], tinted
      - label: digit class (0-9) — the true label
      - spurious_label: tint index (0-9) — the spurious attribute, i.e. which
        of the fixed TINT_COLORS rows was applied

    Args:
        root: Path to store MNIST data.
        split: 'train' (60000) or 'test' (10000).
        p_corr: Probability that a sample gets its class-default tint.
        seed: RNG seed for reproducibility. Combined with the split's
            SPLIT_SEED_OFFSETS entry to form the effective assignment seed;
            use distinct base seeds per environment (see ENVIRONMENTS).
        download: Whether to download MNIST if not found.
    """

    NUM_CLASSES = NUM_CLASSES  # module-level constant, re-exported

    def __init__(
        self,
        root: str = "./data",
        split: str = "train",
        p_corr: float = 0.9,
        seed: int = 42,
        download: bool = True,
        mode: str = "default",
    ):
        if split not in SPLIT_SEED_OFFSETS:
            raise ValueError(
                f"split must be one of {sorted(SPLIT_SEED_OFFSETS)}, got {split!r}"
            )
        if mode not in ("default", "anti"):
            raise ValueError("mode must be 'default' or 'anti'")
        if mode == "anti" and p_corr != 0.0:
            raise ValueError("anti mode requires p_corr=0.0")
        self.p_corr = p_corr
        self.split = split
        self.seed = int(seed)
        # Effective assignment seed: per-split offset keeps train/test
        # assignments distinct even when a caller reuses one base seed.
        self.effective_seed = self.seed + SPLIT_SEED_OFFSETS[split]
        train_flag = split == "train"
        self._mnist = MNIST(root=root, train=train_flag, download=download)
        self._base_transform = T.Compose([
            T.Resize(32),
            T.ToTensor(),  # converts PIL [0,255] -> tensor [0,1]
        ])
        # Fixed RGB tint table (see TINT_COLORS); shared read-only.
        self._tints = TINT_COLORS
        # Precomputed spurious tint index per sample — the whole point of D1:
        # no RNG runs at __getitem__ time, so the assignment for a given
        # (seed, split, index) is identical no matter how/when it is read.
        if mode == "anti":
            labels = np.asarray(self._mnist.targets, dtype=np.int64)
            # Each of the nine non-label tints is equally likely.
            draw = np.random.RandomState(self.effective_seed).randint(1, NUM_CLASSES, len(labels))
            self._spurious = (labels + draw) % NUM_CLASSES
        else:
            self._spurious = assign_spurious_labels(
                self._mnist.targets, p_corr, self.effective_seed
            )
        # Cache of decoded+resized (but NOT tinted) grayscale tensors, built
        # lazily on first access. None of the decode/resize/ToTensor work is
        # random or epoch-dependent, so it only ever needs to happen once.
        # Shape (N, 1, 32, 32) float32 in [0, 1]; ~60k images for train split.
        self._gray_cache = None

    @property
    def spurious_labels(self) -> np.ndarray:
        """Precomputed spurious tint index for every sample (treat as read-only)."""
        return self._spurious

    def _tint_image(self, img_tensor, tint_rgb):
        """Tint a (3, 32, 32) tensor by multiplying channels by [r, g, b]."""
        return img_tensor * tint_rgb.view(3, 1, 1)

    def _build_gray_cache(self):
        """Decode + resize all MNIST images once into a single in-memory tensor.

        Returns:
            torch.Tensor of shape (N, 1, 32, 32), float32 in [0, 1].
        """
        n = len(self._mnist)
        cache = torch.empty((n, 1, 32, 32), dtype=torch.float32)
        for idx in range(n):
            img_pil, _ = self._mnist[idx]
            cache[idx] = self._base_transform(img_pil)
        return cache

    def __len__(self):
        return len(self._mnist)

    def __getitem__(self, idx):
        label = int(self._mnist.targets[idx])
        if hasattr(self._mnist, "data"):
            raw = self._mnist.data[idx].unsqueeze(0).float() / 255
            img_tensor = torch.nn.functional.interpolate(
                raw.unsqueeze(0), size=(32, 32), mode="bilinear",
                align_corners=False, antialias=True).squeeze(0)
        else:
            img_tensor = self._base_transform(self._mnist[idx][0])
        # Repeat to 3 channels
        img_rgb = img_tensor.repeat(3, 1, 1)  # (3, 32, 32)

        # Tint assignment was precomputed at construction: reading it here is
        # order-independent, so shuffled iteration and DataLoader workers
        # cannot change which tint a sample receives.
        spurious_label = int(self._spurious[idx])

        tint_color = self._tints[spurious_label]
        tinted = self._tint_image(img_rgb, tint_color)

        return tinted, label, spurious_label
