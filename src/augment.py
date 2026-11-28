"""Random augmentations for training tiles - numpy only, no extra dependency.

Why: with 120 images the model overfits from ~epoch 11, so we synthesise variety.
Flips and 90-degree rotations are safe here because satellite images have no
canonical orientation and farmland stays farmland under any rotation.
Applied to the image AND the mask with the SAME random choice, never to val/test.
Works for both the in-RAM and the memmap dataset: it asks the base dataset for
raw uint8 arrays, transforms them, then converts exactly as the base does.
"""

import numpy as np                                          # array maths
from torch.utils.data import Dataset                        # base class we wrap


def random_flip_rot90(image: np.ndarray, mask: np.ndarray, rng: np.random.Generator):
    """Apply one random combination of h-flip / v-flip / 90-degree rotation to both arrays."""
    if rng.random() < 0.5:                 # horizontal flip
        image = image[:, ::-1]
        mask = mask[:, ::-1]
    if rng.random() < 0.5:                 # vertical flip
        image = image[::-1]
        mask = mask[::-1]
    k = int(rng.integers(0, 4))            # 0..3 quarter turns
    if k:
        image = np.rot90(image, k)
        mask = np.rot90(mask, k)
    return np.ascontiguousarray(image), np.ascontiguousarray(mask)


class AugDataset(Dataset):
    """Wraps a tile dataset and augments every sample on the fly (training only)."""

    def __init__(self, base: Dataset, seed: int = 42):
        self.base = base                                     # DeepGlobeTiles or MemmapTiles
        self.rng = np.random.default_rng(seed)               # fixed seed -> reproducible

    def __len__(self) -> int:
        return len(self.base)                                # same number of tiles

    def __getitem__(self, i: int):
        image, mask = self.base.sample(i)                    # raw uint8, from RAM or disk
        image, mask = random_flip_rot90(image, mask, self.rng)
        return self.base.to_tensors(image, mask)             # identical conversion as base
