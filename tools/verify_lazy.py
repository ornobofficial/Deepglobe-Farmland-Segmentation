"""Verify the memmap cache against the old in-RAM path, and measure peak RAM / disk.

Run on Colab or Kaggle (needs torch + numpy + Pillow + the dataset):

    python tools/verify_lazy.py          # equivalence checks only (~30 s)
    python tools/verify_lazy.py --all    # also build the full 'all' cache and measure RAM

Checks
  1. 3 tiles from MemmapTiles are byte-identical to the same tiles from DeepGlobeTiles.
  2. AugDataset reproduces the OLD augmentation output for a fixed seed (in-RAM path).
  3. Peak RSS while streaming the cache, and the cache's size on disk.
"""

import resource
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # so src/*.py import
import dataset as ds                                                   # noqa: E402
from augment import AugDataset, random_flip_rot90                      # noqa: E402


def peak_rss_gb() -> float:
    """Peak resident set size of this process in GB (Linux returns KiB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def old_augment(tile_image, tile_mask, rng):
    """The pre-refactor behaviour: transform the raw tile, then convert it the old way."""
    image, mask = random_flip_rot90(tile_image, tile_mask, rng)
    img = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
    msk = torch.from_numpy(mask).long()
    return img, msk


def main() -> None:
    full = "--all" in sys.argv
    print("DATA_ROOT:", ds.INPUT_ROOT, "| OUT_DIR:", ds.OUT_DIR)

    pairs = ds.find_pairs(ds.INPUT_ROOT)
    agri = ds.agriculture_rgb(ds.load_class_dict(ds.INPUT_ROOT))
    splits = ds.split_pairs(pairs, 42)          # same seed as every training run

    # ---- 1. tile-for-tile equivalence on 3 images -------------------------
    small = splits["train"][:3]
    ram = ds.DeepGlobeTiles(ds.build_tiles(small, agri))
    img_p, msk_p = ds.build_cache(small, agri, "verify3")
    lazy = ds.MemmapTiles(img_p, msk_p)

    ok = len(ram) == len(lazy)
    for i in range(min(3, len(ram))):
        a_img, a_msk = ram.sample(i)
        b_img, b_msk = lazy.sample(i)
        same = (a_img.shape == b_img.shape and a_msk.shape == b_msk.shape
                and np.array_equal(a_img, b_img) and np.array_equal(a_msk, b_msk))
        print(f"  tile {i}: image {a_img.shape} == {b_img.shape}, mask "
              f"{a_msk.shape} == {b_msk.shape} -> {'PASS' if same else 'FAIL'}")
        ok = ok and same
    print("EQUIVALENCE:", "PASS" if ok else "FAIL")

    # ---- 2. augmentation still reproduces the old output ------------------
    aug_ok = True
    for seed in (0, 42):
        old_rng = np.random.default_rng(seed)
        new_ds = AugDataset(ram, seed=seed)          # new wrapper over the same in-RAM dataset
        for i in range(5):
            old_img, old_msk = old_augment(*ram.sample(i), old_rng)
            new_img, new_msk = new_ds[i]
            same = (old_img.shape == new_img.shape and torch.equal(old_img, new_img)
                    and torch.equal(old_msk, new_msk))
            aug_ok = aug_ok and same
        print(f"  AugDataset seed {seed}: 5 tiles {'PASS' if aug_ok else 'FAIL'}")
    print("AUGMENTATION:", "PASS" if aug_ok else "FAIL")

    # ---- 3. full 'all' cache: disk + peak RAM while streaming ------------
    if full:
        print("\nbuilding the full train cache (this decodes 562 images once)...")
        big_img, big_msk = ds.build_cache(splits["train"], agri, "train", None)
        size_gb = (big_img.stat().st_size + big_msk.stat().st_size) / 1e9
        print(f"cache disk use: {size_gb:.2f} GB")

        big = ds.MemmapTiles(big_img, big_msk)
        print(f"tiles: {len(big)} | RSS before streaming: {peak_rss_gb():.2f} GB")
        total = 0
        for i in range(len(big)):                    # touch every tile, like one epoch
            img, msk = big[i]
            total += int(msk.sum())
        print(f"peak RSS while streaming all tiles: {peak_rss_gb():.2f} GB "
              f"(mmap pages count as resident but are reclaimable)")
        print(f"farmland pixels seen: {total:,}")

    print("\nsanity: torch", torch.__version__, "| numpy", np.__version__)


if __name__ == "__main__":
    main()
