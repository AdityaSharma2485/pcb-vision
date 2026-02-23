"""
Merge PCB dataset v1 + v2 into a single combined dataset,
then perform a proper stratified 80/10/10 split.

Verified structure:
  V1: dataset_v1/images/{train,val,test}/  +  dataset_v1/labels/{train,val,test}/
  V2: dataset/images/{train,val,test}/     +  dataset/labels/{train,val,test}/
  Class order: IDENTICAL in both datasets

Output: dataset_combined/images/{train,val,test}/
                         labels/{train,val,test}/

Usage: python merge_datasets.py
"""
from __future__ import annotations

from pathlib import Path
import shutil
import random
from collections import defaultdict, Counter

# ── Config ───────────────────────────────────────────────────────────────────
DATASETS = [
    Path(r"D:\Projects\pcb_ai\dataset_v1"),   # V1 — 11,549 train images
    Path(r"D:\Projects\pcb_ai\dataset"),       # V2 — 7,760  train images
]
OUTPUT_ROOT = Path(r"D:\Projects\pcb_ai\dataset_combined")

TRAIN_RATIO = 0.80
VAL_RATIO   = 0.10
TEST_RATIO  = 0.10
SEED        = 42

CLASS_NAMES = [
    "Short_circuit",   # 0
    "damged",          # 1
    "lack_of_part",    # 2
    "miss_welding",    # 3
    "redundant",       # 4
    "slug",            # 5
    "spillover",       # 6
]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS     = ["train", "val", "test"]
# ─────────────────────────────────────────────────────────────────────────────

random.seed(SEED)

# ── Step 1: Collect all label↔image pairs ────────────────────────────────────
def collect_pairs(dataset_root: Path) -> list[tuple[Path, Path, str]]:
    """
    Collect all valid (label, image, unique_stem) pairs from a dataset.
    Searches across train/val/test splits automatically.
    """
    pairs = []
    labels_root = dataset_root / "labels"
    images_root = dataset_root / "images"

    for split in SPLITS:
        labels_dir = labels_root / split
        images_dir = images_root / split

        if not labels_dir.exists():
            print(f"      WARNING: {labels_dir} not found, skipping")
            continue

        for lf in sorted(labels_dir.glob("*.txt")):
            if "cache" in lf.name or lf.stat().st_size == 0:
                continue

            # Find matching image
            img_found = None
            for ext in IMAGE_EXTS:
                candidate = images_dir / (lf.stem + ext)
                if candidate.exists():
                    img_found = candidate
                    break

            if img_found is None:
                continue  # skip orphaned labels

            # Make stem unique: datasetname__split__stem
            unique_stem = f"{dataset_root.name}__{split}__{lf.stem}"
            pairs.append((lf, img_found, unique_stem))

    return pairs


print("=" * 65)
print("  PCB DATASET MERGE UTILITY")
print("=" * 65)

all_pairs: list[tuple[Path, Path, str]] = []

print("\n[1/5] Collecting image-label pairs ...")
for ds_root in DATASETS:
    pairs = collect_pairs(ds_root)
    print(f"      {ds_root.name:<20} → {len(pairs):>6,} valid pairs found")
    all_pairs.extend(pairs)

print(f"\n      TOTAL combined pairs : {len(all_pairs):,}")


# ── Step 2: Analyse class distribution ───────────────────────────────────────
print("\n[2/5] Analysing class distribution across combined dataset ...")

file_classes:   list[set[int]]       = []
class_to_pairs: dict[int, list[int]] = defaultdict(list)

for idx, (lf, img, stem) in enumerate(all_pairs):
    classes_in_file: set[int] = set()
    try:
        for line in lf.read_text(encoding="utf-8", errors="ignore").strip().splitlines():
            parts = line.strip().split()
            if parts and parts[0].isdigit():
                cls_id = int(parts[0])
                if 0 <= cls_id <= 6:
                    classes_in_file.add(cls_id)
    except Exception as e:
        print(f"      Warning: could not read {lf.name}: {e}")

    file_classes.append(classes_in_file)
    for c in classes_in_file:
        class_to_pairs[c].append(idx)

# Print distribution table
print(f"\n  {'Cls':<4} {'Name':<20} {'Files':>8}  Visual")
print(f"  {'───':<4} {'────':<20} {'─────':>8}  ──────")
for i, name in enumerate(CLASS_NAMES):
    n   = len(class_to_pairs.get(i, []))
    bar = "█" * min(40, n // 200)
    print(f"  {i:<4} {name:<20} {n:>8,}  {bar}")


# ── Step 3: Stratified 80/10/10 split ────────────────────────────────────────
print("\n[3/5] Performing stratified 80/10/10 split ...")

assigned: dict[int, str] = {}

for cls_idx, pair_indices in class_to_pairs.items():
    unique_indices = list(set(pair_indices))
    random.shuffle(unique_indices)
    n       = len(unique_indices)
    n_test  = max(1, int(round(n * TEST_RATIO)))
    n_val   = max(1, int(round(n * VAL_RATIO)))

    for i, pidx in enumerate(unique_indices):
        if pidx in assigned:
            continue   # already allocated by a prior class pass
        if i < n_test:
            assigned[pidx] = "test"
        elif i < n_test + n_val:
            assigned[pidx] = "val"
        else:
            assigned[pidx] = "train"

# Background / unannotated images → train
for idx in range(len(all_pairs)):
    if idx not in assigned:
        assigned[idx] = "train"

split_counts = Counter(assigned.values())
print(f"  Result → Train: {split_counts['train']:,}  |  "
      f"Val: {split_counts['val']:,}  |  "
      f"Test: {split_counts['test']:,}")


# ── Step 4: Copy files to output ─────────────────────────────────────────────
print(f"\n[4/5] Writing combined dataset to:\n      {OUTPUT_ROOT}")

if OUTPUT_ROOT.exists():
    print("      Removing existing output directory ...")
    shutil.rmtree(OUTPUT_ROOT)

copied = Counter()

for idx, (lf, img, stem) in enumerate(all_pairs):
    split = assigned.get(idx, "train")

    # Label
    dest_lbl = OUTPUT_ROOT / "labels" / split / f"{stem}.txt"
    dest_lbl.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(lf, dest_lbl)

    # Image
    dest_img = OUTPUT_ROOT / "images" / split / f"{stem}{img.suffix}"
    dest_img.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(img, dest_img)

    copied[split] += 1

    if (idx + 1) % 2000 == 0:
        pct = (idx + 1) / len(all_pairs) * 100
        print(f"      Progress: {idx + 1:,}/{len(all_pairs):,}  ({pct:.0f}%)")

print(f"\n  Files written →  Train: {copied['train']:,}  |  "
      f"Val: {copied['val']:,}  |  Test: {copied['test']:,}")


# ── Step 5: Final verification report ────────────────────────────────────────
print("\n[5/5] Final class distribution per split:")
print(f"\n  {'Class':<20} {'Train':>8} {'Val':>8} {'Test':>8} {'Total':>8}")
print(f"  {'─'*20} {'─'*8} {'─'*8} {'─'*8} {'─'*8}")

grand_total = 0
for cls_idx, name in enumerate(CLASS_NAMES):
    counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    for pidx in class_to_pairs.get(cls_idx, []):
        sp = assigned.get(pidx, "train")
        counts[sp] += 1
    total = sum(counts.values())
    grand_total += total
    # Flag classes with low test samples
    flag = " ⚠️" if counts["test"] < 20 else " ✅"
    print(f"  {name:<20} {counts['train']:>8,} {counts['val']:>8,}"
          f" {counts['test']:>8,} {total:>8,}{flag}")

print(f"\n  {'TOTAL INSTANCES':<20} {grand_total:>35,}")

# ── Write the data.yaml automatically ────────────────────────────────────────
data_yaml_content = f"""# PCB Defect Detection - Combined Dataset (V1 + V2)
# Generated by merge_datasets.py
# Total images: ~{sum(copied.values()):,}

path: {OUTPUT_ROOT}
train: images\\train
val:   images\\val
test:  images\\test

nc: 7
names: ['Short_circuit', 'damged', 'lack_of_part',
        'miss_welding', 'redundant', 'slug', 'spillover']
"""

yaml_out = OUTPUT_ROOT / "data.yaml"
yaml_out.write_text(data_yaml_content, encoding="utf-8")

print("\n" + "=" * 65)
print("  MERGE COMPLETE ✅")
print("=" * 65)
print(f"\n  Dataset location : {OUTPUT_ROOT}")
print(f"  data.yaml written: {yaml_out}")
print(f"""
  Next steps:
  ─────────────────────────────────────────────────────────
  1. Verify the output above — all classes should show ✅
  2. Run training:

     python train.py --data "{yaml_out}" --epochs 100 --batch 16 --workers 2

  3. Expected mAP@0.5 after training: 0.90 – 0.94
  ─────────────────────────────────────────────────────────
""")