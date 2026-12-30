# PCB Vision — Model Training Report

## Model Architecture
- **Base Model**: YOLOv11s (`yolo11s.pt`, small variant)
- **Task**: Object Detection
- **Input Size**: 640 × 640 pixels
- **Parameters**: ~9.4M

## Dataset
- **Total Image-Label Pairs**: 20,241 (`16,193` train / `2,024` val / `2,024` test — 80% / 10% / 10% stratified split)
- **Sources**: 2 local Roboflow exports (`dataset_v1`, from `nbmachinevision/pcb-defect-vagef` v1, and `dataset`) merged with [`../merge_datasets.py`](../merge_datasets.py)
- **Classes**: 7 defect types (`58,398` training instances in `labels.jpg`; `7,268` test instances in `confusion_matrix.png`)

| Class | Train Instances (`labels.jpg`) | Test Instances (`confusion_matrix.png`) |
|---|---|---|
| Short Circuit (`Short_circuit`) | 15,151 | 1,874 |
| Damaged (`damged`) | 12,906 | 1,623 |
| Lack of Part (`lack_of_part`) | 22,482 | 2,811 |
| Miss Welding (`miss_welding`) | 5,764 | 680 |
| Redundant (`redundant`) | 111 | 13 |
| Slug (`slug`) | 421 | 58 |
| Spillover (`spillover`) | 1,563 | 209 |
| **Total** | **58,398** | **7,268** |

> **Data Audit Note (Source-Image Leakage):** Both merged exports originate from the same **1,375 unique source PCB images** (with 4,560 exact overlapping augmented files). Because `merge_datasets.py` prefixed stems with `datasetname__split__` and split at the file level rather than grouping by source image ID, `882/890` val base images (99.1%) and `857/864` test base images (99.2%) also appear in train (`732` exact augmented files in train ∩ val, `677` in train ∩ test). Treat the reported metrics below as optimistic for truly unseen boards until re-evaluated on a deduplicated, source-grouped split.

## Training Configuration
Verified directly from [`args.yaml`](args.yaml) and [`results.csv`](results.csv):
- **Epochs**: 100 (`patience=20`, ran full 100 epochs)
- **Batch Size**: 24
- **Optimizer**: AdamW (`momentum=0.937`, `weight_decay=0.0005`)
- **Learning Rate**: `lr0=0.001`, cosine decay (`cos_lr=true`, `lrf=0.01` → `1e-5`), `warmup_epochs=5`
- **GPU**: NVIDIA RTX 5060 Ti (16GB VRAM)
- **Training Time**: ~11.4 hours (`41,046.8s` in `results.csv`)
- **Seed / AMP**: `seed=42`, `amp=true`, `workers=2`
- **Framework**: Ultralytics YOLOv11 + PyTorch

### Augmentation
- Mosaic: `1.0` (`close_mosaic=10` — disabled for the final 10 epochs)
- MixUp: `0.15`
- Copy-Paste: `0.1` (`copy_paste_mode=flip`)
- HSV shifts: `H=0.015`, `S=0.7`, `V=0.4`
- Geometric: `degrees=10.0`, `translate=0.1`, `scale=0.5`, `flipud=0.5`, `fliplr=0.5`
- Other: `auto_augment=randaugment`, `erasing=0.4`

## Results

### Overall Metrics
Metrics below are taken directly from the plotted test-split curves and `results.csv`:

| Metric | Value | Source |
|---|---|---|
| **Test mAP@0.5** | **0.895** | [`BoxPR_curve.png`](BoxPR_curve.png) |
| **Test Peak F1** | **0.85 @ conf 0.382** | [`BoxF1_curve.png`](BoxF1_curve.png) |
| Val mAP@0.5 (PR curve) | 0.911 | Validation run |
| Best Val mAP@0.5:0.95 (training) | 0.691 (epoch 90; epoch 100: 0.690) | [`results.csv`](results.csv) |
| Peak Val mAP@0.5 (training) | 0.895 (epoch 36; epoch 100: 0.887) | [`results.csv`](results.csv) |

### Per-Class Test Performance
Values from [`BoxPR_curve.png`](BoxPR_curve.png) and [`confusion_matrix.png`](confusion_matrix.png):

| Class | Test TP / Total | Missed (FN) | Background FP | Test mAP@0.5 |
|---|---|---|---|---|
| Short Circuit (`Short_circuit`) | 1,867 / 1,874 (99.6%) | 7 | 48 | 0.992 |
| Damaged (`damged`) | 1,615 / 1,623 (99.5%) | 7 (+1 as `Short_circuit`) | 36 | 0.995 |
| Lack of Part (`lack_of_part`) | 2,804 / 2,811 (99.8%) | 7 | 38 | 0.995 |
| Miss Welding (`miss_welding`) | 672 / 680 (98.8%) | 8 | 10 | 0.993 |
| Redundant (`redundant`) | 7 / 13 (53.8%) | 0 (+6 as `slug`) | 11 | 0.671 |
| Slug (`slug`) | 43 / 58 (74.1%) | 8 (+7 as `redundant`) | 44 | 0.793 |
| Spillover (`spillover`) | 182 / 209 (87.1%) | 27 | 91 | 0.829 |
| **Mean / Total** | **7,190 / 7,268** | **64 (+14 misclassified)** | **278** | **0.895** |

### Key Observations & Learnings
1. **Top 4 classes dominate cleanly:** `Short_circuit`, `damged`, `lack_of_part`, and `miss_welding` all exceed **0.99 mAP@0.5** with only a single cross-class error (`damged` → `Short_circuit`) across 6,988 test instances.
2. **Severe class imbalance & label ambiguity hurt the tail classes:** Training counts span a **~202:1 ratio** (`22,482` `lack_of_part` vs `111` `redundant`). With only **13** test instances, `redundant` is noisy: **6/13 (46%)** were misclassified as `slug`, and **7/58 (12%)** of `slug` instances were predicted as `redundant`.
3. **Spillover drives background false positives:** `spillover` accounts for **91 / 278 (32.7%)** of all background false positives on the test set and **27 / 209 (12.9%)** missed detections.
4. **Source-image leakage inflates headline metrics:** Because the two merged exports share the same 1,375 base images, file-level splitting caused ~99% base-image overlap between train and val/test. Deduplicating and group-splitting by source image stem before augmentation is the highest-priority fix.
5. **Mixed annotations & imaging domains:** Merging public exports introduced segmentation polygons inside detection label files (requiring polygon-to-bbox conversion) and mixed macro phone photos, zoomed solder joints, grayscale SEM micrographs, and red-circle markups baked into images.
6. **Per-class threshold calibration matters:** `BoxF1_curve.png` shows `redundant` F1 drops to **0 above ~0.55 confidence**, while overall F1 peaks at **0.85 at conf 0.382**. `app/config.py` has been updated from the initial `redundant: 0.65` / `DEFAULT_CONF: 0.50` settings so minority classes are not silently suppressed.
7. **Close-mosaic fine-tuning helped stabilize loss:** Disabling mosaic for the final 10 epochs (`close_mosaic=10`, epochs 91–100) produced a sharp drop in training losses while validation losses kept converging smoothly through epoch 100.

## Training Curves

### Loss & mAP over Epochs
![Training Results](results.png)

### Confusion Matrix
![Confusion Matrix](confusion_matrix_normalized.png)

### Precision-Recall Curve
![PR Curve](BoxPR_curve.png)

### F1 Score vs Confidence
![F1 Curve](BoxF1_curve.png)

### Precision vs Confidence
![P Curve](BoxP_curve.png)

### Recall vs Confidence
![R Curve](BoxR_curve.png)

## Sample Predictions

### Validation / Test Batch Predictions
![Val Predictions 1](val_batch0_pred.jpg)
![Val Predictions 2](val_batch1_pred.jpg)

### Training Batch (with augmentation)
![Train Batch](train_batch0.jpg)

### Dataset Distribution
![Labels](labels.jpg)

## Inference Performance

| Device | FPS | Latency |
|---|---|---|
| RTX 5060 Ti (FP32) | 25-40 | ~30ms |
| RTX 5060 Ti (FP16) | 40-60 | ~20ms |

## Future Improvements
1. **Deduplicate & group-split by source image ID** before augmentation, and evaluate on an unaugmented, board-level holdout set.
2. **Collect more diverse `redundant`, `slug`, and `spillover` samples** and tighten labeling guidelines between `redundant` and `slug`.
3. **Harmonize imaging domain** (consistent camera/lighting, remove baked-in markups) and add an explicit **good PCB** class for PASS verification.
4. **Integrate ONNX Runtime / TensorRT** directly into `app/camera_thread.py` (currently loads `.pt` via Ultralytics/PyTorch; `train.py` already handles ONNX export).
5. **Fix class-name typo** (`damged` → `damaged`) on the next retraining cycle.
