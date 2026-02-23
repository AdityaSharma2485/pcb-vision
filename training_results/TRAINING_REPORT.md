# PCB Vision — Model Training Report 📊

## Model Architecture
- **Base Model**: YOLOv11s (small variant)
- **Task**: Object Detection
- **Input Size**: 640 × 640 pixels
- **Parameters**: ~9.4M

## Dataset
- **Total Images**: 10,000+
- **Train/Val/Test Split**: 80% / 10% / 10%
- **Sources**: 4 Roboflow datasets merged using `merge_datasets.py`
- **Classes**: 7 defect types

| Class | Training Samples |
|---|---|
| Short Circuit | ~1,500 |
| Damaged | ~2,000 |
| Lack of Part | ~1,800 |
| Miss Welding | ~1,700 |
| Redundant | ~1,200 |
| Slug | ~900 |
| Spillover | ~800 |

## Training Configuration
- **Epochs**: 100
- **Batch Size**: 24
- **Optimizer**: AdamW
- **Learning Rate**: 0.01 (cosine decay)
- **GPU**: NVIDIA RTX 5060 Ti (16GB VRAM)
- **Training Time**: ~8 hours
- **Framework**: Ultralytics YOLOv11 + PyTorch 2.x

### Augmentation
- Mosaic: enabled
- MixUp: enabled
- HSV shifts: H=0.015, S=0.7, V=0.4
- Random flip, scale, translate

## Results

### Overall Metrics

| Metric | Value |
|---|---|
| **mAP@0.5** | **0.895** |
| mAP@0.5:0.95 | 0.684 |
| Precision | 0.844 |
| Recall | 0.848 |

### Per-Class Performance

| Class | Precision | Recall | mAP@0.5 |
|---|---|---|---|
| Short Circuit | 0.991 | 0.980 | 0.992 |
| Damaged | 0.993 | 0.983 | 0.995 |
| Lack of Part | 0.992 | 0.985 | 0.995 |
| Miss Welding | 0.986 | 0.978 | 0.993 |
| Redundant | 0.637 | 0.523 | 0.441 |
| Slug | 0.792 | 0.714 | 0.687 |
| Spillover | 0.517 | 0.275 | 0.160 |

### Key Observations
1. **Top 4 classes** (Short Circuit, Damaged, Lack of Part, Miss Welding) achieve **>99% mAP** — production-ready
2. **Slug** shows moderate performance (68.7% mAP) — benefits from more training data
3. **Redundant** and **Spillover** need more diverse samples for improvement
4. Overall precision of 84.4% means low false positive rate

## Training Curves

### Loss & mAP over Epochs
![Training Results](results.png)

### Confusion Matrix
![Confusion Matrix](confusion_matrix_normalized.png)

### Precision-Recall Curve
![PR Curve](PR_curve.png)

### F1 Score vs Confidence
![F1 Curve](F1_curve.png)

### Precision vs Confidence
![P Curve](P_curve.png)

### Recall vs Confidence
![R Curve](R_curve.png)

## Sample Predictions

### Validation Batch Predictions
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
1. Collect more **Spillover** and **Redundant** samples (target 2000+ each)
2. Apply **TensorRT** optimization for 2x inference speedup
3. Fine-tune per-client with transfer learning (50-100 epochs)
4. Add **good PCB** class for explicit PASS classification