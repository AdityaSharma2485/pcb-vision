# PCB Vision v1.0 🏭

AI-powered PCB defect detection system for industrial quality inspection using YOLOv11.
<img width="1918" height="1078" alt="image" src="https://github.com/user-attachments/assets/d28b5f32-8805-4fb2-963a-779af53c89f7" />


## Features

- 🔍 **Real-time detection** of 7 PCB defect types
- 📱 **Phone camera support** — use your phone as a wireless inspection camera
- 🖥️ **Industry-grade PyQt5 UI** — live stats, defect log, and CSV export
- 🚨 **LINE STOP alerts** — automatic production halt when defect rate spikes
- 📂 **Multiple sources** — Webcam, IP Camera, Image Folder, Video File
- 📊 **CSV reports** — export inspection data for quality audits

## Defect Classes

Metrics below are from the final test-split precision-recall curve ([`training_results/BoxPR_curve.png`](training_results/BoxPR_curve.png)) and confusion matrix ([`training_results/confusion_matrix.png`](training_results/confusion_matrix.png)):

| Class | Train Instances | Test Instances | Test mAP@0.5 |
|---|---|---|---|
| Short Circuit (`Short_circuit`) | 15,151 | 1,874 | 0.992 |
| Damaged (`damged`) | 12,906 | 1,623 | 0.995 |
| Lack of Part (`lack_of_part`) | 22,482 | 2,811 | 0.995 |
| Miss Welding (`miss_welding`) | 5,764 | 680 | 0.993 |
| Redundant (`redundant`) | 111 | 13 | 0.671 |
| Slug (`slug`) | 421 | 58 | 0.793 |
| Spillover (`spillover`) | 1,563 | 209 | 0.829 |
| **Overall** | **58,398** | **7,268** | **0.895** |

> **Dataset & evaluation note:** Post-hoc auditing showed the two merged Roboflow exports share the same 1,375 unique source PCB images (with 4,560 exact overlapping augmented files). Because splitting ran at the file level after merging, ~99% of val/test base images also appear in train (`882/890` val, `857/864` test). Treat the `0.895` mAP@0.5 as optimistic for truly unseen boards — see [`training_results/TRAINING_REPORT.md`](training_results/TRAINING_REPORT.md) for the full breakdown and planned group-split fix.

## Project Structure

```
pcb-vision/
├── run.py                      # App entry point
├── train.py                    # Model training script
├── merge_datasets.py           # Dataset merging utility
├── app/
│   ├── __init__.py
│   ├── config.py               # Configuration & constants
│   ├── camera_thread.py        # Camera + YOLO inference (QThread)
│   ├── inspection_logic.py     # PASS/FAIL/LINE STOP engine
│   ├── defect_log.py           # Session logger + CSV export
│   └── main_window.py          # PyQt5 main window
├── models/                     # Model weights (not tracked)
├── profiles/                   # Client profiles (multi-client)
├── exports/                    # CSV reports (not tracked)
└── assets/                     # Alert sounds, logos
```

## Setup

### Prerequisites

- Python 3.11+
- NVIDIA GPU with CUDA support (recommended)
- Conda (recommended) or pip

### Installation

```bash
# Create environment
conda create -n pcb_vision python=3.11 -y
conda activate pcb_vision

# Install PyTorch with CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# Install dependencies
pip install -r requirements.txt
```

### Model Setup

Place your trained model in the `models/` directory:
```
models/pcb_yolo11s_v2.pt
```

> Model weights are not included in this repository due to size.
> Train your own using `train.py` or contact for pre-trained weights.

### Run

```bash
python run.py
```

## Phone Camera Setup (IP Webcam)

1. Install **IP Webcam** by Pavel Khlebovich (Android, free)
2. Open app → scroll to bottom → **Start server**
3. Note the URL shown: `http://YOUR_PHONE_IP:8080`
4. Ensure phone and laptop are on the **same WiFi network**
5. In PCB Vision app:
   - Select **IP Camera (Phone)**
   - Enter: `http://YOUR_PHONE_IP:8080/video`
   - Click **START**

## Training

### Dataset Preparation

```bash
# Merge multiple Roboflow datasets
python merge_datasets.py
```

### Train Model

```bash
python train.py
```

Training configuration for the reported run is recorded in [`training_results/args.yaml`](training_results/args.yaml):
- Model: YOLOv11s (small, fast)
- Image size: 640×640
- Epochs: 100 (`close_mosaic=10`, `patience=20`)
- Batch size: 24
- Optimizer: AdamW (`lr0=0.001`, cosine decay to `1e-5`, 5 warmup epochs)
- Augmentation: Mosaic, MixUp (`0.15`), Copy-Paste (`0.1`), HSV shifts, flip/rotate/scale/translate, erasing

## Model Performance

| Metric | Value | Source |
|---|---|---|
| Test mAP@0.5 | 0.895 | `BoxPR_curve.png` |
| Peak Test F1 | 0.85 @ conf 0.382 | `BoxF1_curve.png` |
| Best Val mAP@0.5:0.95 (training) | 0.691 (epoch 90) | `results.csv` |
| Peak Val mAP@0.5 (training) | 0.895 (epoch 36) | `results.csv` |
| Inference FPS | 25–40 (RTX GPU) | Live PyQt5 app |

See [`training_results/TRAINING_REPORT.md`](training_results/TRAINING_REPORT.md) for full training curves, confusion matrices, and key learnings.

## Tech Stack

- **Detection**: YOLOv11s (Ultralytics)
- **UI Framework**: PyQt5
- **Camera**: OpenCV
- **GPU Acceleration**: CUDA 
- **Training Data**: Roboflow datasets

