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

| Class | mAP@0.5 |
|---|---|
| Short Circuit | 0.992 |
| Damaged | 0.995 |
| Lack of Part | 0.995 |
| Miss Welding | 0.993 |
| Redundant | 0.441 |
| Slug | 0.687 |
| Spillover | 0.160 |
| **Overall** | **0.895** |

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

Training configuration is defined in `train.py`. Default setup:
- Model: YOLOv11s (small, fast)
- Image size: 640×640
- Epochs: 100
- Augmentation: Mosaic, MixUp, HSV shifts

## Model Performance

| Metric | Value |
|---|---|
| mAP@0.5 | 0.895 |
| mAP@0.5:0.95 | 0.684 |
| Precision | 0.844 |
| Recall | 0.848 |
| Inference FPS | 25-40 (RTX GPU) |

## Tech Stack

- **Detection**: YOLOv11s (Ultralytics)
- **UI Framework**: PyQt5
- **Camera**: OpenCV
- **GPU Acceleration**: CUDA 
- **Training Data**: Roboflow datasets

