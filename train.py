# %%
"""
Industrial PCB Defect Detection - Training Pipeline
====================================================
Target Hardware : Training    - NVIDIA RTX 5060 (CUDA Device 0)
                  Deployment  - NVIDIA GTX 1050
Framework       : Ultralytics YOLOv11 (v8.4+)
Dataset         : ~20,000 annotated PCB images (V1 + V2 combined)
Classes (7)     : Short_circuit, damged, lack_of_part,
                  miss_welding, redundant, slug, spillover

Usage
-----
    python train.py                            # full train + test + export
    python train.py --epochs 50                # override epochs
    python train.py --no-export                # train + test, skip export
    python train.py --no-test                  # train + export, skip test
    python train.py --test-only                # test existing best.pt
    python train.py --export-only              # export existing best.pt
    python train.py --export-only --best-pt X  # export specific checkpoint
"""

# %%
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import torch
from ultralytics import YOLO

# %%
# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
DEFAULT_CFG = {
    "model_weights" : "yolo11s.pt",
    "data_yaml"     : r"dataset_combined\data.yaml",
    "epochs"        : 100,
    "imgsz"         : 640,
    "batch"         : 32,
    "device"        : 0,
    "project"       : "pcb_defect_runs",
    "name"          : "yolo11s_pcb_v3",
    "exist_ok"      : True,
    "patience"      : 20,
    "workers"       : 2,
    "optimizer"     : "AdamW",
    "lr0"           : 1e-3,
    "lrf"           : 0.01,
    "weight_decay"  : 5e-4,
    "warmup_epochs" : 5,
    "cos_lr"        : True,
    "augment"       : True,
    "mosaic"        : 1.0,
    "mixup"         : 0.15,
    "copy_paste"    : 0.1,
    "hsv_h"         : 0.015,
    "hsv_s"         : 0.7,
    "hsv_v"         : 0.4,
    "degrees"       : 10.0,
    "translate"     : 0.1,
    "scale"         : 0.5,
    "flipud"        : 0.5,
    "fliplr"        : 0.5,
    "seed"          : 42,
    "verbose"       : True,
}

# Must match data.yaml names EXACTLY
PCB_CLASSES = [
    "Short_circuit",
    "damged",
    "lack_of_part",
    "miss_welding",
    "redundant",
    "slug",
    "spillover",
]

# %%
# ──────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("pcb_train")

# %%
# ──────────────────────────────────────────────
# Pre-flight
# ──────────────────────────────────────────────
def preflight() -> None:
    """Validate CUDA availability and display GPU info."""
    log.info("=" * 60)
    log.info("  PCB DEFECT DETECTION - TRAINING PIPELINE")
    log.info("=" * 60)

    if not torch.cuda.is_available():
        log.error("CUDA is NOT available. Training requires an NVIDIA GPU.")
        sys.exit(1)

    gpu_name = torch.cuda.get_device_name(0)

    # Most reliable VRAM detection — works on all PyTorch versions
    try:
        _, total_bytes = torch.cuda.mem_get_info(0)
        vram_gb = total_bytes / 1e9
    except Exception:
        props = torch.cuda.get_device_properties(0)
        total_bytes = getattr(props, "total_memory",
                     getattr(props, "total_global_mem",
                     getattr(props, "total_mem", 0)))
        vram_gb = total_bytes / 1e9

    log.info(f"GPU Detected   : {gpu_name}")
    log.info(f"VRAM           : {vram_gb:.1f} GB")
    log.info(f"CUDA Version   : {torch.version.cuda}")
    log.info(f"PyTorch Version: {torch.__version__}")
    log.info(f"Target Classes : {PCB_CLASSES}")
    log.info("-" * 60)


# %%
# ──────────────────────────────────────────────
# Training
# ────────────────────��─────────────────────────
def train(cfg: dict) -> Path:
    """
    Run YOLOv11 training and return path to best.pt.

    Parameters
    ----------
    cfg : dict
        Merged configuration dictionary.

    Returns
    -------
    Path
        Absolute path to the best-performing checkpoint.
    """
    log.info("Loading base model: %s", cfg["model_weights"])
    model = YOLO(cfg["model_weights"])

    log.info("Starting training - %d epochs, batch=%d, imgsz=%d, workers=%d",
             cfg["epochs"], cfg["batch"], cfg["imgsz"], cfg["workers"])
    t0 = time.perf_counter()

    model.train(
        data         = cfg["data_yaml"],
        epochs       = cfg["epochs"],
        imgsz        = cfg["imgsz"],
        batch        = cfg["batch"],
        device       = cfg["device"],
        project      = cfg["project"],
        name         = cfg["name"],
        exist_ok     = cfg["exist_ok"],
        patience     = cfg["patience"],
        workers      = cfg["workers"],
        optimizer    = cfg["optimizer"],
        lr0          = cfg["lr0"],
        lrf          = cfg["lrf"],
        weight_decay = cfg["weight_decay"],
        warmup_epochs= cfg["warmup_epochs"],
        cos_lr       = cfg["cos_lr"],
        augment      = cfg["augment"],
        mosaic       = cfg["mosaic"],
        mixup        = cfg["mixup"],
        copy_paste   = cfg["copy_paste"],
        hsv_h        = cfg["hsv_h"],
        hsv_s        = cfg["hsv_s"],
        hsv_v        = cfg["hsv_v"],
        degrees      = cfg["degrees"],
        translate    = cfg["translate"],
        scale        = cfg["scale"],
        flipud       = cfg["flipud"],
        fliplr       = cfg["fliplr"],
        seed         = cfg["seed"],
        verbose      = cfg["verbose"],
    )

    elapsed = time.perf_counter() - t0
    log.info("Training complete in %.1f minutes", elapsed / 60)

    best_pt = Path(cfg["project"]) / cfg["name"] / "weights" / "best.pt"
    if not best_pt.exists():
        log.error("best.pt not found at %s", best_pt)
        sys.exit(1)

    log.info("Best checkpoint : %s", best_pt.resolve())

    # -- Validation summary --
    log.info("-" * 60)
    log.info("Running validation on val split ...")
    val_model = YOLO(str(best_pt))
    metrics = val_model.val(
        data    = cfg["data_yaml"],
        device  = cfg["device"],
        workers = cfg["workers"],
        verbose = False,
    )
    log.info("Validation mAP@0.5      : %.4f", metrics.box.map50)
    log.info("Validation mAP@0.5:0.95 : %.4f", metrics.box.map)

    return best_pt


# %%
# ──────────────────────────────────────────────
# Testing
# ──────────────────────────────────────────────
def test(best_pt: Path, cfg: dict) -> None:
    """
    Evaluate the trained model on the held-out test split.

    Parameters
    ----------
    best_pt : Path
        Path to best.pt weights.
    cfg : dict
        Configuration dictionary.
    """
    log.info("=" * 60)
    log.info("  TESTING ON HELD-OUT TEST SET")
    log.info("=" * 60)

    model = YOLO(str(best_pt))

    test_results = model.val(
        data     = cfg["data_yaml"],
        split    = "test",
        device   = cfg["device"],
        imgsz    = cfg["imgsz"],
        batch    = cfg["batch"],
        workers  = cfg["workers"],
        project  = cfg["project"],
        name     = cfg["name"] + "_test_results",
        exist_ok = True,
        plots    = True,
        verbose  = True,
    )

    # -- Overall metrics --
    log.info("-" * 60)
    log.info("TEST RESULTS - Overall")
    log.info("-" * 60)
    log.info("  mAP@0.5      : %.4f", test_results.box.map50)
    log.info("  mAP@0.5:0.95 : %.4f", test_results.box.map)
    log.info("  Precision    : %.4f", test_results.box.mp)
    log.info("  Recall       : %.4f", test_results.box.mr)

    # -- Per-class metrics --
    log.info("-" * 60)
    log.info("TEST RESULTS - Per Class")
    log.info("-" * 60)
    log.info(f"  {'Class':<20} {'P':>8} {'R':>8} {'mAP50':>8} {'mAP50-95':>10}")
    log.info(f"  {'---'*7:<20} {'---':>8} {'---':>8} {'---':>8} {'---':>10}")

    for i, name in test_results.names.items():
        if i < len(test_results.box.p):
            log.info(f"  {name:<20}"
                     f" {test_results.box.p[i]:>8.4f}"
                     f" {test_results.box.r[i]:>8.4f}"
                     f" {test_results.box.ap50[i]:>8.4f}"
                     f" {test_results.box.ap[i]:>10.4f}")

    results_dir = Path(cfg["project"]) / (cfg["name"] + "_test_results")
    log.info("-" * 60)
    log.info("Test plots saved to : %s", results_dir.resolve())
    log.info("  -> confusion_matrix.png")
    log.info("  -> PR_curve.png")
    log.info("  -> F1_curve.png")
    log.info("  -> P_curve.png")
    log.info("  -> R_curve.png")
    log.info("=" * 60)


# %%
# ──────────────────────────────────────────────
# Export
# ──────────────────────────────────────────────
def export_tensorrt(best_pt: Path, imgsz: int = 640, half: bool = True) -> Path:
    """
    Export best.pt to ONNX (always) and TensorRT engine (if available).

    NOTE: TensorRT .engine files are GPU-architecture specific.
          Build the engine ON the deployment machine (GTX 1050),
          NOT on the training machine (RTX 5060).

    Parameters
    ----------
    best_pt : Path   Path to trained best.pt weights.
    imgsz   : int   Input image size (must match training).
    half    : bool  FP16 quantisation for TensorRT.

    Returns
    -------
    Path   Path to exported file (ONNX or TensorRT engine).
    """
    log.info("-" * 60)
    log.info("Starting export pipeline ...")
    log.info("  Source : %s", best_pt)

    # -- Check TensorRT availability --
    try:
        import tensorrt  # noqa: F401
        trt_available = True
        log.info("  TensorRT : Found")
    except ImportError:
        trt_available = False
        log.warning("  TensorRT : Not installed on this machine")

    model = YOLO(str(best_pt))

    # -- Step 1: Always export ONNX (portable) --
    log.info("-" * 60)
    log.info("Step 1/2 - Exporting to ONNX (portable format) ...")
    onnx_path = Path(model.export(
        format   = "onnx",
        imgsz    = imgsz,
        half     = False,     # FP32 for maximum compatibility
        dynamic  = False,
        simplify = True,
        device   = 0,
    ))
    log.info("ONNX saved : %s (%.1f MB)",
             onnx_path, onnx_path.stat().st_size / 1e6)

    # -- Step 2: TensorRT if available --
    if trt_available:
        log.info("-" * 60)
        log.info("Step 2/2 - Exporting to TensorRT engine ...")
        log.info("NOTE: Engine only works on THIS GPU (%s)",
                 torch.cuda.get_device_name(0))
        trt_model = YOLO(str(best_pt))
        engine_path = Path(trt_model.export(
            format    = "engine",
            imgsz     = imgsz,
            half      = half,
            device    = 0,
            simplify  = True,
            workspace = 4,
        ))
        log.info("TensorRT engine saved : %s (%.1f MB)",
                 engine_path, engine_path.stat().st_size / 1e6)
        log.info("=" * 60)
        return engine_path

    else:
        log.info("-" * 60)
        log.info("Step 2/2 - TensorRT SKIPPED (not installed here)")
        log.info("")
        log.info("  ONNX file ready for deployment:")
        log.info("  %s", onnx_path)
        log.info("")
        log.info("  To deploy on GTX 1050 laptop:")
        log.info("  Option A - Use ONNX directly (recommended):")
        log.info("    pip install onnxruntime-gpu")
        log.info("    model = YOLO('best.onnx')  # works in app.py")
        log.info("")
        log.info("  Option B - Build TensorRT engine ON the GTX 1050:")
        log.info("    1. Copy best.onnx + best.pt to deployment laptop")
        log.info("    2. pip install tensorrt")
        log.info("    3. python train.py --export-only --best-pt best.pt")
        log.info("")
        log.info("  WARNING: Never copy .engine between different GPUs")
        log.info("           RTX 5060 engine WILL NOT run on GTX 1050")
        log.info("=" * 60)
        return onnx_path


# %%
# ──────────────────────────────────────────────
# CLI (Jupyter-safe)
# ──────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PCB Defect Detection Trainer")
    p.add_argument("--model",       default=DEFAULT_CFG["model_weights"],
                   help="Base YOLO model weights")
    p.add_argument("--data",        default=DEFAULT_CFG["data_yaml"],
                   help="Path to data.yaml")
    p.add_argument("--epochs",      type=int, default=DEFAULT_CFG["epochs"])
    p.add_argument("--batch",       type=int, default=DEFAULT_CFG["batch"])
    p.add_argument("--imgsz",       type=int, default=DEFAULT_CFG["imgsz"])
    p.add_argument("--device",      type=int, default=DEFAULT_CFG["device"])
    p.add_argument("--workers",     type=int, default=DEFAULT_CFG["workers"],
                   help="Dataloader workers (reduce if memory errors)")
    p.add_argument("--export-only", action="store_true",
                   help="Skip training; export existing best.pt")
    p.add_argument("--test-only",   action="store_true",
                   help="Skip training; test existing best.pt on test set")
    p.add_argument("--best-pt",     default=None,
                   help="Path to best.pt (used with --export-only/--test-only)")
    p.add_argument("--no-export",   action="store_true",
                   help="Skip export after training")
    p.add_argument("--no-test",     action="store_true",
                   help="Skip test set evaluation after training")
                   

    # Jupyter-safe: silently ignore unknown args (e.g. kernel JSON args)
    args, _unknown = p.parse_known_args()
    return args


# %%
# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def main() -> None:
    args = parse_args()
    preflight()

    cfg = {**DEFAULT_CFG}
    cfg["model_weights"] = args.model
    cfg["data_yaml"]     = args.data
    cfg["epochs"]        = args.epochs
    cfg["batch"]         = args.batch
    cfg["imgsz"]         = args.imgsz
    cfg["device"]        = args.device
    cfg["workers"]       = args.workers   # ← correctly wired now

    def _resolve_best_pt() -> Path:
        bp = Path(args.best_pt) if args.best_pt else (
            Path(cfg["project"]) / cfg["name"] / "weights" / "best.pt"
        )
        if not bp.exists():
            log.error("Cannot find best.pt at %s", bp)
            sys.exit(1)
        return bp

    if args.export_only:
        export_tensorrt(_resolve_best_pt(), imgsz=cfg["imgsz"])

    elif args.test_only:
        test(_resolve_best_pt(), cfg)

    else:
        # Full pipeline: train -> test -> export
        best_pt = train(cfg)

        if not args.no_test:
            test(best_pt, cfg)

        if not args.no_export:
            export_tensorrt(best_pt, imgsz=cfg["imgsz"])


if __name__ == "__main__":
    main()