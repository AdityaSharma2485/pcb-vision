"""
PCB Vision v1.0 — Camera & Inference Thread
"""
from __future__ import annotations
import time
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal, QMutex
from ultralytics import YOLO

from app.config import MODEL_PATH, CLASS_COLORS_BGR, CLASS_DISPLAY, INFERENCE_SIZE, DEFAULT_CONF
from app.inspection_logic import Detection


class CameraThread(QThread):
    frame_ready = pyqtSignal(np.ndarray, list, float)
    error = pyqtSignal(str)
    source_opened = pyqtSignal(str)
    source_closed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._mutex = QMutex()
        self._running = False
        self._source = None
        self._model = None
        self._conf = DEFAULT_CONF
        self._folder_files = []
        self._folder_idx = 0
        self._paused = False
        self._mode = "camera"

    # ── Public API ───────────────────────────────────────
    def load_model(self):
        if self._model is None:
            print(f"[MODEL] Loading {MODEL_PATH}...")
            self._model = YOLO(str(MODEL_PATH), task="detect")
            print(f"[MODEL] Loaded. Classes: {self._model.names}")

    def set_conf(self, value):
        self._mutex.lock()
        self._conf = value
        self._mutex.unlock()

    def set_source_camera(self, source):
        self._mode = "camera"
        self._source = source

    def set_source_folder(self, folder_path):
        self._mode = "folder"
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
        folder = Path(folder_path)
        self._folder_files = sorted(
            [f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in exts]
        )
        self._folder_idx = 0
        print(f"[FOLDER] {folder_path} → {len(self._folder_files)} images")
        if not self._folder_files:
            self.error.emit(f"No images in: {folder_path}")

    def set_source_video(self, video_path):
        self._mode = "camera"
        self._source = video_path

    def pause(self):
        self._paused = True

    def resume(self):
        self._paused = False

    def stop(self):
        self._running = False
        self._paused = False

    def next_image(self):
        if self._mode == "folder" and self._folder_files:
            self._folder_idx = min(self._folder_idx + 1, len(self._folder_files) - 1)

    def prev_image(self):
        if self._mode == "folder":
            self._folder_idx = max(self._folder_idx - 1, 0)

    # ── Main loop ───���────────────────────────────────────
    def run(self):
        self.load_model()
        self._running = True

        if self._mode == "camera":
            self._run_camera()
        elif self._mode == "folder":
            self._run_folder()

        self.source_closed.emit()

    def _run_camera(self):
        source = self._source

        # Auto-fix common IP Webcam URL mistakes
        if isinstance(source, str) and source.startswith("http"):
            # Fix https → http (IP Webcam doesn't use SSL)
            source = source.replace("https://", "http://")

            # Ensure /video endpoint is present
            if not source.endswith(("/video", "/videofeed", "/shot.jpg")):
                source = source.rstrip("/") + "/video"

            print(f"[CAMERA] Opening: {source}")
        else:
            print(f"[CAMERA] Opening: {source}")

        if isinstance(source, str) and source.startswith("http"):
            cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                cap = cv2.VideoCapture(source)
        else:
            cap = cv2.VideoCapture(source)

        if not cap.isOpened():
            self.error.emit(f"Cannot open: {source}")
            return

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.source_opened.emit(str(source))
        print(f"[CAMERA] Opened successfully")

        consecutive_fails = 0
        max_reconnects = 3
        reconnect_count = 0

        while self._running:
            if self._paused:
                self.msleep(50)
                continue

            ret, frame = cap.read()
            if not ret:
                consecutive_fails += 1
                if consecutive_fails > 15:
                    cap.release()
                    reconnect_count += 1
                    if reconnect_count > max_reconnects:
                        self.error.emit("Camera disconnected. Press STOP then START.")
                        break
                    self.error.emit(f"Reconnecting ({reconnect_count}/{max_reconnects})...")
                    self.msleep(1500)
                    if not self._running:
                        break
                    if isinstance(source, str) and source.startswith("http"):
                        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
                    else:
                        cap = cv2.VideoCapture(source)
                    consecutive_fails = 0
                    continue
                self.msleep(100)
                continue

            consecutive_fails = 0
            reconnect_count = 0
            self._process_frame(frame)

        if cap.isOpened():
            cap.release()

    def _run_folder(self):
        if not self._folder_files:
            return

        self.source_opened.emit(f"Folder: {len(self._folder_files)} images")
        last_idx = -1

        while self._running:
            if self._paused:
                self.msleep(50)
                continue

            if self._folder_idx == last_idx:
                self.msleep(50)
                continue

            last_idx = self._folder_idx
            img_path = self._folder_files[self._folder_idx]
            frame = cv2.imread(str(img_path))

            if frame is None:
                self.error.emit(f"Cannot read: {img_path.name}")
                continue

            print(f"[FOLDER] Showing: {img_path.name}")
            self._process_frame(frame, label=img_path.name)

    # ── Inference + annotation ───────────────────────────
    def _process_frame(self, frame, label=None):
        t0 = time.perf_counter()

        self._mutex.lock()
        conf = self._conf
        self._mutex.unlock()

        # Run inference at a LOWER threshold than UI slider
        # so we capture all possible detections, then filter in inspection logic
        model_conf = max(0.20, conf - 0.15)

        results = self._model.predict(
            source=frame,
            imgsz=INFERENCE_SIZE,
            conf=model_conf,
            device=0,
            verbose=False,
        )

        detections = []
        annotated = frame.copy()

        if results and len(results) > 0:
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    cls_id = int(box.cls[0])
                    cls_name = results[0].names[cls_id]
                    conf_val = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                    det = Detection(
                        class_name=cls_name,
                        confidence=conf_val,
                        bbox=(x1, y1, x2, y2),
                    )
                    detections.append(det)

                    # Draw box
                    color = CLASS_COLORS_BGR.get(cls_name, (0, 255, 0))
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

                    # Label
                    display = CLASS_DISPLAY.get(cls_name, cls_name)
                    text = f"{display} {conf_val:.2f}"
                    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                    cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
                    cv2.putText(annotated, text, (x1 + 2, y1 - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        if label:
            cv2.putText(annotated, label, (10, annotated.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1, cv2.LINE_AA)

        fps = 1.0 / max(time.perf_counter() - t0, 1e-6)

        print(f"[DETECT] {len(detections)} detections, conf_thresh={model_conf:.2f}, fps={fps:.1f}")

        self.frame_ready.emit(annotated, detections, fps)