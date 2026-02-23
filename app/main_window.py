"""
PCB Vision v1.0 — Main Window
"""
from __future__ import annotations
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap, QFont
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QLabel, QPushButton, QSlider,
    QVBoxLayout, QHBoxLayout, QGridLayout, QGroupBox,
    QRadioButton, QLineEdit, QFileDialog, QTableWidget,
    QTableWidgetItem, QHeaderView, QSpinBox, QCheckBox,
    QStatusBar, QMessageBox, QFrame, QProgressBar,
)

from app.config import (
    APP_TITLE, WINDOW_WIDTH, WINDOW_HEIGHT,
    CLASS_NAMES, CLASS_DISPLAY, CLASS_HEX,
    DEFAULT_CONF, DEFAULT_IP_URL, WEBCAM_INDEX,
    LINE_STOP_WINDOW, LINE_STOP_THRESHOLD,
    ALERT_WAV, MODEL_PATH,
)
from app.camera_thread import CameraThread
from app.inspection_logic import InspectionEngine
from app.defect_log import DefectLogger


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.setMinimumSize(WINDOW_WIDTH, WINDOW_HEIGHT)

        self.engine = InspectionEngine()
        self.logger = DefectLogger()
        self.cam_thread = None
        self._buzzer_enabled = True
        self._is_running = False
        self._pending_inspect = False
        self._last_inspect_time = 0.0      
        self._inspect_cooldown = 3.0
        self._build_ui()
        self._connect_signals()
        self._update_status_bar("System ready")

    # ═════════════════════════════════════════════════════
    # BUILD UI
    # ═════════════════════════════════════════════════════
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(10, 10, 10, 10)

        # ── LEFT PANEL ────────────��─────────────────────
        left = QVBoxLayout()
        left.setSpacing(8)

        # Video
        self.video_label = QLabel("NO FEED")
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setFont(QFont("Segoe UI", 18, QFont.Bold))
        self.video_label.setStyleSheet(
            "background-color: #1a1a2e; border: 2px solid #ccc; border-radius: 4px; color: #888;"
        )
        left.addWidget(self.video_label, stretch=3)

        # Source group
        src_group = QGroupBox("Source")
        src_group.setFont(QFont("Segoe UI", 9, QFont.Bold))
        src_grid = QGridLayout(src_group)
        self.radio_webcam = QRadioButton("Webcam")
        self.radio_ip = QRadioButton("IP Camera (Phone)")
        self.radio_folder = QRadioButton("Image Folder")
        self.radio_video = QRadioButton("Video File")
        self.radio_webcam.setChecked(True)
        self.ip_input = QLineEdit(DEFAULT_IP_URL)
        self.ip_input.setPlaceholderText("http://192.168.x.x:8080/video")
        self.ip_input.setEnabled(False)
        src_grid.addWidget(self.radio_webcam, 0, 0)
        src_grid.addWidget(self.radio_ip, 0, 1)
        src_grid.addWidget(self.radio_folder, 0, 2)
        src_grid.addWidget(self.radio_video, 0, 3)
        src_grid.addWidget(QLabel("IP URL:"), 1, 0)
        src_grid.addWidget(self.ip_input, 1, 1, 1, 3)
        left.addWidget(src_group)

        # Buttons
        btn_row = QHBoxLayout()
        self.btn_start = QPushButton("▶  START")
        self.btn_stop = QPushButton("⏹  STOP")
        self.btn_prev = QPushButton("◀  Prev")
        self.btn_next = QPushButton("▶  Next")
        self.btn_inspect = QPushButton("🔍  Inspect")
        for b in [self.btn_start, self.btn_stop, self.btn_prev, self.btn_next, self.btn_inspect]:
            b.setFont(QFont("Segoe UI", 10, QFont.Bold))
            b.setMinimumHeight(36)
        self.btn_start.setStyleSheet(
            "QPushButton{background:#28a745;color:white;border-radius:4px;padding:6px 16px}"
            "QPushButton:hover{background:#218838}"
        )
        self.btn_stop.setStyleSheet(
            "QPushButton{background:#dc3545;color:white;border-radius:4px;padding:6px 16px}"
            "QPushButton:hover{background:#c82333}"
        )
        self.btn_stop.setEnabled(False)
        self.btn_prev.setEnabled(False)
        self.btn_next.setEnabled(False)
        self.btn_inspect.setEnabled(False)
        btn_row.addWidget(self.btn_start)
        btn_row.addWidget(self.btn_stop)
        btn_row.addWidget(self.btn_prev)
        btn_row.addWidget(self.btn_next)
        btn_row.addWidget(self.btn_inspect)
        left.addLayout(btn_row)

        # Confidence slider
        conf_row = QHBoxLayout()
        conf_row.addWidget(QLabel("Confidence:"))
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(10, 95)
        self.conf_slider.setValue(int(DEFAULT_CONF * 100))
        self.conf_slider.setTickInterval(5)
        self.conf_slider.setTickPosition(QSlider.TicksBelow)
        self.conf_label = QLabel(f"{DEFAULT_CONF:.0%}")
        self.conf_label.setFont(QFont("Segoe UI", 10, QFont.Bold))
        self.conf_label.setMinimumWidth(45)
        conf_row.addWidget(self.conf_slider, stretch=1)
        conf_row.addWidget(self.conf_label)
        left.addLayout(conf_row)

        main_layout.addLayout(left, stretch=3)

        # ── RIGHT PANEL ─────────────────────────────────
        right = QVBoxLayout()
        right.setSpacing(8)

        # Status
        self.status_frame = QFrame()
        self.status_frame.setMinimumHeight(80)
        self.status_frame.setStyleSheet(
            "QFrame{background:#e8e8e8;border:2px solid #ccc;border-radius:8px}"
        )
        sf_layout = QVBoxLayout(self.status_frame)
        self.status_label = QLabel("READY")
        self.status_label.setFont(QFont("Segoe UI", 26, QFont.Bold))
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_detail = QLabel("")
        self.status_detail.setFont(QFont("Segoe UI", 10))
        self.status_detail.setAlignment(Qt.AlignCenter)
        sf_layout.addWidget(self.status_label)
        sf_layout.addWidget(self.status_detail)
        right.addWidget(self.status_frame)

        # Stats
        stats_group = QGroupBox("Inspection Statistics")
        stats_group.setFont(QFont("Segoe UI", 9, QFont.Bold))
        sg = QGridLayout(stats_group)
        self.lbl_inspected = QLabel("0")
        self.lbl_pass = QLabel("0")
        self.lbl_fail = QLabel("0")
        self.lbl_passrate = QLabel("100.0%")
        self.lbl_fps = QLabel("—")
        for i, (title, lbl) in enumerate([
            ("Inspected:", self.lbl_inspected), ("Pass:", self.lbl_pass),
            ("Fail:", self.lbl_fail), ("Pass Rate:", self.lbl_passrate),
            ("FPS:", self.lbl_fps),
        ]):
            t = QLabel(title)
            t.setFont(QFont("Segoe UI", 10))
            lbl.setFont(QFont("Segoe UI", 12, QFont.Bold))
            lbl.setAlignment(Qt.AlignRight)
            sg.addWidget(t, i, 0)
            sg.addWidget(lbl, i, 1)
        right.addWidget(stats_group)

        # Defect bars
        defect_group = QGroupBox("Defect Breakdown")
        defect_group.setFont(QFont("Segoe UI", 9, QFont.Bold))
        dg = QVBoxLayout(defect_group)
        self.defect_bars = {}
        for cls in CLASS_NAMES:
            row = QHBoxLayout()
            name_lbl = QLabel(CLASS_DISPLAY.get(cls, cls))
            name_lbl.setFont(QFont("Segoe UI", 9))
            name_lbl.setMinimumWidth(100)
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setTextVisible(False)
            bar.setMaximumHeight(16)
            color = CLASS_HEX.get(cls, "#888")
            bar.setStyleSheet(
                f"QProgressBar{{background:#e0e0e0;border-radius:3px}}"
                f"QProgressBar::chunk{{background:{color};border-radius:3px}}"
            )
            count_lbl = QLabel("0")
            count_lbl.setFont(QFont("Segoe UI", 9, QFont.Bold))
            count_lbl.setMinimumWidth(35)
            count_lbl.setAlignment(Qt.AlignRight)
            row.addWidget(name_lbl)
            row.addWidget(bar, stretch=1)
            row.addWidget(count_lbl)
            dg.addLayout(row)
            self.defect_bars[cls] = (name_lbl, bar, count_lbl)
        right.addWidget(defect_group)

        # Log table
        log_group = QGroupBox("Defect Log")
        log_group.setFont(QFont("Segoe UI", 9, QFont.Bold))
        lg = QVBoxLayout(log_group)
        self.log_table = QTableWidget()
        self.log_table.setColumnCount(4)
        self.log_table.setHorizontalHeaderLabels(["Time", "Status", "Defects", "Conf"])
        self.log_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.log_table.setSelectionMode(QTableWidget.NoSelection)
        self.log_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.log_table.verticalHeader().setVisible(False)
        self.log_table.setFont(QFont("Segoe UI", 9))
        lg.addWidget(self.log_table)
        right.addWidget(log_group, stretch=1)

        # Settings row
        settings_row = QHBoxLayout()
        ls_group = QGroupBox("Line Stop")
        ls = QHBoxLayout(ls_group)
        ls.addWidget(QLabel("Fails:"))
        self.spin_fails = QSpinBox()
        self.spin_fails.setRange(1, 20)
        self.spin_fails.setValue(LINE_STOP_THRESHOLD)
        ls.addWidget(self.spin_fails)
        ls.addWidget(QLabel("/ Window:"))
        self.spin_window = QSpinBox()
        self.spin_window.setRange(3, 50)
        self.spin_window.setValue(LINE_STOP_WINDOW)
        ls.addWidget(self.spin_window)
        settings_row.addWidget(ls_group)
        self.chk_buzzer = QCheckBox("🔔 Buzzer")
        self.chk_buzzer.setChecked(True)
        self.chk_buzzer.setFont(QFont("Segoe UI", 10))
        settings_row.addWidget(self.chk_buzzer)
        self.chk_auto = QCheckBox("Auto Inspect")
        self.chk_auto.setChecked(False)
        self.chk_auto.setFont(QFont("Segoe UI", 10))
        self.chk_auto.setToolTip("Inspect every frame automatically")
        settings_row.addWidget(self.chk_auto)
        right.addLayout(settings_row)

        # Actions
        action_row = QHBoxLayout()
        self.btn_export = QPushButton("📊  Export CSV")
        self.btn_reset = QPushButton("🔄  Reset")
        self.btn_export.setFont(QFont("Segoe UI", 10))
        self.btn_reset.setFont(QFont("Segoe UI", 10))
        self.btn_export.setMinimumHeight(34)
        self.btn_reset.setMinimumHeight(34)
        action_row.addWidget(self.btn_export)
        action_row.addWidget(self.btn_reset)
        right.addLayout(action_row)

        main_layout.addLayout(right, stretch=2)

        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.model_status = QLabel(f"Model: {MODEL_PATH.name}")
        self.gpu_status = QLabel("")
        self.status_bar.addPermanentWidget(self.model_status)
        self.status_bar.addPermanentWidget(self.gpu_status)
        try:
            import torch
            if torch.cuda.is_available():
                self.gpu_status.setText(f"  GPU: {torch.cuda.get_device_name(0)}")
            else:
                self.gpu_status.setText("  GPU: CPU only")
        except Exception:
            self.gpu_status.setText("  GPU: Unknown")

    # ═════════════════════════════════════════════════════
    # CONNECT SIGNALS
    # ═════════════════════════════════════════════════════
    def _connect_signals(self):
        self.btn_start.clicked.connect(self._on_start)
        self.btn_stop.clicked.connect(self._on_stop)
        self.btn_prev.clicked.connect(self._on_prev)
        self.btn_next.clicked.connect(self._on_next)
        self.btn_inspect.clicked.connect(self._on_manual_inspect)
        self.btn_export.clicked.connect(self._on_export)
        self.btn_reset.clicked.connect(self._on_reset)
        self.conf_slider.valueChanged.connect(self._on_conf_changed)
        self.chk_buzzer.toggled.connect(lambda c: setattr(self, '_buzzer_enabled', c))
        self.spin_fails.valueChanged.connect(self._on_linestop_changed)
        self.spin_window.valueChanged.connect(self._on_linestop_changed)
        self.radio_ip.toggled.connect(lambda c: self.ip_input.setEnabled(c))

    # ═════════════════════════════════════════════════════
    # BUTTON HANDLERS
    # ═════════════════════════════════════════════════════
    def _on_start(self):
        source_type = None
        source_value = None

        if self.radio_webcam.isChecked():
            source_type = "webcam"
            source_value = WEBCAM_INDEX
        elif self.radio_ip.isChecked():
            url = self.ip_input.text().strip()
            if not url:
                QMessageBox.warning(self, "Error", "Enter an IP camera URL")
                return
            source_type = "ip"
            source_value = url
        elif self.radio_folder.isChecked():
            folder = QFileDialog.getExistingDirectory(
                self, "Select Image Folder", "",
                QFileDialog.ShowDirsOnly | QFileDialog.DontResolveSymlinks,
            )
            if not folder:
                return
            exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
            images = [f for f in Path(folder).iterdir() if f.is_file() and f.suffix.lower() in exts]
            if not images:
                QMessageBox.warning(self, "No Images",
                    f"No image files found in:\n{folder}\n\nSupported: .jpg .jpeg .png .bmp .webp .tif")
                return
            source_type = "folder"
            source_value = folder
        elif self.radio_video.isChecked():
            path, _ = QFileDialog.getOpenFileName(
                self, "Select Video File", "",
                "Video Files (*.mp4 *.avi *.mkv *.mov);;All Files (*)")
            if not path:
                return
            source_type = "video"
            source_value = path

        # Create thread
        self.cam_thread = CameraThread()
        self.cam_thread.frame_ready.connect(self._on_frame)
        self.cam_thread.error.connect(self._on_cam_error)
        self.cam_thread.source_opened.connect(
            lambda s: self._update_status_bar(f"Source: {s}"))
        self.cam_thread.source_closed.connect(self._on_source_closed)

        if source_type in ("webcam", "ip"):
            self.cam_thread.set_source_camera(source_value)
        elif source_type == "folder":
            self.cam_thread.set_source_folder(source_value)
            self.btn_prev.setEnabled(True)
            self.btn_next.setEnabled(True)
            self.chk_auto.setChecked(True)
        elif source_type == "video":
            self.cam_thread.set_source_video(source_value)

        self.cam_thread.set_conf(self.conf_slider.value() / 100.0)
        self.cam_thread.start()

        self._is_running = True
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_inspect.setEnabled(True)
        self._update_status_bar(f"Running — {source_type}")

    def _on_stop(self):
        if self.cam_thread:
            self.cam_thread.stop()
            if not self.cam_thread.wait(5000):
                self.cam_thread.terminate()
                self.cam_thread.wait(2000)
            # Disconnect all signals to prevent ghost callbacks
            try:
                self.cam_thread.frame_ready.disconnect()
                self.cam_thread.error.disconnect()
                self.cam_thread.source_opened.disconnect()
                self.cam_thread.source_closed.disconnect()
            except Exception:
                pass
            self.cam_thread = None

        self._is_running = False
        self._pending_inspect = False
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.btn_inspect.setEnabled(False)
        self.btn_prev.setEnabled(False)
        self.btn_next.setEnabled(False)
        self.video_label.setPixmap(QPixmap())
        self.video_label.setText("NO FEED")
        self._update_status_bar("Stopped — select source and press START")

    def _on_source_closed(self):
        """Called when camera thread exits on its own."""
        if self.cam_thread:
            try:
                self.cam_thread.frame_ready.disconnect()
                self.cam_thread.error.disconnect()
                self.cam_thread.source_opened.disconnect()
                self.cam_thread.source_closed.disconnect()
            except Exception:
                pass
            self.cam_thread = None

        self._is_running = False
        self._pending_inspect = False
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.btn_inspect.setEnabled(False)
        self.btn_prev.setEnabled(False)
        self.btn_next.setEnabled(False)
        self.video_label.setPixmap(QPixmap())
        self.video_label.setText("NO FEED")
        self._update_status_bar("Source closed — select source and press START")

    def _on_prev(self):
        if self.cam_thread:
            self.cam_thread.prev_image()

    def _on_next(self):
        if self.cam_thread:
            self.cam_thread.next_image()

    def _on_manual_inspect(self):
        if self.cam_thread:
            self._pending_inspect = True

    def _on_export(self):
        if self.logger.count == 0:
            QMessageBox.information(self, "Export", "No data to export.")
            return
        path = self.logger.export_csv()
        QMessageBox.information(self, "Export", f"Saved to:\n{path}")

    def _on_reset(self):
        reply = QMessageBox.question(self, "Reset",
            "Reset all inspection data?", QMessageBox.Yes | QMessageBox.No)
        if reply == QMessageBox.Yes:
            self.engine.reset()
            self.logger.clear()
            self._update_stats()
            self._update_defect_bars()
            self.log_table.setRowCount(0)
            self._set_status("READY", "#e8e8e8", "#333", "")

    def _on_conf_changed(self, value):
        conf = value / 100.0
        self.conf_label.setText(f"{conf:.0%}")
        if self.cam_thread:
            self.cam_thread.set_conf(conf)

    def _on_linestop_changed(self):
        self.engine.stop_threshold = self.spin_fails.value()
        self.engine.stop_window = self.spin_window.value()
        from collections import deque
        self.engine.history = deque(self.engine.history, maxlen=self.spin_window.value())

    # ═════════════════════════════════════════════════════
    # FRAME HANDLING — SINGLE METHOD, NO DUPLICATES
    # ═════════════════════════════════════════════════════
    def _on_frame(self, frame, detections, fps):
        """Called for EVERY frame from camera thread."""
        import time

        # Always show the video feed
        self._display_frame(frame)
        self.lbl_fps.setText(f"{fps:.1f}")

        # Decide whether to run inspection
        should_inspect = False
        now = time.time()

        if self.chk_auto.isChecked():
            # Auto mode: only inspect once every cooldown period
            if now - self._last_inspect_time >= self._inspect_cooldown:
                should_inspect = True
        elif self._pending_inspect:
            # Manual mode: inspect on button click
            should_inspect = True
            self._pending_inspect = False

        if not should_inspect:
            return

        self._last_inspect_time = now

        # Run inspection
        conf = self.conf_slider.value() / 100.0
        result = self.engine.inspect(detections, global_conf=conf)

        # Update status display
        if result.status == "PASS":
            self._set_status("✅  PASS", "#d4edda", "#155724", result.message)
        else:
            self._set_status("❌  FAIL", "#f8d7da", "#721c24", result.message)

        # Log
        defect_names = [d.class_name for d in result.defects]
        entry = self.logger.log(result.status, defect_names, result.max_conf)
        self._add_log_row(entry)

        # Update stats
        self._update_stats()
        self._update_defect_bars()

        # LINE STOP
        if self.engine.line_stopped:
            self._set_status("🚨  LINE STOP", "#f5c6cb", "#721c24",
                f"{self.engine.stop_threshold} failures in last {self.engine.stop_window}!")
            if self._buzzer_enabled and ALERT_WAV.exists():
                try:
                    from PyQt5.QtMultimedia import QSound
                    QSound.play(str(ALERT_WAV))
                except Exception:
                    pass
            QMessageBox.critical(self, "🚨 LINE STOP",
                f"Production line should be stopped!\n\n"
                f"{self.engine.stop_threshold} defective PCBs in "
                f"last {self.engine.stop_window} inspections.")

    # ═════════════════════════════════════════════════════
    # UI HELPERS
    # ═════════════════════════════════════════════════════
    def _display_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg).scaled(
            self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.video_label.setPixmap(pixmap)

    def _set_status(self, text, bg, fg, detail):
        self.status_frame.setStyleSheet(
            f"QFrame{{background:{bg};border:2px solid {fg};border-radius:8px}}")
        self.status_label.setText(text)
        self.status_label.setStyleSheet(f"color:{fg};")
        self.status_detail.setText(detail)
        self.status_detail.setStyleSheet(f"color:{fg};")

    def _update_stats(self):
        self.lbl_inspected.setText(f"{self.engine.total_inspected:,}")
        self.lbl_pass.setText(f"{self.engine.total_pass:,}")
        self.lbl_fail.setText(f"{self.engine.total_fail:,}")
        self.lbl_passrate.setText(f"{self.engine.pass_rate:.1f}%")

    def _update_defect_bars(self):
        max_count = max(self.engine.defect_counts.values(), default=1)
        for cls, (_, bar, count_lbl) in self.defect_bars.items():
            count = self.engine.defect_counts.get(cls, 0)
            bar.setValue(int((count / max(max_count, 1)) * 100))
            count_lbl.setText(str(count))

    def _add_log_row(self, entry):
        self.log_table.insertRow(0)
        self.log_table.setItem(0, 0, QTableWidgetItem(entry.timestamp))
        si = QTableWidgetItem(entry.status)
        si.setForeground(Qt.red if entry.status == "FAIL" else Qt.darkGreen)
        self.log_table.setItem(0, 1, si)
        self.log_table.setItem(0, 2, QTableWidgetItem(entry.defects))
        self.log_table.setItem(0, 3, QTableWidgetItem(
            f"{entry.max_conf:.2f}" if entry.max_conf > 0 else "—"))
        while self.log_table.rowCount() > 200:
            self.log_table.removeRow(self.log_table.rowCount() - 1)

    def _update_status_bar(self, msg):
        self.status_bar.showMessage(f"  🟢  {msg}")

    def _on_cam_error(self, msg):
        self._update_status_bar(f"⚠️  {msg}")

    def closeEvent(self, event):
        if self.cam_thread:
            self.cam_thread.stop()
            self.cam_thread.wait(3000)
        event.accept()