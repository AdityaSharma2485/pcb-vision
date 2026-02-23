"""
PCB Vision v1.0 — Inspection Logic
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
from app.config import CLASS_THRESHOLDS, DEFAULT_CONF, LINE_STOP_THRESHOLD, LINE_STOP_WINDOW


@dataclass
class Detection:
    class_name: str
    confidence: float
    bbox: tuple


@dataclass
class InspectionResult:
    status: str
    defects: list = field(default_factory=list)
    max_conf: float = 0.0
    message: str = ""


class InspectionEngine:
    def __init__(self):
        self.history = deque(maxlen=LINE_STOP_WINDOW)
        self.total_inspected = 0
        self.total_pass = 0
        self.total_fail = 0
        self.defect_counts = {}
        self.line_stopped = False
        self.stop_window = LINE_STOP_WINDOW
        self.stop_threshold = LINE_STOP_THRESHOLD

    def inspect(self, raw_detections, global_conf=DEFAULT_CONF):
        if not raw_detections:
            result = InspectionResult("PASS", [], 0.0, "NO DEFECTS FOUND")
            self._record(result)
            return result

        confirmed = []
        for det in raw_detections:
            cls_thresh = CLASS_THRESHOLDS.get(det.class_name, DEFAULT_CONF)
            effective = max(cls_thresh, global_conf)
            if det.confidence >= effective:
                confirmed.append(det)

        if not confirmed:
            result = InspectionResult(
                "PASS", [], max(d.confidence for d in raw_detections),
                "PASS (below threshold)"
            )
            self._record(result)
            return result

        max_conf = max(d.confidence for d in confirmed)
        names = list({d.class_name for d in confirmed})
        result = InspectionResult("FAIL", confirmed, max_conf, f"DEFECT: {', '.join(names)}")
        self._record(result)
        return result

    def _record(self, result):
        self.total_inspected += 1
        self.history.append(result.status)
        if result.status == "PASS":
            self.total_pass += 1
        else:
            self.total_fail += 1
            for det in result.defects:
                self.defect_counts[det.class_name] = self.defect_counts.get(det.class_name, 0) + 1
        recent_fails = list(self.history).count("FAIL")
        self.line_stopped = recent_fails >= self.stop_threshold

    @property
    def pass_rate(self):
        if self.total_inspected == 0:
            return 100.0
        return (self.total_pass / self.total_inspected) * 100.0

    def reset(self):
        self.history.clear()
        self.total_inspected = 0
        self.total_pass = 0
        self.total_fail = 0
        self.defect_counts = {}
        self.line_stopped = False