"""
PCB Vision v1.0 — Defect Logger & CSV Export
"""
from __future__ import annotations
import csv
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path
from app.config import EXPORT_DIR


@dataclass
class LogEntry:
    timestamp: str
    status: str
    defects: str
    max_conf: float
    num_defects: int


class DefectLogger:
    def __init__(self):
        self.entries = []
        EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    def log(self, status, defect_names, max_conf):
        entry = LogEntry(
            timestamp=datetime.now().strftime("%H:%M:%S"),
            status=status,
            defects=", ".join(defect_names) if defect_names else "—",
            max_conf=round(max_conf, 3),
            num_defects=len(defect_names),
        )
        self.entries.append(entry)
        return entry

    def export_csv(self):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = EXPORT_DIR / f"inspection_report_{ts}.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Timestamp", "Status", "Defects", "Max Confidence", "Num Defects"])
            for e in self.entries:
                writer.writerow([e.timestamp, e.status, e.defects, e.max_conf, e.num_defects])
        return path

    def clear(self):
        self.entries.clear()

    @property
    def count(self):
        return len(self.entries)