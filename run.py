"""
PCB Vision v1.0 — Industrial PCB Defect Detection System
==========================================================
Entry point for the PyQt5 desktop application.

Usage:
    python app.py
"""
import sys
from PyQt5.QtWidgets import QApplication
from PyQt5.QtGui import QFont
from app.main_window import MainWindow


def main() -> None:
    application = QApplication(sys.argv)

    # Light theme with clean industrial font
    application.setFont(QFont("Segoe UI", 10))
    application.setStyle("Fusion")

    window = MainWindow()
    window.show()

    sys.exit(application.exec_())


if __name__ == "__main__":
    main()