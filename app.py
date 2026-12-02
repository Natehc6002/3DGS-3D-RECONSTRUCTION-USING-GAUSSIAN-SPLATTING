from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from frontend.main_window import MainWindow

from core.gpu import prefer_discrete_gpu


def main() -> int:
    gpu_status = prefer_discrete_gpu()
    app = QApplication(sys.argv)
    app.setApplicationName("3DGS Studio")
    app.setOrganizationName("3DGS Studio Team")
    window = MainWindow()
    window.workspace.append_output(gpu_status + "\n")
    window.show()
    return app.exec()
    app = QApplication(sys.argv)
    app.setApplicationName("3DGS Studio")
    app.setOrganizationName("3DGS Studio Team")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
