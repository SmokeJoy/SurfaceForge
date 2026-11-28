"""Entry point for SurfaceForge Studio v0.2 Alpha."""

from __future__ import annotations

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication
from desktop.logging_utils import setup_studio_logging
from desktop.main_window import MainWindow
from desktop.project_io import StudioProject


def main(argv: list[str] | None = None) -> int:
    logger = setup_studio_logging()
    args = argv if argv is not None else sys.argv[1:]
    app = QApplication.instance() or QApplication(sys.argv)
    icon_p = ROOT / "desktop" / "assets" / "surfaceforge_icon.ico"
    if not icon_p.is_file():
        icon_p = ROOT / "desktop" / "assets" / "surfaceforge_icon.png"
    if icon_p.is_file():
        app.setWindowIcon(QIcon(str(icon_p)))

    proj = None
    demo_pub = ROOT / "examples" / "demo_curved_shell_8slot.sfproj.json"
    if args and Path(args[0]).is_file():
        proj = StudioProject.load(args[0])
    elif demo_pub.is_file():
        proj = StudioProject.load(demo_pub)

    logger.info("Avvio SurfaceForge Studio v0.2 Alpha (project=%s)", proj.name if proj else "default")
    win = MainWindow(initial_project=proj)
    win.show()
    if os.environ.get("SURFACEFORGE_NO_EXEC") == "1":
        return 0
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
