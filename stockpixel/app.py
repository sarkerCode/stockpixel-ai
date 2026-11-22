"""Application bootstrap and Qt lifecycle management."""

import sys
from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from stockpixel.config import APP_NAME, ASSETS_DIR
from stockpixel.ui.main_window import MainWindow
from stockpixel.ui.styles import APPLICATION_STYLESHEET
from stockpixel.utils.logger import logger


def create_application() -> QApplication:
    """Creates and configures the QApplication instance with centralized styles."""
    # Ensure high DPI attributes
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setStyleSheet(APPLICATION_STYLESHEET)

    # Set window / taskbar icon
    icon_path = ASSETS_DIR / "icon.png"
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))

    return app


def main() -> int:
    """Application entry point."""
    logger.info(f"Starting {APP_NAME}...")
    app = create_application()
    window = MainWindow()

    # Smoke test mode for CI or packaged bundle verification
    if "--test" in sys.argv:
        logger.info(f"{APP_NAME} UI & components initialized successfully in test mode.")
        return 0

    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
