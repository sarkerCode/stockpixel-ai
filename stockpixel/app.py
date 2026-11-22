"""Application bootstrap and Qt lifecycle management."""

import sys
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from stockpixel.config import APP_NAME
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
    return app


def main() -> int:
    """Application entry point."""
    logger.info(f"Starting {APP_NAME}...")
    app = create_application()
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
