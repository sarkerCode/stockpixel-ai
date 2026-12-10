"""Pytest configuration and shared fixtures."""

import os
import pytest

# Ensure headless Qt operation in test environments
os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PySide6.QtWidgets import QApplication


@pytest.fixture(scope="session")
def qapp():
    """Provides a singleton QApplication instance for the test session."""
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


@pytest.fixture(autouse=True)
def _qsettings_sandbox(qapp, tmp_path, monkeypatch):
    """Isolates QSettings persistence per test (fresh temp registry path)."""
    from PySide6.QtCore import QSettings

    monkeypatch.setenv("STOCKPIXEL_SETTINGS_ORG", "StockPixelTest")
    base = str(tmp_path / "qsettings")
    QSettings.setPath(QSettings.NativeFormat, QSettings.UserScope, base)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, base)
    yield
