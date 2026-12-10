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

    import uuid

    org = "StockPixelTest" + uuid.uuid4().hex[:8]
    monkeypatch.setenv("STOCKPIXEL_SETTINGS_ORG", org)
    yield
    QSettings(org, "StockPixelAI").clear()

SLOW_TESTS = {
    "test_waifu2x_2x_upscale",
    "test_waifu2x_tiled_upscale",
    "test_waifu2x_4x_upscale",
    "test_waifu2x_5x_upscale",
    "test_waifu2x_dual_pass_models",
    "test_waifu2x_banded_pass_matches_full_pass",
    "test_waifu2x_5x_alpha_and_no_dark_halo",
    "test_batch_worker_sequential_execution",
    "test_batch_worker_error_recovery",
    "test_batch_worker_png_adobe_preset",
    "test_batch_worker_oversize_png_warning",
}


def pytest_collection_modifyitems(items):
    for item in items:
        if item.name in SLOW_TESTS:
            item.add_marker(pytest.mark.slow)
