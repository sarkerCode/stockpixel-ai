# PROJECT_STATUS.md - StockPixel AI Development Tracker

Last Updated: 2026-11-22

---

## 1. Project Overview

**StockPixel AI** is a professional, lightweight, completely offline desktop application for Windows, engineered to upscale low-resolution line art, engravings, ink drawings, and monochrome raster illustrations for Microstock contributors (Adobe Stock, Freepik, Shutterstock, Etsy, etc.). It prepares high-fidelity raster assets ready for vector tracing and EPS generation.

- **Primary Target Audience**: Microstock vector artists & illustrators
- **Target OS**: Windows 10 / 11 (64-bit)
- **Target Hardware**: Intel Core i5-3210M @ 2.50 GHz, 8 GB RAM, Intel HD Graphics 4000 (No CUDA / No Dedicated GPU)

---

## 2. Current Development Phase

**Phase 02: Image Management (COMPLETED) ➔ Ready for Phase 03: AI Engine Integration**

---

## 3. Phase Breakdown & Status Summary

| Phase | Description | Status | Completion Date |
| :--- | :--- | :--- | :--- |
| **Phase 00** | Project Inspection, Environment Setup & Planning | **Completed** | 2026-11-22 |
| **Phase 01** | UI Foundation (PySide6 Main Window, Central Styling) | **Completed** | 2026-11-22 |
| **Phase 02** | Image Management (Queue, Validation, Drag & Drop) | **Completed** | 2026-11-22 |
| **Phase 03** | AI Engine Integration (Waifu2x ONNX, CPU Inference, Tiling) | **Next Up** | - |
| **Phase 04** | Batch Processing & Multi-Format Export (JPG, PNG) | Pending | - |
| **Phase 05** | Line Art Quality, Contrast & Artifact Optimization | Pending | - |
| **Phase 06** | True Vector EPS Converter (Potrace Integration) | Pending | - |
| **Phase 07** | Windows Packaging (PyInstaller standalone EXE) & Testing | Pending | - |

---

## 4. Completed Tasks

### Phase 00: Environment & Architecture Planning
- [x] Initial hardware inspection and constraint verification (Intel Core i5-3210M, 8 GB RAM, Intel HD 4000).
- [x] Automated installation and verification of **Python 3.11.9** (64-bit).
- [x] Installed essential VS Code extensions (`ms-python.python`, `ms-python.debugpy`, `ms-python.vscode-pylance`, `ms-python.vscode-python-envs`).
- [x] Created isolated virtual environment (`.venv`) and installed all core dependencies (`PySide6`, `Pillow`, `numpy`, `onnxruntime`, `opencv-python-headless`, `pytest`, `pyinstaller`).
- [x] Created comprehensive `.gitignore` preventing commit of virtual environments, cache, and binaries.
- [x] Created `AGENTS.md` containing permanent instructions and architecture rules for AI coding assistants.
- [x] Created `PROJECT_STATUS.md` tracking development progress.

### Phase 01: UI Foundation
- [x] Built central application configuration (`stockpixel/config.py`).
- [x] Built centralized modern styling system (`stockpixel/ui/styles.py`) utilizing the prescribed slate & sky-blue color palette.
- [x] Developed modular UI components:
  - Header with branding, app title, and offline badge (`stockpixel/ui/components/header.py`).
  - Settings panel with model, upscale factor (2x, 4x), format, and output folder chooser (`stockpixel/ui/components/settings_panel.py`).
  - Action buttons bar with state management (`stockpixel/ui/components/action_bar.py`).
  - Queue table widget with column formatting and drag-and-drop support (`stockpixel/ui/components/queue_table.py`).
  - Progress section with progress bar, counter badges, and status message (`stockpixel/ui/components/progress_section.py`).
- [x] Assembled `MainWindow` (`stockpixel/ui/main_window.py`) and bootstrap entry point (`run.py`, `stockpixel/app.py`).

### Phase 02: Image Management
- [x] Built `QueueManager` and `ImageItem` dataclass (`stockpixel/core/queue_manager.py`).
- [x] Implemented multi-format validation for JPG, JPEG, PNG, and WebP (rejection of zero-byte, corrupt, or non-image files).
- [x] Implemented file deduplication lookup to prevent adding identical images multiple times.
- [x] Integrated directory scanning (`add_directory`) with recursive option.
- [x] Connected UI signals: file selection dialog, directory chooser, drag-and-drop table, selection removal, and queue clear.

---

## 5. Automated Test Suite Results

Test runner: `pytest` in `.venv`  
Command: `.\.venv\Scripts\python.exe -m pytest -v`  
Result: **13 passed in 0.50s**

- `tests/test_queue_manager.py::test_add_valid_images` ➔ **PASSED**
- `tests/test_queue_manager.py::test_deduplication` ➔ **PASSED**
- `tests/test_queue_manager.py::test_reject_unsupported_extension` ➔ **PASSED**
- `tests/test_queue_manager.py::test_reject_corrupt_or_empty_image` ➔ **PASSED**
- `tests/test_queue_manager.py::test_add_directory` ➔ **PASSED**
- `tests/test_queue_manager.py::test_remove_items` ➔ **PASSED**
- `tests/test_queue_manager.py::test_clear_queue` ➔ **PASSED**
- `tests/test_ui_components.py::test_main_window_structure` ➔ **PASSED**
- `tests/test_ui_components.py::test_main_window_queue_integration` ➔ **PASSED**
- `tests/test_ui_components.py::test_settings_panel_defaults` ➔ **PASSED**
- `tests/test_ui_components.py::test_queue_table_columns_and_status` ➔ **PASSED**
- `tests/test_ui_components.py::test_action_bar_state` ➔ **PASSED**
- `tests/test_ui_components.py::test_progress_section_updates` ➔ **PASSED**

---

## 6. Current Architecture & Structure

```
StockPixel-AI/
├── .gitignore
├── AGENTS.md
├── PROJECT_STATUS.md
├── requirements.txt
├── requirements-dev.txt
├── run.py
├── stockpixel/
│   ├── __init__.py
│   ├── app.py
│   ├── config.py
│   ├── ui/
│   │   ├── __init__.py
│   │   ├── main_window.py
│   │   ├── styles.py
│   │   └── components/
│   │       ├── __init__.py
│   │       ├── header.py
│   │       ├── settings_panel.py
│   │       ├── queue_table.py
│   │       ├── action_bar.py
│   │       └── progress_section.py
│   ├── core/
│   │   ├── __init__.py
│   │   └── queue_manager.py
│   ├── engine/
│   │   └── models/
│   └── utils/
│       ├── __init__.py
│       └── logger.py
└── tests/
    ├── __init__.py
    ├── conftest.py
    ├── test_queue_manager.py
    └── test_ui_components.py
```

---

## 7. Installed Dependencies & Tools

- **Python Version**: 3.11.9 (64-bit)
- **Virtual Environment**: `.venv`
- **Key Packages**:
  - `PySide6` 6.8.3
  - `Pillow` 11.1.0
  - `opencv-python-headless` 4.14.0.94
  - `numpy` 2.0.2
  - `onnxruntime` 1.19.2 (CPU execution provider)
  - `pytest` 9.2.0 & `pytest-qt` 4.5.0
  - `pyinstaller` 6.22.3
- **VS Code Extensions**:
  - `ms-python.python`
  - `ms-python.debugpy`
  - `ms-python.vscode-pylance`
  - `ms-python.vscode-python-envs`

---

## 8. Important Technical Decisions

1. **CPU-Only Execution**: Zero CUDA / NVIDIA requirement. ONNX Runtime CPU is bundled and tuned to run within the 8 GB RAM and dual-core i5 hardware limits.
2. **Memory Safety**: `QueueManager` uses lightweight Pillow metadata extraction without loading uncompressed full-res pixel arrays into RAM during queue population.
3. **Decoupled Architecture**: Modular components communicating through Qt signals and slots; UI, business logic, and image utilities maintain strict separation.
4. **Automated Headless Testing**: Configured `pytest` with `QT_QPA_PLATFORM=offscreen` to allow fast CI/local test runs without spawning physical desktop windows.

---

## 9. Next Development Task

**Phase 03: AI Engine Integration**
- Integrate pretrained Waifu2x Line Art ONNX model.
- Implement ONNX Runtime CPU inference wrapper (`stockpixel/engine/onnx_engine.py`).
- Implement tile-based processing with overlap blending to preserve memory (`stockpixel/engine/waifu2x.py`).
- Support 2x and 4x upscaling passes.
- Test and benchmark inference on CPU with sample line art.
