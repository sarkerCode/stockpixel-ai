# AGENTS.md - Permanent Guidelines for AI Coding Agents

> **CRITICAL DIRECTIVE**: Every AI agent working on this repository MUST read and adhere strictly to this document and `PROJECT_STATUS.md` before reading, writing, or modifying any code. Do not overwrite user instructions or alter established architectural decisions without explicit user confirmation.

---

## 1. Project Overview & Objective

**StockPixel AI** is a professional, lightweight, completely offline Windows desktop application designed specifically for **Microstock Contributors** (Adobe Stock, Shutterstock, Freepik, Creative Market, Etsy).

Its core purpose is to upscale low-resolution JPG/PNG line art and black-and-white raster illustrations to high resolutions while preserving fine artistic detail, eliminating compression artifacts, and improving edge sharpness. Microstock contributors frequently prepare these upscaled raster files for vector tracing in Adobe Illustrator to generate editable `.ai` and `.eps` vector artwork.

### Target Artworks:
- Black and White Line Art
- Coloring Book Illustrations
- Botanical & Ink Drawings
- Solid & Botanical Silhouettes (Animals, Birds, Humans, Clipart)
- Vintage Engraving Artwork
- Monochrome Art for Adobe Illustrator Image Trace

---

## 2. Hardware Constraints & Target Profile

The software must run reliably on modest consumer hardware:
- **OS**: Windows 10 / 11 (64-bit)
- **CPU**: Dual-Core / Quad-Thread (e.g., Intel Core i5-3210M @ 2.50 GHz)
- **RAM**: 8.00 GB (must keep RAM usage strictly below 2 GB during inference)
- **GPU**: Integrated Graphics only (Intel HD Graphics 4000, 32 MB VRAM)
- **Storage**: Standard SATA / NVMe SSD
- **CUDA / Dedicated GPU**: **STRICTLY FORBIDDEN**. Must run purely on CPU via ONNX Runtime CPU.

### Performance & Memory Rules:
1. **Never load all batch images into RAM simultaneously.** Images must be processed strictly sequentially (one-by-one).
2. **Tile-based Processing**: Divide high-resolution images into overlapping tiles during AI inference to prevent Out-Of-Memory (OOM) crashes. Blend tile edges cleanly.
3. **Explicit Memory Release**: Force garbage collection (`gc.collect()`) and delete intermediate NumPy arrays / Pillow image instances after each image completes.
4. **Non-blocking GUI**: Heavy processing (AI inference, image I/O, vectorization) must ALWAYS run on separate background threads (`QThread`). The UI event loop must remain 100% responsive at 60 FPS.
5. **No False Benchmarks**: Never guarantee processing speeds without running benchmarks on target hardware.

---

## 3. Technology Stack

| Component | Technology | Version / Specification |
| :--- | :--- | :--- |
| **Language** | Python | 3.11+ (64-bit) |
| **Desktop GUI** | PySide6 | 6.6+ (Qt for Python) |
| **AI Runtime** | ONNX Runtime CPU | `onnxruntime` (CPU execution provider only) |
| **Image Loading/Export** | Pillow (PIL) | Modern Pillow (ICC profile & EXIF preservation) |
| **Image Processing** | OpenCV (`opencv-python-headless`) | Edge enhancement, tile stitching, filtering |
| **Array Computing** | NumPy | Tensor preprocessing and normalization |
| **Line Art Upscaler** | Waifu2x (ONNX) | Pretrained line-art model (upconv_7_anime_style_art_rgb or cunet) |
| **Testing** | Pytest | Unit and integration testing |
| **Packaging** | PyInstaller | Single-folder / standalone Windows `.exe` bundle |
| **Optional Vector** | Potrace | Bitmap-to-vector path tracing for True EPS |

---

## 4. Software Architecture Rules

Adopt a strictly decoupled, modular architecture. Avoid monolithic script files.

```
StockPixel-AI/
├── AGENTS.md                  # Permanent agent instructions
├── PROJECT_STATUS.md          # Real-time progress tracker
├── requirements.txt           # Production dependencies
├── requirements-dev.txt       # Development & testing dependencies
├── run.py                     # Entry point
├── stockpixel/                # Main application package
│   ├── __init__.py
│   ├── app.py                 # QApplication setup & lifecycle
│   ├── config.py              # Central constants, default settings, colors
│   ├── ui/                    # PySide6 presentation layer
│   │   ├── __init__.py
│   │   ├── main_window.py     # Main application window
│   │   ├── components/        # Isolated UI components
│   │   │   ├── header.py
│   │   │   ├── settings_panel.py
│   │   │   ├── queue_table.py
│   │   │   ├── action_bar.py
│   │   │   └── progress_section.py
│   │   ├── preview_dialog.py  # Lightweight before/after comparison
│   │   └── styles.py          # Centralized QSS styling
│   ├── core/                  # Application business logic
│   │   ├── __init__.py
│   │   ├── queue_manager.py   # Queue state, validation, deduplication
│   │   ├── batch_processor.py # Batch coordinator
│   │   ├── worker.py          # QThread worker for async execution
│   │   ├── exporter.py        # Safe file export (naming, formats, metadata)
│   │   └── quality_checker.py # Microstock compliance validation (Adobe Stock 4 MP)
│   ├── engine/                # AI inference & image processing
│   │   ├── __init__.py
│   │   ├── onnx_engine.py     # ONNX Runtime CPU inference session
│   │   ├── waifu2x.py         # Waifu2x line art inference & tiling pipeline
│   │   ├── post_process.py    # Line art, silhouette, illustration post-processing
│   │   ├── image_utils.py     # Format conversion, color space, padding
│   │   └── models/            # Bundled ONNX models & license manifests
│   ├── vector/                # Phase 06: Vector Conversion (Optional module)
│   │   ├── __init__.py
│   │   ├── binarizer.py       # Grayscale thresholding
│   │   ├── potrace_wrapper.py # Vector tracing engine
│   │   └── eps_exporter.py    # Illustrator-compatible vector EPS output
│   └── utils/                 # General utilities
│       ├── __init__.py
│       ├── logger.py          # Centralized logging
│       └── system_info.py     # RAM and CPU core detection
└── tests/                     # Pytest suite
```

### Architectural Principles:
1. **Separation of Concerns**: UI components never do file I/O or AI inference directly. They communicate via signals and slots with the `core` layer.
2. **Pure Functions for Image Logic**: Image manipulation utilities in `engine/` must be pure or class-encapsulated functions, easily unit-testable without launching Qt.
3. **No Circular Imports**: Keep module dependencies unidirectional: `ui` -> `core` -> `engine` -> `utils`.
4. **Graceful Degradation**: If an AI model fails or a file is corrupted, the application must catch the exception, mark that specific item as `Failed`, and continue batch processing without crashing.

---

## 5. Coding Standards & Naming Conventions

- **PEP 8 Compliance**: Enforce 4-space indentation, clear variable names, and line lengths up to 100 characters.
- **Type Annotations**: Use Python typing (`from typing import List, Dict, Optional, Tuple, Union`) on all function signatures and return types.
- **Docstrings**: Google or Sphinx docstring style for all public classes, methods, and functions.
- **Naming Conventions**:
  - Modules & Packages: `lowercase_with_underscores.py`
  - Classes: `PascalCase` (e.g., `QueueManager`, `OnnxEngine`)
  - Functions & Variables: `snake_case` (e.g., `upscale_tile`, `output_path`)
  - Constants: `UPPER_SNAKE_CASE` (e.g., `DEFAULT_TILE_SIZE`, `COLOR_PRIMARY`)
  - Signals: `snake_case` with verb or past participle (e.g., `file_processed`, `progress_updated`)

---

## 6. Offline & Model Licensing Requirements

1. **Strictly 100% Offline**: The application must not contact any remote server, cloud API, or telemetry endpoint during normal runtime.
2. **AI Model Integrity & Legitimacy**:
   - Model files (`.onnx`) must be physically packaged or local.
   - Do not invent model URLs.
   - Only use models with clear open-source licenses compatible with redistribution (e.g., MIT, BSD, Apache 2.0).
   - Document model sources, commit hashes, license files, and authors inside `stockpixel/engine/models/README.md`.
3. **No Fake AI Upscaling**: Never pass an OpenCV bicubic resize off as AI upscaling. Traditional filters may preprocess or postprocess, but the core enhancement must come from a verified neural network.

---

## 7. UI / UX Design System

- **Framework**: PySide6 with Qt Stylesheets (QSS).
- **Theme Palette**:
  - Primary Brand: `#0EA5E9` (Sky Blue)
  - Primary Hover: `#0284C7`
  - Background Window: `#F1F5F9` (Clean Modern Slate)
  - Surface / Card: `#FFFFFF` (Pure White)
  - Text Primary: `#0F172A` (Slate 900)
  - Text Secondary: `#64748B` (Slate 500)
  - Border: `#E2E8F0` (Slate 200)
  - Success: `#16A34A` (Green 600)
  - Error: `#DC2626` (Red 600)
- **Ergonomics**:
  - Consistent 8px grid system for padding and margins.
  - Clear visual feedback on hover, press, and disabled states.
  - Large drag-and-drop target zone.
  - Native Windows look and feel with high-DPI scaling enabled.

---

## 8. Error Handling & Testing Rules

1. **Robust Validation**: Before attempting processing, validate file existence, image readability, headers, non-zero dimensions, and supported extensions (`.jpg`, `.jpeg`, `.png`, `.webp`).
2. **Safe Output Handling**:
   - Never overwrite user original files.
   - If an output file with the target name exists, append `_1`, `_2`, etc., or follow safe conflict resolution.
3. **Automated Testing**:
   - Run `pytest` regularly.
   - Maintain minimum test coverage across: image loading, queue additions, deduplication, format export, ONNX inference sanity, and cancellation logic.
   - Never mark tasks complete in `PROJECT_STATUS.md` without running verification tests.

---

## 9. Git and Commit Guidelines

- Work in small, focused increments aligned with project phases.
- Never commit virtual environments (`venv`), model binaries exceeding Git limits, temporary output images, or OS metadata.
- Follow Conventional Commits format:
  - `feat: <description>`
  - `fix: <description>`
  - `refactor: <description>`
  - `test: <description>`
  - `docs: <description>`
  - `chore: <description>`
- Always provide the user with the git commit message after completing each phase so the user can commit.

---

## 10. Rules for Updating `PROJECT_STATUS.md`

- Update `PROJECT_STATUS.md` immediately upon completing any milestone, phase, or meaningful architectural task.
- Document exact files created, dependencies installed, test results, and next actions.
- Keep `PROJECT_STATUS.md` and `AGENTS.md` perfectly synchronized with repository reality.

---

## 11. Performance & Quality Workflow

- Benchmark before and after engine changes on target hardware using
  scripts/bench.py (smoke tier minimum); record numbers in PROJECT_STATUS.md.
- Tiling or stitching changes require seam-equivalence tests against a
  single-tile reference.
- Quality-affecting changes (models, resamplers, tile skips, quantization)
  require ground-truth PSNR or visual crop checks. Exact-uniform tile skip
  is approved (identity within 1 LSB, measured); epsilon-range skips are not.
- Memory budget: process peak working set under 2 GB on the 8 GB target at
  the 70 MP stock ceiling; measure in a fresh subprocess via
  PeakWorkingSetSize, never tracemalloc alone.
- Dead code: unreachable UI features are removed together with backend,
  tests and packaging references in a single commit.
- Commits: provide per-phase commit messages for the user to run (Section
  9), unless the user explicitly asks the agent to commit.
