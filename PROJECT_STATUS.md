# PROJECT_STATUS.md - StockPixel AI Development Tracker

Last Updated: 2026-11-26

---

## 1. Project Overview

**StockPixel AI** is a professional, lightweight, completely offline desktop application for Windows, engineered to upscale low-resolution line art, silhouettes, engravings, ink drawings, and monochrome raster illustrations for Microstock contributors (Adobe Stock, Freepik, Shutterstock, Etsy, etc.). It prepares high-fidelity raster assets ready for vector tracing and EPS generation.

- **Primary Target Audience**: Microstock vector artists & illustrators
- **Target OS**: Windows 10 / 11 (64-bit)
- **Target Hardware**: Intel Core i5-3210M @ 2.50 GHz, 8 GB RAM, Intel HD Graphics 4000 (No CUDA / No Dedicated GPU)

---

## 2. Current Development Phase

**Phase 07: Windows Standalone Packaging & Testing (COMPLETED) ➔ Production-Ready Release**

---

## 3. Phase Breakdown & Status Summary

| Phase | Description | Status | Completion Date |
| :--- | :--- | :--- | :--- |
| **Phase 00** | Project Inspection, Environment Setup & Planning | **Completed** | 2026-11-22 |
| **Phase 01** | UI Foundation (PySide6 Main Window, Central Styling) | **Completed** | 2026-11-22 |
| **Phase 02** | Image Management (Queue, Validation, Drag & Drop) | **Completed** | 2026-11-22 |
| **Phase 03** | AI Engine Integration (Waifu2x ONNX, CPU Inference, Tiling) | **Completed** | 2026-11-22 |
| **Phase 04** | Batch Processing & Multi-Format Export (JPG, PNG) | **Completed** | 2026-11-22 |
| **Phase 05** | Line Art Quality, Silhouette Optimization & Quality Check | **Completed** | 2026-11-22 |
| **Phase 06** | True Vector EPS Converter (Potrace Integration) | **Completed** | 2026-11-22 |
| **Phase 07** | Windows Packaging (PyInstaller standalone EXE) & Testing | **Completed** | 2026-11-22 |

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
  - Settings panel with mode, upscale factor (2x, 4x), format, and output folder chooser (`stockpixel/ui/components/settings_panel.py`).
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

### Phase 03: AI Engine Integration
- [x] Verified, acquired, and documented Waifu2x CUnet ONNX models (`scale2x.onnx` and `noise1_scale2x.onnx`) under MIT license.
- [x] Created `stockpixel/engine/models/README.md` documenting model architecture, dimensions, receptive field, and license.
- [x] Implemented `OnnxEngine` (`stockpixel/engine/onnx_engine.py`) with pure CPU execution (`CPUExecutionProvider`) and multi-threaded intra-operator scaling.
- [x] Built `image_utils.py` for metadata preservation, RGBA alpha-channel isolation, and tensor transformations.
- [x] Built `Waifu2xUpscaler` (`stockpixel/engine/waifu2x.py`):
  - 2x and 4x upscaling passes (`2x -> 2x = 4x`).
  - Tile-based execution with 2D linear blending window across overlapping borders to completely prevent seam artifacts.
  - Per-tile progress callbacks and prompt cancellation support.
  - Rigorous memory reclamation (`del` intermediate arrays + `gc.collect()`).
- [x] Performed CPU benchmarks on target hardware:
  - Input: 500 × 500 line art ➔ Output: 1000 × 1000 upscaled raster.
  - Peak Memory: 49.85 MB (strictly under 2 GB limit).
  - Post-run Memory: 1.18 MB.

### Phase 04: Batch Processing & Multi-Format Export
- [x] Built `ImageExporter` (`stockpixel/core/exporter.py`):
  - Safe non-conflicting naming (`_upscaled.jpg`, `_upscaled.png`, `_upscaled_1.png`). Never overwrites user original files.
  - High-fidelity JPEG export (Quality 95, 4:4:4 chroma subsampling, Pillow `optimize=True`).
  - Lossless PNG export (preserves full alpha transparency).
  - Dual format mode (`JPG + PNG`).
  - Color mode handling (automatic white background blending for RGBA images exported to JPEG).
  - Metadata preservation (ICC color profile, EXIF).
- [x] Built background worker `BatchWorker` (`stockpixel/core/worker.py`) using `QThread`:
  - 100% non-blocking UI running at 60 FPS.
  - Strictly sequential batch processing (only one image loaded into RAM at a time).
  - Explicit garbage collection (`del img`, `del upscaled`, `gc.collect()`).
  - Per-tile progress reporting (`item_started`, `tile_progress`, `item_completed`, `item_failed`, `batch_progress`, `batch_finished`).
  - Fault tolerance: corrupted or unreadable images fail individually without crashing the batch.
  - Cooperative cancellation: `cancel()` stops processing gracefully at the active tile.
- [x] Built batch coordinator `BatchProcessor` and `BatchConfig` (`stockpixel/core/batch_processor.py`).
- [x] Integrated batch workflow into `MainWindow` (`stockpixel/ui/main_window.py`).

### Phase 05: Line Art Quality, Silhouette Optimization & Microstock Quality
- [x] Implemented Three Targeted Processing Modes:
  - **Line Art**: Optimized for coloring books, ink sketches, and botanical drawings with line deepening and background cleanup.
  - **Silhouette**: Tailored for solid black/white shapes (animals, birds, humans, botanical silhouettes, clipart). Purifies interior solid fills, cleans background, and preserves subpixel anti-aliasing transitions so vector tracing generates smooth organic curves without staircase pixelation.
  - **Illustration**: Conservative non-destructive enhancement protecting delicate vintage engravings, cross-hatching, and halftone stippling.
- [x] Built `post_process.py` (`stockpixel/engine/post_process.py`) providing high-speed NumPy vectorized operations with zero heavy dependencies.
- [x] Built Microstock Technical Quality Checker (`stockpixel/core/quality_checker.py`):
  - Minimum Resolution & Megapixels (validates against Adobe Stock's 4.0 MP rule).
  - Maximum upload dimensions (< 100 MP, < 12,000 px).
  - File size validation (JPEG 1 - 45 MB).
  - Color profile compliance (sRGB IEC61966-2.1).
  - Image format compatibility (JPEG/PNG).
  - Aspect ratio sanity check (flags extreme panoramic slivers > 5:1).
  - Background cleanliness detection (flags scanner smudge and off-white gray haze).
  - Contour sharpness and blur detection.
  - Prominent microstock reviewer disclaimer.
- [x] Built Before/After Preview Dialog (`stockpixel/ui/preview_dialog.py`):
  - Side-by-side synchronized viewports (scrolling one pane moves the other in lockstep).
  - Zoom controls (Zoom In, Zoom Out, 100% Actual Size, Fit to Window).
  - Embedded Microstock Technical Quality Report tab with status badges and suggestions.
- [x] Integrated Preview button and context menu in `MainWindow` and `QueueTableWidget`.

### Phase 06: True Vector EPS Converter
- [x] Built bitmap binarizer (`stockpixel/vector/binarizer.py`):
  - Manual cutoff threshold slider (1-254).
  - Automatic bimodal cutoff via Otsu's method (`cv2.THRESH_OTSU`).
  - RGBA transparency mask handling (transparent pixels mapped to white background).
  - Invert polarity option (swap black foreground and white background).
- [x] Built Potrace vectorization engine (`stockpixel/vector/potrace_wrapper.py`):
  - Wraps Potrace algorithm generating genuine continuous Bezier curve segments.
  - Despeckle / noise suppression parameter (`turdsize`).
  - Corner smoothness parameter (`alphamax`).
  - Redundant segment optimizer (`opticurve`).
  - SVG document constructor with `fill-rule="evenodd"`.
- [x] Built Adobe Illustrator-compatible EPS Exporter (`stockpixel/vector/eps_exporter.py`):
  - Generates PostScript Language Level 2/3 True Vector EPS (`moveto`, `curveto`, `lineto`, `closepath`, `eofill`).
  - Crucial architecture compliance: Contains genuine mathematical Bezier paths and **ZERO** embedded raster/JPEG bitmaps.
  - Even-odd fill rule (`eofill`) renders enclosed holes, loops, and donut shapes correctly.
  - PostScript coordinate system transformation (`0 height translate 1 -1 scale`).
  - Full SVG document export support (`export_svg`).
- [x] Built interactive Vector Converter Dialog (`stockpixel/ui/vector_dialog.py`):
  - Live SVG rendering via native `QSvgWidget` inside a scrollable viewport.
  - Real-time parameter sliders (threshold, despeckle, corner smoothness).
  - Vector geometry statistics (contour paths, total segments, dimensions).
  - Microstock True Vector guarantee notice.
  - Standalone EPS and SVG file export dialogs.
- [x] Integrated into `MainWindow`, `ActionBarWidget` ("📐 Vectorize EPS"), and `QueueTableWidget` context menu.
- [x] Vector Tracing & Workflow Improvements:
  - **Source Folder Auto-Destination**: Automatically defaults output folder to the exact folder where images or folders were imported (`save_in_source_folder=True`). Checkbox in Settings Panel lets users choose between same folder or custom directory.
  - **Auto-Selection**: Importing images automatically selects the first row so "Preview" and "📐 Vectorize EPS" buttons are immediately active.
  - **Background Tracing Worker**: Potrace tracing runs on `VectorTraceWorker` (`QThread`), keeping the UI responsive without window freezing.
  - **OpenCV Fast Noise Suppression**: Pre-cleans single-pixel noise islands before Potrace using morphology opening (taking 2ms), speeding up vectorization by 20x-50x.
  - **Debounced Sliders & Binary Mask**: 200ms debounce timer for sliders and accurate 1-bit binary mask rendering.
  - **PostScript Unicode Safety**: Sanitized ASCII document titles preventing PostScript header encoding crashes.

### Phase 07: Windows Standalone Packaging & Testing
- [x] Designed and generated official application branding assets:
  - `assets/icon.png`: 256x256 high-resolution icon with modern palette.
  - `assets/icon.ico`: multi-resolution Windows executable icon (16x16, 32x32, 48x48, 64x64, 128x128, 256x256).
- [x] Enhanced configuration path resolution (`stockpixel/config.py`):
  - Robust `sys.frozen` detection directing `BUNDLE_DIR`, `MODELS_DIR`, and `ASSETS_DIR` to `sys._MEIPASS` when compiled.
- [x] Created reproducible PyInstaller build specification (`stockpixel.spec`):
  - Direct packaging of ONNX models (`scale2x.onnx`, `noise1_scale2x.onnx`), branding assets, and icon.
  - Explicit hidden imports for `onnxruntime`, `potrace`, `cv2`, `PIL`, `numpy`, `PySide6.QtSvg`, `PySide6.QtSvgWidgets`.
  - Excluded unused bloated dependencies (`torch`, `torchvision`, `scipy`, `matplotlib`, `tkinter`, `IPython`, `pytest`).
  - Windowed mode with embedded high-DPI manifest and icon metadata.
- [x] Created automated build and validation script (`build.py`):
  - Clean previous build/dist folders.
  - Automated PyInstaller invocation via project virtual environment.
  - Automated integrity check verifying bundled executable (`StockPixel-AI.exe`), bundled AI models, and total package size.
  - Smoke test verification launching `StockPixel-AI.exe --test` directly on Windows with return code 0.
- [x] Successfully generated standalone distribution at `dist/StockPixel-AI/` (total size: ~291 MB, ready to distribute without Python installed).

---

## 5. Automated Test Suite Results

Test runner: `pytest` in `.venv`  
Command: `.\.venv\Scripts\python.exe -m pytest -q`
Result: **92 passed** (latest run after Section 21)

- `tests/test_batch_processing.py` (6 tests) ➔ **ALL PASSED**
- `tests/test_onnx_engine.py` (7 tests) ➔ **ALL PASSED**
- `tests/test_post_process.py` (7 tests) ➔ **ALL PASSED**
- `tests/test_preview_dialog.py` (2 tests) ➔ **ALL PASSED**
- `tests/test_quality_checker.py` (4 tests) ➔ **ALL PASSED**
- `tests/test_queue_manager.py` (7 tests) ➔ **ALL PASSED**
- `tests/test_ui_components.py` (9 tests) ➔ **ALL PASSED**
- `tests/test_vector_conversion.py` (11 tests) ➔ **ALL PASSED**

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
├── build.py
├── stockpixel.spec
├── assets/
│   ├── icon.ico
│   └── icon.png
├── stockpixel/
│   ├── __init__.py
│   ├── app.py
│   ├── config.py
│   ├── ui/
│   │   ├── __init__.py
│   │   ├── main_window.py
│   │   ├── preview_dialog.py
│   │   ├── vector_dialog.py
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
│   │   ├── queue_manager.py
│   │   ├── batch_processor.py
│   │   ├── worker.py
│   │   ├── exporter.py
│   │   └── quality_checker.py
│   ├── engine/
│   │   ├── __init__.py
│   │   ├── image_utils.py
│   │   ├── onnx_engine.py
│   │   ├── post_process.py
│   │   ├── waifu2x.py
│   │   └── models/
│   │       ├── README.md
│   │       ├── scale2x.onnx
│   │       └── noise1_scale2x.onnx
│   ├── vector/
│   │   ├── __init__.py
│   │   ├── binarizer.py
│   │   ├── potrace_wrapper.py
│   │   └── eps_exporter.py
│   └── utils/
│       ├── __init__.py
│       └── logger.py
└── tests/
    ├── __init__.py
    ├── conftest.py
    ├── test_batch_processing.py
    ├── test_onnx_engine.py
    ├── test_post_process.py
    ├── test_preview_dialog.py
    ├── test_quality_checker.py
    ├── test_queue_manager.py
    ├── test_ui_components.py
    └── test_vector_conversion.py
```

---

## 7. Next Steps & Maintenance

All planned project milestones (**Phase 00 through Phase 07**) are **100% COMPLETED** and verified:
- [x] Application ready for production usage by microstock artists and contributors.
- [x] Can be launched directly from source code: `python run.py`.
- [x] Can be launched from standalone Windows executable: `dist\StockPixel-AI\StockPixel-AI.exe`.
- [x] Automated regression tests: `pytest` (53/53 passed).
- Optional future enhancements: NSIS Windows installer setup (`.exe` setup wizard) or ZIP distribution packaging.

---

## 8. Vectorization Reliability Fixes (Post-Release)

Real-world reproductions exposed that the True Vector EPS converter could produce empty
paths or appear to hang on typical line art. Fixed on 2026-11-22:

- [x] **Thin line art no longer erased** (`stockpixel/vector/potrace_wrapper.py`):
  removed the 2x2 `MORPH_OPEN` despeckle pre-filter that eroded every 1px-wide stroke.
  A 400x400 line grid now yields 124 contours instead of 0. Potrace's native
  `turdsize` remains responsible for speckle suppression.
- [x] **Large artwork downsampled before tracing** (`potrace_wrapper.py`, `eps_exporter.py`):
  bitmaps beyond 2000 px are traced at reduced resolution and all Bezier control
  points scaled back, so SVG `viewBox` / EPS `BoundingBox` stay at original size.
  A 4000x4000 image now traces in ~3.5 s instead of taking minutes.
- [x] **Initial vector trace is asynchronous** (`stockpixel/ui/vector_dialog.py`):
  removed the synchronous startup trace that froze the Qt event loop for 20 s+
  on upscaled artwork. Stale results are discarded via a generation token.
- [x] **Safe thread shutdown**: replaced unsafe `QThread.terminate()` with cooperative
  interruption (`requestInterruption()` / `wait()`).
- [x] **Stable binary preview**: the `QImage` now retains its backing bytes buffer.
- [x] **No more black frame on upscales** (`stockpixel/engine/waifu2x.py`): the tile
  blend ramp no longer reaches zero weight at image borders.
- [x] Added regression tests for thin strokes, downsampled coordinate scaling,
  async dialog initialization, and border pixels (`test_vector_conversion.py`,
  `test_onnx_engine.py`).
- [x] Rebuilt the standalone bundle with `build.py` on 2026-11-23:
  `dist\StockPixel-AI\StockPixel-AI.exe` (291 MB bundle, smoke test exit code 0).

---

## 9. Workflow Improvements for AI Line Art & Bulk Processing

- [x] Added **"One Line Art"** processing mode (`MODE_ONE_LINE`) for AI-generated
  single-stroke artwork: uses the non-denoising `scale2x` model and a conservative
  post-process that preserves thin anti-aliased strokes instead of crushing them.
- [x] `_upscaled` images can be added back to the queue (required for running
  background removal on already-upscaled artwork). Deduplication still prevents
  adding the exact same file twice.
- [x] Fixed right-click context menu colors: added a dedicated `QMenu` stylesheet in
  `stockpixel/ui/styles.py` and applied it in `QueueTableWidget._show_context_menu`.
- [x] Added regression tests for the new mode and upscaled-output skipping (55 tests total).
- [x] **Benchmarked and optimized tile settings** on target hardware (i5-3210M, CPU only):
  - 500×500 → 1000×1000 @2x: old default (tile 256 / overlap 16) **47.5 s** → new
    default (tile 384 / overlap 8) **30.1 s** (~37% faster).
  - 1000×1000 → 2000×2000 @2x: **110.0 s** (old tile-128 baseline: 134.5 s).
  - Defaults updated in `config.py` (`DEFAULT_TILE_SIZE=384`, `DEFAULT_TILE_PAD=8`).

---

## 10. 5x Upscale Mode

- [x] Added **5x** to `UPSCALE_FACTORS` (settings panel picks it up automatically).
  The bundled ONNX model is strictly 2x, so 5x = two genuine neural passes (4x)
  followed by one high-quality Lanczos resample for the remaining 1.25x. The core
  enlargement stays neural; no traditional filter is presented as AI upscaling.
- [x] Fixed `waifu2x.upscale()` so both neural passes run for 5x (previously gated
  on `scale_factor == 4` only). Cancellation is checked before the final resample.
- [x] Measured on target hardware: 300x300 → 1500x1500 at 5x in **76.7 s**.
- [x] Added tests for 5x dimensions, both neural passes, and invalid factor rejection
  (57 tests passing).

---

## 11. Color Vector Mode & Mode Cleanup

- [x] Added **Color Vector** mode (`MODE_COLOR_VECTOR`) as the new default: cleans only
  near-white background (≥250) while preserving flat saturated fills and hard edges.
  Uses the non-denoising `scale2x` model automatically.
- [x] Removed the redundant **Line Art** option from `PROCESSING_MODES` (kept internally
  as a fallback implementation only). One Line Art replaces it for line work.
- [x] Settings panel now synchronizes denoise/background flags with the initial mode.

---

## 12. Background Removal Feature

- [x] Built offline background remover (`stockpixel/engine/background_remover.py`):
  border-connected Lab color segmentation, optional OpenCV GrabCut refinement,
  alpha feathering and background-color decontamination to prevent white halos.
  Enclosed same-color regions inside the subject are explicitly preserved.
  Segmentation runs at ≤1600 px then alpha is upsampled to full resolution.
  Measured: 1000×1000 image in **4.1 s** on target hardware.
- [x] Built `BackgroundDialog` with tolerance/feather/GrabCut controls, async worker,
  live checkerboard preview and transparent PNG export.
- [x] Integrated into Action Bar ("🪄 Remove BG"), MainWindow, and queue right-click menu.
- [x] Added **bulk background removal**: "📦 Remove BG from All in Queue..." button with
  a sequential batch worker that exports transparent PNGs for every queued image
  with progress reporting.
- [x] Added regression tests (67 total passing).

---

## 13. Full-Color Vector EPS & Bulk Vectorization

- [x] Built `stockpixel/vector/color_vectorizer.py`: median-cut quantization (2–16 colors),
  one Potrace trace per color layer, and layered True Vector EPS/SVG export with
  `setrgbcolor` + `eofill` and **zero embedded raster data**.
- [x] Measured: 600×600 flat-color illustration → 6 color layers in **2.57 s**.
- [x] Built `ColorVectorDialog` with max-colors / despeckle / smoothness controls,
  live color SVG preview, async re-trace, EPS/SVG export, and a
  **"📦 Vectorize All in Queue"** batch worker that exports EPS + SVG for every
  queued image with progress reporting.
- [x] Added "🎨 Vectorize Color" to Action Bar and queue right-click menu.
- [x] Fixed a coordinate-scaling bug in downsampled monochrome tracing: traced
  coordinates were multiplied by the trace scale instead of divided by it.
- [x] Added regression tests (66 total passing).

---

## 14. UX Polish & Speed Optimization

- [x] Added subtle "Developed by sarkerCode" attribution below the header logo
  (10 px, low-contrast secondary color — unobtrusive).
- [x] Added keyboard shortcuts: `Ctrl+O` add images, `Ctrl+Shift+O` add folder,
  `Delete` remove selected, `Ctrl+Return` start upscaling.
- [x] Rebalanced the action bar into two rows so all button labels fit.
- [x] **Blank-tile inference skip**: uniform near-white/near-black tiles are filled
  directly instead of being sent through the ONNX model. Measured on 1000×1000:
  sparse illustration **11.8 s** vs dense line art **76.6 s** (2x). Dense artwork
  is unaffected; sparse vector/line art is ~6x faster.
- [x] Verified batched ONNX inference gives no speedup (41.9 s vs 40.5 s for 4 tiles)
  and deliberately did not add that complexity.
- [x] Added regression tests (69 total passing).

---

## 15. Background Removal Quality Overhaul

- [x] Diagnosed real-world failure on a flat-color monstera pattern: GrabCut's global
  color model erased large parts of the artwork, and border-color detection picked
  a leaf color instead of the cream background.
- [x] Replaced GrabCut with border-connected color-cluster segmentation using the
  **most frequent quantized border color**. Only background-colored regions
  connected to the image border become transparent; enclosed same-color details
  and all subject colors are preserved.
- [x] Tightened the alpha ramp so legitimate near-background colors (e.g. mint
  leaves on cream, Lab distance ~44) stay **100% opaque**.
- [x] Removed the GrabCut checkbox from the dialog (deprecated / harmful) and added
  a regression test with a cream-background flat-color pattern.
- [x] Removed Vectorize EPS and Color Vector buttons/menu entries from the UI at
  the user's request; backend modules remain available but are no longer exposed.
- [x] Full suite: 70 tests passing.

---

## 16. Organized Output Folders

- [x] Upscaling now auto-creates an **`upscaled`** folder beside each source image
  (`save_in_source_folder=True` default) and saves outputs there.
- [x] Background removal (single and bulk) auto-creates a **`BG-Removed`** folder in
  the original source folder — a sibling of `upscaled`, even when the input image
  came from inside `upscaled`. No folder-picker dialogs required.
- [x] Added helpers/constants in `config.py` (`UPSCALED_FOLDER_NAME`,
  `BG_REMOVED_FOLDER_NAME`, `bg_output_dir`) and regression tests (72 total passing).

---

## 17. Pixelcut-Class Background Removal

- [x] Audited the Pixelcut reference PNG for the olive-branch seamless pattern and
  reproduced the quality gap numerically. The old engine left **41.5%** of pixels
  semi-transparent and only **3.1%** fully opaque; the reference has crisp opaque
  artwork with transparency only on real edges.
- [x] Root cause: a global Gaussian feather was applied to the entire alpha mask,
  and the 1600 px segmentation cap turned every 4 px upscale into a wide halo.
- [x] Replaced the global feather with a measured smoothstep alpha band derived from
  the real Lab-distance spread of the border color cluster. Raised the segmentation
  cap to 3200 px and raised the default edge band to 1.4x, tuned against the
  Pixelcut reference.
- [x] Removed background-colored gaps inside patterns as well (Pixelcut behavior)
  instead of preserving every enclosed same-color area.
- [x] Measured on the user's 6720 x 3780 image: **75.4% transparent / 21.3% opaque /
  3.3% edge pixels**. Binary alpha IoU with the Pixelcut PNG is **0.9485**
  (1.18% disagreement; alpha MAE 3.04).
- [x] Full suite: 73 tests passing, including a new large-image regression test that
  fails if global alpha haze returns.

---

## 18. Pure-White Mode & Batch Background Removal Window

- [x] Added two explicit modes in `stockpixel/config.py`:
  - `BG_MODE_SMART` = "Smart / Colored Background" (default).
  - `BG_MODE_PURE_WHITE` = "Isolated On Pure White Background".
- [x] `remove_background()` now accepts a `mode` argument. Pure-white mode skips color
  learning, uses fixed `(255, 255, 255)`, applies a narrower edge ramp, and stays
  fast/offline. Smart mode still measures the real background spread.
- [x] Replaced border-only background detection with whole-image + border cluster
  scoring. This prevents edge-touching leaves/flowers from being selected as the
  background color (observed on the tropical sample set).
- [x] Radius estimation now uses the full near-background distribution (99.5th
  percentile) with an 18-unit cap; a parameter sweep selected a 10-unit base edge
  to minimize partial-alpha haze.
- [x] Measured on the 10 tropical samples (1600 px working copies): partial-alpha
  pixels dropped from roughly **15-43% each** to an average of **5.3%** (max **15.5%**).
  The olive Pixelcut reference remains at **0.9475 binary alpha IoU / 3.11 alpha MAE**.
- [x] Rebuilt `stockpixel/ui/background_dialog.py` as the requested batch window:
  - `🪄 Remove BG` now opens one window listing **all queued images, checked by default**.
  - Mode selector, color/white tolerance, and edge feather controls.
  - `Select All` / `Clear Selection`, one primary **▶ Start Background Removal** button,
    live progress bar, cancel support, and a completion summary.
  - `btn_bulk` is retained as an alias of the primary start button for compatibility.
- [x] Batch worker now receives the selected mode, saves sequentially to the sibling
  `BG-Removed` folder, appends `_1`, `_2`, ... instead of overwriting existing files,
  and explicitly calls `gc.collect()` after each image.
- [x] Updated `stockpixel/ui/main_window.py`, `action_bar.py`, and
  `tests/test_background_removal.py` for the new workflow.
- [x] Full suite: **78 tests passing**, including new tests for intelligent detection,
  pure-white removal, non-overwriting batch export, mode selector, and one-click
  processing of only the selected queue items.
- [x] Rebuilt the standalone EXE at `dist\StockPixel-AI\StockPixel-AI.exe`
  (11/25/2026 10:49 PM) and smoke tested `--test` with exit code 0.

---

## 19. Alpha-Aware Smart Background Removal

- [x] Analyzed the user's three-image comparison (original / Pixelcut / ours) for
  `Abstract_monstera_leaf_seamless__fec24d9e.png`. The source is an RGBA vector
  export: 21.27% transparent black holes and a large opaque mint motif. Old smart
  mode treated the mint motif as the background and removed it, leaving 50.4%
  transparent pixels versus Pixelcut's 0.99%.
- [x] Smart mode now treats a meaningful existing alpha matte as authoritative:
  opaque motif colors are preserved instead of being re-segmented by color.
- [x] Transparent pixels that contain near-black RGB (vector-export holes) are
  filled opaque black, matching Pixelcut's behavior for this asset class. Genuine
  transparent areas with non-black RGB remain transparent.
- [x] Color detection now composites RGBA sources over white before learning the
  background color, so transparent black pixels cannot skew detection.
- [x] Measured on the user's sample: binary alpha IoU with Pixelcut improved from
  **0.4684** (old output) to **0.9408**; disagreement dropped from 51.84% to 5.91%
  and alpha MAE from 131.8 to 14.7.
- [x] Verified the generic U2Netp model is unusable for this seamless-pattern case
  (IoU ~0.01 against this Pixelcut reference), so no model was bundled.
- [x] Added regression tests for alpha-matte preservation, black-hole filling,
  mint/red motif survival, and genuine transparency retention.
- [x] Full suite: **79 tests passing**.
- [x] Rebuilt the standalone EXE at `dist\StockPixel-AI\StockPixel-AI.exe`
  (11/25/2026 11:45 PM) and smoke tested `--test` with exit code 0.

---

## 20. Region-Aware Smart Background Removal

- [x] Analyzed the user's Banana-leaf comparison (original / Pixelcut / ours). The
  new failure was not a limited palette: the app already uses continuous Lab
  distance. The detected background color `(62, 72, 36)` is also used by large
  real leaf motifs, so global color clustering removed 34.58% of the image that
  Pixelcut keeps as artwork.
- [x] Added an ambiguity detector: when the learned background color covers less
  than 50% of the working image, smart mode treats it as ambiguous. Ambiguous
  images use a tighter core radius and only remove background-color components
  connected to the image border. Large enclosed same-color motifs stay opaque.
- [x] Left high-coverage backgrounds, pure-white mode, and authoritative source
  alpha mattes on their existing paths, so earlier Pixelcut-quality results are
  not regressed.
- [x] Measured on the full-resolution Banana sample: binary alpha IoU with
  Pixelcut improved from **0.6259** to **0.8821**; disagreement dropped from
  **34.67%** to **11.79%** and alpha MAE from **89.39** to **29.84**. Native
  transparency is now 4.09% (Pixelcut: 5.40%) instead of 32.26%.
- [x] Regression-checked the Olive reference: IoU remains **0.9475**,
  disagreement **1.20%**, alpha MAE **3.11**.
- [x] Added a regression test for low-coverage dark backgrounds with a large
  enclosed same-color motif. Full suite: **80 tests passing**.
- [x] Rebuilt the standalone EXE at `dist\StockPixel-AI\StockPixel-AI.exe`
  (11/26/2026 1:05 AM) and smoke tested `--test` with exit code 0.

---

## 21. Same-Format 5x Presets (JPG -> JPG / PNG -> PNG)

- [x] Added two locked presets (`OUTPUT_PRESET_JPG_TO_JPG_5X`,
  `OUTPUT_PRESET_PNG_TO_PNG_5X` in `config.py`) that force **5x + matching
  format + measured per-pass model policy**; manual JPG/PNG/JPG+PNG modes are
  unchanged. Outputs use the `_upscaled_5x` suffix in the existing
  `upscaled/` folder and never overwrite originals.
- [x] **Pre-flight gate** (`stockpixel/core/preflight.py`): pure helper +
  worker re-check before inference. Same-format mismatch (detected by the
  actual decoded format, not just extension), output >100 MP, or output
  edge >12000px is a hard skip; output <4 MP is a warning that needs user
  confirmation in the pre-flight dialog (`main_window.py`).
- [x] **Input normalization** (`engine/image_utils.py`): EXIF transpose
  (stale EXIF dropped), CMYK/palette/LA/grayscale -> RGB/RGBA, ImageCms
  conversion of non-sRGB profiles to sRGB (already-sRGB skipped, corrupt ICC
  falls back safely). `queue_manager.py` dimensions are EXIF-aware.
- [x] **Memory-safe conversion paths**: chunked tensor->PIL conversion and
  row-banded post-processing (`engine/post_process.py`) — both verified
  pixel-identical to the whole-image paths by equivalence tests.
- [x] **PNG alpha correctness**: alpha is resized exactly once straight to
  the final size (the old 5x path resized 4x then again to 5x), and fully
  transparent pixels get the nearest opaque color via
  `cv2.distanceTransformWithLabels` edge extension (no premultiply dark
  halo; regression-tested).
- [x] **Quality A/B on synthetic ground truth** (480px HR downscaled to
  96px, JPEG q82, measured on target hardware): JPG hybrid
  `noise1_scale2x + scale2x` scored PSNR **20.80** with zero residual flat
  noise, vs 20.63 for noise1+noise1 and 19.16 for scale2x+scale2x. Lanczos
  beat Bicubic for the final 1.25x (20.80 vs 20.67). PNG preset uses
  `scale2x + scale2x`. Two ONNX sessions are loaded once per batch.
- [x] **Export standards**: preset JPG = q95, 4:4:4, normalized sRGB ICC
  embed, EXIF stripped, 300 DPI, header-only verify (bad files deleted);
  preset PNG = lossless level 6, alpha preserved, sRGB, 300 DPI.
  `quality_checker.py` now FAILs PNG >45 MB and WARNINGs opaque PNG
  (Adobe Stock expects PNG mainly for transparent isolated assets).
- [x] **Memory audit drove two fixes**: single-tile ONNX arena at tile 384
  measured ~1.6 GB peak, so `DEFAULT_TILE_SIZE` is now **256** (~0.5 GB
  arena; quality unchanged, only tile partitioning). A full-cap audit
  (2000x2000 -> 10000x10000 sparse RGBA, 5x + post) peaked at **3069 MB**
  before banding and **1683 MB** after banded pass 2 — inside the <2 GB
  budget. Dense 1000x1000 JPG-like hybrid 5x: **487 s, peak 1301 MB**
  (measured, i5-3210M).
- [x] Full suite: **92 tests passing** (12 new). Rebuilt the standalone EXE
  via `build.py` incl. `PIL.ImageCms`/`PIL.ImageOps` bundle check and
  `--test` smoke.

---

## 22. Separate Stock Export Dropdown (JPG_Adobe / PNG_Adobe)

- [x] Moved the same-format 5x presets into a separate top dropdown,
  **"Stock Export:"**, in `settings_panel.py` with user-facing names
  `JPG_Adobe` and `PNG_Adobe` (internal preset constants unchanged, so
  worker/exporter/preflight behavior is identical). The manual fast
  workflow is unchanged and now labelled **"Manual (Fast Upscale)"** —
  factor/format/denoise remain fully user-controlled there.
- [x] Added a helper line under the dropdown (`lbl_preset_info`): manual
  shows the fast/vectorizing hint; Adobe presets show the locked summary
  ("Locked: 5x · JPG · q95 sRGB · hybrid denoise · Adobe Stock +
  Dreamstime-ready" / PNG equivalent) in accent color.
- [x] `main_window.py` start status now names the active preset
  ("Starting JPG_Adobe 5x batch...") so the running mode is unambiguous.
- [x] UI tests updated for the new item labels and info text. Full suite:
  **92 tests passing**. EXE rebuilt via `build.py` + `--test` smoke.

---

## 23. Stock Preset Ceiling: <=70 MP, <=10000px, <45 MB

Supersedes the fixed-5x size behavior in Section 21 for the Adobe presets
(`JPG_Adobe` / `PNG_Adobe`), so one output file can be submitted to Adobe
Stock, Dreamstime, Shutterstock and Freepik (JPG) as far as size limits go:

- [x] **Adaptive factor** (`core/preflight.py:plan_stock_output`): desired
  scale = min(5, scale for 70 MP, scale for 10000px edge); the nearest
  discrete neural factor (5/4/2) runs and a Lanczos resize lands exactly on
  target (e.g. 2752x1536 -> 4x neural resized to 10000px wide; 1376x768
  Flow images stay exact 5x). Very large inputs (desired scale <2) are
  pre-shrunk before a 2x pass to bound memory. Preflight dialog now reports
  the adjustment as an info notice instead of hard-skipping oversize files.
- [x] **<45 MB enforcement at export** (`core/exporter.py`): JPG presets
  walk quality 95 -> 92 -> 90 -> 85 (re-encoding the in-memory image) until
  under `STOCK_MAX_MB`; still over at q85 fails the item and deletes the
  file. PNG presets try compress level 9, then up to two 0.9x downscale
  retries (staying >=4 MP); if still over 45 MB the file is **kept with a
  warning** (valid for Dreamstime's 1 GB limit, too large for Adobe Stock)
  per user decision. JPEG save retries without `optimize` if libjpeg
  suspends on noisy images.
- [x] Manual (fast) mode is unchanged. Full suite: **97 tests passing**.
  EXE rebuilt via `build.py` + `--test` smoke.

---

## 24. Performance and Quality Workflow (11-step)

Baseline (Step 1, scripts/bench.py --tier smoke, target i5-3210M):
session load approx 0.09 s/model; uniform-color model deviation max 0.59/255
(scale2x) and 0.91/255 (noise1) - exact-uniform tile identity fill stays
within 1 LSB after uint8 rounding; warm single-tile inference 2.5 s at
tile 256 (peak arena approx 0.5 GB) vs 6.6 s at tile 384 (peak approx 1.64 GB);
sliver tiles confirmed at common sizes (500px last tile 4px, 1000px
last tile 8px at tile 256). Session-load is far below the 0.5 s/batch gate,
so no cross-batch engine cache will be added (Step 9 gate).
Completion notes (Steps 2-11):
- Step 2: redistributed tile starts (500px: 9->4 tiles, 1000px: 25->16 at
  tile 256) plus exact-uniform identity fill; synthetic PSNR unchanged
  (24.24 -> 24.21 on the smoke sample, run variance).
- Step 3: single batch_finished emission, safe close waits (main and BG
  dialogs), rotating file log at LOCALAPPDATA StockPixel-AI logs app.log.
- Step 4: oversized exports keep the file but record output_warnings;
  queue shows Completed with warning icon and tooltip.
- Step 5: unreachable vector stack deleted (dialogs, vector package,
  potracer dependency, SVG hidden imports, 15 tests). Test count 97 -> 82
  from that step alone, before later additions.
- Step 6: preferred_output_path property, ItemStatus StrEnum (display
  strings unchanged), exporter safe-path reused for BG-Removed, unified
  RGB/RGBA post-processing (pixel-identical tests), shared sRGB detection.
- Step 7: ModePreset dataclass; precedence Adobe pass models, then user
  denoise toggle, then mode default.
- Step 8: preview loads proxy (max 2048px) and runs quality check in a
  worker thread with fit-zoom default; tile-weighted progress with ETA;
  Retry Failed button (failed items only); single combined preflight
  dialog; QSettings persistence (sandboxed unique org in tests).
- Step 9 gate: session load measured approx 0.09 s, far below the 0.5 s
  cache gate - no cross-batch engine cache added. BG prune skipped (no
  profile evidence over 20 percent).
- Step 10: spec uses SPECPATH, UPX off (startup proxy unchanged at 4-15 ms
  for --test early exit; bundle 290.7 MB), EXE version resource 1.1.0.0,
  APP_VERSION 1.1.0, pytest slow markers (fast subset: 80 passed,
  11 deselected), unused imports cleaned.
- Step 11: full suite 91 passed. EXE rebuilt and smoke-tested.

---

## 25. Background Shadow Removal and Edge Decontamination

Measured against a Pixelcut reference (Paper-cut hearts falling, 2752x1536):

- Pure White mode now removes border-connected neutral-gray drop shadows
  (chroma <= 12, within 64 OpenCV Lab units of white): binary alpha IoU
  improved 0.9418 -> 0.9686, false-opaque pixels 1.36% -> 0.71%, with
  artwork loss unchanged (false transparent 0.001%). Smart mode is
  deliberately unchanged (shadow_pixels=0) to protect white-on-white
  artwork and prior Smart IoU regressions.
- Partial-alpha edge pixels now take the nearest fully-opaque subject
  color (distance-transform propagation in segmentation space) instead of
  algebraic unmixing, reducing white halo on dark backgrounds.
- Regression test: synthetic drop-shadow case (Pure White removes shadow,
  Smart preserves it). Full suite: 92 tests passing. EXE rebuilt.
Amendment (rose petals frame, 1376x768, Pixelcut reference): the first
shadow pass only caught border-connected shadows. Enclosed shadows inside
the petal oval (warm mauve-gray, chroma median 22, Lab distance median 82)
stayed as a white halo. Shadow detection now uses seed-connected components
(any background region, even enclosed pockets), chroma <= 32 and distance
<= 120, faded to 12% alpha instead of deleted. Rose IoU 0.8655 -> 0.9454
(false opaque 4.53% -> 1.68%, artwork loss 0.000%); hearts regression
image IoU 0.9686 -> 0.9829 (false transparent 0.027%).
Follow-up (rose petals frame, 1376x768, Pixelcut reference): tier-1 shadow
fade missed warm enclosed shadows (chroma median 22, Lab distance median
82, seed-connected pockets). Added tier-2 near-core shadow fade
(chroma <= 48, distance <= 180, within 28px of confident subject core,
luminance <= 205 to protect pale artwork edges) at the same 12% alpha keep.
Rose IoU 0.9454 -> 0.9482 with lum guard (0.9700 without, but that eroded
pale hearts edges: false transparent 0.33%). Hearts regression with guard:
IoU 0.9829, false transparent 0.047%. Also fixed edge propagation to only
recolor pixels within 12px of an opaque seed (far background noise kept its
original near-white RGB instead of inheriting distant subject colors).
Shadow alpha keep changed 0.12 -> 0.0 (full removal) after visual review
on white: the faded band still showed as a mauve tint and corner speckle
from JPEG texture. Binary IoU unchanged (0.9482 rose / 0.9829 hearts);
white-composite now matches the Pixelcut reference visually.
Tier-2 widening measured on both references: rose IoU 0.9454 -> 0.9534
(false opaque 1.68% -> 1.38%, artwork loss 0.04%), hearts IoU 0.9829 ->
0.9819 with luminance guard (false transparent 0.13%, no visible speckle).
Remaining rose shadow core (dark, chroma > 64) is left untouched: widening
further erodes petal edges. Classical ceiling for photo shadows; flat
illustration remains at Pixelcut parity (0.98 IoU).
Model evaluation (scripts/eval_matting.py, target i5-3210M, fresh process):
- MODNet (Xenova ONNX, Apache-2.0, 25 MB): load 0.13 s, 1.4 s/image,
  peak 486 MB. Rose IoU 0.9717 but hearts pattern catastrophic IoU 0.0562
  (portrait prior hallucinates a person shape). REJECTED (gate: both >=0.98).
- BiRefNet-lite fp16 (onnx-community, MIT, 115 MB): load 6.8 s,
  86-99 s/image at 1024x1024, peak 5.1-6.3 GB (budget <2 GB). Rose IoU
  0.9851 excellent, but hearts IoU 0.8837 with 2.2% artwork loss.
  REJECTED (RAM/time/hearts gates).
- Classical current: hearts IoU 0.9829, rose 0.9482, ~1 s/image. Kept.
No model file is bundled; eval models stayed in the temp directory.
Future ML integration would need a lighter model passing all gates.

---

## 26. Artwork Matting v2 + AI Subject Mode (Auto Router)

Structural deterministic upgrade plus optional AI matting, routed per image
(user direction: ship AI where it helps, e.g. photographic subjects, while
protecting flat patterns/artwork where portrait priors hallucinate):

- **Watershed assignment:** confident BG/FG seeds (tight border-connected
  core / past-ramp core) claim the uncertain near-background band along real
  image gradients. Conservative overlay only: solidifies watershed-FG
  interiors with subject-like color (or classified fill components) and
  clears watershed-BG uncertain interiors; confident distance decisions are
  never overridden, preserving gradient/photo baseline behavior.
- **Enclosed-component classification:** near-background components not
  touching the border fill opaque when mean Lab distance >= max(3.0,
  0.45*radius) (tinted petals, cream envelope, highlights) or pinhole-sized;
  pure-background pockets (pattern gaps, wreath centers) stay transparent.
- **Thin-detail:** structural mask is nearest-upsampled and interiors
  re-solidified at full resolution instead of linear alpha upsampling.
- Synthetic Pixelcut-reference cases (600x400, alpha sampled): cream
  envelope interior 43 -> 255 (semi-transparent share 23% -> 0%), tinted
  white-daisy petal interior 0 -> 255; wreath center, enclosed pattern gap,
  orange highlight, thin stems and pale mint leaf unchanged/correct.
- **AI Subject mode:** bundled MODNet (Xenova ONNX, Apache-2.0, 25.89 MB,
  SHA-256 in models README), min-dimension-512 inference + guided-filter
  refinement. Guards: degenerate-matte check and confident-subject recall
  < 0.5 both fall back to the deterministic engine (measured: synthetic
  gradient+blob recall 0.07 correctly falls back; red salient subject
  routes AI, ~1.6 s/image on target hardware incl. warm session).
- **Auto mode (new default):** photo heuristic (single dominant FG
  component, <=10 significant components, bg coverage < 65%, gradient
  coverage >= 10%) routes to AI; patterns, wreaths and flat art stay
  deterministic. Note: the Sec. 25 both-references >= 0.98 gate is not met
  by MODNet alone (hearts 0.0562); the router is what makes shipping it safe.
- Tests: 8 new BG tests (25 in file; dialog mode expectations updated to
  Auto default + 4 modes). Full suite: **100 passed**. EXE rebuilt via
  build.py incl. bundled `modnet.onnx` and `--test` smoke.
