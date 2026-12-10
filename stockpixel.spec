# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification file for StockPixel AI desktop executable."""

import sys
from pathlib import Path

block_cipher = None

ROOT_DIR = Path.cwd()
MODELS_DIR = ROOT_DIR / "stockpixel" / "engine" / "models"
ASSETS_DIR = ROOT_DIR / "assets"

# Data files to bundle with executable
datas = [
    (str(MODELS_DIR / "*.onnx"), "stockpixel/engine/models"),
    (str(ASSETS_DIR / "*"), "assets"),
]

# Hidden imports that dynamic loaders or plugins might miss
hiddenimports = [
    "onnxruntime",
    "potrace",
    "PIL",
    "PIL.Image",
    "PIL.ImageDraw",
    "PIL.ImageCms",
    "PIL.ImageOps",
    "cv2",
    "numpy",
    "PySide6",
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtWidgets",
    "PySide6.QtSvg",
    "PySide6.QtSvgWidgets",
]

# Excluded heavy packages not needed by StockPixel AI
excludes = [
    "torch",
    "torchvision",
    "scipy",
    "matplotlib",
    "tkinter",
    "IPython",
    "pytest",
    "_pytest",
]

a = Analysis(
    ["run.py"],
    pathex=[str(ROOT_DIR)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="StockPixel-AI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ASSETS_DIR / "icon.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="StockPixel-AI",
)
