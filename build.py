"""Build script to automate PyInstaller packaging and bundle verification."""

import shutil
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DIST_DIR = ROOT_DIR / "dist"
BUILD_DIR = ROOT_DIR / "build"
SPEC_FILE = ROOT_DIR / "stockpixel.spec"


def clean():
    """Removes previous build artifacts."""
    print("--> Cleaning previous build directories...")
    if DIST_DIR.exists():
        shutil.rmtree(DIST_DIR, ignore_errors=True)
    if BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR, ignore_errors=True)
    print("    Clean complete.")


def build():
    """Executes PyInstaller build using the spec file."""
    print("--> Running PyInstaller build...")
    pyinstaller_exe = ROOT_DIR / ".venv" / "Scripts" / "pyinstaller.exe"
    if not pyinstaller_exe.exists():
        pyinstaller_exe = Path(shutil.which("pyinstaller") or "pyinstaller")

    cmd = [str(pyinstaller_exe), str(SPEC_FILE), "--noconfirm"]
    print(f"    Executing: {' '.join(cmd)}")

    res = subprocess.run(cmd, cwd=str(ROOT_DIR))
    if res.returncode != 0:
        print(f"ERROR: PyInstaller build failed with exit code {res.returncode}")
        sys.exit(res.returncode)

    print("--> PyInstaller build finished successfully.")


def verify():
    """Verifies that all required executable and AI model files exist in dist."""
    print("--> Verifying bundled distribution...")
    app_dir = DIST_DIR / "StockPixel-AI"
    exe_file = app_dir / "StockPixel-AI.exe"

    if not exe_file.is_file():
        print(f"ERROR: Executable not found at {exe_file}")
        sys.exit(1)

    print(f"    [OK] Found Executable: {exe_file.name} ({exe_file.stat().st_size / (1024*1024):.2f} MB)")

    # Find models inside app_dir (can be under _internal or root)
    model_files = list(app_dir.rglob("*.onnx"))
    model_names = [f.name for f in model_files]

    print(f"    [OK] Found {len(model_files)} bundled ONNX models:")
    for m in model_files:
        print(f"         - {m.name} ({m.stat().st_size / (1024*1024):.2f} MB)")

    if "scale2x.onnx" not in model_names or "noise1_scale2x.onnx" not in model_names:
        print("ERROR: Missing required Waifu2x ONNX model files in bundled output!")
        sys.exit(1)

    # Calculate total bundle size
    total_bytes = sum(f.stat().st_size for f in app_dir.rglob("*") if f.is_file())
    print(f"--> Standalone Windows Distribution Bundle ready at:")
    print(f"    {app_dir}")
    print(f"    Total Bundle Size: {total_bytes / (1024*1024):.1f} MB")

    # Smoke test execution
    print("--> Smoke testing packaged executable (--test)...")
    smoke_res = subprocess.run([str(exe_file), "--test"], capture_output=True, text=True, timeout=30)
    if smoke_res.returncode != 0:
        print(f"ERROR: Executable smoke test failed with code {smoke_res.returncode}")
        print("STDERR:", smoke_res.stderr)
        sys.exit(smoke_res.returncode)
    print("    [OK] Packaged executable initialized and exited cleanly (Return code 0).")


def main():
    clean()
    build()
    verify()
    print("\n[SUCCESS] Phase 07: Windows Standalone Packaging Complete!")


if __name__ == "__main__":
    main()
