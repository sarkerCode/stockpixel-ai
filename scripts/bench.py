"""Target-hardware benchmark harness for StockPixel AI.

Tiers:
  smoke    - fast sanity measurements (session load, uniform-tile deviation,
             single-tile times, tiny ground-truth PSNR). Default.
  standard - 500px sparse/dense upscales at tile 256 vs 384.
  full     - 1000/2000px runs (long; on demand only).

All memory numbers are process PeakWorkingSetSize (Windows), measured
in-process; run each tier in a fresh interpreter for clean peaks.
"""
import argparse
import csv
import ctypes
import io
import sys
import time
from ctypes import wintypes
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stockpixel.config import MODELS_DIR
from stockpixel.engine.onnx_engine import OnnxEngine
from stockpixel.engine.waifu2x import Waifu2xUpscaler


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def peak_mb() -> float:
    ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]
    ctypes.windll.psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    counters = _PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    )
    return counters.PeakWorkingSetSize / (1024 * 1024) if ok else -1.0


RESULTS = []


def record(case: str, seconds: float, detail: str = ""):
    row = {"case": case, "seconds": round(seconds, 2), "peak_mb": round(peak_mb(), 1), "detail": detail}
    RESULTS.append(row)
    print(f"{case:42s} {seconds:7.2f}s  peak={row['peak_mb']:7.1f}MB  {detail}", flush=True)


def _session_load_and_uniform():
    colors = [
        (0, 0, 0), (255, 255, 255), (128, 128, 128), (200, 100, 50),
        (120, 90, 30), (80, 140, 70), (180, 160, 90), (30, 40, 50),
    ]
    for model in ("scale2x", "noise1_scale2x"):
        t0 = time.time()
        engine = OnnxEngine(MODELS_DIR / f"{model}.onnx", num_threads=4)
        load_s = time.time() - t0
        worst = 0.0
        for c in colors:
            x = np.empty((1, 3, 100, 100), dtype=np.float32)
            for i, v in enumerate(c):
                x[0, i] = v / 255.0
            y = engine.run(x)
            expected = np.array(c, dtype=np.float32) / 255.0
            worst = max(worst, float(np.max(np.abs(y[0].transpose(1, 2, 0) - expected)) * 255))
        engine.close()
        record(f"session_load+uniform_dev[{model}]", load_s, f"max_dev={worst:.2f}/255")


def _single_tile_times():
    for tile in (256, 384):
        engine = OnnxEngine(MODELS_DIR / "scale2x.onnx", num_threads=4)
        x = np.random.default_rng(0).random((1, 3, tile + 36, tile + 36), dtype=np.float32)
        engine.run(x)
        t0 = time.time()
        engine.run(x)
        record(f"single_tile[{tile}]", time.time() - t0, "warm timing")
        engine.close()


def _tile_counts():
    for dim in (500, 1000, 757, 1376, 2752):
        tile, step = 256, 248
        starts = list(range(0, dim, step)) if dim > tile else [0]
        print(f"  dim={dim}: starts={starts} tiles_1d={len(starts)} last_tile={min(tile, dim - starts[-1])}px")


def _synthetic_psnr():
    hr = Image.new("RGB", (480, 480), (255, 255, 255))
    d = ImageDraw.Draw(hr)
    for i in range(4):
        d.line([(20, 30 + i * 40), (460, 40 + i * 40)], fill=(0, 0, 0), width=1 + i)
    d.rectangle([300, 300, 450, 450], fill=(220, 30, 30))
    d.ellipse([30, 300, 180, 450], fill=(30, 80, 220))
    small = hr.resize((96, 96), Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    small.save(buf, format="JPEG", quality=82)
    buf.seek(0)
    jpg_in = Image.open(buf).convert("RGB").copy()
    hr_arr = np.asarray(hr).astype(np.float64)
    up = Waifu2xUpscaler(model_name="noise1_scale2x", pass_model_name="scale2x", tile_size=128)
    t0 = time.time()
    out = up.upscale(jpg_in, scale_factor=5)
    up.close()
    mse = float(np.mean((hr_arr - np.asarray(out).astype(np.float64)) ** 2))
    psnr = 10.0 * np.log10(255.0**2 / mse) if mse else 99.0
    record("synthetic_5x_hybrid[96->480]", time.time() - t0, f"PSNR={psnr:.2f}")


def _upscale_case(label: str, size: int, dense: bool, tile: int, scale: int):
    img = Image.new("RGB", (size, size), (255, 255, 255))
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(2)
    n = 2500 if dense else 60
    for _ in range(n):
        x, y = int(rng.integers(0, max(2, size - 60))), int(rng.integers(0, max(2, size - 60)))
        r = int(rng.integers(5, 50))
        d.ellipse([x, y, x + r, y + r], outline=(0, 0, 0), width=3)
    up = Waifu2xUpscaler(model_name="scale2x", tile_size=tile)
    t0 = time.time()
    out = up.upscale(img, scale_factor=scale)
    up.close()
    record(label, time.time() - t0, f"out={out.size} tile={tile} scale={scale}")


def main():
    parser = argparse.ArgumentParser(description="StockPixel benchmark harness")
    parser.add_argument("--tier", choices=("smoke", "standard", "full"), default="smoke")
    parser.add_argument("--out", type=Path, default=None, help="optional CSV output")
    args = parser.parse_args()
    print(f"Tier: {args.tier}  baseline peak={peak_mb():.0f} MB")
    _tile_counts()
    _session_load_and_uniform()
    _single_tile_times()
    _synthetic_psnr()
    if args.tier in ("standard", "full"):
        for tile in (256, 384):
            _upscale_case(f"standard_sparse_500[tile{tile}]", 500, False, tile, 2)
            _upscale_case(f"standard_dense_500[tile{tile}]", 500, True, tile, 2)
    if args.tier == "full":
        _upscale_case("full_sparse_2000_5x", 2000, False, 256, 5)
        _upscale_case("full_dense_1000_5x", 1000, True, 256, 5)
    if args.out:
        with open(args.out, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=["case", "seconds", "peak_mb", "detail"])
            writer.writeheader()
            writer.writerows(RESULTS)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
