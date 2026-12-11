"""Offline matting model evaluation harness (evaluation only, not shipped).

Usage:
  python scripts/eval_matting.py --kind modnet --model-path path/to/model.onnx \
      --image src.jpg --reference pixelcut.png --outdir out/
Run each model in a fresh interpreter for clean PeakWorkingSetSize numbers.
"""
import argparse
import ctypes
import time
from ctypes import wintypes
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image


class _Counters(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def peak_mb() -> float:
    ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_Counters),
        wintypes.DWORD,
    ]
    ctypes.windll.psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    c = _Counters()
    c.cb = ctypes.sizeof(c)
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb
    )
    return c.PeakWorkingSetSize / (1024 * 1024) if ok else -1.0


def preprocess(pil_img: Image.Image, kind: str):
    rgb = np.asarray(pil_img.convert("RGB"))
    h, w = rgb.shape[:2]
    if kind == "modnet":
        scale = 512 / min(w, h)
        nw = max(32, int(round(w * scale / 32)) * 32)
        nh = max(32, int(round(h * scale / 32)) * 32)
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x = resized.astype(np.float32) / 255.0
        x = (x - 0.5) / 0.5
    else:  # birefnet: square 1024 resize, ImageNet normalization
        resized = cv2.resize(rgb, (1024, 1024), interpolation=cv2.INTER_LINEAR)
        x = resized.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        x = (x - mean) / std
    tensor = np.transpose(x, (2, 0, 1))[np.newaxis].astype(np.float32)
    return tensor


def predict_alpha(session, pil_img: Image.Image, kind: str) -> np.ndarray:
    input_meta = session.get_inputs()[0]
    tensor = preprocess(pil_img, kind)
    if "16" in input_meta.type:
        tensor = tensor.astype(np.float16)
    outputs = session.run(None, {input_meta.name: tensor})
    raw = outputs[0]
    print(f"  raw output shape={raw.shape} dtype={raw.dtype} min={float(raw.min()):.3f} max={float(raw.max()):.3f}", flush=True)
    alpha = raw[0, 0].astype(np.float32) if raw.ndim == 4 else raw.astype(np.float32)
    if kind == "birefnet":
        alpha = 1.0 / (1.0 + np.exp(-alpha))
    alpha = np.clip(alpha, 0.0, 1.0)
    orig_w, orig_h = pil_img.size
    return cv2.resize(alpha, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=("modnet", "birefnet"), required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--image", action="append", required=True, help="src path (repeatable)")
    ap.add_argument("--reference", action="append", required=True, help="pixelcut ref path (repeatable, paired)")
    ap.add_argument("--outdir", default=".")
    args = ap.parse_args()
    assert len(args.image) == len(args.reference)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    t0 = time.time()
    session = ort.InferenceSession(args.model_path, sess_options=opts, providers=["CPUExecutionProvider"])
    print(f"model load: {time.time()-t0:.2f}s peak={peak_mb():.0f}MB input={session.get_inputs()[0].name} {session.get_inputs()[0].type}", flush=True)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for src_path, ref_path in zip(args.image, args.reference):
        img = Image.open(src_path).convert("RGB")
        ref_alpha = np.asarray(Image.open(ref_path).convert("RGBA"))[:, :, 3]
        t0 = time.time()
        alpha = predict_alpha(session, img, args.kind)
        elapsed = time.time() - t0
        pred_bin = alpha >= 0.5
        ref_bin = ref_alpha >= 128
        inter = float(np.logical_and(pred_bin, ref_bin).sum())
        union = float(np.logical_or(pred_bin, ref_bin).sum())
        iou = inter / union if union else 1.0
        ft = float((ref_bin & (~pred_bin)).mean() * 100)
        fo = float(((~ref_bin) & pred_bin).mean() * 100)
        print(f"{Path(src_path).name}: time={elapsed:.1f}s IoU={iou:.4f} false_trans={ft:.3f}% false_opaque={fo:.3f}% peak={peak_mb():.0f}MB", flush=True)
        rgba = np.dstack((np.asarray(img), (alpha * 255).astype(np.uint8)))
        out_img = Image.fromarray(rgba, mode="RGBA")
        out_img.save(outdir / f"{Path(src_path).stem}_matte.png")
        black = Image.new("RGB", out_img.size, (0, 0, 0))
        black.paste(out_img, mask=out_img.split()[-1])
        black.thumbnail((1376, 1376))
        black.save(outdir / f"{Path(src_path).stem}_matte_onblack.jpg", quality=88)


if __name__ == "__main__":
    main()
