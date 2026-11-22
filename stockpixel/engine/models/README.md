# AI Models Manifest & Licensing

This directory contains pretrained ONNX neural network models utilized by StockPixel AI for CPU-based line art upscaling.

---

## 1. Models Summary

| Model File | Architecture | Function | Parameters / Size | License |
| :--- | :--- | :--- | :--- | :--- |
| `scale2x.onnx` | Waifu2x CUnet (Art) | 2x Super-Resolution | ~5.18 MB | MIT License |
| `noise1_scale2x.onnx` | Waifu2x CUnet (Art) | 2x Super-Resolution + JPEG Artifact Denoising | ~5.18 MB | MIT License |

---

## 2. Model Specifications

- **Input Tensor**: `(1, 3, H + 36, W + 36)`, Float32, RGB color range `[0.0, 1.0]`
- **Required Padding**: 18 pixels on all four sides (`pad = 18`) to account for convolution boundaries.
- **Output Tensor**: `(1, 3, 2*H, 2*W)`, Float32, RGB color range `[0.0, 1.0]`
- **Scaling Factor**: 2x native per pass. For 4x upscaling, two sequential 2x passes are applied (`2x -> 2x = 4x`).
- **Execution Provider**: Pure CPU (`CPUExecutionProvider`) via ONNX Runtime.

---

## 3. Provenance & License

- **Original Architecture & Weights**: Waifu2x by nagadomi (https://github.com/nagadomi/waifu2x and https://github.com/nagadomi/nunif)
- **Author**: nagadomi / DeepGHS community
- **License**: MIT License
- **Redistribution Terms**: The MIT License explicitly allows copying, modification, merging, publishing, distribution, and commercial use.
