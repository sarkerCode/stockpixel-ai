# AI Models Manifest & Licensing

This directory contains pretrained ONNX neural network models utilized by StockPixel AI for CPU-based line art upscaling.

---

## 1. Models Summary

| Model File | Architecture | Function | Parameters / Size | License |
| :--- | :--- | :--- | :--- | :--- |
| `scale2x.onnx` | Waifu2x CUnet (Art) | 2x Super-Resolution | ~5.18 MB | MIT License |
| `noise1_scale2x.onnx` | Waifu2x CUnet (Art) | 2x Super-Resolution + JPEG Artifact Denoising | ~5.18 MB | MIT License |
| `modnet.onnx` | MODNet (portrait matting) | AI Subject background removal (photo mode only) | 25.89 MB, SHA-256 `07c308cf0fc7e6e8b2065a12ed7fc07e1de8febb7dc7839d7b7f15dd66584df9` | Apache-2.0 License |

---

## 2. Model Specifications

- **Input Tensor**: `(1, 3, H + 36, W + 36)`, Float32, RGB color range `[0.0, 1.0]`
- **Required Padding**: 18 pixels on all four sides (`pad = 18`) to account for convolution boundaries.
- **Output Tensor**: `(1, 3, 2*H, 2*W)`, Float32, RGB color range `[0.0, 1.0]`
- **Scaling Factor**: 2x native per pass. For 4x upscaling, two sequential 2x passes are applied (`2x -> 2x = 4x`). For 5x, the two neural passes produce 4x and one Lanczos resample covers the remaining 1.25x.
- **5x same-format preset pass policy** (A/B-measured on target hardware with a synthetic ground-truth sample, 96px JPEG q82 input -> 480px): JPG -> JPG uses `noise1_scale2x` (pass 1) + `scale2x` (pass 2) — PSNR 20.80 vs 20.63 (noise1+noise1) and 19.16 (scale2x+scale2x), with zero residual flat-area noise. PNG -> PNG uses `scale2x` + `scale2x`. Lanczos beat Bicubic for the final 1.25x (PSNR 20.80 vs 20.67).
- **Execution Provider**: Pure CPU (`CPUExecutionProvider`) via ONNX Runtime.

---

## 3. Provenance & License

- **Original Architecture & Weights**: Waifu2x by nagadomi (https://github.com/nagadomi/waifu2x and https://github.com/nagadomi/nunif)
- **Author**: nagadomi / DeepGHS community
- **License**: MIT License
- **Redistribution Terms**: The MIT License explicitly allows copying, modification, merging, publishing, distribution, and commercial use.

### MODNet (`modnet.onnx`)

- **Source**: Xenova/modnet ONNX export (https://huggingface.co/Xenova/modnet), upstream MODNet portrait matting (https://github.com/ZhihongZhang/MODNet)
- **License**: Apache-2.0 (as tagged on the Hugging Face model card)
- **Redistribution Terms**: Apache-2.0 permits copying, modification, and commercial redistribution with attribution and license notice.
- **Usage constraint**: Portrait-matting prior. StockPixel routes only photographic single-subject images to it (Auto mode); flat patterns/artwork always use the deterministic engine, and degenerate mattes fall back automatically.
