# Production Split-DSP ONNX Models (`opset 17`)

Contract: **`subband_features` (`float32`, `[B, 128, T, 128]`) → `complex_mask` (`float32`, `[B, 4, 128, T, 128]`)** (`T = 201` for `2.0s` windows at `48 kHz`).

| File | Size | Latency (`2s`, CUDA) | `RTF` | Median Mask SNR | `NaN/Inf` | SHA-256 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`subroformer_eco_core_fp16.onnx` ★** | **`187.59 MB`** | **`253.75 ms`** | **`0.1269`** | **`48.98 dB`** | **`0`** | `9d195ddce953be5cd8ebb1a6d68cf1d8620a9c228aba85e4dc891e032361e441` |
| `subroformer_eco_core_fp32.onnx` | `373.53 MB` | `641.80 ms` | `0.3209` | `112.44 dB` | `0` | `434322e15710e9c61a130090e5f007ccd588d3690e2be6523ce3ca2197d69130` |

> **Recommendation:** Deploy **`subroformer_eco_core_fp16.onnx`** paired with `weights/dsp.safetensors` (`23.48 MB`) for production Rust (`ort` + `rustfft`) inference. It cuts size in half (`1.99×`) and runs **`2.53×` faster** than `FP32 ONNX` on CUDA (`37.69×` faster than PyTorch CPU).
