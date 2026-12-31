# Production Split-DSP ONNX Models (`opset 17`, `onnxslim`)

Contract: **`subband_features` (`float32`, `[B, 128, T, 128]`) → `complex_mask` (`float32`, `[B, 4, 128, T, 128]`)** (`T = 201` for `2.0s` windows at `48 kHz`).

Verified end-to-end on 3 real stereo slices from `demo/test.wav` using exact FP32 polyphase analysis/synthesis (`reports/prod_export_report.json`):

| File | Size | Latency (`2s`, CUDA) | `RTF` | Median Mask SNR | End-to-End Wav SNR *(med / min)* | `NaN/Inf` | SHA-256 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`subroformer_eco_core_fp16.onnx` ★** | **`187.95 MB`** | **`250.58 ms`** | **`0.1253`** | **`49.81 dB`** | **`63.36 / 62.14 dB`** | **`0`** | `287870c87170e4c2be9386c3473d21c37ff0520e50ed44b7344d1bc3b22fb2dd` |
| `subroformer_eco_core_fp32.onnx` | `373.81 MB` | `601.85 ms` | `0.3009` | `114.87 dB` | `126.49 / 124.97 dB` | `0` | `ffa6474c1efbe818b0b05258e5edd4129e975309ec3fc85f9f420d9dcd88d0ce` |

> **Recommendation:** Deploy **`subroformer_eco_core_fp16.onnx`** paired with `weights/dsp.safetensors` (`23.48 MB`) for standalone Rust (`ort` + `rustfft`) inference. It cuts size in half (`1.99×`), runs **`2.40×` faster** than `FP32 ONNX` on the same CUDA GPU (`601.85 → 250.58 ms`), and preserves **`63.36 dB` median end-to-end waveform SNR** (`62.14 dB` min).
