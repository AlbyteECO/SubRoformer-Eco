# Architecture — SubRoformer-Eco Split-DSP & Model Soup

![Split-DSP Architecture](assets/subroformer_eco_architecture.png)

## 1. Split-DSP Separation Contract
Rather than forcing complex-valued polyphase filterbank math into ONNX (where cross-platform runtime support is brittle), `SubRoformer-Eco` strictly follows the upstream `SubRoformer` Split-DSP boundary:

1. **FP32 DSP Analysis (`rustfft` / `dsp.safetensors`):** Pads `48 kHz` stereo audio (`[B, 2, 96000]`) by `sb_factor`, runs `sb_filter.analysis`, and projects into real-valued subband features `[B, 128, T, 128]` (`T = 201` for `2.0s` windows).
2. **ONNX Neural Core (`MaskNetwork`):** Wraps `model.predict_mask(features)` with **FP32 I/O boundary**, running 12 axial RoFormer layers (`GEGLU`, `dim=576`, `97.235M` parameters) internally in `FP16` (or `FP32`) and returning real-valued masks `[B, 4, 128, T, 128]`.
3. **FP32 DSP Synthesis & Overlap-Add:** Applies masks to the exact FP32 subband residual and reconstructs four aligned `48 kHz` stereo stems (`vocals`, `bass`, `drums`, `other`) with `0`-sample drift.

## 2. Frozen Holdout Model Soup (`Ramen`)
Weight-space interpolation was executed in `FP32` and cast back to model dtype across **10 food-named candidates** (`Base`, `P1`, `P2`, `3C`):

```text
W_Ramen = 0.30 · W_Base(1.4M) + 0.35 · W_P2(step 4500) + 0.35 · W_3C(step 800)
```

```mermaid
flowchart TB
    Base["SubRoformer-B Base<br/>(1.4M EMA)"] -->|"× 0.30"| Soup["Ramen Final Weights<br/>subroformer_eco_final_v2.safetensors<br/>395.4 MB"]
    P2["Stage 3B Part 2<br/>(step 4500 EMA)"] -->|"× 0.35"| Soup
    P3C["Stage 3C Hard-Case Polish<br/>(step 800 EMA)"] -->|"× 0.35"| Soup
    Soup --> FP32["FP32 ONNX<br/>373.53 MB · 112.44 dB"]
    Soup --> FP16["FP16 ONNX (Prod ★)<br/>187.59 MB · 48.98 dB"]
    Soup --> INT8["INT8 ONNX (Exp)<br/>99.72 MB · 14.24 dB"]
```

## 3. Verified Tensor & Hash Summary
| Component | Input Shape | Output Shape | Size | SHA-256 (prefix) |
| :--- | :--- | :--- | :---: | :--- |
| `subroformer_eco_final_v2.safetensors` | `[B, 2, 96000]` | `[B, 4, 2, 96000]` | `395.40 MB` | `3e3ccbcc6744` |
| `dsp.safetensors` | Polyphase filterbank state | — | `23.48 MB` | *(see `dsp_buffers.json`)* |
| `subroformer_eco_core_fp32.onnx` | `[B, 128, T, 128]` | `[B, 4, 128, T, 128]` | `373.53 MB` | `434322e15710` |
| **`subroformer_eco_core_fp16.onnx`** | `[B, 128, T, 128]` | `[B, 4, 128, T, 128]` | **`187.59 MB`** | `9d195ddce953` |
| `subroformer_eco_core_int8.onnx` | `[B, 128, T, 128]` | `[B, 4, 128, T, 128]` | `99.72 MB` | `ee9b3fa28340` |
