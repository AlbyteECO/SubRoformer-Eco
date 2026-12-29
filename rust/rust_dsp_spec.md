# Rust Split-DSP Integration Spec (`ort` + `rustfft` FP32)

## 1. Boundary Contract
- **Sample Rate:** `48,000 Hz` stereo (`[B, 2, 96000]` per `2.0s` window)
- **DSP Filterbank State:** `weights/dsp.safetensors` (`23.48 MB`, descriptors in `weights/dsp_buffers.json`)
- **ONNX Session Input:** `"subband_features"` — `float32`, shape `[B, 128, T, 128]` (`T = 201` for `96,000` samples)
- **ONNX Session Output:** `"complex_mask"` — `float32`, shape `[B, 4, 128, T, 128]` (stem order: `0=vocals, 1=bass, 2=drums, 3=other`)
- **Precision Rule:** Keep analysis, mask multiplication, inverse synthesis, and overlap-add strictly in **`f32`**. Only the neural core runs internally in `FP16` (`onnx/subroformer_eco_core_fp16.onnx`).

## 2. Minimal Processing Loop
1. Pad stereo window `[2, 96000]` using `sb_factor` (exact match to `SBRoformer.pad_audio`).
2. Run polyphase analysis with `dsp.safetensors` + `rustfft` in `f32` to produce `[1, 128, 201, 128]`.
3. Execute `ort::Session::run` returning `[1, 4, 128, 201, 128]` masks (`f32`).
4. Multiply each stem mask against the exact `f32` subband residual from step 2.
5. Run inverse synthesis and Hann-windowed overlap-add (`50%` recommended balanced overlap; `75%` for maximum continuity) trimming padding to guarantee **`0`-sample drift**.

## 3. Target Runtime Envelope
- **Model File:** `187.59 MB` (`FP16 ONNX`) + `23.48 MB` (`dsp.safetensors`) = **`211.07 MB` total bundle**
- **Latency (CUDA EP):** `~254 ms` per `2.0s` chunk (`RTF 0.127`)
- **Peak Memory Budget:** `< 2.50 GiB` RSS (verified PyTorch baseline: `1.94 GiB` RSS / `0.92 GB` VRAM)
