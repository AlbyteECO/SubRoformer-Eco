# Experimental Artifacts — Selective `INT8` ONNX

> **⚠️ Experimental Warning — Not Recommended for Production Audio Quality**
>
> `subroformer_eco_core_int8.onnx` shrinks the neural core to **`99.72 MB`** (`3.75×` smaller than `FP32`), but dynamic weight quantization degrades mask fidelity to **`14.24 dB` median SNR** (`10.10 dB` min SNR, `max_abs_err = 3.361558`), even with `8` boundary/mask projection nodes excluded.
>
> On CPU (`CPUExecutionProvider`), it averages **`9,063.73 ms`** per `2.0s` stereo chunk (`RTF 4.5319`). For production quality and speed, use **`onnx/subroformer_eco_core_fp16.onnx`** (`187.59 MB`, `48.98 dB` SNR, `253.75 ms` CUDA).

| File | Size | Provider | Mean (`2s`) | Median Mask SNR | `NaN/Inf` | SHA-256 |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| `subroformer_eco_core_int8.onnx` | `99.72 MB` | `CPUExecutionProvider` | `9,063.73 ms` | `14.24 dB` | `0` | `ee9b3fa2834081d52d17002d1ca45db724df68eccdce20199d2d07b4a5cf640a` |
