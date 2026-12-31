# Experimental Quantized ONNX Artifacts (`INT8-PC` & `Q4-WO`)

> **⚠️ Experimental Warning — Not Recommended for Production Audio Quality**
>
> Both artifacts below were built with `quant_pre_process`, `per_channel=True` selective quantization (`10` boundary/mask projection nodes excluded), and `MatMulNBits` 4-bit weight-only compression (`block_size=32`). While they shrink storage dramatically and run cleanly with **`0` NaN/Inf**, dynamic quantization without audio calibration degrades end-to-end waveform parity to **`25.56 dB` median WavSNR** (`17.80 dB` min) for `INT8-PC` and **`23.71 dB` median WavSNR** (`19.83 dB` min) for `Q4-WO`.
>
> For production audio fidelity and speed, use **`onnx/subroformer_eco_core_fp16.onnx`** (`187.95 MB`, **`63.36 dB` WavSNR**, `250.58 ms` CUDA).

Verified end-to-end on 3 real stereo slices from `demo/test.wav` (`reports/prod_export_report.json`):

| File | Method | Size | vs `FP32` | Provider | Mean (`2s`) | `RTF` | Mask SNR | End-to-End Wav SNR *(med / min)* | `NaN/Inf` | SHA-256 |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `subroformer_eco_core_int8_pc.onnx` | `quant_pre_process` + dynamic `per_channel=True` (`excl=10`) | `99.35 MB` | `3.76×` | `CPUExecutionProvider` | `6,915.97 ms` | `3.4580` | `13.81 dB` | `25.56 / 17.80 dB` | `0` | `f1b346f897ac9f20c7ed4babde81d8572facc2bb2b556b3c3607ddedecd6f57d` |
| `subroformer_eco_core_q4_wo.onnx` | `MatMulNBits` 4-bit (`block_size=32`, `sym=True`) | `64.24 MB` | `5.82×` | `CPUExecutionProvider` | `9,137.63 ms` | `4.5688` | `11.41 dB` | `23.71 / 19.83 dB` | `0` | `f200b4c12af4bed33d3122789e4c3ab35994958501678cbe428e40ca5c875f8c` |

*Legacy v1 file `subroformer_eco_core_int8.onnx` (`99.72 MB`, `9,063.73 ms` CPU, `14.24 dB` Mask SNR) has been superseded by `subroformer_eco_core_int8_pc.onnx` (`23.7%` faster on CPU).*

To promote `INT8` to production quality in a future release, calibrated **static PTQ** (with representative audio clips), **mixed-precision** (`FP16` attention/output head + `INT8` FFN), or **QAT** is required.
