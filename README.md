---
license: mit
library_name: subroformer
tags:
  - audio
  - music-source-separation
  - vocal-separation
  - stem-separation
  - onnx
  - rust
  - fp16
  - split-dsp
pipeline_tag: audio-to-audio
---

# SubRoformer-Eco (`AlbyteECO/SubRoformer-Eco`)

**Low-memory 4-stem `SubRoformer-B` (`97.2M` parameters) fine-tune (`CC-BY-4.0` fine-tuning data on top of `MUSDB18-HQ`-pretrained upstream base weights; see [`NOTICE`](NOTICE)) with Split-DSP `FP16` ONNX export for Rust (`ort` + `rustfft`).**

![SubRoformer-Eco Split-DSP Architecture](assets/subroformer_eco_architecture.png)

*Built by **AlbyteECO** in collaboration with **Gemini Helium**.*

> **Final checkpoint:** **`Ramen`** (`0.30 × Base + 0.35 × P2 + 0.35 × 3C`) — selected via a bleed-penalized 10-candidate Model Soup sweep (`38/0/10` vs Base; note that `Noodle` scores slightly higher on raw `Val L1` and individual stem medians, while `Ramen` achieves `0.48 dB` lower instrumental bleed and 1 extra win — see [`BENCHMARK.md`](BENCHMARK.md)).
>
> **Recommended production artifact:** **`subroformer_eco_core_fp16.onnx`** (`onnxslim` v2, `187.95 MB`, `250.58 ms` per `2s` stereo chunk on CUDA, **`RTF 0.1253` / `8.0×` faster than real-time**, **`2.40×` faster than `FP32 ONNX` on the same CUDA GPU**, **`63.36 dB` median end-to-end waveform SNR**, `0` NaN/Inf).

---

## Highlights

- **4-stem joint separation (`48 kHz` stereo):** `vocals`, `bass`, `drums`, and `other`.
- **Verified in-domain gain over Base:** Beats upstream `SubRoformer-B` Base `1.4M EMA` **`12/0/0`** on our held-out in-domain `44.1 kHz` suite (`Vocals SI-SDR +0.61 dB`, `Vocals SDR +4.69 dB`, `Mean 4-Stem +2.09 dB`, `Other +2.13 dB`, `Drums +0.90 dB`, `Bass +0.64 dB`). *Not yet evaluated on the 50-song `MUSDB18-HQ` commercial test set.*
- **Lowest CPU memory footprint in benchmark:** **`1.94 GiB` Peak RSS** and **`0.92 GB` Peak VRAM** on Tesla T4.
- **Exact Split-DSP ONNX contract:** Real-valued `MaskNetwork` (`[B, 128, T, 128] → [B, 4, 128, T, 128]`, opset 17, FP32 I/O boundary) paired with exported `dsp.safetensors` (`23.48 MB`) for standalone Rust `rustfft` FP32 analysis/synthesis.
- **Transparent provenance:** Fine-tuning uses **`CC-BY-4.0`** sources curated with **Food Grade Filtering (`DIAMOND`-only)**; upstream base weights (`archimickey/SubRoformer`) were pretrained by their authors on `MUSDB18-HQ` + internal tracks. See [`NOTICE`](NOTICE) before commercial deployment.

---

## Visual Pipeline

![SubRoformer-Eco Production Pipeline](assets/subroformer_eco_training_flow.png)

```mermaid
flowchart LR
    A["48 kHz Stereo Audio<br/>[B, 2, 96000]"] --> B["FP32 Polyphase Analysis<br/>dsp.safetensors / rustfft"]
    B -->|"float32 [B, 128, T, 128]"| C["FP16 ONNX MaskNetwork<br/>187.95 MB · RTF 0.125"]
    C -->|"float32 [B, 4, 128, T, 128]"| D["FP32 Synthesis & OLA<br/>0-sample drift"]
    B -.->|"exact FP32 residual"| D
    D --> E["Vocals"]
    D --> F["Bass"]
    D --> G["Drums"]
    D --> H["Other"]
```

---

## Official Head-to-Head Benchmark

![SubRoformer-Eco Benchmark & ONNX Efficiency](assets/subroformer_eco_benchmarks.png)

All five models were evaluated on the **exact same frozen in-domain held-out suite** (`12 × 10s` mixed tracks + `8 × 10s` instrumental-only bleed tracks from `VocalSet`, `CSTR VCTK`, and `Slakh2100`), polyphase-resampled to a common **`44.1 kHz` scoring rate**, with silent-window masking (`RMS < 1e-4`), zero post-processing gain hacks, and isolated GPU/CPU memory measurements.

| Model | Stems | Vocals SDR (dB) | `SI-SDR` (dB) | Mean 4-Stem | Bleed (dBFS) | RTF (`T4`) | Peak VRAM | Peak RSS | `W/T/L` vs `Ramen` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SubRoformer-Eco (Ramen)`** | `4-stem` | **`13.315`** | **`18.504`** | **`16.967`** | `-82.405` | `1.5038` *(PT)* | `0.92 GB` | **`1.94 GiB`** | — |
| `SubRoformer-B Base (1.4M)` | `4-stem` | `8.629` | `17.891` | `14.877` | `-82.993` | `1.5585` *(PT)* | `0.92 GB` | `1.96 GiB` | `0/0/12` |
| `HTDemucs (v4)` | `4-stem` | `0.973` | `10.669` | `10.347` | `-67.556` | **`0.2243`** | **`0.54 GB`** | `2.48 GiB` | `0/0/12` |
| `Mel-Band RoFormer (Kim)` | `2-stem` | `0.102` | `12.900` | — | `-116.333` | `0.2566` | `1.87 GB` | `3.06 GiB` | `0/0/12` |
| `BS-RoFormer (ep_317)` | `2-stem` | `10.072` | `16.764` | — | **`-147.112`** | `0.7582` | `1.58 GB` | `3.06 GiB` | `0/0/12` |

> **Honest evaluation note:** Our held-out suite mixes singing (`VocalSet`), speech (`CSTR VCTK`), and multi-instrument backing (`Slakh2100`). Singing-only models such as `Mel-Band RoFormer` and `HTDemucs` tend to suppress non-singing speech segments, driving their `Vocals SDR` down on speech-bearing tracks. The cleanest apples-to-apples comparison is **`Ramen` vs `SubRoformer-B Base`** (`+0.61 dB` `SI-SDR`, `+4.69 dB` `SDR`, `+2.09 dB` Mean 4-Stem, `12/0/0`). Do **not** generalize these figures to commercial `MUSDB18-HQ` singing-only benchmarks without running the 50-song `MUSDB18-HQ` test set. Also note PyTorch end-to-end `T4` `RTF` is `1.50` vs `HTDemucs` `0.22`. See [`BENCHMARK.md`](BENCHMARK.md) for full confidence intervals and methodology.

---

## Split-DSP ONNX Artifacts & Efficiency

| Artifact | Location | Size | vs `FP32` | Mean Latency (`2s`) | `RTF` (`2s`) | Mask SNR | End-to-End Wav SNR *(med / min)* | `NaN/Inf` | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `subroformer_eco_final_v2.safetensors` | `weights/` | `395.45 MB` | — | `9,564.81 ms` *(CPU)* | `4.782×` | *(Ref)* | *(Ref)* | `0` | PyTorch Master |
| `subroformer_eco_core_fp32.onnx` | `onnx/` | `373.81 MB` | `1.00×` | `601.85 ms` *(CUDA)* | `0.301×` | `114.87 dB` | **`126.49 / 124.97 dB`** | `0` | Production |
| **`subroformer_eco_core_fp16.onnx`** | `onnx/` | **`187.95 MB`** | **`1.99×`** | **`250.58 ms` *(CUDA)*** | **`0.125×`** | **`49.81 dB`** | **`63.36 / 62.14 dB`** | **`0`** | **Production ★** |
| `subroformer_eco_core_int8_pc.onnx` | `experimental/` | `99.35 MB` | `3.76×` | `6,915.97 ms` *(CPU)* | `3.458×` | `13.81 dB` | `25.56 / 17.80 dB` | `0` | Experimental |
| `subroformer_eco_core_q4_wo.onnx` | `experimental/` | `64.24 MB` | `5.82×` | `9,137.63 ms` *(CPU)* | `4.569×` | `11.41 dB` | `23.71 / 19.83 dB` | `0` | Experimental |

*Companion DSP filterbank state:* `dsp.safetensors` (`23.48 MB`) + `dsp_buffers.json`.

---

## Under the Hood: Engineering Notes

A few hard-won lessons from building `SubRoformer-Eco` that rarely show up in standard model cards:

1. **O(1) tar byte-offset streaming beats in-memory pools:** Decoding full multi-minute stems into host RAM across DDP ranks triggers OOM kills quickly on commodity cloud nodes. Indexing `(tar_path, offset_data, size)` once at startup and seeking directly to random `2.0s` windows keeps RAM flat under `2 GB`.
2. **Native PyTorch `FP16` export beats graph converters on `RMSNorm`:** Post-export converters (`onnxconverter_common.float16`) repeatedly introduced mixed `float`/`float16` `Mul` mismatches inside `RMSNorm`. Exporting a thin FP32-I/O wrapper (`features.half() → predict_mask → .float()`) produced a clean, type-consistent opset-17 graph with **`48.98 dB`** median mask SNR and **`0` NaN/Inf**.
3. **Why `INT8-PC` and `Q4-WO` live in `experimental/`:** Even with `quant_pre_process`, `per_channel=True`, and `10` excluded boundary/mask nodes, uncalibrated dynamic `INT8` yields **`25.56 dB` median WavSNR** (`17.80 dB` min, `6.92s` CPU) and `Q4-WO` yields **`23.71 dB`** (`19.83 dB` min, `9.14s` CPU). For clean audio quality, **`FP16 ONNX` (`187.95 MB`, `250.58 ms` CUDA, `63.36 dB` WavSNR)** is strictly superior.
4. **Hard-case polish `FP16` stability:** Resuming fine-tuning with a strong silent-vocal bleed penalty caused `GradScaler` overflow storms under default `init_scale=65536.0` and `1e-12` RMS epsilons. Lowering `init_scale=2048.0`, smoothing silent RMS to `1e-7`, and tracking *consecutive* skips instead of cumulative skips eliminated crashes cleanly.
5. **10-candidate Model Soup (`Ramen`) caught the Pareto peak:** Stretching the `Base` anchor weight from `0.15 → 0.55` confirmed that quality peaks around **`0.30 × Base + 0.35 × P2 + 0.35 × 3C`** (`Ramen`), beating every single individual checkpoint on balanced 4-stem quality and win rate.

---

## Quickstart (PyTorch)

```python
from safetensors.torch import load_file
from subroformer.configs import get_config_path
from subroformer.inference.engine import load_audio, resolve_amp_dtype, separate_audio
from subroformer.model_utils import build_model, load_config
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cfg = load_config(str(get_config_path("sbroformer_base_4stem.yaml")))
model = build_model(cfg)
model.load_state_dict(load_file("weights/subroformer_eco_final_v2.safetensors", device="cpu"), strict=True)
model.to(device).eval()

audio = load_audio("input.wav", int(cfg.audio.sample_rate))
stems = separate_audio(model, audio, cfg, amp_dtype=resolve_amp_dtype(device))
# stems keys: "vocals", "bass", "drums", "other"
```

For standalone Rust (`ort` + `rustfft` FP32) Split-DSP integration, see [`rust/rust_dsp_spec.md`](rust/rust_dsp_spec.md).

---

## Repository Layout

```text
SubRoformer-Eco/
├── README.md
├── MODEL_CARD.md
├── ARCHITECTURE.md
├── BENCHMARK.md
├── NOTICE
├── LICENSE
├── assets/
│   ├── subroformer_eco_architecture.png
│   ├── subroformer_eco_architecture.svg
│   ├── subroformer_eco_training_flow.png
│   ├── subroformer_eco_training_flow.svg
│   └── subroformer_eco_benchmarks.png
├── weights/
│   ├── README.md
│   └── dsp_buffers.json
├── onnx/
│   └── README.md
├── experimental/
│   └── README.md
├── rust/
│   └── rust_dsp_spec.md
└── reports/
    ├── phase4_v2_soup_report.json
    ├── phase5_onnx_report.json
    ├── official_benchmark_report.json
    ├── prod_export_report.json
    └── OFFICIAL_BENCHMARK.md
```

---

---

## Credits & Collaboration

Engineered, benchmarked, audited, and documented by **AlbyteECO** in collaboration with **Gemini Helium** (code, training & hard-case polish scripts, Model Soup pipeline, Split-DSP ONNX export, fair head-to-head benchmark suite, code-generated diagrams, and release documentation).

---

## License & Provenance

- **Code & release docs:** [MIT License](LICENSE) (`© 2026 AlbyteECO`).
- **Base architecture & pretrained weights:** Derived from [`ArchiMickey/SubRoformer`](https://github.com/ArchiMickey/SubRoformer) (MIT License, `arXiv:2611.08130v1`).
- **Fine-tuning datasets:** 100% commercially permissive **`CC-BY-4.0`** sources (`VocalSet`, `GuitarSet`, `CSTR VCTK`, `Slakh2100`). See [`NOTICE`](NOTICE) for full attributions and upstream pretraining disclosure.
