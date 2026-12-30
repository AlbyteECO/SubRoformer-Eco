# Model Card — SubRoformer-Eco (`Ramen`)

## Model Details
- **Repository:** `AlbyteECO/SubRoformer-Eco`
- **Base Model:** `archimickey/SubRoformer` (`SubRoformer-B` Base `1.4M EMA`, `GEGLU`, `97.235M` parameters, `48 kHz` stereo, 4-stem joint)
- **Final Release Checkpoint:** `Ramen` (`0.30 × Base + 0.35 × P2 + 0.35 × 3C`)
- **Primary Production Artifact:** `subroformer_eco_core_fp16.onnx` (`187.59 MB`, opset 17, FP32 I/O boundary)
- **Engineering & Documentation:** AlbyteECO × **Gemini Helium**
- **License:** MIT (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE))

## Intended Use
- Offline and near-real-time **4-stem music & speech separation** (`vocals`, `bass`, `drums`, `other`) at `48 kHz` stereo.
- Edge, desktop, and backend deployment via **Rust Split-DSP** (`ort` ONNX Runtime + `rustfft` FP32 polyphase filterbank).
- Environments requiring **low memory footprint** (`0.92 GB` Peak VRAM, `1.94 GiB` Peak CPU RSS).

## Out-of-Scope / Known Limitations
- **Experimental `INT8` quality:** `experimental/subroformer_eco_core_int8.onnx` (`99.72 MB`) drops median mask SNR to `14.24 dB` and is **not recommended** for mastering or high-fidelity vocal extraction. Use `FP16 ONNX` (`187.59 MB`, `48.98 dB`).
- **Evaluation domain caveat:** Reported multi-window benchmark improvements (`+4.69 dB` Vocals SDR, `+2.09 dB` Mean 4-Stem vs `Base`) are measured on held-out segments from our `CC-BY-4.0` evaluation suite (`VocalSet`, `CSTR VCTK`, `Slakh2100`), not on commercial `MUSDB18-HQ` test songs.
- **Silent-floor nuance:** `BS-RoFormer` and `Mel-Band RoFormer` achieve deeper absolute silence on instrumental-only clips (`-147.11 dBFS` / `-116.33 dBFS`) than `Ramen` (`-82.41 dBFS`), though `-82.41 dBFS` remains well below typical audible noise floors.

## Training & Data Hygiene
- **Commercially permissive fine-tuning:** Strictly `CC-BY-4.0` curated sources (`VocalSet`, `GuitarSet`, `CSTR VCTK`, `Slakh2100`) filtered through **Food Grade Filtering (FgF)** so only `DIAMOND`-tier audio entered training.
- **Upstream provenance disclosure:** Upstream `archimickey/SubRoformer` base weights were originally pretrained on `MUSDB18-HQ` plus internal tracks as documented by its authors. Full details appear in [`NOTICE`](NOTICE).
- **Zero-regression safeguard:** Selected via a 10-candidate Model Soup sweep (`Cheese`, `Butter`, `Yogurt`, `Waffle`, `Donut`, `Pretzel`, `Biscuit`, `Noodle`, `Ramen`, `Pizza`).

## Hardware Envelope
- **Training:** `2× NVIDIA Tesla T4` (`sm_75`, `FP16 + GradScaler` hardened, `FP32 RMSNorm`, `SDPA EFFICIENT_ATTENTION`).
- **Inference (`FP16 ONNX` CUDA):** `253.75 ms` per `2.0s` stereo chunk (`RTF 0.1269`), `0` NaN/Inf.
- **Inference (PyTorch `separate_audio` T4):** `0.92 GB` Peak VRAM, `1.94 GiB` Peak CPU RSS.
