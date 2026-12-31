# Official Benchmark Report — SubRoformer-Eco (`Ramen`)

![SubRoformer-Eco Benchmark Chart](assets/subroformer_eco_benchmarks.png)

## 1. Fair Evaluation Protocol
Every contender was benchmarked on identical frozen audio and hardware using seven fairness rules:
1. **Identical frozen suite:** `12` stereo mixed tracks (`10s` each = `120s` total) + `8` instrumental-only bleed tracks (`80s` total) from held-out `VocalSet`, `CSTR VCTK`, and `Slakh2100` tails.
2. **Unified scoring rate:** All outputs are polyphase-resampled to **`44,100 Hz`** before metric computation (zero header-rate cheating).
3. **Zero post-processing bias:** No peak renormalization, EQ, or noise-gating is applied after separation.
4. **Silent-window masking:** Windows with reference `RMS < 1e-4` are excluded from `SDR`/`SI-SDR` (following `museval`), while silent-clip leakage is scored separately via **`bleed_dbfs`**.
5. **Robust statistics:** Median-across-songs of per-song `1s`-window median SDR + **95% bootstrap CI** (`2,000` resamples) + paired **`W/T/L` vs `Ramen`**.
6. **Isolated timing & memory:** `1` warmup pass excluded; `torch.cuda.empty_cache()` and `reset_peak_memory_stats()` called between every contender.
7. **Full transparency:** Reports stems count, license status, caveats, and exact machine-readable JSON outputs in [`reports/`](reports/).

## 2. Five-Model Head-to-Head Scorecard

| Model | Stems | Vocals SDR (dB) | 95% CI | `SI-SDR` | Bass | Drums | Other | Mean 4-Stem | Bleed (dBFS) | RTF (`T4`) | VRAM | Peak RSS | `W/T/L` vs `Ramen` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SubRoformer-Eco (Ramen)`** | `4` | **`13.315`** | `[8.68, 16.35]` | **`18.504`** | **`16.011`** | **`19.203`** | **`19.336`** | **`16.967`** | `-82.405` | `1.5038` | `0.92 GB` | **`1.94 GiB`** | — |
| `SubRoformer-B Base (1.4M)` | `4` | `8.629` | `[3.67, 15.49]` | `17.891` | `15.374` | `18.299` | `17.205` | `14.877` | `-82.993` | `1.5585` | `0.92 GB` | `1.96 GiB` | `0/0/12` |
| `HTDemucs (v4)` | `4` | `0.973` | `[-0.04, 4.11]` | `10.669` | `11.378` | `16.249` | `12.787` | `10.347` | `-67.556` | **`0.2243`** | **`0.54 GB`** | `2.48 GiB` | `0/0/12` |
| `Mel-Band RoFormer (Kim)` | `2` | `0.102` | `[0.00, 9.59]` | `12.900` | — | — | — | — | `-116.333` | `0.2566` | `1.87 GB` | `3.06 GiB` | `0/0/12` |
| `BS-RoFormer (ep_317)` | `2` | `10.072` | `[5.97, 15.28]` | `16.764` | — | — | — | — | **`-147.112`** | `0.7582` | `1.58 GB` | `3.06 GiB` | `0/0/12` |

### Key Caveat on Singing vs. Speech Tracks
Half of the vocal stems in this suite come from **speech (`CSTR VCTK`)** and solo vocal exercises (`VocalSet`). Models trained predominantly on commercial singing (`Mel-Band RoFormer`, `HTDemucs`) intentionally suppress speech-like audio, which depresses their `Vocals SDR` on speech-bearing mixtures. On pure music singing benchmarks (such as `MUSDB18-HQ`), `BS-RoFormer` and `Mel-Band RoFormer` remain top-tier vocal specialists. The most direct apples-to-apples gain here is **`Ramen` vs `SubRoformer-B Base` (`+4.69 dB` Vocals SDR, `+2.09 dB` Mean 4-Stem, `12/0/0`)**.

## 3. 10-Candidate Final Model Soup Sweep (`2.0s` Frozen Holdout)

| Candidate | `(Base / P1 / P2 / 3C)` | Val L1 | Vocals *(med)* | Bass *(med)* | Drums *(med)* | Other *(med)* | Mean *(all crops)* | Bleed (dBFS) | `W/T/L` vs Base |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` | `1.00 / 0.00 / 0.00 / 0.00` | `0.00775` | `15.581` | `13.272` | `15.224` | `17.205` | `10.743` | `-85.088` | `0/48/0` |
| `Cheese` | `0.00 / 0.00 / 0.00 / 1.00` | `0.00568` | **`17.276`** | `14.040` | `15.458` | `17.949` | `11.600` | `-80.817` | `35/0/13` |
| `Butter` | `0.15 / 0.00 / 0.00 / 0.85` | `0.00578` | `17.228` | `14.002` | `15.413` | `17.936` | `11.641` | `-81.781` | `37/0/11` |
| `Yogurt` | `0.25 / 0.00 / 0.00 / 0.75` | `0.00595` | `17.178` | `14.007` | `15.379` | `17.921` | `11.596` | `-82.314` | `37/1/10` |
| `Waffle` | `0.35 / 0.00 / 0.00 / 0.65` | `0.00627` | `17.149` | `13.997` | `15.354` | `17.906` | `11.480` | `-82.801` | `38/1/9` |
| `Donut` | `0.45 / 0.00 / 0.00 / 0.55` | `0.00642` | `17.140` | `13.965` | `15.355` | `17.884` | `11.479` | `-83.232` | `39/0/9` |
| `Pretzel` | `0.55 / 0.00 / 0.00 / 0.45` | `0.00670` | `17.107` | `13.443` | `15.356` | `17.581` | `11.347` | **`-83.808`** | `39/0/9` |
| `Biscuit` | `0.00 / 0.00 / 0.40 / 0.60` | **`0.00561`** | `17.275` | **`14.174`** | **`15.513`** | **`17.979`** | `11.609` | `-80.989` | `36/0/12` |
| `Noodle` | `0.20 / 0.00 / 0.30 / 0.50` | `0.00574` | `17.244` | `14.053` | `15.443` | `17.956` | **`11.663`** | `-82.289` | `37/0/11` |
| **`Ramen` ★** | **`0.30 / 0.00 / 0.35 / 0.35`** | `0.00585` | `17.190` | `14.005` | `15.414` | `17.947` | `11.647` | `-82.766` | `38/0/10` |
| `Pizza` | `0.30 / 0.10 / 0.20 / 0.40` | `0.00590` | `17.184` | `14.000` | `15.391` | `17.935` | `11.614` | `-82.750` | `38/0/10` |

> **Metric definition note:** `Vocals / Bass / Drums / Other` columns report **per-stem medians** across the 48 crops (e.g., for `Ramen`, avg of medians = **`16.139 dB`**), whereas `Mean (all crops)` reports the **arithmetic mean** across all `[48, 4]` crop-stem entries (`11.647 dB`, lower because it includes quiet/empty 2.0s crop outliers). Also note that **`Noodle`** wins slightly on `Val L1`, all 4 stem medians, and `Mean (all crops)`, while **`Ramen`** wins on bleed (`-82.77` vs `-82.29 dBFS`) and win count (`38/0/10` vs `37/0/11`).

## 4. Split-DSP ONNX End-to-End Parity (`onnxslim` v2, `3× 2.0s demo/test.wav` slices)

Full machine-readable report: [`reports/prod_export_report.json`](reports/prod_export_report.json). All variants were reconstructed end-to-end through exact FP32 polyphase analysis/synthesis (`dsp.safetensors`).

| Format | Size (MB) | vs `FP32` | Provider | Mean (`2s`) | `RTF` | Mask SNR | End-to-End Wav SNR *(med / min)* | `NaN/Inf` | Status |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `FP32 ONNX` (`onnxslim`) | `373.81` | `1.00×` | `CUDAExecutionProvider` | `601.85 ms` | `0.3009` | `114.87 dB` | **`126.49 / 124.97 dB`** | `0` | Production |
| **`FP16 ONNX` (`onnxslim`) ★** | **`187.95`** | **`1.99×`** | `CUDAExecutionProvider` | **`250.58 ms`** | **`0.1253`** | **`49.81 dB`** | **`63.36 / 62.14 dB`** | **`0`** | **Production ★** |
| `INT8-PC ONNX` *(exp.)* | `99.35` | `3.76×` | `CPUExecutionProvider` | `6,915.97 ms` | `3.4580` | `13.81 dB` | `25.56 / 17.80 dB` | `0` | Experimental |
| `Q4-WO ONNX` *(exp.)* | `64.24` | `5.82×` | `CPUExecutionProvider` | `9,137.63 ms` | `4.5688` | `11.41 dB` | `23.71 / 19.83 dB` | `0` | Experimental |

*(Same-GPU comparison: `FP16 ONNX` `250.58 ms` vs `FP32 ONNX` `601.85 ms` = **`2.40×` speedup** on CUDA. `INT8-PC` improves CPU latency by **`23.7%`** over the legacy v1 dynamic INT8 export (`9,063.73 → 6,915.97 ms`), but both `INT8-PC` and `Q4-WO` remain in `experimental/` due to degraded waveform parity without calibration/QAT. Cross-device GPU-vs-CPU ratios are intentionally omitted from headlines.)*
