# PyTorch Master Weights & DSP State

| File | Size | SHA-256 | Description |
| :--- | :---: | :--- | :--- |
| `subroformer_eco_final_v2.safetensors` | `395.40 MB` | `3e3ccbcc6744865e2e7961d6526ddcabeb19d6f8d38a862444fcff7ffbb4e84f` | Final **`Ramen`** Model Soup (`0.30 Base + 0.35 P2 + 0.35 3C`) |
| `dsp.safetensors` | `23.48 MB` | *(see `dsp_buffers.json`)* | Exact `sb_filter` polyphase filterbank state for FP32 Split-DSP |
| `dsp_buffers.json` | `< 1 KB` | Included in folder | Tensor shapes, dtypes, and SHA-256 descriptor for `dsp.safetensors` |

Upload the binary `.safetensors` files alongside this README when publishing to Hugging Face Hub (`AlbyteECO/SubRoformer-Eco`).
