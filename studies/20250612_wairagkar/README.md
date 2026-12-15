# `studies/20250612_wairagkar` — Wairagkar et al., *Nature* 2025 (Instantaneous Voice Synthesis, T15): zero → LPCNet → Mel Pearson $r$

All commands run from the repository root. [中文版](README_cn.md) · Interactive companion: [tutorial.ipynb](tutorial.ipynb) · Background and comparison rules: [evaluation protocol](docs/20261124_evaluation_protocol/README.md).

- **Paper**: Wairagkar, M. et al. An instantaneous voice-synthesis neuroprosthesis. *Nature* **642**, 417–424 (2025-06-12). [doi:10.1038/s41586-025-09127-3](https://doi.org/10.1038/s41586-025-09127-3)
- **Dataset & Released Weights**: Dryad [`doi:10.5061/dryad.2280gb64f`](https://doi.org/10.5061/dryad.2280gb64f)
- **Upstream Code**: [`Neuroprosthetics-Lab/brain-to-voice-2025`](https://github.com/Neuroprosthetics-Lab/brain-to-voice-2025)

| Budget | Wall time |
|---|---|
| Steps 0–1 (download `t15_neural_data.zip`, 26.16 GB; read directly from ZIP without extracting) | Download-bound |
| Step 2 (Tier-1 official `.h5` encoder inference, feature-level correlation) | ≈ 10–15 min (1.5 GB VRAM / CPU fallback) |
| Step 3 (Tier-2 full-trial LPCNet vocoder synthesis + 40-band Mel Pearson $r$, 20 trials/day) | ≈ 15–20 min (requires compiled `lpcnet_demo` in WSL) |

*(Unlike the seven brain-to-text studies, Wairagkar et al. synthesize continuous speech audio directly from neural activity via an LPCNet vocoder — there is **no** KenLM or text language-model stage.)*

## Step 0 — Environment (once)

Requires `tensorflow` 2.14 (for the authors' released Keras `.h5` models) and `librosa` (for 40-band Mel spectrograms). Step 3 additionally uses the official Xiph **`lpcnet_demo`** vocoder binary compiled in **WSL (Ubuntu)**.

```powershell
conda env create -f environment.yml
conda activate bci-repro
python shared/tools/setup_upstream.py --study 20250612_wairagkar
```

## Step 1 — Download → save as

Both the neural data and the per-day released `.h5` decoders are read directly from `t15_neural_data.zip` (no separate extraction step is required for Steps 2–4):

| From [Dryad](https://doi.org/10.5061/dryad.2280gb64f) | Save as | Size |
|---|---|---|
| `t15_neural_data.zip` | `studies/20250612_wairagkar/data/raw/dryad_2280gb64f/dryad_2280gb64f__t15_neural_data.zip` | 26.16 GB |

## Step 2 — Run the authors' released neural-to-voice `.h5` decoders (Tier 1)

*Where the test set appears:* each held-out evaluation day is decoded strictly causally by the official pretrained `.h5` checkpoint trained on all *earlier* days (e.g., `t15_day195` is decoded by `brain2voice_t15_day193.h5`; `t15_day179` by `brain2voice_t15_day174.h5`). Channels are reordered via `data_utils.reorder_channels` (matching the official notebook).

```powershell
$env:BCI_RUN_ID = "reader_tier1_official"
python studies/20250612_wairagkar/code/infer.py
```

Expected (raw 20-dim LPCNet feature Pearson $r$ on non-silent frames defined by official `word_indices`, before waveform vocoding):
- **`t15_day179`** (139 eval trials): `r = 0.458 ± 0.073`
- **`t15_day195`** (147 eval trials): `r = 0.488 ± 0.073`
- **2-day grand mean**: `r = 0.473 ± 0.021`

## Step 3 — Full-trial LPCNet vocoding & 40-band Mel Pearson $r$ (Tier 2)

To match the paper's Fig. 2b acoustic metric (*40-band Mel-spectrogram Pearson correlation at 16 kHz after removing inter-word silences*), `evaluate.py` (`tier2_mel_full_trial.py`) synthesizes each complete trial (predicted and target features) through the Xiph `lpcnet_demo -synthesis` vocoder in WSL, computes 40-band log-power Mel spectrograms (`n_fft=512, hop_length=160`), and drops inter-word silence frames in the Mel domain:

```powershell
$env:BCI_RUN_ID = "reader_tier2_mel"
python studies/20250612_wairagkar/code/evaluate.py
```

Expected (20 eval trials per day, paper-faithful full-trial synthesis):
- **`t15_day195` (paper demo day)**: Mel Pearson **$r = 0.686 \pm 0.037$** (spectral distortion $1 - r = 31.4\%$; Figure 2e bar)
- **`t15_day179`**: Mel Pearson **$r = 0.612 \pm 0.050$**
- **2-day mean**: **$r = 0.649$** vs. paper Fig. 2b online real-time synthesis anchor **$r = 0.83 \pm 0.04$** ($1 - r = 17.0\%$, trained on 3× RTX 3090 + RTX A6000).

## Step 4 — (Optional) Unified session format (HDF5) + validation

Exports a day's neural arrays, speech indices, and target speech features into the repository's shared 10 ms HDF5 session format and verifies trial-by-trial traceability:

```powershell
python studies/20250612_wairagkar/code/export_sessions.py --session t15_day195
python shared/tools/validate_session.py studies/20250612_wairagkar/data/processed/t15/dryad_2280gb64f_day195.h5 --source trials
```

## Notes

- **Why there is no WER bar in Figure 2f / Table 2**: the paper's word error rate (`43.8%` median) comes from human listeners transcribing synthesized audio clips rather than a deterministic text language model; our automated reproduction therefore reports the deterministic acoustic Mel Pearson $r$ (and $1 - r$) in Figure 2e.
- Training the full multi-GPU brain-to-voice model from scratch is not required to verify the released checkpoints; see the [evaluation protocol](docs/20261124_evaluation_protocol/README.md) for frame-alignment (`ALIGN = 63`) and Mel-parameter diagnostics (`code/mel_param_scan.py`).
