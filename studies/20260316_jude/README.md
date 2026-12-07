# `studies/20260316_jude` — Jude et al., *Nature Neuroscience* 2026a (Touch-Typing Neuroprosthesis, T17 & T18)

Reproduce the T17/T18 bimanual typing neuroprosthesis **from raw neural recordings to the character error rate (CER)** on a single consumer GPU, using our faithful PyTorch port of the TF 2.14 upstream trainer. The word-level stage (WER, typing 5-gram decode) is a separate downstream step in WSL — everything on this page runs on plain Windows (or Linux) with CUDA.

- **Paper**: Jude, J. et al. Restoring rapid natural bimanual typing with a neuroprosthesis after paralysis. *Nat. Neurosci.* **29**, 2613–2622 (2026-03-16). [doi:10.1038/s41593-026-02218-y](https://doi.org/10.1038/s41593-026-02218-y)
- **Dataset**: Dryad [`doi:10.5061/dryad.cz8w9gjjk`](https://doi.org/10.5061/dryad.cz8w9gjjk) — 16 typing sessions (8 × T17, 8 × T18; `Data.zip` ~19.5 GB; `LanguageModels.zip` ~18.5 GB **only** needed for word decoding)
- **Upstream code**: [`justin-jude/typingBCI`](https://github.com/justin-jude/typingBCI) (the MAT→TFRecord conversion and the 5-gram decoder; the TF trainer is ported to PyTorch in [`code/pytorch_port/`](code/pytorch_port) — see its [README](code/pytorch_port/README.md) for the component-by-component fidelity table)
- **中文版**: [`README_cn.md`](README_cn.md) — the same guide in Chinese.
- **Companion notebook**: [`tutorial.ipynb`](tutorial.ipynb) — executable cells that recompute the archived metrics from files shipped with the repository in seconds (zero download) and walk the trial → day → reported-result plumbing. This README is the linear from-zero path; the notebook is the interactive verification lab. Command blocks in the notebook mirror these steps — this README is the canonical copy.

## Reproduction summary (archived results)

| Arm | Raw greedy CER (no language model) | Post-LM WER |
|---|---|---|
| T18, 8 sessions (multi-session joint + warm-start) | **7.69 ± 2.79%**, best **2.6%** | **6.66 ± 3.67%**, best **0.0%**; 4-session copy-typing mean **5.17%** (paper: <7%) |
| T17, 8 sessions (multi-session joint + warm-start) | **19.42 ± 5.80%**, best **8.2%** (paper Source Data: 18.6 ± 5.75%) | **11.41 ± 6.85%** across the 6 Fig. 3b online days, best **4.6%** (paper: 12.5 ± 2.49%) |

Cross-machine stability check (2026-12-06/07, [committed](results/20261206_dryad_cz8w9gjjk__npz__ctc_greedy__multisession_full/summary.json)): the full 16-session retrain on a different GPU (RTX 4090 Laptop) reproduced the archived desktop means to **+0.24 pp** (T17) / **−0.02 pp** (T18), per-session deltas within ±1.83 pp.

Consumer-PC adaptations behind those numbers: bypassing the upstream decoder's eager preload of the unpruned 5-gram FST (**64+ GB → 22.5 GB host RAM**) and the single-layer cuDNN GRU stack that preserves Keras variational dropout exactly (11.5 GB peak VRAM).

---

## From zero to CER, step by step

Every command below was verified on a 16 GB laptop GPU (RTX 4090 Laptop, 2026-12-07). Run them from the **repository root**. The example uses T17's April 25 session; every session follows the same shape with its own conversion parameters.

### Step 0 — What you need

| Budget | Hardware | Wall time |
|---|---|---|
| One session, reader budget (Steps 1–6, 1,000 batches) | any CUDA GPU ≥ 8 GB, ~60 GB free disk | **≈ 12 minutes** of compute |
| One session, full official budget (10,000 batches) | 16 GB GPU | 0.3–5 h per session (archived runs) |
| All 16 sessions, multi-session joint + warm-start | 16 GB GPU | ≈ 2 h (T17) / ≈ 5–10 h (T18), measured |

### Step 1 — Set up the environment (once)

```powershell
conda env create -f environment.yml
conda activate bci-repro
python shared/tools/setup_upstream.py --study 20260316_jude
```

`setup_upstream.py` clones the upstream `typingBCI` code (the MAT→TFRecord conversion imports it). The reader path also works on a plain recent Python (verified on Python 3.14 + PyTorch 2.14 with `numpy`/`h5py`).

### Step 2 — Download the data

From [the Dryad release](https://doi.org/10.5061/dryad.cz8w9gjjk) download `Data.zip` and save it as:

```text
studies/20260316_jude/data/raw/dryad_cz8w9gjjk/dryad_cz8w9gjjk__Data.zip
```

`LanguageModels.zip` is **not** needed for CER — it only feeds the word-level decode stage (Step 8).

### Step 3 — Extract

```powershell
python -m zipfile -e "studies/20260316_jude/data/raw/dryad_cz8w9gjjk/dryad_cz8w9gjjk__Data.zip" "studies/20260316_jude/data/extracted/dryad_cz8w9gjjk"
```

Expected result: `studies/20260316_jude/data/extracted/dryad_cz8w9gjjk/Data/t17/` and `.../Data/t18/`, each with 8 session folders containing the publisher's `.mat` typing blocks.

### Step 4 — Convert one session to the trainer input (MAT → TFRecord → NPZ)

Each session's conversion parameters (which blocks, which trials removed, how many test trials) are the **official per-session parameters** recorded in [`data/splits/dryad_cz8w9gjjk__typing_conversion.csv`](data/splits/dryad_cz8w9gjjk__typing_conversion.csv) and summarized in each session's `mat_to_tfrecord_params.json`. The example session uses blocks 1, 3, 4, 5 and holds out 20 test trials:

```powershell
python studies/20260316_jude/code/prepare_data.py t17.2024.04.25 1,3,4,5 20
python studies/20260316_jude/code/pytorch_port/export_tfrecord_to_npz.py t17.2024.04.25
```

Expected outputs:

- `studies/20260316_jude/data/derived/dryad_cz8w9gjjk/tfrecord/typing_20ms/t17/t17.2024.04.25/` — `train/`, `test/`, `blockMean.npy`, `blockStd.npy`, `mat_to_tfrecord_params.json`
- `studies/20260316_jude/data/derived/dryad_cz8w9gjjk/npz/typing_20ms/t17/t17.2024.04.25/m1_torch_data.npz` — the single file the PyTorch trainer reads

To prepare **all 16 sessions**, loop the conversion manifest (PowerShell):

```powershell
Import-Csv "studies/20260316_jude/data/splits/dryad_cz8w9gjjk__typing_conversion.csv" | ForEach-Object {
    python studies/20260316_jude/code/prepare_data.py $_.session $_.blocks $_.test_trials $_.trial_removals
    python studies/20260316_jude/code/pytorch_port/export_tfrecord_to_npz.py $_.session
}
```

### Step 5 — Train the model on one session

Reader budget (1,000 batches):

```powershell
$run = "studies/20260316_jude/results/20261207_reader_train/runtime"
$inputFile = "studies/20260316_jude/data/derived/dryad_cz8w9gjjk/npz/typing_20ms/t17/t17.2024.04.25/m1_torch_data.npz"
python studies/20260316_jude/code/pytorch_port/train.py --npz $inputFile --out $run --n-features 768 --batches 1000
```

Expected output (measured 2026-12-07):

```text
device: cuda (NVIDIA GeForce RTX 4090 Laptop GPU)
trials: train=60 test=20
begin training: 1000 batches, batch_size=64
...
FINAL val CER 0.6735 | best 0.6735 | total 0.20 h
TRAIN_DONE
```

Honest learning-curve shape on this session (t17.2024.04.25): 1,000 batches → **0.67**; the full single-session budget (archived, 5,451 batches ≈ 5 h with early stop) → **0.27** best; the multi-session joint + warm-start arm on the same session (Step 7) → **0.2031** best. The 1,000-batch model decodes timing structure but not characters yet; typing accuracy needs the long training tail, and cross-session data helps more than more single-session batches.

Both participants' NPZ exports are 768 features wide (verified), so `--n-features 768` is correct for T17 and T18 alike; the participant-specific hyperparameters (T17 patch 16/9 vs T18 patch 15/6, noise levels) are encoded in the multi-session trainer (Step 7). The run writes `best.pt`, `training_log`, and `final_report.json` — the last one holds your metric:

```json
{"best_cer": 0.6735218508997429, "final_cer": 0.6735218508997429, "n_batches_trained": 1000, "hours": 0.198}
```

Full official budget: `--batches 10000` (0.3–5 h per session, archived). Greedy CER is printed every 50 batches — watch it fall from 1.0 toward the single-digit range on good sessions.

### Step 6 — Export the held-out predictions

```powershell
python studies/20260316_jude/code/infer.py $run $inputFile
```

Expected output (measured): `DUMP_DONE: 20 trials -> ...\test_logits.npz | step=999 cer=...` — the 20 held-out test trials' frame-level logits, the input consumed by the word decoder in Step 8.

### Step 7 — (Optional) Multi-session joint training — the archived arm

The archived per-session numbers in the summary table come from joint training across all 8 sessions of a participant, then per-session warm-start fine-tuning (10000 joint + 1500 fine-tune batches, official hyperparameters):

```powershell
python studies/20260316_jude/code/pytorch_port/train_multisession.py --participant t17 --out-root <run-root>
python studies/20260316_jude/code/pytorch_port/train_multisession.py --participant t18 --out-root <run-root>
```

Per-session results land in `<run-root>/<arm>/<session>/final_report.json`; compare them with the committed [multisession summary](results/20261124_import_multisession/t17/multisession_summary.json) (e.g. `t17.2024.04.25: best_cer 0.2031 at joint+1075, train 60 / test 20`).

### Step 8 — (Optional) Audit layer and where the WER lives

```powershell
python studies/20260316_jude/code/export_sessions.py --all
python shared/tools/validate_session.py studies/20260316_jude/data/processed/t17/dryad_cz8w9gjjk_t17.2024.04.25.h5 --source trials
python studies/20260316_jude/code/build_split_manifest.py
```

`validate_session.py --source trials` re-reads every exported trial from its publisher `.mat` file (16/16 sessions PASS on the 2026-12-06 laptop run); `build_split_manifest.py` re-derives the official train/test split (seed-9 shuffle, last `num_test_trials` kept as test) and fails unless the exported trials equal the archived evaluation list.

- **"Same test set" means same sessions *and* same trials in the same order.** The official conversion parameters are deterministic, so a fresh run's test trials are trial-identical to the archived runs — that is what makes the +0.24/−0.02 pp cross-machine check meaningful.
- Word-level WER needs `LanguageModels.zip` and the WSL `py310lm` decoder — follow [typing word decoding in the reader guide](../../docs/20261124_repository_migration/reader_workflow.md) when you are ready.
- **Honest caveat**: the released test split is reused for checkpoint selection (`best_cer` is the best *test* CER during training), mirroring the archived protocol for comparability with the paper's per-session best values. Treat the numbers as protocol-matched comparators, not as untouched independent test results.
