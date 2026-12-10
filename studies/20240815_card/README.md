# `studies/20240815_card` — Card et al., *NEJM* 2024 (Speech, T15): zero → PER

All commands run from the repository root. Verified 2026-12-07 on a 16 GB laptop GPU (RTX 4090 Laptop, Python 3.14 + torch 2.14). [中文版](README_cn.md) · Interactive companion: [tutorial.ipynb](tutorial.ipynb) · Background and comparison rules: [evaluation protocol](docs/20261124_evaluation_protocol/README.md).

| Budget | Wall time |
|---|---|
| Steps 0–3 (score the released RNN, no training) | ≈ 5 min |
| Steps 0–5 (train 1,000 batches yourself) | ≈ 20 min |
| Full official training (120,000 batches) | ≈ 17–21 h (21 h measured on the archived RTX 5060 Ti desktop run; ≈17 h extrapolated for a 16 GB laptop from today's measured batch rate — the laptop's own Nov full run summed higher under disk contention) |

## Step 0 — Environment (once)

Hardware check — this is the whole "machine selection": an **NVIDIA CUDA GPU with ≥ 8 GB VRAM** (training peaks at 13 GB; inference fits in 8 GB). No other machine requirement; both a desktop and a laptop were verified. Check with `nvidia-smi`. Below that, run only Step 3 (released weights, no training) on any 8 GB card, or the zero-download [companion notebook](tutorial.ipynb) on CPU.

```powershell
conda env create -f environment.yml
conda activate bci-repro
python shared/tools/setup_upstream.py --study 20240815_card
```

(A plain Python with `torch`, `h5py`, `omegaconf`, `pandas`, `rapidfuzz` also works — `train_btot25.py` shims `torch.compile` and the absent `torchaudio`.)

## Step 1 — Download → save as

| From [Dryad](https://doi.org/10.5061/dryad.dncjsxm85) | Save as | Size |
|---|---|---|
| `t15_copyTask_neuralData.zip` | `studies/20240815_card/data/raw/dryad_dncjsxm85/dryad_dncjsxm85__t15_copyTask_neuralData.zip` | ~11 GB |
| `t15_pretrained_rnn_baseline.zip` | `studies/20240815_card/data/raw/dryad_dncjsxm85/dryad_dncjsxm85__t15_pretrained_rnn_baseline.zip` | 463 MB |

## Step 2 — Extract

```powershell
python -m zipfile -e "studies/20240815_card/data/raw/dryad_dncjsxm85/dryad_dncjsxm85__t15_copyTask_neuralData.zip" "studies/20240815_card/data/extracted/dryad_dncjsxm85"
python -m zipfile -e "studies/20240815_card/data/raw/dryad_dncjsxm85/dryad_dncjsxm85__t15_pretrained_rnn_baseline.zip" "studies/20240815_card/data/checkpoints/dryad_dncjsxm85"
```

Expected: `data/extracted/dryad_dncjsxm85/hdf5_data_final/` with **45 session folders** (this is already the trainer's native input — no conversion step), and `data/checkpoints/dryad_dncjsxm85/t15_pretrained_rnn_baseline/checkpoint/best_checkpoint`.

## Step 3 — Score the authors' released RNN (no training)

*Where the test set appears:* the 1,426 trials scored here are the authors' released **validation split** (41 sessions) — the only scoreable held-out data in the release (`data_test.hdf5` ships without labels). The split is the authors', pre-cut in every `data_val.hdf5`; there is no selection step to run.

```powershell
python studies/20240815_card/code/infer.py "studies/20240815_card/data/checkpoints/dryad_dncjsxm85/t15_pretrained_rnn_baseline"
python studies/20240815_card/code/score_logits_per.py "studies/20240815_card/data/checkpoints/dryad_dncjsxm85/t15_pretrained_rnn_baseline"
```

Expected (≈ 1 min GPU):

```text
saved ...t15_logits_fixed.hdf5 (1426 trials)
greedy PER (no language model): 0.10183
```

Reference: the checkpoint's shipped `training_log` ends at 0.10101, our full retrain reaches 0.1019 — three numbers within 0.1 pp.

## Step 4 — Train from scratch (reader budget)

```powershell
$run = "studies/20240815_card/results/20261207_reader_train/runtime"
python studies/20240815_card/code/train.py 1000 $run 1000
```

Expected (10.3 min):

```text
sessions: 45 (val days: 41) | optimizer batches: 1000 | micro-batch 32 x accum 2 | val every 1000 opt-steps
Best avg val PER achieved: 0.40397
Total training time: 10.30 minutes
```

Full official run: same command with `120000 <run> 2000` (~17–21 h) → **0.102** (archived).

## Step 5 — Score your own run

```powershell
python studies/20240815_card/code/infer.py $run
python studies/20240815_card/code/score_logits_per.py $run
```

Expected: pooled greedy PER within ~0.5% relative of the trainer's printed val PER (single-trial vs batched bf16 rounding).

## Step 6 — (Optional) Unified session format (HDF5) + validation

The repository's cross-study contribution: one HDF5 schema ([`shared/session_format.py`](../../shared/session_format.py)) shared by all eight studies, written under `data/processed/<participant>/<release>_<date>.h5`. Trainers deliberately read their native inputs instead — this layer is the audit and cross-study tooling interface. Export one session and verify it re-reads identically from the publisher archive:

```powershell
python studies/20240815_card/code/export_sessions.py --session t15.2023.08.13
python shared/tools/validate_session.py studies/20240815_card/data/processed/t15/dryad_dncjsxm85_2023-08-13.h5 --source trials
```

Expected:

```text
written   t15.2023.08.13: 383 trials, 381.1 MiB -> ...dryad_dncjsxm85_2023-08-13.h5
    source trace: 383/383 trials re-read and identical
1 passed, 0 failed
```

## Notes

- PER is computed on the released **validation split** (41 sessions, 1,426 trials) — the only scoreable held-out data; the released `data_test.hdf5` carries no labels.
- Authors' online records, one command: `python shared/tools/pkl_online_metrics.py` → greedy-PER **9.82%** / WER **4.50%** on the 1,628 online trials (different trial cohort — see the protocol page before comparing).
- Word-level WER needs the WSL 5-gram decoder: [reader guide](../../docs/20261124_repository_migration/reader_workflow.md).
