# `studies/20240815_card` — Card et al., *NEJM* 2024 (Speech, T15): zero → PER → WER

All commands run from the repository root. Verified 2026-12-07 on a 16 GB laptop GPU (RTX 4090 Laptop, Python 3.14 + torch 2.14). [中文版](README_cn.md) · Interactive companion: [tutorial.ipynb](tutorial.ipynb) · Background and comparison rules: [evaluation protocol](docs/20261124_evaluation_protocol/README.md).

| Budget | Wall time |
|---|---|
| Steps 0–3 (score the released RNN, no training) | ≈ 5 min |
| Steps 0–5 (train 1,000 batches yourself) | ≈ 20 min |
| Full official training (120,000 batches) | ≈ 17–21 h (21 h measured on the archived RTX 5060 Ti desktop run; ≈17 h extrapolated for a 16 GB laptop from today's measured batch rate — the laptop's own Nov full run summed higher under disk contention) |
| Step 6 (Phoneme → Word: unified 1.75 GB 5-gram KenLM + OPT-6.7B) | ≈ 19–25 s CPU (16T, 1.81 GB RAM; 27.7 ms/trial 1T) + ≈ 13 min GPU (FP16 OPT-6.7B, 13.0 GB VRAM) |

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

## Step 6 — Phoneme → Word (unified 1.75 GB 5-gram KenLM + OPT-6.7B)

Our unified word-decoding stack replaces the legacy 19.6–44 GB Kaldi/OpenFST `TLG.fst` graph with a zero-dependency native C++17 OpenMP CTC beam searcher ([`shared/tools/ctc_phoneme_kenlm.cc`](../../shared/tools/ctc_phoneme_kenlm.cc)) linked directly to `libkenlm.a` and sharing one **1.75 GB 125k-word 5-gram KenLM (`G5.trie.bin`)** across all seven brain-to-text studies.

**Prerequisites (once in WSL2 / Linux):**
- Build KenLM once (skip if `$HOME/kenlm/build/lib/libkenlm.a` already exists):

```bash
sudo apt update && sudo apt install -y build-essential cmake libboost-all-dev libeigen3-dev zlib1g-dev libbz2-dev liblzma-dev
git clone https://github.com/kpu/kenlm.git $HOME/kenlm
mkdir -p $HOME/kenlm/build && cd $HOME/kenlm/build && cmake .. && make -j$(nproc)
cd -
```

- Compile the native phoneme decoder once (reused across all four speech studies):

```bash
mkdir -p ~/bin
g++ -O3 -std=c++17 -fopenmp -DKENLM_MAX_ORDER=6 -I$HOME/kenlm \
  shared/tools/ctc_phoneme_kenlm.cc \
  $HOME/kenlm/build/lib/libkenlm.a $HOME/kenlm/build/lib/libkenlm_util.a \
  -lz -lbz2 -llzma -lpthread -o ~/bin/ctc_phoneme_kenlm
```

- Download the shared 1.75 GB `G5.trie.bin` + 125k `lexicon_numbers.txt` + `words.txt` from Hugging Face ([`Physics-Lee/bci-125k-5gram-kenlm`](https://huggingface.co/datasets/Physics-Lee/bci-125k-5gram-kenlm), CC0 derivative of Willett et al., 2023 Dryad) in one command:

```powershell
# Optional mirror for fast download in mainland China:
# $env:HF_ENDPOINT = "https://hf-mirror.com"
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Physics-Lee/bci-125k-5gram-kenlm', repo_type='dataset', local_dir='studies/20240815_card/data/language_models/kenlm_5gram')"
```

*(Prefer not to download the prebuilt binary? See the **Optional Appendix** at the end of this document to rebuild `G5.trie.bin` from the official Willett 2023 Dryad `G.fst` yourself.)*

**Step 6a — First-pass 5-gram KenLM beam search (WSL, 1.81 GB RAM):**

Use `t15_logits_fixed.hdf5` produced in Step 3 (released RNN) or Step 5 (your own run):

```bash
python3 shared/tools/decode_phonemes_kenlm.py \
  --binary ~/bin/ctc_phoneme_kenlm \
  --lm studies/20240815_card/data/language_models/kenlm_5gram/G5.trie.bin \
  --lexicon studies/20240815_card/data/language_models/kenlm_5gram/lexicon_numbers.txt \
  --logits <run>/t15_logits_fixed.hdf5 \
  --out-dir studies/20240815_card/results/reader_kenlm5 \
  --ac-scale 0.36 --blank-penalty 90.0 --word-bonus 0.5 \
  --beam 800 --beam-margin 22.0 --max-per-ctx 12 --nbest 100 --threads 16
```

Expected (41 validation sessions, 1,426 trials; ≈ 19–25 s wall on 16 threads, or **27.7 ms/trial** single-thread; peak host RSS **1.81 GB**):

```text
1-best pooled WER: 8.76% (P4 GRU) / 7.72% (BiGRU-48k)
n-best Oracle WER: 4.30% (P4 GRU) / 3.79% (BiGRU-48k)
outputs: final.tsv, nbest.tsv, trials.csv, summary.json
```

**Step 6b — Second-pass OPT-6.7B rescoring (Windows GPU, FP16, 13.0 GB VRAM):**

Pass either a Hugging Face model ID (`facebook/opt-6.7b`) or a local OPT-6.7B checkpoint directory via `--model`. Fixed default weights (`--acs 0.30 --alpha 0.55`) require zero tuning on the evaluation set:

```powershell
python shared/tools/opt_rescore.py `
  studies/20240815_card/results/reader_kenlm5/nbest.tsv `
  studies/20240815_card/results/reader_kenlm5/opt_fixed_a055.tsv `
  --ref-tsv studies/20240815_card/results/reader_kenlm5/final.tsv `
  --model facebook/opt-6.7b --dtype float16 `
  --acs 0.30 --alpha 0.55 --length-penalty 0.0 --augment 20 --batch 48
```

Expected (≈ 13 min on RTX 5060 Ti 16 GB, peak VRAM **12.98 GB**):
- **P4 GRU (41 days, 1,426 trials)**: pooled WER **7.60%** fixed (`7.40%` swept); 14 online dates equal-day mean **7.24 ± 6.45%**.
- **BiGRU-48k (41 days, 1,426 trials)**: pooled WER **6.70%** fixed (`6.52%` swept, matching the Brain-to-Text '25 6.70% baseline); 14 online dates equal-day mean **7.42 ± 7.12%**.

## Step 7 — (Optional) Unified session format (HDF5) + validation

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
- Word-level WER defaults to the unified 1.75 GB 5-gram KenLM + OPT-6.7B stack in Step 6 (`1.81 GB` RAM, no Kaldi/OpenFST/Flashlight-Text required). For the legacy 19.6 GB mmap WFST anchor, see the [reader guide](../../docs/20261124_repository_migration/reader_workflow.md).

## Optional Appendix — Build `G5.trie.bin` yourself from the official `G.fst`

If you want to verify or rebuild `G5.trie.bin` from scratch instead of downloading it from Hugging Face, download `languageModel_5gram.tar.gz` from the [Willett 2023 Dryad release](https://doi.org/10.5061/dryad.x69p8czpq) into `studies/20230831_willett/data/raw/dryad_x69p8czpq/dryad_x69p8czpq__languageModel_5gram.tar.gz`, then run these commands in WSL from the repository root (requires OpenFST headers, e.g. `sudo apt install -y libfst-dev`, and a compiled `$HOME/kenlm/build/bin/build_binary`):

```bash
# 1. Extract official G.fst and words.txt
mkdir -p studies/20230831_willett/data/language_models/wfst_5gram
tar -xzf studies/20230831_willett/data/raw/dryad_x69p8czpq/dryad_x69p8czpq__languageModel_5gram.tar.gz \
  -C studies/20230831_willett/data/language_models/wfst_5gram \
  ./speech_5gram/lang_test/G.fst ./speech_5gram/lang_test/words.txt

# 2. Compile the OpenFST arc dumper once
mkdir -p ~/bin
cp studies/20240815_card/code/tools/fst_dump_arcs.cc.txt /tmp/fst_dump_arcs.cc
g++ -O2 -std=c++17 -I/usr/local/include /tmp/fst_dump_arcs.cc \
  -o ~/bin/fst_dump_arcs -L/usr/local/lib -lfst

# 3. Dump arcs -> reconstruct 5-gram ARPA -> compile 1.75 GB G5.trie.bin (bit-packed trie)
~/bin/fst_dump_arcs \
  studies/20230831_willett/data/language_models/wfst_5gram/speech_5gram/lang_test/G.fst \
  /tmp/g5.dump
python3 studies/20240815_card/code/tools/fst_to_arpa_20261129.py \
  /tmp/g5.dump \
  studies/20230831_willett/data/language_models/wfst_5gram/speech_5gram/lang_test/words.txt \
  /tmp/G5.arpa
mkdir -p studies/20240815_card/data/language_models/kenlm_5gram
$HOME/kenlm/build/bin/build_binary -s trie \
  /tmp/G5.arpa \
  studies/20240815_card/data/language_models/kenlm_5gram/G5.trie.bin
cp studies/20230831_willett/data/language_models/wfst_5gram/speech_5gram/lang_test/words.txt \
  studies/20240815_card/data/language_models/kenlm_5gram/words.txt
```

Expected: `G5.arpa` with **131,643,163** n-gram entries → `G5.trie.bin` (**1.75 GB**, `1,753,979,356` bytes, SHA-256 `475b6a93...cc6`; peak decode RSS **1.81 GB**). Clean up `/tmp/g5.dump` and `/tmp/G5.arpa` afterwards to reclaim scratch disk space.
