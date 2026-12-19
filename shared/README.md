# `shared` — Cross-Study C++ WFST Decoders, KenLM/LLM Rescorers & Finetune Utilities

Shared infrastructure used across the speech and handwriting reproduction pipelines:

- **`tools/ctc_phoneme_kenlm.cc` & `tools/decode_phonemes_kenlm.py`**: Native C++17 OpenMP phoneme-level CTC beam searcher (linked directly against `libkenlm.a`) with bottom-up `MAX` unigram trie smearing, CTC blank penalty, and full-word-sequence n-best deduplication. Decodes all 4 speech studies with the single **1.75 GB `G5.trie.bin`** at **~1.8 GB** (≤ 1.81 GB) peak RSS and **27.7 ms/trial** single-thread latency.
- **`tools/decode_chars_kenlm.py`**: Unified character-level CTC prefix-trie KenLM decoder sharing the exact same **1.75 GB `G5.trie.bin`** (or 0.61 GB `G3.trie.bin`) across all 3 typing/handwriting studies (`jude26a`, `fan23`, `willett21`) at **~1.8 GB** peak RSS.
- **`tools/tlg_viterbi.cc` & `tools/wenet_lattice.cc`**: Memory-mapped (`mmap` + `.idx`) C++ Kaldi OpenFST 5-gram WFST beam-search decoders (19.6 GB host RAM anchor runs, kept read-only for comparability).
- **`tools/opt_rescore.py` & `tools/qwen_rank_probe.py`**: Second-pass N-best lattice rescorers supporting Facebook OPT-6.7B (FP16, 12.9–13.1 GB VRAM) and bfloat16 Qwen3.5-4B / Qwen3-4B / Qwen3-1.7B on a single 16 GB GPU.
- **`tools/wer_from_tsv.py` & `tools/compare_rescorers.py`**: Case-insensitive, punctuation-normalized word error rate (WER) evaluators matching the official Brain-to-Text sidecar convention.
- **`finetune_chain/` & `vacation_tlg/`**: Cross-day adaptation and hyperparameter sweep scripts for acoustic scale, word insertion penalty (WIP), and LLM interpolation weights ($\alpha$, $\beta$).

## File-by-file

### `tools/`

| File | Role |
|---|---|
| `ctc_phoneme_kenlm.cc` | Native C++17 OpenMP phoneme CTC beam search linked to `libkenlm.a` (`MAX` unigram trie smearing, blank penalty, full-word-sequence n-best; 3.0 GB RSS, 27.7 ms/trial single-thread). Compile in WSL: `g++ -O3 -std=c++17 -fopenmp -DKENLM_MAX_ORDER=6 -I$HOME/kenlm ctc_phoneme_kenlm.cc $HOME/kenlm/build/lib/libkenlm.a $HOME/kenlm/build/lib/libkenlm_util.a -lz -lbz2 -llzma -lpthread -o ~/bin/ctc_phoneme_kenlm`. |
| `decode_phonemes_kenlm.py` | Python wrapper around `ctc_phoneme_kenlm` that packs speech HDF5 logits, measures peak RSS via `/usr/bin/time -v`, scores 1-best/oracle WER, and emits `opt_rescore.py`-compatible `nbest.tsv`. |
| `decode_chars_kenlm.py` | Unified character-level lexicon-trie KenLM decoder for typing and handwriting (`--study jude26a|fan23|willett21`), sharing `G5.trie.bin` / `G3.trie.bin` and emitting `opt_rescore.py`-compatible `nbest.tsv`. |
| `tlg_viterbi.cc` | Frame-synced CTC Viterbi over the composed `TLG.fst` (mmap + `.idx` state offsets): the 19.6 GB 5-gram WFST anchor path. |
| `wenet_lattice.cc` | N-best lattice version of the same mmap decoder (feeds LLM rescoring). |
| `glog_shim.h` | Minimal glog header shim so the two `.cc` files build without a full glog install. |
| `opt_rescore.py` | Second-pass rescoring of decoder n-best TSVs with OPT-6.7B / Qwen (FP16/4-bit, single 16 GB GPU); interpolation weights $\alpha$, $\beta$. |
| `qwen_rank_probe.py` | Diagnosis: does the rescorer's raw sentence score rank the near-reference candidate highly within each n-best pool? |
| `wer_from_tsv.py` | WER for decoder TSV output (case/punctuation-normalized, official sidecar convention). |
| `compare_rescorers.py` | Pooled-WER comparison of 5-gram / OPT / Qwen rescoring across the four papers. |
| `parse_train_log.py` | Post-hoc parser of the nejm-brain-to-text trainer log → curves.csv + training_curves.png. |
| `pkl_online_metrics.py` | Online-decoding metrics computed from the paper's own `t15_copyTask.pkl` records (greedy PER before LM; final PER/WER after). |
| `extract_four_papers.py` | Fault-tolerant per-page PDF→text extraction of the four papers (anchor mining). |
| `*.sh` | WSL-side sweep drivers for the decoders/rescorers. |

### `plots/` (supplementary figures — distinct from the root benchmark figure)

| File | Figure |
|---|---|
| `plot_overview.py` | Six-panel BtoT24/BtoT25 run dashboard (training trajectory, per-day PER, corpus/timeline panels). |
| `plot_figs_separate.py` | The same six panels as separate figures. |
| `plot_wer_summary.py` | Four-paper WER reproduction summary (PER and WER, ours vs anchors). |
| `plot_wer_spectrum.py` | Same-pipeline greedy-PER difficulty spectrum across the five participants. |
| `plot_kunz_jude.py` | Kunz + Jude-2026b figures: PER spectrum extension + ours-vs-author-online comparison. |
| `plot_recording_days.py` | Recording-day calendar timelines of the four BrainGate speech datasets. |
| `plot_two_experiments.py` | 2026-09-29/30 experiments: official-decoder port WERs and rescoring-model swap. |
| `plot_vacation_tlg.py` | Vacation-week TLG results (oracle depth, rescorers, error anatomy, day adaptation). |

### `vacation_tlg/` (TLG-decoder experiment series; runners `vac_*.sh`)

| File | Role |
|---|---|
| `vac_day_adapt.py` | T6: label-free per-session logit mean-shift correction (day adaptation sweep over λ). |
| `vac_error_ops.py` | T7: word-level INS/DEL/SUB error anatomy of final TSVs. |
| `vac_oracle_depth.py` | Oracle WER vs n-best depth from an nbest TSV. |
| `vac_vocab_audit.py` | T7: OOV audit of reference words against the TLG 125k vocabulary. |
| `vac_patch_wip.py` | One-shot patcher that added the word-insertion-penalty knob to the WSL-side `wenet_lattice.cc` (kept for provenance of `wenet_lattice_wip`). |

### `finetune_chain/`

| File | Role |
|---|---|
| `train_finetune.py` | Rapid-calibration Step 3: fine-tune from the expanded Step-2 checkpoint on the target day's first N trials (driven by `run_finetune_chain.sh`). |
