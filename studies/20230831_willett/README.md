# `studies/20230831_willett` — Willett et al., *Nature* 2023 (High-Performance Speech Neuroprosthesis, T12)

Start with the [study notebook](tutorial.ipynb) and the [evaluation and input guide](docs/20261124_evaluation_protocol/README.md).

- **Paper**: Willett, F. R. et al. A high-performance speech neuroprosthesis. *Nature* **620**, 1031–1036 (2023-08-31). [doi:10.1038/s41586-023-06377-x](https://doi.org/10.1038/s41586-023-06377-x)
- **Dataset**: Dryad [`doi:10.5061/dryad.x69p8czpq`](https://doi.org/10.5061/dryad.x69p8czpq)
- **Upstream Code**: [`fwillett/speechBCI`](https://github.com/fwillett/speechBCI)

## Consumer-PC Memory & LLM Rescorer Adaptations
1. **Host RAM Wall (300 GB 5-gram WFST → 3.02 GB unified 5-gram KenLM)**: Replaced the 19.6 GB `mmap` + `.idx` Kaldi 5-gram WFST anchor (`../shared/tools/tlg_viterbi.cc`) with our native C++ 3.10 GB 5-gram KenLM decoder (`../shared/tools/ctc_phoneme_kenlm.cc`, 3.02 GB measured peak RSS; 3-gram KenLM fallback `code/decode_words_btot24_v2.py`).
2. **GPU VRAM Wall (80 GB A100 → 13.0 GB RTX 5060 Ti)**: 5-layer GRU trained in FP16 (`code/train_btot24.py`, 3.5 GB VRAM); second-pass rescoring evaluated with OPT-6.7B (FP16, 13.0 GB VRAM) and local bfloat16 Qwen3.5-4B / Qwen3-4B (`../shared/tools/opt_rescore.py`).

## Reproduction Summary (`results/20261124_import_btot24/` & `results/20261210_*`)
- **Acoustic Stage (No LM)**: Greedy PER **23.42%** vs. paper **19.7%**.
- **Full Pipeline (125k 5-gram KenLM/WFST + OPT-6.7B)**: Pooled WER **23.07%** unified 3.1 GB KenLM (fixed OPT; **22.78%** swept) vs. **23.22%** WFST anchor (Qwen3-4B / Qwen3.5-4B-Base comparison arms: **22.14–24.11%**) vs. paper **23.8%**.
