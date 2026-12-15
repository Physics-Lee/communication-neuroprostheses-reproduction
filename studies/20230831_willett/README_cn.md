# `studies/20230831_willett` — Willett 等，*Nature* 2023（T12 语音）：从零到 PER 再到 WER

所有命令均在仓库根目录运行。[English](README.md) · 交互式伴随笔记本：[tutorial.ipynb](tutorial.ipynb) · 评测与对照规程：[评测协议](docs/20261124_evaluation_protocol/README.md)。

- **论文**：Willett, F. R. et al. A high-performance speech neuroprosthesis. *Nature* **620**, 1031–1036 (2023-08-31). [doi:10.1038/s41586-023-06377-x](https://doi.org/10.1038/s41586-023-06377-x)
- **数据集**：Dryad [`doi:10.5061/dryad.x69p8czpq`](https://doi.org/10.5061/dryad.x69p8czpq)
- **官方代码**：[`fwillett/speechBCI`](https://github.com/fwillett/speechBCI)（训练主干沿用 `nejm-brain-to-text` PyTorch 五层 GRU）

| 预算 | 墙钟耗时 |
|---|---|
| 第 0–3 步（下载、解压、转换全部 24 天 HDF5） | ≈ 10 分钟 |
| 第 4 步冒烟训练（1,000 batch） | ≈ 10 分钟 |
| 完整训练（`run_60k`，60,000 batch，24 天，显存 3.5 GB） | ≈ 4–5 小时（RTX 5060 Ti 16 GB） |
| 第 6 步（音素 → 词：统一 3.10 GB 五元 KenLM + OPT-6.7B） | ≈ 19 秒 CPU（16 线程，内存 3.02 GB）+ ≈ 8.6 分钟 GPU（FP16 OPT-6.7B，显存 13.0 GB） |

## 第 0 步 —— 环境配置（一次性）

需要 **≥ 8 GB 显存的 NVIDIA CUDA 显卡**（OPT-6.7B FP16 重打分需 16 GB），以及 **WSL（Ubuntu）** 运行原生 C++ KenLM 解码器。

```powershell
conda env create -f environment.yml
conda activate bci-repro
python shared/tools/setup_upstream.py --study 20230831_willett
python shared/tools/setup_upstream.py --study 20240815_card
```

*（PyTorch 训练器复用了 `studies/20240815_card/open_source_code_for_reference/nejm-brain-to-text/model_training` 中的 `GRUDecoder`，因此需同时初始化 `20240815_card` 上游源码。）*

## 第 1 步 —— 下载并保存到指定路径

只需下载 `competitionData.tar.gz`（3.67 GB）。**无需**下载 38 GB 的 `languageModel_5gram.tar.gz` 或 14 GB 的 `languageModel.tar.gz`——第 6 步直接从 Hugging Face 拉取共用的 3.10 GB 五元 KenLM。

| 来自 [Dryad](https://doi.org/10.5061/dryad.x69p8czpq) | 保存路径 | 大小 |
|---|---|---|
| `competitionData.tar.gz` | `studies/20230831_willett/data/raw/dryad_x69p8czpq/dryad_x69p8czpq__competitionData.tar.gz` | 3.67 GB |

## 第 2 步 —— 解压

```powershell
mkdir -Force studies/20230831_willett/data/extracted/dryad_x69p8czpq | Out-Null
tar -xzf "studies/20230831_willett/data/raw/dryad_x69p8czpq/dryad_x69p8czpq__competitionData.tar.gz" -C "studies/20230831_willett/data/extracted/dryad_x69p8czpq"
```

预期：`data/extracted/dryad_x69p8czpq/competitionData/` 下出现 `train/`（24 天 8,800 句）、`test/`（24 天 880 句带标签）和 `competitionHoldOut/`（15 个发声日 1,200 句无标签盲测集）。

## 第 3 步 —— 将 MAT 转换为训练用 HDF5

*测试集来源说明：*880 条可计分留出试次即发布方的 `test/` 分区（每天最后一个区块，写入 `data_val.hdf5`；`competitionHoldOut/` 不含标签）。特征拼接 `[spikePow, tx1]` 共 512 维并按区块做 z-score 标准化；音素目标通过 `g2p_en` 生成。

```powershell
python studies/20230831_willett/code/prepare_data.py
```

*（可先加 `--session t12.2022.05.19` 试转单个会话。）*

预期：`studies/20230831_willett/data/processed/hdf5/` 下生成 24 个会话目录（各自包含 `data_train.hdf5` 与 `data_val.hdf5`）。

## 第 4 步 —— 训练五层 GRU 音素解码器

1,000 步冒烟测试（≈ 10 分钟）或完整 60,000 步复现（`run_60k`，RTX 5060 Ti ≈ 4–5 小时，峰值显存 3.5 GB）：

```powershell
# 冒烟测试（1,000 batch，每 500 步验证一次）：
python studies/20230831_willett/code/train.py 1000 studies/20230831_willett/results/reader_smoke 500

# 完整复现（60,000 batch，每 1,000 步验证一次）：
python studies/20230831_willett/code/train.py 60000 studies/20230831_willett/results/reader_run_60k 1000
```

预期 60,000 步（`checkpoint/best_checkpoint`）：全部 24 天（880 句、24,223 个参考音素）合并贪心 PER **23.42%**。

## 第 5 步 —— 评估贪心 PER 并导出 CTC Logits

在 24 天 `test/` 分区上计算贪心 PER：

```powershell
python studies/20230831_willett/code/evaluate.py studies/20230831_willett/results/reader_run_60k
```

预期：`per = 23.42%`（880 句共 `5,674 / 24,223` 个音素错误），对照论文表 1 发声在线 PER **19.7%**。

导出逐试次 CTC 对数概率（`test_logits.hdf5`）供下一步词级解码：

```powershell
python studies/20230831_willett/code/infer.py studies/20230831_willett/results/reader_run_60k studies/20230831_willett/results/reader_run_60k/test_logits.hdf5
```

## 第 6 步 —— 音素 → 词解码（统一 3.10 GB 五元 KenLM + OPT-6.7B）

四篇语音研究共用同一个原生 C++ KenLM 解码器（`~/bin/ctc_phoneme_kenlm`）以及托管在 Hugging Face 的同一份 3.10 GB 五元 KenLM 包（[`Physics-Lee/bci-125k-5gram-kenlm`](https://huggingface.co/datasets/Physics-Lee/bci-125k-5gram-kenlm)）。

**一次性前置准备（若已在 Card 2024 中完成则直接跳过）：**
- 在 WSL 中编译 KenLM 与 `~/bin/ctc_phoneme_kenlm`：见 [Card 2024 第 6 步](../20240815_card/README_cn.md#第-6-步--音素--词统一-310-gb-五元-kenlm--opt-67b)（如需从官方 `G.fst` 自行构建 `G5.trie.bin`，见 [Card 2024 文末可选附录](../20240815_card/README_cn.md#可选附录--从官方-gfst-自行构建-g5triebin)）。
- 一条命令下载共用的 3.10 GB `G5.trie.bin` + `lexicon_numbers.txt` + `words.txt`：

```powershell
# 中国大陆用户建议先设国内镜像加速（同样适用于下方 OPT-6.7B 下载）：
# $env:HF_ENDPOINT = "https://hf-mirror.com"
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Physics-Lee/bci-125k-5gram-kenlm', repo_type='dataset', local_dir='studies/20240815_card/data/language_models/kenlm_5gram')"
```

**第 6a 步 —— 一遍五元 KenLM 束搜索（WSL，峰值内存 3.02 GB）：**

```bash
python3 shared/tools/decode_phonemes_kenlm.py \
  --binary ~/bin/ctc_phoneme_kenlm \
  --lm studies/20240815_card/data/language_models/kenlm_5gram/G5.trie.bin \
  --lexicon studies/20240815_card/data/language_models/kenlm_5gram/lexicon_numbers.txt \
  --logits studies/20230831_willett/results/reader_run_60k/test_logits.hdf5 \
  --out-dir studies/20230831_willett/results/reader_kenlm5 \
  --ac-scale 0.36 --blank-penalty 90.0 --word-bonus 0.5 \
  --beam 800 --beam-margin 22.0 --max-per-ctx 12 --nbest 100 --threads 16
```

预期（24 天 880 句、5,500 词；16 线程耗时 ≈ 19 秒；主机峰值 RSS **3.02 GB**）：

```text
一遍 1-best 合并 WER：24.47%（等日均值 25.76 ± 11.42%，100-best Oracle 14.11%，0 空句）
输出文件：final.tsv, nbest.tsv, trials.csv, summary.json
```

**第 6b 步 —— 二遍 OPT-6.7B 重打分（Windows GPU，FP16，显存 13.0 GB）：**

采用零调参固定权重（`--acs 0.30 --alpha 0.55`）：

```powershell
python shared/tools/opt_rescore.py `
  studies/20230831_willett/results/reader_kenlm5/nbest.tsv `
  studies/20230831_willett/results/reader_kenlm5/opt_fixed_a055.tsv `
  --ref-tsv studies/20230831_willett/results/reader_kenlm5/final.tsv `
  --model facebook/opt-6.7b --dtype float16 `
  --acs 0.30 --alpha 0.55 --length-penalty 0.0 --augment 20 --batch 48
```

预期（RTX 5060 Ti 16 GB 耗时 ≈ 8.6 分钟，峰值显存 **12.98 GB**）：
- **全部 24 天（880 句、5,500 词）**：固定权重合并 WER **23.07%**（扫参 `22.78%`；等日均值 **24.44 ± 11.83%**），对比 19.6 GB WFST 锚点 `23.22%` 与论文 125k 词表在线 **23.8%**。
- **5 个在线评估日（200 句，综述表 2 口径）**：等日均值 **19.26 ± 4.43%**（优于 19.6 GB WFST 锚点 `19.46 ± 3.82%`）。
- *（第三方盲测补充：用完全相同的单向 `run_60k` + 3.10 GB KenLM + 固定 OPT-6.7B 解码 EvalAI Brain-to-Text '24 的 1,200 句无标签 `competitionHoldOut`，实测官方盲测 WER 约 **17%**。）*

## 第 7 步 ——（可选）统一会话格式（HDF5）+ 校验

```powershell
python studies/20230831_willett/code/export_sessions.py --session t12.2022.05.19
python shared/tools/validate_session.py studies/20230831_willett/data/processed/t12/dryad_x69p8czpq_2022-05-19.h5 --source trials
```

## 备注

- `test/`（880 句，每日最后区块）同时用于训练过程中的 `best_checkpoint` 选择，与公开基准流程一致。
- 如需复核传统 19.6 GB `mmap` WFST 锚点或低显存 Qwen3-4B / Qwen3.5-4B 重打分对照（`22.14–24.11%`），见[评测协议](docs/20261124_evaluation_protocol/README.md)。
