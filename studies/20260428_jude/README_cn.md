# `studies/20260428_jude` — Jude 等，*Cell Reports* 2026b（T17 闭锁综合征意图言语）：从零到 PER 再到 WER

所有命令均在仓库根目录运行。[English](README.md) · 交互式伴随笔记本：[tutorial.ipynb](tutorial.ipynb) · 评测与对照规程：[评测协议](docs/20261124_evaluation_protocol/README.md)。

- **论文**：Jude, J. et al. Decoding intended speech with an intracortical brain-computer interface in a person with long-standing anarthria and locked-in syndrome. *Cell Rep.* **45**, 117162 (2026-04-28). [doi:10.1016/j.celrep.2026.117162](https://doi.org/10.1016/j.celrep.2026.117162)
- **数据集**：Dryad [`doi:10.5061/dryad.vq83bk481`](https://doi.org/10.5061/dryad.vq83bk481)
- **官方代码**：[`justin-jude/anarthria-speech-bci`](https://github.com/justin-jude/anarthria-speech-bci)

| 预算 | 墙钟耗时 |
|---|---|
| 第 0–3 步（下载 `Data.zip`、解压并转换 12 天句子数据至 20 ms HDF5） | ≈ 15 分钟 |
| 第 4 步冒烟训练（1,000 batch） | ≈ 8 分钟 |
| 完整训练（`run_25k`，25,000 batch，12 天） | ≈ 2–3 小时（RTX 5060 Ti 16 GB） |
| 第 6 步（音素 → 词：统一 1.75 GB 五元 KenLM + OPT-6.7B） | ≈ 20 秒 CPU（16 线程，内存 1.81 GB）+ ≈ 3.8 分钟 GPU（FP16 OPT-6.7B，显存 13.0 GB） |

## 第 0 步 —— 环境配置（一次性）

需要 **≥ 8 GB 显存的 NVIDIA CUDA 显卡**（OPT-6.7B FP16 重打分需 16 GB）与 **WSL（Ubuntu）**。

```powershell
conda env create -f environment.yml
conda activate bci-repro
python shared/tools/setup_upstream.py --study 20260428_jude
python shared/tools/setup_upstream.py --study 20240815_card
```

*（PyTorch 训练器复用了 `studies/20240815_card/open_source_code_for_reference/nejm-brain-to-text/model_training` 中的 `GRUDecoder`。）*

## 第 1 步 —— 下载并保存到指定路径

| 来自 [Dryad](https://doi.org/10.5061/dryad.vq83bk481) | 保存路径 | 大小 |
|---|---|---|
| `Data.zip` | `studies/20260428_jude/data/raw/dryad_vq83bk481/dryad_vq83bk481__Data.zip` | 18.98 GB |

## 第 2 步 —— 解压

```powershell
python -m zipfile -e "studies/20260428_jude/data/raw/dryad_vq83bk481/dryad_vq83bk481__Data.zip" "studies/20260428_jude/data/extracted/dryad_vq83bk481"
```

预期：`data/extracted/dryad_vq83bk481/Data/t17/<session>/brainToText/RedisMat/` 下出现全部公开 T17 会话。

## 第 3 步 —— 将 RedisMat 句子区块转换为 20 ms 训练 HDF5

*测试集来源说明：*`convert_jude.py` 按官方 README 筛选 12 天句子任务（`t17.2024.03.26` 至 `t17.2024.05.28`，剔除孤立音素 `03.25`、单词块及分阶段任务 `05.23`），将 10 ms 帧成对压缩至 20 ms（`TX` 求和、`SBP` 求均），对 256 通道日（`04.15–04.17`）补零至 768 维并按区块 z-score 标准化，并固定将**每日最后一个句子区块**划为 `data_val.hdf5`（12 天共 417 句）。

```powershell
python studies/20260428_jude/code/prepare_data.py
```

预期：`studies/20260428_jude/data/processed/hdf5/` 下生成 12 个会话目录（各自含 `data_train.hdf5` 与 `data_val.hdf5`）。

## 第 4 步 —— 训练五层 GRU 音素解码器

```powershell
# 冒烟测试（1,000 batch，每 500 步验证一次）：
python studies/20260428_jude/code/train.py 1000 studies/20260428_jude/results/reader_smoke 500

# 完整复现（25,000 batch，每 1,000 步验证一次）：
python studies/20260428_jude/code/train.py 25000 studies/20260428_jude/results/reader_run_25k 1000
```

预期 25,000 步（`checkpoint/best_checkpoint`）：12 天共 417 句留出集上合并贪心 PER **39.97%**。

## 第 5 步 —— 评估贪心 PER 并导出 CTC Logits

评估贪心 PER（自动输出逐日、50 词/125k 词及开/闭环分项）：

```powershell
python studies/20260428_jude/code/evaluate.py studies/20260428_jude/results/reader_run_25k
```

预期：合并贪心 PER **39.97%**（逐日 SD `9.15%`），对照论文包含闭环训练块时的离线 PER **34.0%**。

导出逐试次 CTC 对数概率（`jude_logits.hdf5`）：

```powershell
python studies/20260428_jude/code/infer.py studies/20260428_jude/results/reader_run_25k studies/20260428_jude/results/reader_run_25k/jude_logits.hdf5
```

## 第 6 步 —— 音素 → 词解码（统一 1.75 GB 五元 KenLM + OPT-6.7B）

与 [Card 2024 第 6 步](../20240815_card/README_cn.md#第-6-步--音素--词统一-310-gb-五元-kenlm--opt-67b) 共用同一个 `~/bin/ctc_phoneme_kenlm` 和 Hugging Face 5-gram KenLM 包（[`Physics-Lee/bci-125k-5gram-kenlm`](https://huggingface.co/datasets/Physics-Lee/bci-125k-5gram-kenlm)）。

**一次性下载（若已下载可跳过）：**

```powershell
# 中国大陆用户建议先设国内镜像加速：
# $env:HF_ENDPOINT = "https://hf-mirror.com"
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Physics-Lee/bci-125k-5gram-kenlm', repo_type='dataset', local_dir='studies/20240815_card/data/language_models/kenlm_5gram')"
```

**第 6a 步 —— 一遍五元 KenLM 束搜索（WSL，峰值内存 1.81 GB）：**

```bash
python3 shared/tools/decode_phonemes_kenlm.py \
  --binary ~/bin/ctc_phoneme_kenlm \
  --lm studies/20240815_card/data/language_models/kenlm_5gram/G5.trie.bin \
  --lexicon studies/20240815_card/data/language_models/kenlm_5gram/lexicon_numbers.txt \
  --logits studies/20260428_jude/results/reader_run_25k/jude_logits.hdf5 \
  --out-dir studies/20260428_jude/results/reader_kenlm5 \
  --ac-scale 0.36 --blank-penalty 90.0 --word-bonus 0.5 \
  --beam 800 --beam-margin 22.0 --max-per-ctx 12 --nbest 100 --threads 16
```

预期（12 天 417 句、2,319 词；16 线程耗时 ≈ 20 秒；主机峰值 RSS **1.81 GB**）：

```text
一遍 1-best 合并 WER：47.99%（等日均值 49.26 ± 15.45%，100-best Oracle 31.26%）
输出文件：final.tsv, nbest.tsv, trials.csv, summary.json
```

**第 6b 步 —— 二遍 OPT-6.7B 重打分（Windows GPU，FP16，显存 13.0 GB）：**

采用零调参固定权重（`--acs 0.30 --alpha 0.55`）：

```powershell
python shared/tools/opt_rescore.py `
  studies/20260428_jude/results/reader_kenlm5/nbest.tsv `
  studies/20260428_jude/results/reader_kenlm5/opt_fixed_a055.tsv `
  --ref-tsv studies/20260428_jude/results/reader_kenlm5/final.tsv `
  --model facebook/opt-6.7b --dtype float16 `
  --acs 0.30 --alpha 0.55 --length-penalty 0.0 --augment 20 --batch 48
```

预期（RTX 5060 Ti 16 GB 耗时 ≈ 3.8 分钟，峰值显存 **12.98 GB**）：
- **全部 12 个句子日（417 句、2,319 词）**：固定权重合并 WER **46.57%**（扫参 `45.84%`；等日均值 **48.00 ± 15.67%**），对比 19.6 GB WFST 锚点 `46.47%` 与论文对话基准 **~50%**。
- **4 个在线评估日（131 句，综述表 2 口径）**：等日均值 **44.81 ± 21.56%**。

## 第 7 步 ——（可选）统一会话格式（HDF5）+ 校验

```powershell
python studies/20260428_jude/code/export_sessions.py --session t17.2024.03.26
python shared/tools/validate_session.py studies/20260428_jude/data/processed/t17/dryad_vq83bk481_2024-03-26.h5 --source trials
```

## 备注

- 留出每日最后区块避免了块内相邻试次泄露；该留出验证集同时用于训练过程选择 `best_checkpoint`。
- 如需复核传统 19.6 GB `mmap` WFST 锚点或低显存 Qwen3-4B / Qwen3.5-4B 重打分对照（`~45.2%`），见[评测协议](docs/20261124_evaluation_protocol/README.md)。
