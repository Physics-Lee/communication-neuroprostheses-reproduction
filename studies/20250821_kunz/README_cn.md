# `studies/20250821_kunz` — Kunz 等，*Cell* 2025（T12 / T15 / T16 内言语）：从零到 PER 再到 WER

所有命令均在仓库根目录运行。[English](README.md) · 交互式伴随笔记本：[tutorial.ipynb](tutorial.ipynb) · 评测与差距归因：[评测协议](docs/20261124_evaluation_protocol/README.md)。

- **论文**：Kunz, E. M. et al. Inner speech in motor cortex and implications for speech neuroprostheses. *Cell* **188**, 4658–4673 (2025-08-21). [doi:10.1016/j.cell.2025.06.015](https://doi.org/10.1016/j.cell.2025.06.015)
- **数据集**：Dryad [`doi:10.5061/dryad.gf1vhhn1j`](https://doi.org/10.5061/dryad.gf1vhhn1j)
- **官方代码**：[`nptl-stanford/inner_speech`](https://github.com/nptl-stanford/inner_speech)

| 预算 | 墙钟耗时 |
|---|---|
| 第 0–3 步（下载 `sentenceData.zip`、解压并统一转为 20 ms HDF5） | ≈ 5 分钟 |
| 第 4 步（按被试训练 `mixed` 条件下五层 GRU，10,000 batch） | 每位被试 ≈ 15–30 分钟（RTX 5060 Ti） |
| 第 6 步（音素 → 词：统一 1.75 GB 五元 KenLM + OPT-6.7B） | 每位被试 ≈ 17 秒 CPU（16 线程，内存 1.81 GB）+ ≈ 1 分钟 GPU（FP16 OPT-6.7B，显存 13.0 GB） |

## 第 0 步 —— 环境配置（一次性）

需要 **≥ 8 GB 显存的 NVIDIA CUDA 显卡**（OPT-6.7B FP16 重打分需 16 GB）和 **WSL（Ubuntu）**。

```powershell
conda env create -f environment.yml
conda activate bci-repro
python shared/tools/setup_upstream.py --study 20250821_kunz
python shared/tools/setup_upstream.py --study 20240815_card
```

*（PyTorch 训练器复用了 `studies/20240815_card/open_source_code_for_reference/nejm-brain-to-text/model_training` 中的 `GRUDecoder`。）*

## 第 1 步 —— 下载并保存到指定路径

语音解码复现仅需 `sentenceData.zip`（3.93 GB），其余 Dryad 压缩包为记忆/计数等辅助实验。

| 来自 [Dryad](https://doi.org/10.5061/dryad.gf1vhhn1j) | 保存路径 | 大小 |
|---|---|---|
| `sentenceData.zip` | `studies/20250821_kunz/data/raw/dryad_gf1vhhn1j/dryad_gf1vhhn1j__sentenceData.zip` | 3.93 GB |

## 第 2 步 —— 解压

```powershell
python -m zipfile -e "studies/20250821_kunz/data/raw/dryad_gf1vhhn1j/dryad_gf1vhhn1j__sentenceData.zip" "studies/20250821_kunz/data/extracted/dryad_gf1vhhn1j"
```

预期：`data/extracted/dryad_gf1vhhn1j/sentenceData/` 下包含 T12（1 天 50 词评估）、T15（3 天：1 天 50 词 + 2 天 125k 词）与 T16（2 天：1 天 50 词 + 1 天 125k 词）的开环（`.mat`）与闭环内言语评估（`*_eval.mat`）文件。

## 第 3 步 —— 转换为统一 20 ms 训练 HDF5

*测试集来源说明：*开环 `.mat` 写入 `data_train.hdf5`，闭环内言语评估 `*_eval.mat` 直接写入 `data_val.hdf5`（与发布方评估试次一一对应：T12 100 句、T15 105 句、T16 85 句）。所有采样步长统一到 20 ms（10 ms 成对压缩、33 ms 线性插值），特征重排为 `[spikePow, TX]` 并按区块 z-score 标准化。

```powershell
python studies/20250821_kunz/code/prepare_data.py
```

预期：`studies/20250821_kunz/data/processed/hdf5/` 下生成逐会话 HDF5 目录。

*（可选：运行 `python studies/20250821_kunz/code/make_t16_holdout.py` 构建 T16 尝试发声的 3 折区块级留出验证集。）*

## 第 4 步 —— 训练五层 GRU 音素解码器（`mixed` 条件）

`train.py` 参数格式：`PARTICIPANT (t12|t15|t16) ARM (mixed|imagined|attempted) BATCHES RUN_DIRECTORY [VALIDATION_INTERVAL]`：

```powershell
python studies/20250821_kunz/code/train.py t12 mixed 10000 studies/20250821_kunz/results/reader_t12_mixed 500
python studies/20250821_kunz/code/train.py t15 mixed 10000 studies/20250821_kunz/results/reader_t15_mixed 500
python studies/20250821_kunz/code/train.py t16 mixed 10000 studies/20250821_kunz/results/reader_t16_mixed 500
```

## 第 5 步 —— 评估贪心 PER 并导出 CTC Logits

在各被试闭环 `*_eval` 内言语试次上计算贪心 PER：

```powershell
python studies/20250821_kunz/code/evaluate.py studies/20250821_kunz/results/reader_t12_mixed t12
python studies/20250821_kunz/code/evaluate.py studies/20250821_kunz/results/reader_t15_mixed t15
python studies/20250821_kunz/code/evaluate.py studies/20250821_kunz/results/reader_t16_mixed t16
```

预期（仅在公开小样本上从零训练；原论文仅报 WER、未报 PER）：
- **T12**（1 天 50 词，100 句）：贪心 PER **61.4%**
- **T15**（3 天 105 句）：贪心 PER **59.7 ± 8.38%**（50 词 `51.5%`，125k 词 `54.4% / 67.2%`）
- **T16**（2 天 85 句）：贪心 PER **61.5 ± 12.13%**（50 词 `52.2%`，125k 词 `69.4%`）

导出逐试次 CTC 对数概率（各自输出至 `<run_dir>/kunz_logits.hdf5`）：

```powershell
python studies/20250821_kunz/code/infer.py studies/20250821_kunz/results/reader_t12_mixed
python studies/20250821_kunz/code/infer.py studies/20250821_kunz/results/reader_t15_mixed
python studies/20250821_kunz/code/infer.py studies/20250821_kunz/results/reader_t16_mixed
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

因从零训练的内言语原始 PER ≈ 60%（远高于约 25% 的语言模型相变交叉点），此处需设 `--blank-penalty 1.0 --word-bonus 0.0` 以抑制无效插入：

```bash
for P in t12 t15 t16; do
  python3 shared/tools/decode_phonemes_kenlm.py \
    --binary ~/bin/ctc_phoneme_kenlm \
    --lm studies/20240815_card/data/language_models/kenlm_5gram/G5.trie.bin \
    --lexicon studies/20240815_card/data/language_models/kenlm_5gram/lexicon_numbers.txt \
    --logits studies/20250821_kunz/results/reader_${P}_mixed/kunz_logits.hdf5 \
    --out-dir studies/20250821_kunz/results/reader_kenlm5_${P} \
    --ac-scale 0.36 --blank-penalty 1.0 --word-bonus 0.0 \
    --beam 800 --beam-margin 22.0 --max-per-ctx 12 --nbest 100 --threads 16
done
```

预期（每位被试 16 线程耗时 ≈ 15–18 秒；主机峰值 RSS **1.81 GB**）：
- **T12**（100 句）：一遍合并 WER **85.26%**（Oracle `53.56%`）
- **T15**（3 天 105 句）：一遍合并 WER **76.02%**（Oracle `56.88%`）
- **T16**（2 天 85 句）：一遍合并 WER **75.68%**（Oracle `58.31%`）

**第 6b 步 —— 二遍 OPT-6.7B 重打分（Windows GPU，FP16，显存 13.0 GB）：**

```powershell
# T12（验证集选优权重 acs=0.40, alpha=0.70；固定 0.30/0.55 为 92.14%）：
python shared/tools/opt_rescore.py `
  studies/20250821_kunz/results/reader_kenlm5_t12/nbest.tsv `
  studies/20250821_kunz/results/reader_kenlm5_t12/opt_selected.tsv `
  --ref-tsv studies/20250821_kunz/results/reader_kenlm5_t12/final.tsv `
  --model facebook/opt-6.7b --dtype float16 `
  --acs 0.40 --alpha 0.70 --length-penalty 0.0 --augment 20 --batch 48

# T15（acs=0.40, alpha=0.30）：
python shared/tools/opt_rescore.py `
  studies/20250821_kunz/results/reader_kenlm5_t15/nbest.tsv `
  studies/20250821_kunz/results/reader_kenlm5_t15/opt_selected.tsv `
  --ref-tsv studies/20250821_kunz/results/reader_kenlm5_t15/final.tsv `
  --model facebook/opt-6.7b --dtype float16 `
  --acs 0.40 --alpha 0.30 --length-penalty 0.0 --augment 20 --batch 48

# T16（acs=0.36, alpha=0.40）：
python shared/tools/opt_rescore.py `
  studies/20250821_kunz/results/reader_kenlm5_t16/nbest.tsv `
  studies/20250821_kunz/results/reader_kenlm5_t16/opt_selected.tsv `
  --ref-tsv studies/20250821_kunz/results/reader_kenlm5_t16/final.tsv `
  --model facebook/opt-6.7b --dtype float16 `
  --acs 0.36 --alpha 0.40 --length-penalty 0.0 --augment 20 --batch 48
```

预期（RTX 5060 Ti 每位被试耗时 ≈ 40–55 秒，峰值显存 **12.98 GB**）：
- **T12**（1 天 50 词，100 句）：**81.57%**
- **T15**（全 3 天 105 句）：合并 **74.72%**（等日均值 `76.12 ± 27.50%`）；**125k 词 2 天子集（55 句，表 2 口径）**：**91.96 ± 2.71%**
- **T16**（全 2 天 85 句）：合并 **73.95%**（等日均值 `72.50 ± 32.94%`）；**125k 词 1 天子集（35 句，表 2 口径）**：**95.79%**

## 第 7 步 ——（可选）统一会话格式（HDF5）+ 校验

```powershell
python studies/20250821_kunz/code/export_sessions.py --session t12.2023.11.28_attempted_50words
python shared/tools/validate_session.py studies/20250821_kunz/data/processed/t12/dryad_gf1vhhn1j_2023-11-28_attempted_50words.h5 --source trials
```

## 备注

- **为什么离线 WER 远高于论文在线值（24% / 54% / 52%）**：Dryad 仅公开每位被试 1–3 天内言语评估子集，且未提供作者长期预训练的在线权重；当原始音素错误率高达 ≈ 60%（跨过 ~25% 语言模型有效边界）时，125k 词表语言模型无法从高噪后验中恢复目标词。详细归因见 `code/20261028_gap_decomposition.py` 与[评测协议](docs/20261124_evaluation_protocol/README.md)。
- T12 原始 `.mat` 连续数组为 128 电极，而 `sentenceFeatures` 是 8 位截断后的每半 256 列副本；`convert_kunz.py` 直接读取 `sentenceFeatures`。
