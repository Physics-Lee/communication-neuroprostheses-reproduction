# `studies/20210512_willett` — Willett 等，*Nature* 2021（T5 手写）：从零到 CER 再到 WER

所有命令均在仓库根目录运行。[English](README.md) · 交互式伴随笔记本：[tutorial.ipynb](tutorial.ipynb) · 评测与对照规程：[评测协议](docs/20261124_evaluation_protocol/README.md)。

- **论文**：Willett, F. R., Avansino, D. T., Hochberg, L. R., Henderson, J. M. & Shenoy, K. V. High-performance brain-to-text communication via handwriting. *Nature* **593**, 249–254 (2021-05-12). [doi:10.1038/s41586-021-03506-2](https://doi.org/10.1038/s41586-021-03506-2)
- **数据集**：Dryad [`doi:10.5061/dryad.wh70rxwmv`](https://doi.org/10.5061/dryad.wh70rxwmv)
- **官方代码**：[`fwillett/handwritingBCI`](https://github.com/fwillett/handwritingBCI)（已将原版 TF 1.15 RNN 移植为原生 PyTorch，位于 `code/torch_port/`）

| 预算 | 墙钟耗时 |
|---|---|
| 第 0–3 步（下载、解压，直接解码作者发布的概率矩阵） | ≈ 5 分钟 |
| 第 4 步（PyTorch CharSeqRNN 在 `HeldOutTrials` 上从零重训） | ≈ 1–2 小时（RTX 5060 Ti 16 GB） |
| 第 6 步（字符 → 词：统一 3.10 GB 五元 KenLM + OPT-6.7B） | ≈ 10 秒 CPU（16 进程，内存 3.01 GB）+ ≈ 1–2 分钟 GPU（FP16 OPT-6.7B，显存 13.1 GB） |

## 第 0 步 —— 环境配置（一次性）

需要 **≥ 8 GB 显存的 NVIDIA CUDA 显卡**（OPT-6.7B FP16 重打分需 16 GB），以及安装有 `pip install kenlm` 的 **WSL（Ubuntu）** 运行统一字符 KenLM 解码器。

```powershell
conda env create -f environment.yml
conda activate bci-repro
python shared/tools/setup_upstream.py --study 20210512_willett
```

## 第 1 步 —— 下载并保存到指定路径

| 来自 [Dryad](https://doi.org/10.5061/dryad.wh70rxwmv) | 保存路径 | 大小 |
|---|---|---|
| `handwritingBCIData.tar.gz` | `studies/20210512_willett/data/raw/dryad_wh70rxwmv/dryad_wh70rxwmv__handwritingBCIData.tar.gz` | 1.41 GB |

## 第 2 步 —— 解压

```powershell
mkdir -Force studies/20210512_willett/data/extracted/dryad_wh70rxwmv | Out-Null
tar -xzf "studies/20210512_willett/data/raw/dryad_wh70rxwmv/dryad_wh70rxwmv__handwritingBCIData.tar.gz" -C "studies/20210512_willett/data/extracted/dryad_wh70rxwmv"
```

预期：`data/extracted/dryad_wh70rxwmv/handwritingBCIData/` 下出现 `Datasets/`（10 天 T5 数据）、`RNNTrainingSteps/`（官方 Step 2 HMM 对齐标签与 Step 6 KaldiMatrices，涵盖 `HeldOutTrials` 与 `HeldOutBlocks`）及 `BigramLM/`。

## 第 3 步 ——（可选）构建内存映射合成数据

若需开启与论文一致的合成句增强训练，运行流式 `numpy.memmap` 合成缓存（避免原版一次性拼装导致的 56 GB 内存溢出）：

```powershell
python studies/20210512_willett/code/prepare_data.py --cvPart HeldOutTrials --phase both
```

*（可直接跳过第 3 步，在第 4 步用真实数据训练，或直接跳至第 6 步解码作者发布的 Step 6 KaldiMatrices。）*

## 第 4 步 —— 训练 PyTorch 手写 RNN（替代原版 TF 1.15）

*测试集来源说明：*Willett 等（2021）提供两种官方交叉验证划分：**`HeldOutTrials`**（10 天共 63 句——其中 5 个在线评估日 33 句用于综述表 2；注意其中 47/63 句被同区块训练句前后夹击）和 **`HeldOutBlocks`**（7 天共 228 句，严格按区块隔离）。

```powershell
# 冒烟测试（500 batch）：
python studies/20210512_willett/code/train.py --partition HeldOutTrials --nBatches 500 --outputDir studies/20210512_willett/results/reader_smoke

# 完整复现 HeldOutTrials（如跑严格区块留出，改为 --partition HeldOutBlocks）：
python studies/20210512_willett/code/train.py --partition HeldOutTrials --outputDir studies/20210512_willett/results/reader_heldout_trials
```

预期：自训 PyTorch CharSeqRNN 在 `HeldOutTrials`（63 句）上获得无语言模型原始 CER **4.71 ± 1.88%**（对比论文官方离线权重 **2.78 ± 1.43%**）。

## 第 5 步 —— 推理并导出 Kaldi 格式字符对数概率矩阵

在留出划分上运行推理，并将 RNN 输出转换为 32 列 `kaldiMat_*.txt`（含官方 5 倍降采样、字符起始伪空白与通道重排）：

```powershell
python studies/20210512_willett/code/infer.py `
  --partition HeldOutTrials `
  --runDir studies/20210512_willett/results/reader_heldout_trials

python studies/20210512_willett/code/step6_make_kaldimat.py `
  --inferDir studies/20210512_willett/results/reader_heldout_trials/step5_inference `
  --cvPart HeldOutTrials
```

预期：生成 `step6_kaldimat/HeldOutTrials/<session>/kaldiMat_<i>.txt`。

## 第 6 步 —— 字符 → 词解码（统一 3.10 GB 五元 KenLM + OPT-6.7B）

无需编译原版 Kaldi 50k 二元 WFST + GPT-2 XL（峰值内存 26.9 GB），我们的统一字符解码器（[`shared/tools/decode_chars_kenlm.py`](../../shared/tools/decode_chars_kenlm.py)）直接复用全部七篇脑转文字研究共用的 **3.10 GB 125k 词五元 KenLM（`G5.trie.bin`）**。

**一次性下载共用 3.10 GB KenLM 包（[`Physics-Lee/bci-125k-5gram-kenlm`](https://huggingface.co/datasets/Physics-Lee/bci-125k-5gram-kenlm)）：**

```powershell
# 中国大陆用户建议先设国内镜像加速：
# $env:HF_ENDPOINT = "https://hf-mirror.com"
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Physics-Lee/bci-125k-5gram-kenlm', repo_type='dataset', local_dir='studies/20240815_card/data/language_models/kenlm_5gram')"
```

*（如需从官方 Dryad `G.fst` 自行构建 `G5.trie.bin`，见 [Card 2024 文末可选附录](../20240815_card/README_cn.md#可选附录--从官方-gfst-自行构建-g5triebin)。）*

**第 6a 步 —— 一遍五元 KenLM 束搜索（WSL，峰值内存 3.01 GB；需先 `pip install kenlm`）：**

`--input` 可直接填 `studies/20210512_willett/data/extracted/dryad_wh70rxwmv/handwritingBCIData`（解码作者发布的 Step 6 KaldiMatrices），或填指向第 5 步自训 `step6_kaldimat/` 的 `manifest.json`：

```bash
python3 shared/tools/decode_chars_kenlm.py \
  --study willett21 \
  --cv-part HeldOutTrials \
  --input studies/20210512_willett/data/extracted/dryad_wh70rxwmv/handwritingBCIData \
  --lm studies/20240815_card/data/language_models/kenlm_5gram/G5.trie.bin \
  --words studies/20240815_card/data/language_models/kenlm_5gram/words.txt \
  --out-dir studies/20210512_willett/results/reader_kenlm5_trials \
  --alpha 1.3 --beta 0.5 --beam 250 --topk 8 \
  --boundary strict --nbest 100 --workers 16
```

*（换成 `--cv-part HeldOutBlocks` 即可解码严格区块留出的 7 天 228 句。）*

预期（16 进程耗时 ≈ 10 秒；主机峰值 RSS **3.01 GB**；0 空句）：
- **自训 PyTorch RNN（`HeldOutTrials`，10 天 63 句）**：一遍合并 WER **3.79%**（等日均值 `4.92 ± 5.08%`，Oracle `2.12%`）。
- **作者发布矩阵（`HeldOutTrials`，63 句）**：一遍合并 WER **3.34%**（等日均值 `4.23 ± 4.11%`，Oracle `1.82%`）。
- **作者发布矩阵（`HeldOutBlocks`，7 天 228 句）**：一遍合并 WER **2.20%**（等日均值 `2.25 ± 1.62%`，Oracle `1.15%`）。

**第 6b 步 —— 二遍 OPT-6.7B 重打分（Windows GPU，FP16，显存 13.1 GB）：**

采用零调参固定权重（`--acs 0.7692 --alpha 0.50`，其中 `0.7692 = 1 / 1.3`）：

```powershell
python shared/tools/opt_rescore.py `
  studies/20210512_willett/results/reader_kenlm5_trials/nbest.tsv `
  studies/20210512_willett/results/reader_kenlm5_trials/opt_fixed_a05.tsv `
  --ref-tsv studies/20210512_willett/results/reader_kenlm5_trials/final.tsv `
  --model facebook/opt-6.7b --dtype float16 `
  --acs 0.7692 --alpha 0.50 --length-penalty 0.0 --augment 20 --batch 48
```

预期（RTX 5060 Ti 16 GB 耗时 ≈ 1–2 分钟，峰值显存 **13.13 GB**）：
- **自训 PyTorch RNN（`HeldOutTrials`）**：全 10 天合并 WER **3.03%**（等日均值 `3.48 ± 2.67%`）；**5 个在线评估日（33 句，表 2 口径）**：等日均值 **1.88 ± 1.99%**（合并 `1.52%`，扫参 `1.49 ± 1.66%`）。
- **作者发布矩阵**：`HeldOutTrials` 合并 **2.73%**（`3.62 ± 3.99%`）；`HeldOutBlocks` 合并 **1.83%**（`1.87 ± 1.24%`），均优于原论文 50k 二元 + GPT-2 基线（**3.45%**）。

## 第 7 步 ——（可选）统一会话格式（HDF5）+ 校验

```powershell
python studies/20210512_willett/code/export_sessions.py --session t5.2019.05.08
python shared/tools/validate_session.py studies/20210512_willett/data/processed/t5/dryad_wh70rxwmv_2019-05-08.h5 --source trials
```

## 备注

- **划分泄露提示**：官方 `HeldOutTrials` 中 `63/63` 条测试句与同区块训练句紧邻（其中 `47/63 = 74.6%` 被前后夹击）；如评估严格区块外泛化，请采用 `HeldOutBlocks`（`0/228` 夹击）。
- 如需复核传统 Kaldi 50k 二元 WFST + GPT-2 XL 锚点（`code/decode.py`、`code/step7_rescore_gpt2.py`），见[评测协议](docs/20261124_evaluation_protocol/README.md)。
