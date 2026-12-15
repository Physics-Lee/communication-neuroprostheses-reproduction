# `studies/20231201_fan` — Fan 等，*NeurIPS* 2023（T5 403 天即插即用手写 CORP）：从零到 CER 再到 WER

所有命令均在仓库根目录运行。[English](README.md) · 交互式伴随笔记本：[tutorial.ipynb](tutorial.ipynb) · 评测与对照规程：[评测协议](docs/20261124_evaluation_protocol/README.md)。

- **论文**：Fan, C. et al. Plug-and-Play Stability for Intracortical Brain-Computer Interfaces: A One-Year Demonstration of Seamless Brain-to-Text Communication. In *NeurIPS 2023*, 42258–42270. [doi:10.52202/075280-1831](https://doi.org/10.52202/075280-1831)
- **数据集与官方种子权重**：Dryad [`doi:10.5061/dryad.hqbzkh1p6`](https://doi.org/10.5061/dryad.hqbzkh1p6)
- **官方代码**：[`cffan/CORP`](https://github.com/cffan/CORP)

| 预算 | 墙钟耗时 |
|---|---|
| 第 0–2 步（下载并解压 `CORP_data_release.zip`，3.57 GB） | ≈ 5 分钟 |
| 第 3 步（冻结种子模型基线，10 个随访日跨 403 天） | ≈ 3 分钟 |
| 第 4 步（严格留出 CORP 自适应 v7 + 导出 logits，10 天，`--backend torch-cuda`） | ≈ 10–15 分钟（RTX 5060 Ti，显存 4.0 GB） |
| 第 5 步（字符 → 词：统一 3.10 GB 五元 KenLM + OPT-6.7B） | ≈ 8 秒 CPU（16 进程，内存 3.01 GB）+ ≈ 37 秒 GPU（FP16 OPT-6.7B，显存 13.0 GB） |

## 第 0 步 —— 环境配置（一次性）

需要 **≥ 8 GB 显存的 NVIDIA CUDA 显卡**（OPT-6.7B FP16 重打分需 16 GB；环境含 `tensorflow` 2.14 用于读取 TFRecord 与种子权重），以及安装有 `pip install kenlm` 的 **WSL（Ubuntu）**。

```powershell
conda env create -f environment.yml
conda activate bci-repro
python shared/tools/setup_upstream.py --study 20231201_fan
```

## 第 1 步 —— 下载并保存到指定路径

| 来自 [Dryad](https://doi.org/10.5061/dryad.hqbzkh1p6) | 保存路径 | 大小 |
|---|---|---|
| `CORP_data_release.zip` | `studies/20231201_fan/data/raw/dryad_hqbzkh1p6/dryad_hqbzkh1p6__CORP_data_release.zip` | 3.57 GB |

## 第 2 步 —— 解压

```powershell
python -m zipfile -e "studies/20231201_fan/data/raw/dryad_hqbzkh1p6/dryad_hqbzkh1p6__CORP_data_release.zip" "studies/20231201_fan/data/extracted/dryad_hqbzkh1p6"
```

预期：`data/extracted/dryad_hqbzkh1p6/CORP_data_release/` 下包含 11 个种子会话、10 个跨 403 天在线随访会话（含 `no_recalibration` 与 `recalibration` 两臂）以及 `pretrained_seed_model/ckpt-12500`。

## 第 3 步 ——（可选）评估冻结种子解码器（不做校准）

在自适应前验证官方种子权重，直观复现 403 天神经漂移：

```powershell
$env:BCI_RUN_ID = "reader_seed_baseline"
python studies/20231201_fan/code/infer.py
```

预期：不校准时原始 CER 从第 7 天的 **2.65%** 漂移至第 403 天的 **34.71%**。

## 第 4 步 —— 运行严格留出 CORP 校准（v7）并导出 Logits

*测试集来源说明：*发布包未对 10 个随访会话预切独立测试集。为杜绝校准泄露，`evaluate.py`（底层调用 `reproduce_paired_wer.py`）在开始逐日校准前，严格划出**每个随访会话的最后 6 句**作为留出测试集（10 天 × 6 = **60 句**、500 词），仅用前面的试次配合官方在线伪标签做 CORP 校准（500 步、30% 种子回放），最后在留出的 60 句上导出 CTC logits（`--save-logits`）：

```powershell
# 单会话冒烟验证：
python studies/20231201_fan/code/evaluate.py `
  --study studies/20231201_fan `
  --output studies/20231201_fan/results/reader_paired_v7_smoke `
  --sessions 1 --steps 500 --backend torch-cuda --save-logits

# 完整 10 会话严格留出 CORP 复现（60 句）：
python studies/20231201_fan/code/evaluate.py `
  --study studies/20231201_fan `
  --output studies/20231201_fan/results/reader_paired_v7 `
  --sessions 10 --steps 500 --backend torch-cuda --save-logits
```

预期（10 天共 60 条严格留出试次）：
- 无语言模型贪心 CER：**12.39 ± 3.33%**（合并 `12.20%`），对照论文第 8 页在线 CORP 原始 CER **6.35 ± 1.75%**。
- 在 `results/reader_paired_v7/` 下写出 `logits_manifest.json` 与逐句 `.npz` logits。

## 第 5 步 —— 字符 → 词解码（统一 3.10 GB 五元 KenLM + OPT-6.7B）

*替代语言模型口径说明：*Fan 等（2023）未公开发布其在线使用的 13 万词 Kaldi 3-gram + GPT-2 XL。用种子句训出的小字符 5-gram 在留出集上会崩至 `43.8%` WER，借用 Willett 2021 的 50k 二元模型也为 `34.80%`（且 5 句解码失败）。对**同一份冻结的 v7 留出 logits** 换用我们统一的 **3.10 GB 125k 词五元 KenLM（`G5.trie.bin`）** 后，失败归零并直接恢复论文级精度。

**一次性下载共用 3.10 GB KenLM 包（[`Physics-Lee/bci-125k-5gram-kenlm`](https://huggingface.co/datasets/Physics-Lee/bci-125k-5gram-kenlm)）：**

```powershell
# 中国大陆用户建议先设国内镜像加速：
# $env:HF_ENDPOINT = "https://hf-mirror.com"
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Physics-Lee/bci-125k-5gram-kenlm', repo_type='dataset', local_dir='studies/20240815_card/data/language_models/kenlm_5gram')"
```

**第 5a 步 —— 一遍五元 KenLM 束搜索（WSL，峰值内存 3.01 GB；需先 `pip install kenlm`）：**

```bash
python3 shared/tools/decode_chars_kenlm.py \
  --study fan23 \
  --input studies/20231201_fan/results/reader_paired_v7/logits_manifest.json \
  --lm studies/20240815_card/data/language_models/kenlm_5gram/G5.trie.bin \
  --words studies/20240815_card/data/language_models/kenlm_5gram/words.txt \
  --out-dir studies/20231201_fan/results/reader_kenlm5 \
  --alpha 0.8 --beta 0.0 --beam 250 --topk 8 \
  --boundary strict --nbest 100 --workers 16
```

预期（10 天 60 句、500 词；16 进程耗时 ≈ 8 秒；主机峰值 RSS **3.01 GB**；0 失败）：

```text
一遍 1-best 合并 WER：6.40%（等日均值 6.49 ± 3.94%，100-best Oracle 2.80%，0 失败）
输出文件：final.tsv, nbest.tsv, trials.csv, summary.json
```

**第 5b 步 —— 二遍 OPT-6.7B 重打分（Windows GPU，FP16，显存 13.0 GB）：**

采用零调参固定权重（`--acs 1.25 --alpha 0.50`，其中 `1.25 = 1 / 0.8`）：

```powershell
python shared/tools/opt_rescore.py `
  studies/20231201_fan/results/reader_kenlm5/nbest.tsv `
  studies/20231201_fan/results/reader_kenlm5/opt_fixed_a05.tsv `
  --ref-tsv studies/20231201_fan/results/reader_kenlm5/final.tsv `
  --model facebook/opt-6.7b --dtype float16 `
  --acs 1.25 --alpha 0.50 --length-penalty 0.0 --augment 20 --batch 48
```

预期（RTX 5060 Ti 16 GB 耗时 ≈ 37 秒，峰值显存 **12.95 GB**）：
- **固定权重（`--acs 1.25 --alpha 0.50`，表 2 口径）**：合并 WER **6.40%**，等日均值 **6.45 ± 4.04%**（对照论文在线 CORP **6.16 ± 2.28%**）。
- **扫参最优（`--acs 0.875 --alpha 0.50`）**：合并 WER **4.60%**，等日均值 **4.71 ± 3.62%**。

## 第 6 步 ——（可选）统一会话格式（HDF5）+ 校验

```powershell
python studies/20231201_fan/code/export_sessions.py --session t5.2022.09.29
python shared/tools/validate_session.py studies/20231201_fan/data/processed/t5/dryad_hqbzkh1p6_2022-09-29.h5 --source trials
```

## 备注

- **为何必须用 v7 而非早期 v6**：早期归档 `tier3_corp_sim_v6.json`（CER `6.20%`）允许最后 6 条计分试次通过伪标签进入校准池；请始终采用严格留出最后 6 句的 **v7** 流程（`reproduce_paired_wer.py`，0/60 夹击）。
- 直接重算作者发布的在线转录（`code/rescore_official_outputs.py`）在 10 个公开会话上给出等日均值 `4.0 ± 1.2%`（合并 `4.10%`）。
