# `studies/20260316_jude` — Jude 等，《Nat. Neurosci.》2026a（打字，T17 与 T18）：从零到 CER 与 WER

所有命令在**仓库根目录**运行。2026-12-07 已在 16 GB 笔记本 GPU（RTX 4090 Laptop，Python 3.14 + torch 2.14）上全程验证。示例 session：`t17.2024.04.25`——所有 session 形状相同，只是转换参数各异。[English version](README.md) · 交互伴侣：[tutorial.ipynb](tutorial.ipynb) · 背景：[评测协议](docs/20261124_evaluation_protocol/README.md)。

| 预算 | 耗时 |
|---|---|
| 第 0–5 步（单个 session，1,000 批） | ≈ 15 分钟 |
| 全部 16 个 session，多会话联合 + 热启动（第 6 步——归档数字的来源） | 训练 ≈ 2 小时（T17）/ 5–10 小时（T18），另加 16 个 session 的一次性转换 |
| 第 7 步（字符 → 词：统一 3.10 GB 5-gram KenLM + OPT-6.7B） | CPU ≈ 36 秒（16 进程，3.02 GB 内存）+ GPU ≈ 2 分钟（FP16 OPT-6.7B，12.9 GB 显存） |

## 第 0 步 —— 环境（一次性）

硬件检查——这就是全部的"选机器"：**一块 ≥ 8 GB 显存的 NVIDIA CUDA GPU**（训练峰值 11.5 GB）。其余无要求，台式和笔记本都验证过。用 `nvidia-smi` 查看。没有 GPU 时：在 CPU 上跑零下载的[伴侣 notebook](tutorial.ipynb) 代替。

```powershell
conda env create -f environment.yml
conda activate bci-repro
python shared/tools/setup_upstream.py --study 20260316_jude
```

## 第 1 步 —— 下载 → 保存为

从 [Dryad](https://doi.org/10.5061/dryad.cz8w9gjjk) 下载 `Data.zip` → `studies/20260316_jude/data/raw/dryad_cz8w9gjjk/dryad_cz8w9gjjk__Data.zip`（19.5 GB）。无论是算 CER 还是走第 7 步的统一 3.10 GB KenLM 词级解码，都**无需下载 `LanguageModels.zip`**（该包仅在复核旧版 16 GB WFST 锚点时需要）。

## 第 2 步 —— 解压

```powershell
python -m zipfile -e "studies/20260316_jude/data/raw/dryad_cz8w9gjjk/dryad_cz8w9gjjk__Data.zip" "studies/20260316_jude/data/extracted/dryad_cz8w9gjjk"
```

预期：`data/extracted/dryad_cz8w9gjjk/Data/t17/` 与 `.../Data/t18/`，各 8 个 session 文件夹，内含发布方 `.mat` 打字 block。

## 第 3 步 —— 转换单个 session（MAT → TFRecord → NPZ）

*测试集在此选取*：第一条命令末尾的 `20` 是该 session 官方的 `num_test_trials`——合格 trial 用固定 NumPy seed-9 洗牌后，最后 20 个即测试集（60/20）。这是作者逐 session 的官方转换参数（各 session 的 `mat_to_tfrecord_params.json` 有记录），因此任何新跑一遍得到的测试集与归档 run 逐 trial 一致。

```powershell
python studies/20260316_jude/code/prepare_data.py t17.2024.04.25 1,3,4,5 20
python studies/20260316_jude/code/pytorch_port/export_tfrecord_to_npz.py t17.2024.04.25
```

预期：`data/derived/dryad_cz8w9gjjk/npz/typing_20ms/t17/t17.2024.04.25/m1_torch_data.npz`（train 60 / test 20）。全部 16 个 session：按 [`data/splits/dryad_cz8w9gjjk__typing_conversion.csv`](data/splits/dryad_cz8w9gjjk__typing_conversion.csv) 循环这两条命令。

## 第 4 步 —— 训练（读者预算）

```powershell
$inputFile = "studies/20260316_jude/data/derived/dryad_cz8w9gjjk/npz/typing_20ms/t17/t17.2024.04.25/m1_torch_data.npz"
$run = "studies/20260316_jude/results/20261207_reader_train/runtime"
python studies/20260316_jude/code/pytorch_port/train.py --npz $inputFile --out $run --n-features 768 --batches 1000
```

预期（12 分钟）：

```text
trials: train=60 test=20
FINAL val CER 0.6735 | best 0.6735 | total 0.20 h
TRAIN_DONE
```

同一条命令改 `--batches 10000` 即可把该 session 训到完整预算（归档早停 run：best CER **0.27**）；多会话臂（第 6 步）在本 session 达 **0.2031**。两位参与者都用 `--n-features 768`。

## 第 5 步 —— 导出留出集预测

```powershell
python studies/20260316_jude/code/infer.py $run $inputFile
```

预期：`DUMP_DONE: 20 trials -> ...\test_logits.npz`

## 第 6 步 ——（可选）多会话臂——归档数字的来源

```powershell
python studies/20260316_jude/code/pytorch_port/train_multisession.py --participant t17 --out-root <run-root>
```

预期：`<run-root>/<arm>/<session>/` 下逐 session 的 `final_report.json`；本 session 为 `best_cer 0.2031 @ joint+1075`（归档对照：[多会话汇总](results/20261124_import_multisession/t17/multisession_summary.json)）。

## 第 7 步 —— 字符 → 词（统一 3.10 GB 五元 KenLM + OPT-6.7B）

无需下载 16 GB 的官方 `LanguageModels.zip` WFST（`Typing5gramPunc`），我们的统一字符解码器（[`shared/tools/decode_chars_kenlm.py`](../../shared/tools/decode_chars_kenlm.py)）直接复用语音研究同一份 **3.10 GB 12.5 万词五元 KenLM（`G5.trie.bin`）** 与 125k 词表 `words.txt`，仅把拼写前缀树从音素换成字符。

**一次性前置准备 —— 从 Hugging Face（[`Physics-Lee/bci-125k-5gram-kenlm`](https://huggingface.co/datasets/Physics-Lee/bci-125k-5gram-kenlm)）下载共用 3.10 GB KenLM 包：**

```powershell
# 中国大陆用户建议先设国内镜像加速（同样适用于下方 OPT-6.7B 下载）：
# $env:HF_ENDPOINT = "https://hf-mirror.com"
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Physics-Lee/bci-125k-5gram-kenlm', repo_type='dataset', local_dir='studies/20240815_card/data/language_models/kenlm_5gram')"
```

**第 7a 步 —— 一遍五元 KenLM 束搜索（WSL，峰值内存 3.02 GB；需先 `pip install kenlm`）：**

`--input` 指向包含 `<participant>/<session>/test_logits.npz` 的根目录（即第 6 步多会话输出目录，或将第 5 步单会话导出的 `test_logits.npz` 放在 `t17/<session>/` 下）。T17 与 T18 严格分开统计（可加 `--participant t17` 或 `--participant t18` 单独解码）：

```bash
python3 shared/tools/decode_chars_kenlm.py \
  --study jude26a \
  --input <多会话输出根目录> \
  --lm studies/20240815_card/data/language_models/kenlm_5gram/G5.trie.bin \
  --words studies/20240815_card/data/language_models/kenlm_5gram/words.txt \
  --out-dir studies/20260316_jude/results/reader_kenlm5 \
  --alpha 1.0 --beta 0.5 --beam 250 --topk 8 \
  --boundary blank --free-close-penalty 2.5 --nbest 100 --workers 16
```

预期（全部 16 个会话、275 句；16 进程耗时 ≈ 36 秒；主机峰值 RSS **3.02 GB**）：

```text
T17（8 天 134 句）：一遍 1-best 合并 WER 13.09%（Oracle 9.39%）
T18（8 天 141 句）：一遍 1-best 合并 WER  3.39%（Oracle 1.81%）
输出文件：final.tsv, nbest.tsv, trials.csv, summary.json
```

**第 7b 步 —— 二遍 OPT-6.7B 重打分（Windows GPU，FP16，显存 12.9 GB）：**

采用零调参固定权重（`--acs 1.0 --alpha 0.50`）；`--model` 可填 `facebook/opt-6.7b` 或本地已下载权重目录：

```powershell
python shared/tools/opt_rescore.py `
  studies/20260316_jude/results/reader_kenlm5/nbest.tsv `
  studies/20260316_jude/results/reader_kenlm5/opt_fixed_a05.tsv `
  --ref-tsv studies/20260316_jude/results/reader_kenlm5/final.tsv `
  --model facebook/opt-6.7b --dtype float16 `
  --acs 1.0 --alpha 0.50 --length-penalty 0.0 --augment 20 --batch 48
```

预期（RTX 5060 Ti 16 GB 耗时 ≈ 2 分钟，峰值显存 **12.86 GB**）：
- **T17**：全 8 天合并 WER **12.80%**；6 个在线评估日等日均值 **11.40 ± 7.49%**。
- **T18**：全 8 天合并 WER **3.05%**；7 个在线评估日等日均值 **3.10 ± 2.25%**（较 16 GB WFST 锚点 `7.61 ± 2.69%` 砍半以上）。

## 第 8 步 ——（可选）统一会话格式（HDF5）+ 校验

仓库的跨研究贡献：八个研究共用一套 HDF5 模式（[`shared/session_format.py`](../../shared/session_format.py)），写在 `data/processed/<participant>/<release>_<date>.h5`。训练器刻意只读各自的原生输入——这一层是审计与跨研究工具的接口。导出一个 session 并验证它能从发布原始包逐 trial 回读一致：

```powershell
python studies/20260316_jude/code/export_sessions.py --session t17.2024.04.25
python shared/tools/validate_session.py studies/20260316_jude/data/processed/t17/dryad_cz8w9gjjk_2024-04-25.h5 --source trials
```

预期：

```text
written   t17.2024.04.25: 80 trials, 518.6 MiB -> ...dryad_cz8w9gjjk_2024-04-25.h5
    source trace: 80/80 trials re-read and identical
1 passed, 0 failed
```

## 备注

- 发布 test split 兼作 checkpoint 选择（`best_cer` = 训练中的最佳 *test* CER）——与归档 run 及论文逐 session 最优值协议对齐；请当作对照量，而非未被碰过的测试。
- 转换是确定性的，新 run 的 test trial 与归档 run 逐 trial 一致——这是已入库跨机检验（+0.24 / −0.02 pp）有意义的前提。
- 词级 WER 默认采用第 7 步的统一 3.10 GB 五元 KenLM + OPT-6.7B 流程（主机内存仅 `3.02 GB`，无需 `LanguageModels.zip` 或 `py310lm`）。如需复核传统的 16 GB `Typing5gramPunc` WFST 锚点（`py310lm`），见[读者指南](../../docs/20261124_repository_migration/reader_workflow.md)。
