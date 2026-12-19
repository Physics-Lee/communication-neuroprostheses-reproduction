# `studies/20240815_card` — Card 等，《NEJM》2024（言语，T15）：从零到 PER 与 WER

所有命令在**仓库根目录**运行。2026-12-07 已在 16 GB 笔记本 GPU（RTX 4090 Laptop，Python 3.14 + torch 2.14）上全程验证。[English version](README.md) · 交互伴侣：[tutorial.ipynb](tutorial.ipynb) · 背景与对比规则：[评测协议](docs/20261124_evaluation_protocol/README.md)。

| 预算 | 耗时 |
|---|---|
| 第 0–3 步（给作者发布的 RNN 打分，不训练） | ≈ 5 分钟 |
| 第 0–5 步（自己训 1,000 批） | ≈ 20 分钟 |
| 完整官方训练（120,000 批） | ≈ 17–21 小时（归档 RTX 5060 Ti 台式实测 21 h；笔记本 ≈17 h 为按今日实测批速率的外推——笔记本 11 月那次完整训练因磁盘争用加总更高） |
| 第 6 步（音素 → 词：统一 1.75 GB 5-gram KenLM + OPT-6.7B） | CPU ≈ 19–25 秒（16 线程，1.81 GB 内存；单线程 27.7 ms/句）+ GPU ≈ 13 分钟（FP16 OPT-6.7B，13.0 GB 显存） |

## 第 0 步 —— 环境（一次性）

硬件检查——这就是全部的"选机器"：**一块 ≥ 8 GB 显存的 NVIDIA CUDA GPU**（训练峰值 13 GB；纯推理 8 GB 够）。其余无要求，台式和笔记本都验证过。用 `nvidia-smi` 查看。低于此配置：只在 8 GB 卡上跑第 3 步（发布权重、不训练），或在 CPU 上跑零下载的[伴侣 notebook](tutorial.ipynb)。

```powershell
conda env create -f environment.yml
conda activate bci-repro
python shared/tools/setup_upstream.py --study 20240815_card
```

（裸 Python 装 `torch`、`h5py`、`omegaconf`、`pandas`、`rapidfuzz` 也可跑——`train_btot25.py` 已 shim 掉 `torch.compile` 与缺失的 `torchaudio`。）

## 第 1 步 —— 下载 → 保存为

| 从 [Dryad](https://doi.org/10.5061/dryad.dncjsxm85) 下载 | 保存为 | 大小 |
|---|---|---|
| `t15_copyTask_neuralData.zip` | `studies/20240815_card/data/raw/dryad_dncjsxm85/dryad_dncjsxm85__t15_copyTask_neuralData.zip` | 约 11 GB |
| `t15_pretrained_rnn_baseline.zip` | `studies/20240815_card/data/raw/dryad_dncjsxm85/dryad_dncjsxm85__t15_pretrained_rnn_baseline.zip` | 463 MB |

## 第 2 步 —— 解压

```powershell
python -m zipfile -e "studies/20240815_card/data/raw/dryad_dncjsxm85/dryad_dncjsxm85__t15_copyTask_neuralData.zip" "studies/20240815_card/data/extracted/dryad_dncjsxm85"
python -m zipfile -e "studies/20240815_card/data/raw/dryad_dncjsxm85/dryad_dncjsxm85__t15_pretrained_rnn_baseline.zip" "studies/20240815_card/data/checkpoints/dryad_dncjsxm85"
```

预期：`data/extracted/dryad_dncjsxm85/hdf5_data_final/` 下有 **45 个 session 文件夹**（这就是训练器的原生输入——无需转换），以及 `data/checkpoints/dryad_dncjsxm85/t15_pretrained_rnn_baseline/checkpoint/best_checkpoint`。

## 第 3 步 —— 给作者发布的 RNN 打分（不训练）

*测试集在此出现*：打分的 1,426 个 trial 是作者发布的**验证 split**（41 sessions）——发布数据中唯一可打分的留出数据（`data_test.hdf5` 不带标签）。切分是作者预先切在每个 `data_val.hdf5` 里的，没有需要运行的选取步骤。

```powershell
python studies/20240815_card/code/infer.py "studies/20240815_card/data/checkpoints/dryad_dncjsxm85/t15_pretrained_rnn_baseline"
python studies/20240815_card/code/score_logits_per.py "studies/20240815_card/data/checkpoints/dryad_dncjsxm85/t15_pretrained_rnn_baseline"
```

预期（GPU 约 1 分钟）：

```text
saved ...t15_logits_fixed.hdf5 (1426 trials)
greedy PER (no language model): 0.10183
```

参照：该 checkpoint 随数据附带的 `training_log` 终值 0.10101、我们完整重训 0.1019——三个数字相差不到 0.1 个百分点。

## 第 4 步 —— 从零训练（读者预算）

```powershell
$run = "studies/20240815_card/results/20261207_reader_train/runtime"
python studies/20240815_card/code/train.py 1000 $run 1000
```

预期（10.3 分钟）：

```text
sessions: 45 (val days: 41) | optimizer batches: 1000 | micro-batch 32 x accum 2 | val every 1000 opt-steps
Best avg val PER achieved: 0.40397
Total training time: 10.30 minutes
```

完整官方预算：同一命令改 `120000 <run> 2000`（台式实测 21 小时）→ **0.102**（归档值）。

## 第 5 步 —— 给自己的 run 打分

```powershell
python studies/20240815_card/code/infer.py $run
python studies/20240815_card/code/score_logits_per.py $run
```

预期：合并贪心 PER 与训练器打印的 val PER 相对偏差约 0.5% 以内（单 trial 与批量 bf16 推理的舍入差异）。

## 第 6 步 —— 音素 → 词（统一 1.75 GB 五元 KenLM + OPT-6.7B）

我们用零外部依赖的原生 C++17 OpenMP CTC 束搜索解码器（[`shared/tools/ctc_phoneme_kenlm.cc`](../../shared/tools/ctc_phoneme_kenlm.cc)，直接静态链接 `libkenlm.a`）取代了传统的 19.6–44 GB Kaldi/OpenFST `TLG.fst` 大图，全部七项脑转文字研究共用同一份 **1.75 GB 12.5 万词五元 KenLM（`G5.trie.bin`）**。

**一次性前置准备（在 WSL2 / Linux 中）：**
- 首次在 WSL 中编译 KenLM（若 `$HOME/kenlm/build/lib/libkenlm.a` 已存在可跳过）：

```bash
sudo apt update && sudo apt install -y build-essential cmake libboost-all-dev libeigen3-dev zlib1g-dev libbz2-dev liblzma-dev
git clone https://github.com/kpu/kenlm.git $HOME/kenlm
mkdir -p $HOME/kenlm/build && cd $HOME/kenlm/build && cmake .. && make -j$(nproc)
cd -
```

- 一次性编译原生音素解码器（全部四篇语音研究共用这一个可执行文件）：

```bash
mkdir -p ~/bin
g++ -O3 -std=c++17 -fopenmp -DKENLM_MAX_ORDER=6 -I$HOME/kenlm \
  shared/tools/ctc_phoneme_kenlm.cc \
  $HOME/kenlm/build/lib/libkenlm.a $HOME/kenlm/build/lib/libkenlm_util.a \
  -lz -lbz2 -llzma -lpthread -o ~/bin/ctc_phoneme_kenlm
```

- 一条命令从 Hugging Face（[`Physics-Lee/bci-125k-5gram-kenlm`](https://huggingface.co/datasets/Physics-Lee/bci-125k-5gram-kenlm)，衍生自 Willett 等 2023 Dryad CC0 公开包）下载共用的 1.75 GB `G5.trie.bin` + 125k `lexicon_numbers.txt` + `words.txt`：

```powershell
# 中国大陆用户建议先设国内镜像加速（同样适用于下方 OPT-6.7B 下载）：
# $env:HF_ENDPOINT = "https://hf-mirror.com"
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Physics-Lee/bci-125k-5gram-kenlm', repo_type='dataset', local_dir='studies/20240815_card/data/language_models/kenlm_5gram')"
```

*（不想直接下预编译文件？见文末 **可选附录**，可直接复制命令从 Willett 2023 Dryad 官方 `G.fst` 自行构建 `G5.trie.bin`。）*

**第 6a 步 —— 一遍五元 KenLM 束搜索（WSL，峰值内存 1.81 GB）：**

直接读取第 3 步（作者发布权重）或第 5 步（自训模型）导出的 `t15_logits_fixed.hdf5`：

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

预期（41 个验证会话、1,426 句；16 线程耗时 ≈ 19–25 秒，单线程延迟 **27.7 ms/句**；主机峰值 RSS **1.81 GB**）：

```text
一遍 1-best 合并 WER：8.76%（P4 GRU）/ 7.72%（BiGRU-48k）
n-best Oracle WER：  4.30%（P4 GRU）/ 3.79%（BiGRU-48k）
输出文件：final.tsv, nbest.tsv, trials.csv, summary.json
```

**第 6b 步 —— 二遍 OPT-6.7B 重打分（Windows GPU，FP16，显存 13.0 GB）：**

`--model` 可填 Hugging Face 模型名（`facebook/opt-6.7b`）或本地已下载权重目录；采用固定默认权重（`--acs 0.30 --alpha 0.55`），无需在验证集上调参：

```powershell
python shared/tools/opt_rescore.py `
  studies/20240815_card/results/reader_kenlm5/nbest.tsv `
  studies/20240815_card/results/reader_kenlm5/opt_fixed_a055.tsv `
  --ref-tsv studies/20240815_card/results/reader_kenlm5/final.tsv `
  --model facebook/opt-6.7b --dtype float16 `
  --acs 0.30 --alpha 0.55 --length-penalty 0.0 --augment 20 --batch 48
```

预期（RTX 5060 Ti 16 GB 耗时 ≈ 13 分钟，峰值显存 **12.98 GB**）：
- **P4 GRU（41 天 1,426 句）**：固定权重合并 WER **7.60%**（扫参 `7.40%`）；14 个在线评估日等日均值 **7.24 ± 6.45%**。
- **BiGRU-48k（41 天 1,426 句）**：固定权重合并 WER **6.70%**（扫参 `6.52%`，精准匹配 Brain-to-Text '25 的 6.70% 基线）；14 个在线评估日等日均值 **7.42 ± 7.12%**。

## 第 7 步 ——（可选）统一会话格式（HDF5）+ 校验

仓库的跨研究贡献：八个研究共用一套 HDF5 模式（[`shared/session_format.py`](../../shared/session_format.py)），写在 `data/processed/<participant>/<release>_<date>.h5`。训练器刻意只读各自的原生输入——这一层是审计与跨研究工具的接口。导出一个 session 并验证它能从发布原始包逐 trial 回读一致：

```powershell
python studies/20240815_card/code/export_sessions.py --session t15.2023.08.13
python shared/tools/validate_session.py studies/20240815_card/data/processed/t15/dryad_dncjsxm85_2023-08-13.h5 --source trials
```

预期：

```text
written   t15.2023.08.13: 383 trials, 381.1 MiB -> ...dryad_dncjsxm85_2023-08-13.h5
    source trace: 383/383 trials re-read and identical
1 passed, 0 failed
```

## 备注

- PER 算在**发布验证 split**（41 sessions、1,426 trials）上——唯一可打分的留出数据；发布的 `data_test.hdf5` 不带标签。
- 作者在线记录一条命令：`python shared/tools/pkl_online_metrics.py` → 贪心 PER **9.82%** / WER **4.50%**（1,628 个在线 trial；trial 队列不同——比较前先看协议页）。
- 词级 WER 默认采用第 6 步的统一 1.75 GB 五元 KenLM + OPT-6.7B 流程（主机内存仅 `1.81 GB`，无需 Kaldi / OpenFST / Flashlight-Text）。如需复核传统的 19.6 GB `mmap` WFST 锚点，见[读者指南](../../docs/20261124_repository_migration/reader_workflow.md)。

## 可选附录 —— 从官方 `G.fst` 自行构建 `G5.trie.bin`

如需完全从头复现或自行校验 `G5.trie.bin`（不走 Hugging Face 预编译下载），先从 [Willett 2023 Dryad 发布页](https://doi.org/10.5061/dryad.x69p8czpq) 下载 `languageModel_5gram.tar.gz` 并保存至 `studies/20230831_willett/data/raw/dryad_x69p8czpq/dryad_x69p8czpq__languageModel_5gram.tar.gz`，然后在 WSL 仓库根目录逐行执行以下命令（需安装 OpenFST 开发库，如 `sudo apt install -y libfst-dev`，并已编译 `$HOME/kenlm/build/bin/build_binary`）：

```bash
# 1. 从官方 5-gram 压缩包解压 G.fst 和 words.txt
mkdir -p studies/20230831_willett/data/language_models/wfst_5gram
tar -xzf studies/20230831_willett/data/raw/dryad_x69p8czpq/dryad_x69p8czpq__languageModel_5gram.tar.gz \
  -C studies/20230831_willett/data/language_models/wfst_5gram \
  ./speech_5gram/lang_test/G.fst ./speech_5gram/lang_test/words.txt

# 2. 一次性编译 OpenFST 边表导出工具
mkdir -p ~/bin
cp studies/20240815_card/code/tools/fst_dump_arcs.cc.txt /tmp/fst_dump_arcs.cc
g++ -O2 -std=c++17 -I/usr/local/include /tmp/fst_dump_arcs.cc \
  -o ~/bin/fst_dump_arcs -L/usr/local/lib -lfst

# 3. 导出 G.fst 边表 -> 无损还原 5-gram ARPA -> 编译 1.75 GB G5.trie.bin（位压缩 trie）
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

预期：`G5.arpa` 共 **131,643,163** 条 n-gram → 编译产出 `G5.trie.bin`（**1.75 GB**，`1,753,979,356` 字节，SHA-256 `475b6a93...cc6`；解码峰值 RSS **1.81 GB**）。完成后可删去 `/tmp/g5.dump` 与 `/tmp/G5.arpa` 释放临时磁盘空间。
