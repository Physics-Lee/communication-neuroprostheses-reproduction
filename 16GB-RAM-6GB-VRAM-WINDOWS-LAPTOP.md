# 16 GB 内存 + 6 GB 显存 Windows 笔记本全流程复现指南（WSL2 + SmolLM2-1.7B）

本指南面向配备 **16 GB 系统内存 + 6 GB 独立显存 NVIDIA 显卡**（典型机型：联想拯救者 R7000P / R9000P / Y9000P RTX 3060 6 GB、RTX 4050 6 GB 等）的 Windows 10/11 笔记本用户，从零开始手把手完成 **WSL2 创建、资源划分、环境配置、KenLM 编译与零量化 1.7B Base 模型配置**，最终无缝衔接到本仓库全部 **7 篇脑转文本（Brain-to-Text）论文** 各自的 `README`。

> **为什么 6 GB 显存可以零量化直跑？**  
> 本仓库将传统 300 GB 5-gram WFST + 12.4 GB `OPT-6.7B` 压缩为三阶段轻量流水线：  
> 1. **Step 1（Brain → Phoneme / Char，GRU）**：推理仅占 **~0.1–0.2 GB 显存**；  
> 2. **Step 2（Phoneme / Char → n-best，5-gram KenLM）**：纯 CPU 运行，**0 GB 显存**，常驻 **1.81 GB 内存**；  
> 3. **Step 3（n-best 二遍重打分，推荐 `SmolLM2-1.7B` BF16 零量化）**：纯标准 Transformer 架构，权重 **3.20 GB**，长句压力峰值（batch 8, 128 tokens）仅 **3.60 GB 显存**。  
> 三步全常驻总显存约 **~4.0–4.5 GB / 6 GB**，无需 INT8/INT4 量化，也无需安装 `flash-attn` / `bitsandbytes` 等第三方编译库；在全部 7 篇公开数据集上平均排名紧追 `OPT-6.7B`（相对中位数仅差 **`+0.20 pp`**，且在 `Willett 2023`、`Fan 2023`、`Kunz T12` 上直接反超 `OPT-6.7B`）。

---

## 0. 资源规划总览（内存 / 显存 / 硬盘）

| 资源项 | 本机总量 | 建议划分 / 实际占用 | 关键说明 |
| --- | ---: | --- | --- |
| **系统内存（RAM）** | 16 GB | **WSL2 上限设 `10 GB` + `4 GB` swap** | WSL2 默认只分 50%（8 GB），KenLM（1.75 GB）+ PyTorch 容易触顶；手动调至 10 GB 后，跑实验时关掉占内存的浏览器即可稳跑 |
| **独立显存（VRAM）** | 6 GB | **无需手动划分**（WSL2 直通整张独显） | 推理全链路约占 `4.0–4.5 GB`；**务必开启“混合模式”**（核显输出屏幕），避免 Windows 桌面吃掉独显 0.5–0.8 GB |
| **硬盘空间（SSD）** | 建议空余 ≥ 130 GB（全 8 篇） | 环境 `~15 GB` + KenLM `~4 GB` + SmolLM2-1.7B `~3.4 GB` + 数据（见下表） | 空间哪个盘大放哪个盘（C 盘大可直接放 WSL2 `~/`，D 盘大可放 `/mnt/d/...`） |

**8 篇公开数据集磁盘占用实测（GB）**：

| 研究 | 压缩包 `raw` | 解压 `extracted` | 预处理 `processed` | 训练实际读取 | 全部保留合计 |
| --- | ---: | ---: | ---: | --- | ---: |
| Willett 2021 | 1.3 | 7.8 | 0.1 | `extracted` (7.8) | 9.2 |
| Willett 2023（仅神经数据） | ~3.8 | 6.5 | 3.6 | `processed` (3.6) | ~13.9 |
| Fan 2023 | 3.3 | 11.6 | 0.1 | `extracted` (11.6) | 15.0 |
| Card 2024 | 10.8 | 12.0 | 9.8 | `extracted` (12.0) | 32.6 |
| Wairagkar 2025 | 25.0 | — | 1.6 | `raw` (25.0) | 26.6 |
| Kunz 2025（仅 `sentenceData.zip`） | 3.9 | 3.7 | 1.2 | `processed` (1.2) | 8.8 |
| Jude 2026a | 35.4 | 33.1 | 8.2 | `processed` (8.2) | 76.7 |
| Jude 2026b | 17.7 | 36.4 | 3.9 | `processed` (3.9) | 58.0 |
| **8 篇合计** | **~101** | **~111** | **~28.5** | **~73.3 GB** | **~241 GB** |

---

## 1. Windows 侧准备：驱动与显卡模式

1. **检查并更新 Windows NVIDIA 显卡驱动（易踩坑！）**：打开 Windows PowerShell 运行：
   ```powershell
   nvidia-smi
   ```
   看右上角的 **`CUDA Version`**（向下兼容）：
   - 如果低于 **`12.8`**（例如旧驱动 `546.xx` 仅显示 `CUDA Version: 12.3`），直接装下文 `cu128` 版 PyTorch 会报驱动过旧。
   - **推荐**：到 [NVIDIA 驱动官网](https://www.nvidia.cn/drivers/)（产品系列选带 **Notebooks** 的笔记本版，Game Ready 或 Studio 驱动均可）或在 **NVIDIA App** 中更新 Windows 驱动至最新版（≥ 570，`CUDA Version ≥ 12.8`），装完重启电脑。**切勿在 WSL2 内单独安装 Linux NVIDIA 驱动**。
   - **备选（不更新驱动）**：若 `CUDA Version` 在 `12.1–12.7`，第 3 步装 PyTorch 时把 `--index-url` 里的 `cu128` 改成 `cu121` 即可。
2. **开启“混合模式”（关键！）**：在联想 Legion Zone / 拯救者控制台（或其他品牌控制中心）中，将显卡模式从“独显直连”切换为**混合模式**（核显驱动显示器，独显专用于 CUDA 计算），可直接省出 **0.4–0.8 GB** 独显显存，让 `SmolLM2-1.7B` 运行更宽裕。

---

## 2. 从零安装与配置 WSL2（Ubuntu 22.04）

### 2.1 一键安装 WSL2（先选好装在哪个盘）
以**管理员身份**打开 Windows PowerShell，根据自己哪个盘空闲空间更大二选一：

```powershell
# 情况 A：C 盘空间大（默认装在 C 盘）
wsl --install -d Ubuntu-22.04

# 情况 B：D 盘空间大（直接装到 D 盘，避免占 C 盘）
wsl --install -d Ubuntu-22.04 --location D:\WSL\Ubuntu-22.04
```

> 若旧版 WSL 提示不支持 `--location`，可先按情况 A 装完，再用 `wsl --shutdown` 后执行 `wsl --manage Ubuntu-22.04 --move D:\WSL\Ubuntu-22.04` 迁到 D 盘。

安装完成后**重启电脑**。重启后会自动弹出 Ubuntu 终端，按提示设置 Linux 用户名和密码（输入密码时屏幕无回显，输完直接回车）。

### 2.2 划分 WSL2 内存、CPU 与 Swap（必做！）
在 Windows PowerShell 中创建 `C:\Users\<你的Windows用户名>\.wslconfig` 文件：

```powershell
@"
[wsl2]
memory=10GB
swap=4GB
processors=8
"@ | Out-File -FilePath "$env:USERPROFILE\.wslconfig" -Encoding ascii
```

> 说明：
> - **`memory=10GB`**：给 WSL2 分配 10 GB 内存上限（留约 6 GB 给 Windows 11 系统；若你后续自行升级到了 32 GB 内存，可改为 `memory=20GB`）；
> - **`swap=4GB`**：作为大文件加载或训练瞬时峰值的安全缓冲；
> - **`processors=8`**：如 R7-5800H / i7-11800H（8 核 16 线程）可填 `8` 或 `12`；
> - **显存不需要在 `.wslconfig` 中手动划分**：WSL2 自动通过 Windows NVIDIA 驱动直通全部 6 GB 显存。

保存后在 PowerShell 中重启 WSL2 使配置生效：

```powershell
wsl --shutdown
```

### 2.3 仓库与数据集存放位置
- **哪个盘空间大就放哪个盘**：如果第 2.1 步已把 WSL2 装在空间大的那个盘（C 盘大装在 C、D 盘大装在 D），**直接把仓库、数据集和模型克隆/存放在 WSL2 内部的 `~/` 目录**（如 `~/communication-neuroprostheses-reproduction`），Linux 原生磁盘读写速度最快；
- 如果 WSL2 装在 C 盘、但只有 D 盘空间大，也可以把仓库和数据放在 `/mnt/d/...`（即 Windows D 盘）。

---

## 3. 在 WSL2 中配置 `bci-repro` 环境

打开 **Ubuntu 22.04 (WSL2)** 终端，依次执行：

### 3.1 验证 WSL2 内存上限与 GPU 直通
```bash
free -h          # 确认 Mem 总量接近 10Gi，Swap 接近 4.0Gi
nvidia-smi       # 确认能看到 RTX 3060 / 4050 6 GB（切勿在 WSL2 内单独安装 Linux NVIDIA 驱动！）
```

### 3.2 安装系统编译工具（供 KenLM 使用）
```bash
sudo apt update && sudo apt install -y \
  build-essential cmake git wget curl \
  libboost-all-dev zlib1g-dev libbz2-dev liblzma-dev
```

### 3.3 安装 Miniconda 并创建 `bci-repro` 环境
```bash
wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
bash /tmp/miniconda.sh -b -p $HOME/miniconda3
eval "$($HOME/miniconda3/bin/conda shell.bash hook)"
conda init bash
source ~/.bashrc
```

克隆并进入仓库目录并安装依赖（若已克隆可跳过 `git clone`）：

```bash
mkdir -p ~/repositories && cd ~/repositories
# 如尚未克隆仓库：
# git clone https://github.com/Physics-Lee/communication-neuroprostheses-reproduction.git
cd ~/repositories/communication-neuroprostheses-reproduction

# 创建并激活 Python 3.11 + CUDA 12.8 环境
conda create -n bci-repro python=3.11 -y
conda activate bci-repro
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128

# 安装 NLTK 发音词典与上游依赖
python -m nltk.downloader cmudict averaged_perceptron_tagger averaged_perceptron_tagger_eng
python shared/tools/setup_upstream.py
```

验证 PyTorch GPU 与 BF16 支持（RTX 3060 / 4050 均为 Ampere 及以上架构，原生支持 BF16）：

```bash
python -c "import torch; print(torch.__version__, 'CUDA:', torch.cuda.is_available(), 'BF16:', torch.cuda.is_bf16_supported(), torch.cuda.get_device_name(0))"
```

---

## 4. 一次性编译 KenLM + 下载共用 1.75 GB 5-gram 语言模型

全部 7 篇脑转文本研究共用同一套 **C++17 OpenMP 束搜索解码器** 与 **1.75 GB 5-gram KenLM**（一次性配好，7 篇通用）：

### 4.1 编译 KenLM 与 `ctc_phoneme_kenlm`
```bash
git clone https://github.com/kpu/kenlm.git $HOME/kenlm
mkdir -p $HOME/kenlm/build && cd $HOME/kenlm/build
cmake .. && make -j$(nproc)

cd ~/repositories/communication-neuroprostheses-reproduction
mkdir -p $HOME/bin
g++ -O3 -std=c++17 -fopenmp -DKENLM_MAX_ORDER=6 -I$HOME/kenlm \
  shared/tools/ctc_phoneme_kenlm.cc \
  $HOME/kenlm/build/lib/libkenlm.a $HOME/kenlm/build/lib/libkenlm_util.a \
  -lz -lbz2 -llzma -lpthread -o $HOME/bin/ctc_phoneme_kenlm
```

### 4.2 下载 1.75 GB 5-gram KenLM（`G5.trie.bin` + 125k 词表）
```bash
# 中国大陆用户建议先启用国内镜像加速：
export HF_ENDPOINT="https://hf-mirror.com"

python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Physics-Lee/bci-125k-5gram-kenlm', repo_type='dataset', local_dir='studies/20240815_card/data/language_models/kenlm_5gram')"
```

---

## 5. 下载并配置 6 GB 显存推荐模型：`SmolLM2-1.7B`

根据我们在全部 7 篇公开数据集上的同口径实测，**`HuggingFaceTB/SmolLM2-1.7B`（Apache 2.0 免申请，纯标准 Transformer Base，49k 小词表，BF16 权重 3.20 GB，最坏峰值 3.60 GB）** 是 6 GB 显存笔记本的综合首选：

### 5.1 下载权重到本地目录
```bash
export HF_ENDPOINT="https://hf-mirror.com"   # 可选：国内镜像加速
python -c "import os; from huggingface_hub import snapshot_download; snapshot_download(repo_id='HuggingFaceTB/SmolLM2-1.7B', local_dir=os.path.expanduser('~/repositories/models/SmolLM2-1.7B'), ignore_patterns=['*.msgpack', '*.h5', 'original/*'])"
```

### 5.2 如何替换各篇 README 中的重打分命令（含重要前缀说明）
各篇论文 README 的 **“第 6b 步：二遍 `OPT-6.7B` 重打分”** 默认命令使用 `--model facebook/opt-6.7b --dtype float16 --batch 48`。在 6 GB 显存笔记本上，只需做 **3 处替换**：

1. `--model` 改为 `~/repositories/models/SmolLM2-1.7B`；
2. `--dtype` 改为 `bfloat16`（RTX 3060 / 4050 原生满速）；
3. `--batch` 调小为 `8`（或 `16`，防长句 OOM）。

示例（以 `Card 2024` 为例）：

```bash
python shared/tools/opt_rescore.py \
  studies/20240815_card/results/reader_kenlm5/nbest.tsv \
  studies/20240815_card/results/reader_kenlm5/smollm2_fixed_a055.tsv \
  --ref-tsv studies/20240815_card/results/reader_kenlm5/final.tsv \
  --model ~/repositories/models/SmolLM2-1.7B --dtype bfloat16 \
  --acs 0.30 --alpha 0.55 --length-penalty 0.0 --augment 20 --batch 8
```

> **⚠️ 重要 Tokenizer 避坑提示**：  
> - `SmolLM2-1.7B` 的原生 `bos_token == eos_token == "<|endoftext|>"`（`id=0`）且 `pad_token=None`。如果你自行编写打分脚本，**推荐用换行符 `"\n"`（`id=198`）作为句首前缀、句尾不加后缀**，可完全避免 `bos` 与 `pad` 碰撞导致的 batch 误差（且子集 WER 最优）。  
> - **同档备选模型**：若想留出更大显存余量或更省心的原生独立 `<|pad|>`，也可替换为 **`allenai/OLMo-2-0425-1B`**（权重 `2.77 GB` / 峰值 `3.33 GB`，原生 `<|endoftext|>` 前缀与 `<|pad|>` 分离，`Card 2024` 达 `7.32 ± 6.47%`）。

---

## 6. 衔接 7 篇脑转文本论文的各自 README

完成上述一次性配置后，即可直接进入任意一篇论文的 README，从数据下载一路跑到最终 WER 指标（遇到第 6b 步 `OPT-6.7B` 时按第 5.2 节替换为 `SmolLM2-1.7B` 即可）：

| 论文 | 模态与受试者 | 固定权重 `(acs, α)` | `SmolLM2-1.7B` 预期 WER（Table 2 口径） | 对比 `OPT-6.7B` | 入口文档 |
| :--- | :--- | :---: | ---: | ---: | :--- |
| **Willett et al., 2021** | 手写 (T5) | `0.77, 0.50` | `2.27 ± 2.60%` | `1.88 ± 1.99%` | [EN](studies/20210512_willett/README.md) · [中文](studies/20210512_willett/README_cn.md) |
| **Willett et al., 2023** | 语音 (T12) | `0.30, 0.55` | **`18.71 ± 4.16%`** | `19.26 ± 4.43%` | [EN](studies/20230831_willett/README.md) · [中文](studies/20230831_willett/README_cn.md) |
| **Fan et al., 2023** | 默念打字 (T5) | `1.25, 0.50` | **`5.85 ± 4.02%`** | `6.45 ± 4.04%` | [EN](studies/20231201_fan/README.md) · [中文](studies/20231201_fan/README_cn.md) |
| **Card et al., 2024** | 语音 (T15, P4 GRU) | `0.30, 0.55` | `7.36 ± 6.74%` | `7.24 ± 6.45%` | [EN](studies/20240815_card/README.md) · [中文](studies/20240815_card/README_cn.md) |
| **Kunz et al., 2025** | 内心默念 (T12/T15/T16) | 验证集选参 | **`80.34%`** / `92.16%` / `96.26%` | `81.57%` / `91.96%` / `95.79%` | [EN](studies/20250821_kunz/README.md) · [中文](studies/20250821_kunz/README_cn.md) |
| **Jude et al., 2026a** | 打字 (T17/T18) | `1.00, 0.50` | `11.60%` / `3.58%` | `11.40%` / `3.10%` | [EN](studies/20260316_jude/README.md) · [中文](studies/20260316_jude/README_cn.md) |
| **Jude et al., 2026b** | 闭锁语音 (T17) | `0.30, 0.55` | `45.97 ± 22.24%` | `44.81 ± 21.56%` | [EN](studies/20260428_jude/README.md) · [中文](studies/20260428_jude/README_cn.md) |

> 第 8 篇 [Wairagkar et al., 2025](studies/20250612_wairagkar/README.md)（[中文](studies/20250612_wairagkar/README_cn.md)）为连续语音合成任务，推理仅需 `~1.5 GB` 显存，6 GB 笔记本同样可直接运行。

---

## 7. 6 GB 显存 / 16 GB 内存防 OOM 速查

- **确保逐句算分防长句 OOM**：在 6 GB 显卡上跑 `kunz25` 等含极长噪声候选的数据集时，保持 `--batch 8`；若遇到 OOM，直接降至 `--batch 4`。
- **从头训练第一步 GRU（`train.py`）**：推理仅占 `0.1–0.2 GB` 显存；6 GB 显存也足够支持从头训练大部分单向 GRU（若 `batch_size=32` 吃紧，改为 `16` + 梯度累积 `2` 即可与官方 `batch 32` 数学等价）。
- **监控资源**：另开一个 WSL2 终端运行 `watch -n 2 free -h` 与 `nvidia-smi`，确保 WSL2 内存不超 10 GB、显存不超 5.5 GB 即可长时间稳定运行。
- 更多通用命令与目录规范见 [`fresh_machine_setup.md`](fresh_machine_setup.md)。
