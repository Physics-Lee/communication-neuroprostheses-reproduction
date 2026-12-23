#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cross-hardware per-sentence latency benchmark for all 7 text BCI studies (10 splits).

Implements Plan B (decoupled per-stage single-sentence latency, excluding model
loading and disk I/O) and adapts automatically to consumer GPUs from 6 GB
laptops (RTX 3060 Laptop) to 16 GB+ GPUs (RTX 4090 Laptop, RTX 5060 Ti).

Stages measured
---------------
- ``stage1``  : Neural front-end forward pass (GPU, ``batch_size=1``,
  ``torch.inference_mode()``, synchronized with ``torch.cuda.synchronize()``).
  Uses exact per-study RNN/GRU architecture dimensions (``arch_proxy``) with
  actual trial frame lengths ``T`` read from ``trials.csv`` when available, so
  it runs out-of-the-box without requiring multi-gigabyte raw datasets.
- ``stage2a`` : 5-gram KenLM beam search (CPU, single-sentence latency).
  Reads per-trial ``ms`` from archived ``trials.csv`` / ``summary.json`` by
  default (``--stage2a-mode archive``), or runs live single-thread decoding
  when ``--stage2a-mode live`` is requested and local logits/LM files exist.
- ``stage2b`` : Causal LLM n-best rescoring (GPU, live single-sentence loop).
  Loads the rescoring LLM once (default ``HuggingFaceTB/SmolLM2-1.7B``), runs
  warmup trials, then times each trial individually (``augment_nbest`` +
  tokenization + forward + memory-lean per-sentence ``logsumexp`` +
  ``torch.cuda.synchronize()``).

Examples
--------
Run on RTX 3060 Laptop / RTX 4090 Laptop / RTX 5060 Ti (50 trials per split)::

    python shared/tools/benchmark_e2e_latency.py \\
        --model HuggingFaceTB/SmolLM2-1.7B \\
        --max-trials 50

Compare GPUs with identical batch size (recommended for fair cross-GPU tables)::

    python shared/tools/benchmark_e2e_latency.py \\
        --model HuggingFaceTB/SmolLM2-1.7B \\
        --batch 8 --token-budget 1024 --max-trials 50
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# Import augment_nbest / read_nbest from sibling opt_rescore.py
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT_DEFAULT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from opt_rescore import augment_nbest  # noqa: E402


# ---------------------------------------------------------------------------
# Study manifest: all 7 brain-to-text studies (10 participant splits)
# ---------------------------------------------------------------------------
SPLITS = [
    {
        "id": "willett21_t5",
        "study": "Willett et al., 2021",
        "participant": "T5",
        "modality": "handwriting",
        "studies_nbest": [
            "studies/20210512_willett/results/20261211_dryad_wh70rxwmv__pytorch_kaldimat__kenlm_5gram__char_unified_trials/nbest.tsv",
            "studies/20210512_willett/results/20261209_dryad_wh70rxwmv__kaldimat__kenlm_5gram__char_unified_trials/nbest.tsv",
        ],
        "laptop_nbest": "verifications/20261219_yixuanli_3060laptop/20210512_willett/nbest.tsv",
        "key_prefix": None,
        "acs": 0.4,
        "arch": dict(kind="gru", in_dim=192, hidden=512, layers=2, out_dim=32, bidir=False, default_T=600, bin_ms=20.0),
    },
    {
        "id": "willett23_t12",
        "study": "Willett et al., 2023",
        "participant": "T12",
        "modality": "speech",
        "studies_nbest": [
            "studies/20230831_willett/results/20261210_dryad_x69p8czpq__hdf5__kenlm_5gram__speech_unified/nbest.tsv",
        ],
        "laptop_nbest": "verifications/20261219_yixuanli_3060laptop/20230831_willett/nbest.tsv",
        "key_prefix": None,
        "acs": 0.4,
        "arch": dict(kind="gru", in_dim=256, hidden=1024, layers=5, out_dim=41, bidir=False, default_T=80, bin_ms=80.0),
    },
    {
        "id": "fan23_t5",
        "study": "Fan et al., 2023",
        "participant": "T5",
        "modality": "handwriting",
        "studies_nbest": [
            "studies/20231201_fan/results/20261209_dryad_hqbzkh1p6__npz__kenlm_5gram__char_unified/nbest.tsv",
        ],
        "laptop_nbest": "verifications/20261219_yixuanli_3060laptop/20231201_fan/nbest.tsv",
        "key_prefix": None,
        "acs": 0.4,
        "arch": dict(kind="gru", in_dim=192, hidden=512, layers=2, out_dim=32, bidir=False, default_T=500, bin_ms=20.0),
    },
    {
        "id": "card24_t15",
        "study": "Card et al., 2024",
        "participant": "T15",
        "modality": "speech",
        "studies_nbest": [
            "studies/20240815_card/results/20261210_dryad_dncjsxm85__hdf5__kenlm_5gram__speech_unified/nbest.tsv",
        ],
        "laptop_nbest": "verifications/20261219_yixuanli_3060laptop/20240815_card/nbest.tsv",
        "key_prefix": None,
        "acs": 0.4,
        "arch": dict(kind="gru", in_dim=512, hidden=768, layers=5, out_dim=41, bidir=False, default_T=120, bin_ms=80.0),
    },
    {
        "id": "kunz25_t12",
        "study": "Kunz et al., 2025",
        "participant": "T12",
        "modality": "inner_speech",
        "studies_nbest": [
            "studies/20250821_kunz/results/20261210_dryad_gf1vhhn1j__hdf5__kenlm_5gram__speech_unified_t12/nbest.tsv",
        ],
        "laptop_nbest": "verifications/20261219_yixuanli_3060laptop/20250821_kunz/t12/nbest.tsv",
        "key_prefix": None,
        "acs": 0.4,
        "arch": dict(kind="gru", in_dim=256, hidden=1024, layers=5, out_dim=41, bidir=False, default_T=110, bin_ms=80.0),
    },
    {
        "id": "kunz25_t15",
        "study": "Kunz et al., 2025",
        "participant": "T15",
        "modality": "inner_speech",
        "studies_nbest": [
            "studies/20250821_kunz/results/20261210_dryad_gf1vhhn1j__hdf5__kenlm_5gram__speech_unified_t15/nbest.tsv",
        ],
        "laptop_nbest": "verifications/20261219_yixuanli_3060laptop/20250821_kunz/t15/nbest.tsv",
        "key_prefix": None,
        "acs": 0.4,
        "arch": dict(kind="gru", in_dim=512, hidden=1024, layers=5, out_dim=41, bidir=False, default_T=160, bin_ms=80.0),
    },
    {
        "id": "kunz25_t16",
        "study": "Kunz et al., 2025",
        "participant": "T16",
        "modality": "inner_speech",
        "studies_nbest": [
            "studies/20250821_kunz/results/20261210_dryad_gf1vhhn1j__hdf5__kenlm_5gram__speech_unified_t16/nbest.tsv",
        ],
        "laptop_nbest": "verifications/20261219_yixuanli_3060laptop/20250821_kunz/t16/nbest.tsv",
        "key_prefix": None,
        "acs": 0.4,
        "arch": dict(kind="gru", in_dim=512, hidden=1024, layers=5, out_dim=41, bidir=False, default_T=130, bin_ms=80.0),
    },
    {
        "id": "jude26a_t17",
        "study": "Jude et al., 2026a",
        "participant": "T17",
        "modality": "typing",
        "studies_nbest": [
            "studies/20260316_jude/results/20261209_dryad_cz8w9gjjk__npz__kenlm_5gram__char_unified/nbest.tsv",
        ],
        "laptop_nbest": "verifications/20261219_yixuanli_3060laptop/20260316_jude/nbest.tsv",
        "key_prefix": "t17.",
        "acs": 0.4,
        "arch": dict(kind="gru", in_dim=512, hidden=512, layers=3, out_dim=31, bidir=False, default_T=450, bin_ms=20.0),
    },
    {
        "id": "jude26a_t18",
        "study": "Jude et al., 2026a",
        "participant": "T18",
        "modality": "typing",
        "studies_nbest": [
            "studies/20260316_jude/results/20261209_dryad_cz8w9gjjk__npz__kenlm_5gram__char_unified/nbest.tsv",
        ],
        "laptop_nbest": "verifications/20261219_yixuanli_3060laptop/20260316_jude/nbest.tsv",
        "key_prefix": "t18.",
        "acs": 0.4,
        "arch": dict(kind="gru", in_dim=512, hidden=512, layers=3, out_dim=31, bidir=False, default_T=350, bin_ms=20.0),
    },
    {
        "id": "jude26b_t17",
        "study": "Jude et al., 2026b",
        "participant": "T17",
        "modality": "speech",
        "studies_nbest": [
            "studies/20260428_jude/results/20261210_dryad_vq83bk481__hdf5__kenlm_5gram__speech_unified/nbest.tsv",
        ],
        "laptop_nbest": "verifications/20261219_yixuanli_3060laptop/20260428_jude/nbest.tsv",
        "key_prefix": None,
        "acs": 0.4,
        "arch": dict(kind="gru", in_dim=768, hidden=1024, layers=5, out_dim=41, bidir=False, default_T=120, bin_ms=80.0),
    },
]


# ---------------------------------------------------------------------------
# Hardware profiling & adaptive configuration
# ---------------------------------------------------------------------------
def detect_hardware(device_arg: str = "auto") -> dict:
    """Detect GPU, CPU, RAM, OS, and PyTorch/CUDA runtime metadata.

    Parameters
    ----------
    device_arg : str, optional
        ``"auto"``, ``"cuda"``, ``"cuda:0"``, or ``"cpu"``.

    Returns
    -------
    dict
        Structured hardware metadata and recommended adaptive defaults.
    """
    use_cuda = (device_arg != "cpu") and torch.cuda.is_available()
    device = device_arg if (device_arg != "auto") else ("cuda" if use_cuda else "cpu")

    gpu_name = "CPU-only"
    vram_gb = 0.0
    cc = (0, 0)
    if device.startswith("cuda") and torch.cuda.is_available():
        idx = int(device.split(":")[1]) if ":" in device else 0
        props = torch.cuda.get_device_properties(idx)
        gpu_name = props.name
        vram_gb = round(props.total_memory / (1024 ** 3), 2)
        cc = (props.major, props.minor)

    # Host RAM (cross-platform without mandatory psutil)
    ram_gb = None
    try:
        import psutil  # type: ignore
        ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 2)
    except Exception:
        if os.name == "posix" and Path("/proc/meminfo").exists():
            txt = Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"MemTotal:\s+(\d+)\s+kB", txt)
            if m:
                ram_gb = round(int(m.group(1)) / (1024 ** 2), 2)

    # CPU model
    cpu_name = platform.processor() or platform.machine()
    if os.name == "posix" and Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                cpu_name = line.split(":", 1)[1].strip()
                break

    # Adaptive defaults
    if vram_gb <= 0:
        rec_dtype, rec_batch, rec_budget = "float32", 4, 512
    elif vram_gb < 8.5:  # 6 GB RTX 3060 Laptop / 8 GB cards
        rec_dtype = "bfloat16" if cc[0] >= 8 else "float16"
        rec_batch, rec_budget = 8, 1024
    elif vram_gb < 20.0:  # 12-16 GB: RTX 5060 Ti, RTX 4090 Laptop
        rec_dtype = "bfloat16" if cc[0] >= 8 else "float16"
        rec_batch, rec_budget = 16, 2048
    else:  # 24 GB+: RTX 4090 / 5090
        rec_dtype = "bfloat16" if cc[0] >= 8 else "float16"
        rec_batch, rec_budget = 32, 4096

    is_wsl = "microsoft" in platform.release().lower()
    return {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "os": f"{platform.system()} {platform.release()}" + (" (WSL2)" if is_wsl else ""),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": device,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "compute_capability": f"{cc[0]}.{cc[1]}" if cc[0] else None,
        "cpu_name": cpu_name,
        "cpu_cores_logical": os.cpu_count(),
        "ram_gb": ram_gb,
        "recommended": {
            "dtype": rec_dtype,
            "batch": rec_batch,
            "token_budget": rec_budget,
        },
    }


def _slugify(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()
    return s[:48] or "machine"


def _sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _stats(values: list[float]) -> dict:
    """Compute robust latency summary statistics in milliseconds."""
    if not values:
        return {"n": 0, "median_ms": None, "mean_ms": None, "sd_ms": None, "p95_ms": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "median_ms": round(float(np.median(arr)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "sd_ms": round(float(np.std(arr, ddof=1)), 2) if arr.size > 1 else 0.0,
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
    }


# ---------------------------------------------------------------------------
# Path resolution & trial loading
# ---------------------------------------------------------------------------
def resolve_nbest(repo_root: Path, spec: dict, source: str) -> Path | None:
    """Locate ``nbest.tsv`` for a split under ``studies/`` or ``verifications/``."""
    candidates: list[Path] = []
    if source in ("auto", "studies"):
        candidates.extend(repo_root / p for p in spec["studies_nbest"])
    if source in ("auto", "laptop"):
        candidates.append(repo_root / spec["laptop_nbest"])
    for p in candidates:
        if p.is_file():
            return p
    return None


def load_nbest_filtered(nbest_path: Path, key_prefix: str | None) -> collections.OrderedDict:
    """Load ``nbest.tsv`` grouped by trial key, optionally filtering by key prefix."""
    groups: collections.OrderedDict = collections.OrderedDict()
    with open(nbest_path, encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 5:
                continue
            key = p[0]
            if key_prefix and not key.lower().startswith(key_prefix.lower()):
                continue
            groups.setdefault(key, []).append((p[4], float(p[2]), float(p[3])))
    return groups


def load_trials_meta(nbest_path: Path, key_prefix: str | None) -> dict:
    """Read per-trial frame lengths ``T`` and archived Stage-2a ``ms`` if present."""
    parent = nbest_path.parent
    trials_csv = parent / "trials.csv"
    summary_json = parent / "summary.json"

    t_list: list[int] = []
    ms_list: list[float] = []
    if trials_csv.is_file():
        with open(trials_csv, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                key = row.get("key", "")
                if key_prefix and not key.lower().startswith(key_prefix.lower()):
                    continue
                if row.get("T"):
                    try:
                        t_list.append(int(float(row["T"])))
                    except ValueError:
                        pass
                if row.get("ms"):
                    try:
                        ms_list.append(float(row["ms"]))
                    except ValueError:
                        pass

    summary_ms = None
    summary_source = None
    if summary_json.is_file():
        try:
            d = json.loads(summary_json.read_text(encoding="utf-8"))
            if d.get("avg_cpu_ms_per_trial") is not None:
                summary_ms = float(d["avg_cpu_ms_per_trial"])
                summary_source = "summary.avg_cpu_ms_per_trial"
            elif d.get("runtime_sec") is not None and d.get("n_trials"):
                summary_ms = round(1000.0 * float(d["runtime_sec"]) / float(d["n_trials"]), 2)
                summary_source = "summary.runtime_sec/n_trials"
        except Exception:
            pass

    return {
        "frame_lengths": t_list,
        "archive_stage2a_ms_list": ms_list,
        "archive_stage2a_summary_ms": summary_ms,
        "archive_stage2a_source": (
            "trials.csv:ms" if ms_list else summary_source
        ),
    }


# ---------------------------------------------------------------------------
# Stage 1: Neural front-end forward pass (batch_size=1, GPU)
# ---------------------------------------------------------------------------
class _FrontEndGRU(nn.Module):
    """Exact-dimension GRU front-end proxy matching each study's architecture."""

    def __init__(self, in_dim: int, hidden: int, layers: int, out_dim: int, bidir: bool = False):
        super().__init__()
        self.day_proj = nn.Linear(in_dim, in_dim)
        self.rnn = nn.GRU(
            input_size=in_dim,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            bidirectional=bidir,
        )
        self.head = nn.Linear(hidden * (2 if bidir else 1), out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.softsign(self.day_proj(x))
        out, _ = self.rnn(h)
        return self.head(out)


def benchmark_stage1(
    spec: dict,
    frame_lengths: list[int],
    device: str,
    dtype_str: str,
    warmup: int,
    max_trials: int,
) -> dict:
    """Measure Stage-1 single-trial neural inference latency on the local GPU."""
    arch = spec["arch"]
    dt = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(dtype_str, torch.float32)
    model = _FrontEndGRU(
        in_dim=arch["in_dim"],
        hidden=arch["hidden"],
        layers=arch["layers"],
        out_dim=arch["out_dim"],
        bidir=arch["bidir"],
    ).to(device=device, dtype=dt).eval()

    lengths = frame_lengths if frame_lengths else [arch["default_T"]] * max(max_trials or 50, 50)
    if max_trials and len(lengths) > max_trials:
        lengths = lengths[:max_trials]

    # Warmup
    with torch.inference_mode():
        w_t = lengths[0] if lengths else arch["default_T"]
        x_w = torch.randn(1, w_t, arch["in_dim"], device=device, dtype=dt)
        for _ in range(max(warmup, 3)):
            _ = model(x_w)
        _sync(device)

        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()

        times_ms: list[float] = []
        for t_len in lengths:
            x = torch.randn(1, max(1, int(t_len)), arch["in_dim"], device=device, dtype=dt)
            _sync(device)
            t0 = time.perf_counter()
            _ = model(x)
            _sync(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        peak_vram_gb = (
            round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
            if device.startswith("cuda")
            else 0.0
        )

    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    res = _stats(times_ms)
    res["source"] = "arch_proxy"
    res["peak_vram_gb"] = peak_vram_gb
    res["median_T"] = int(statistics.median(lengths))
    res["est_trial_sec"] = round(res["median_T"] * arch["bin_ms"] / 1000.0, 2)
    return res


# ---------------------------------------------------------------------------
# Stage 2b: Memory-lean causal LLM rescoring (single-sentence loop, GPU)
# ---------------------------------------------------------------------------
def _detect_safe_prefix(model_name: str, tok, prefix_arg: str) -> str:
    """Choose a safe sentence prefix avoiding bos==eos==pad collisions."""
    if prefix_arg != "auto":
        return prefix_arg.replace("\\n", "\n")
    low = model_name.lower()
    if any(k in low for k in ("smollm", "qwen")):
        return "\n"
    if tok.bos_token:
        return tok.bos_token
    return "\n"


def _score_one_trial_candidates(
    model,
    tok,
    device: str,
    sentences: list[str],
    prefix: str,
    batch: int,
    token_budget: int,
    max_length: int = 192,
) -> tuple[list[float], int]:
    """Score all n-best candidates for ONE trial using memory-lean per-sentence logsumexp.

    Returns ``(scores, effective_batch)``. Automatically halves ``batch`` on CUDA OOM.
    """
    if not sentences:
        return [], batch

    texts = [f"{prefix}{s}" if s else prefix for s in sentences]
    enc = tok(texts, padding=False, truncation=True, max_length=max_length, add_special_tokens=False)
    order = sorted(range(len(texts)), key=lambda i: -len(enc["input_ids"][i]))
    scores = [0.0] * len(texts)

    i = 0
    cur_batch = batch
    with torch.inference_mode():
        while i < len(order):
            maxlen = max(1, len(enc["input_ids"][order[i]]))
            n = max(1, min(cur_batch, token_budget // maxlen))
            idx = order[i:i + n]
            i += n
            chunk = [texts[j] for j in idx]
            while True:
                try:
                    inputs = tok(
                        chunk,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=max_length,
                        add_special_tokens=False,
                    )
                    inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
                    logits = model(**inputs).logits  # [B, L, V] in bf16/fp16
                    ids = inputs["input_ids"]
                    mask = inputs["attention_mask"]
                    # Memory-lean per-sentence FP32 logsumexp (prevents 6 GB VRAM OOM)
                    for b, j in enumerate(idx):
                        n_tok = int(mask[b].sum().item())
                        if n_tok <= 1:
                            scores[j] = 0.0
                            continue
                        lg = logits[b, :n_tok - 1].float()  # [L-1, V]
                        tgt = lg.gather(1, ids[b, 1:n_tok].unsqueeze(-1)).squeeze(-1)
                        lse = torch.logsumexp(lg, dim=-1)
                        scores[j] = float((tgt - lse).sum().item())
                    del logits, inputs
                    break
                except torch.cuda.OutOfMemoryError:
                    if device.startswith("cuda"):
                        torch.cuda.empty_cache()
                    if len(chunk) == 1:
                        raise
                    new_n = max(1, len(chunk) // 2)
                    i -= len(chunk) - new_n
                    cur_batch = min(cur_batch, new_n)
                    idx, chunk = idx[:new_n], chunk[:new_n]
    return scores, cur_batch


def load_rescoring_llm(model_name: str, device: str, dtype_str: str):
    """Load tokenizer and causal LM once on ``device``."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dt = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(dtype_str, torch.float32)
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dt)
    model = model.to(device).eval()
    _sync(device)
    load_sec = round(time.perf_counter() - t0, 2)
    return model, tok, load_sec


def benchmark_stage2b_split(
    model,
    tok,
    prefix: str,
    groups: collections.OrderedDict,
    acs: float,
    augment_topk: int,
    max_cands: int,
    device: str,
    batch: int,
    token_budget: int,
    warmup: int,
    max_trials: int,
) -> dict:
    """Measure per-sentence live Stage-2b LLM rescoring latency for one split."""
    keys = list(groups.keys())
    if not keys:
        return {"n": 0, "error": "no trials in nbest.tsv"}

    # Warmup on first few trials (not timed)
    for k in keys[:max(1, min(warmup, len(keys)))]:
        cands = groups[k][:max_cands] if max_cands else groups[k]
        aug = augment_nbest(cands, top_k=augment_topk, acs=acs) if augment_topk > 0 else cands
        sents = [s.lower() for s, _, _ in aug]
        _, batch = _score_one_trial_candidates(model, tok, device, sents, prefix, batch, token_budget)
    _sync(device)

    eval_keys = keys[:max_trials] if (max_trials and len(keys) > max_trials) else keys
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    times_ms: list[float] = []
    cand_counts: list[int] = []
    for k in eval_keys:
        cands = groups[k][:max_cands] if max_cands else groups[k]
        _sync(device)
        t0 = time.perf_counter()
        aug = augment_nbest(cands, top_k=augment_topk, acs=acs) if augment_topk > 0 else cands
        sents = [s.lower() for s, _, _ in aug]
        _, batch = _score_one_trial_candidates(model, tok, device, sents, prefix, batch, token_budget)
        _sync(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        cand_counts.append(len(sents))

    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        if device.startswith("cuda")
        else 0.0
    )

    res = _stats(times_ms)
    res["avg_cands"] = round(float(np.mean(cand_counts)), 1)
    res["effective_batch"] = batch
    res["peak_vram_gb"] = peak_vram_gb
    res["source"] = "live_gpu"
    return res


# ---------------------------------------------------------------------------
# Report formatting
# ---------------------------------------------------------------------------
def format_markdown(report: dict) -> str:
    """Format benchmark JSON into a concise Markdown table."""
    hw = report["hardware"]
    cfg = report["config"]
    lines = [
        "# End-to-End Per-Sentence Latency Benchmark (Plan B)",
        "",
        f"- **Timestamp**: {hw['timestamp']}",
        f"- **GPU**: {hw['gpu_name']} ({hw['vram_gb']} GB VRAM, CC {hw['compute_capability']})",
        f"- **CPU / RAM**: {hw['cpu_name']} ({hw['cpu_cores_logical']} threads) / {hw['ram_gb']} GB RAM",
        f"- **OS / Runtime**: {hw['os']} | Python {hw['python']} | PyTorch {hw['pytorch']} (CUDA {hw['cuda']})",
        f"- **LLM**: `{cfg['model']}` (`{cfg['dtype']}`, `batch={cfg['batch']}`, `token_budget={cfg['token_budget']}`, `augment_topk={cfg['augment']}`, `max_cands={cfg['max_cands']}`)",
        "",
        "| Study | ID | Modality | Trials | Step 1 (ms)<br>med / p95 | Step 2a KenLM (ms)<br>med (src) | Step 2b LLM (ms)<br>med / p95 (cands) | E2E Sum (ms)<br>med | Est. RTF | Peak VRAM (GB) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["splits"]:
        s1 = r.get("stage1") or {}
        s2a = r.get("stage2a") or {}
        s2b = r.get("stage2b") or {}
        s1_str = f"{s1['median_ms']:.1f} / {s1['p95_ms']:.1f}" if s1.get("median_ms") is not None else "—"
        if s2a.get("median_ms") is not None:
            s2a_str = f"{s2a['median_ms']:.1f}"
        elif s2a.get("summary_ms") is not None:
            s2a_str = f"{s2a['summary_ms']:.1f}*"
        else:
            s2a_str = "—"
        s2b_str = (
            f"{s2b['median_ms']:.1f} / {s2b['p95_ms']:.1f} ({s2b.get('avg_cands', 0):.0f})"
            if s2b.get("median_ms") is not None
            else "—"
        )
        e2e = r.get("e2e_median_ms")
        e2e_str = f"**{e2e:.1f}**" if e2e is not None else "—"
        rtf = r.get("est_rtf")
        rtf_str = f"{rtf:.3f}" if rtf is not None else "—"
        vram = s2b.get("peak_vram_gb") or s1.get("peak_vram_gb")
        vram_str = f"{vram:.2f}" if vram is not None else "—"
        n_tr = s2b.get("n") or s1.get("n") or 0
        lines.append(
            f"| {r['study']} | {r['participant']} | {r['modality']} | {n_tr} | "
            f"{s1_str} | {s2a_str} | {s2b_str} | {e2e_str} | {rtf_str} | {vram_str} |"
        )
    lines.extend([
        "",
        "Notes:",
        "- `Step 1`: exact-architecture GPU forward pass (`batch_size=1`, `arch_proxy`) using archived trial frame lengths `T` where available.",
        "- `Step 2a`: single-sentence CPU KenLM latency (`*` = mean from `summary.json` when per-trial `trials.csv` timing is absent).",
        "- `Step 2b`: live single-sentence LLM rescoring on local GPU after warmup (includes `augment_nbest`, tokenization, forward, and memory-lean per-sentence `logsumexp`).",
        "- `E2E Sum` = `Step 1 med + Step 2a med + Step 2b med`; `Est. RTF` = `E2E Sum / (median_T * bin_ms)`.",
    ])
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def main() -> None:
    """Run the cross-hardware Plan B per-sentence latency benchmark."""
    ap = argparse.ArgumentParser(
        description="Cross-hardware Plan B per-sentence latency benchmark (7 text studies, 10 splits)."
    )
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT_DEFAULT,
                    help="Path to communication-neuroprostheses-reproduction root.")
    ap.add_argument("--source", choices=["auto", "studies", "laptop"], default="auto",
                    help="Where to resolve nbest.tsv / trials.csv files.")
    ap.add_argument("--splits", default="all",
                    help="Comma-separated split IDs (e.g. card24_t15,willett23_t12) or 'all'.")
    ap.add_argument("--stages", default="stage1,stage2a,stage2b",
                    help="Comma-separated stages to run: stage1, stage2a, stage2b.")
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-1.7B",
                    help="HuggingFace ID or local path for Stage-2b rescoring LLM.")
    ap.add_argument("--device", default="auto", help="Device: auto, cuda, cuda:0, cpu.")
    ap.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"],
                    help="Compute dtype for GPU stages.")
    ap.add_argument("--batch", default="8",
                    help="LLM rescoring batch size (integer or 'auto'; default 8 for fair cross-GPU comparison).")
    ap.add_argument("--token-budget", default="1024",
                    help="Max padded tokens per LLM batch (integer or 'auto'; default 1024).")
    ap.add_argument("--prefix", default="auto",
                    help="Safe sentence prefix for LLM scoring ('auto', '\\n', etc.).")
    ap.add_argument("--augment", type=int, default=20,
                    help="top_k for augment_nbest (0 disables augmentation; default 20).")
    ap.add_argument("--max-cands", type=int, default=100,
                    help="Cap raw n-best candidates per trial before augmentation (default 100).")
    ap.add_argument("--warmup", type=int, default=5,
                    help="Warmup trials per split before timing (default 5).")
    ap.add_argument("--max-trials", type=int, default=50,
                    help="Max timed trials per split (0 = all trials; default 50).")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="Output directory (default: <repo-root>/tmp/latency_bench).")
    args = ap.parse_args()

    hw = detect_hardware(args.device)
    device = hw["device"]
    dtype_str = hw["recommended"]["dtype"] if args.dtype == "auto" else args.dtype
    batch = hw["recommended"]["batch"] if args.batch == "auto" else int(args.batch)
    token_budget = (
        hw["recommended"]["token_budget"] if args.token_budget == "auto" else int(args.token_budget)
    )
    stages = {s.strip().lower() for s in args.stages.split(",") if s.strip()}

    wanted = None if args.splits == "all" else {s.strip() for s in args.splits.split(",") if s.strip()}
    selected_splits = [s for s in SPLITS if (wanted is None or s["id"] in wanted)]
    if not selected_splits:
        sys.exit(f"No matching splits for --splits={args.splits}")

    print(f"[HW] {hw['gpu_name']} ({hw['vram_gb']} GB VRAM) | {hw['cpu_name']} | {hw['ram_gb']} GB RAM")
    print(f"[CFG] device={device} dtype={dtype_str} batch={batch} token_budget={token_budget} stages={sorted(stages)}")

    # Pre-resolve inputs
    resolved = []
    for spec in selected_splits:
        nb_path = resolve_nbest(args.repo_root, spec, args.source)
        meta = load_trials_meta(nb_path, spec["key_prefix"]) if nb_path else {}
        resolved.append((spec, nb_path, meta))

    # Stage 1 (run before loading LLM so VRAM stays decoupled, obeying AGENTS.md)
    s1_results = {}
    if "stage1" in stages:
        print("\n=== Stage 1: Neural Front-End (batch_size=1) ===")
        for spec, _, meta in resolved:
            r1 = benchmark_stage1(
                spec=spec,
                frame_lengths=meta.get("frame_lengths", []),
                device=device,
                dtype_str=dtype_str,
                warmup=args.warmup,
                max_trials=args.max_trials,
            )
            s1_results[spec["id"]] = r1
            print(f"  {spec['id']:14s} | med={r1['median_ms']:6.2f} ms | p95={r1['p95_ms']:6.2f} ms | T={r1['median_T']}")

    # Stage 2a (archived single-sentence KenLM CPU latency)
    s2a_results = {}
    if "stage2a" in stages:
        print("\n=== Stage 2a: KenLM 5-gram (single-sentence CPU) ===")
        for spec, _, meta in resolved:
            ms_list = meta.get("archive_stage2a_ms_list", [])
            if ms_list:
                r2a = _stats(ms_list)
                r2a["summary_ms"] = r2a["mean_ms"]
            else:
                r2a = {"n": 0, "median_ms": None, "mean_ms": None, "sd_ms": None, "p95_ms": None,
                       "summary_ms": meta.get("archive_stage2a_summary_ms")}
            r2a["source"] = meta.get("archive_stage2a_source")
            s2a_results[spec["id"]] = r2a
            val = r2a["median_ms"] if r2a["median_ms"] is not None else r2a["summary_ms"]
            print(f"  {spec['id']:14s} | {str(val):>7s} ms | src={r2a['source']}")

    # Stage 2b (live LLM rescoring on local GPU)
    s2b_results = {}
    llm_load_sec = None
    if "stage2b" in stages:
        print(f"\n=== Stage 2b: Live LLM Rescoring ({args.model}) ===")
        model, tok, llm_load_sec = load_rescoring_llm(args.model, device, dtype_str)
        prefix = _detect_safe_prefix(args.model, tok, args.prefix)
        print(f"  Loaded in {llm_load_sec:.2f} s | prefix={repr(prefix)}")
        for spec, nb_path, _ in resolved:
            if nb_path is None:
                print(f"  {spec['id']:14s} | SKIPPED (nbest.tsv not found)")
                s2b_results[spec["id"]] = {"n": 0, "error": "nbest.tsv not found"}
                continue
            groups = load_nbest_filtered(nb_path, spec["key_prefix"])
            r2b = benchmark_stage2b_split(
                model=model,
                tok=tok,
                prefix=prefix,
                groups=groups,
                acs=spec["acs"],
                augment_topk=args.augment,
                max_cands=args.max_cands,
                device=device,
                batch=batch,
                token_budget=token_budget,
                warmup=args.warmup,
                max_trials=args.max_trials,
            )
            s2b_results[spec["id"]] = r2b
            print(
                f"  {spec['id']:14s} | med={r2b['median_ms']:6.1f} ms | p95={r2b['p95_ms']:6.1f} ms | "
                f"cands={r2b['avg_cands']:5.1f} | VRAM={r2b['peak_vram_gb']:.2f} GB"
            )
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    # Assemble combined report
    split_rows = []
    for spec, nb_path, _ in resolved:
        sid = spec["id"]
        r1 = s1_results.get(sid)
        r2a = s2a_results.get(sid)
        r2b = s2b_results.get(sid)
        t1 = r1.get("median_ms") if r1 else None
        t2a = (r2a.get("median_ms") if (r2a and r2a.get("median_ms") is not None)
               else (r2a.get("summary_ms") if r2a else None))
        t2b = r2b.get("median_ms") if r2b else None
        e2e = round(t1 + t2a + t2b, 2) if all(v is not None for v in (t1, t2a, t2b)) else None
        est_sec = r1.get("est_trial_sec") if r1 else None
        est_rtf = round((e2e / 1000.0) / est_sec, 4) if (e2e is not None and est_sec) else None
        split_rows.append({
            "id": sid,
            "study": spec["study"],
            "participant": spec["participant"],
            "modality": spec["modality"],
            "nbest_path": str(nb_path) if nb_path else None,
            "stage1": r1,
            "stage2a": r2a,
            "stage2b": r2b,
            "e2e_median_ms": e2e,
            "est_rtf": est_rtf,
        })

    report = {
        "hardware": hw,
        "config": {
            "source": args.source,
            "stages": sorted(stages),
            "model": args.model,
            "dtype": dtype_str,
            "batch": batch,
            "token_budget": token_budget,
            "augment": args.augment,
            "max_cands": args.max_cands,
            "warmup": args.warmup,
            "max_trials": args.max_trials,
            "llm_load_sec": llm_load_sec,
        },
        "splits": split_rows,
    }

    out_dir = args.out_dir or (args.repo_root / "tmp" / "latency_bench")
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = _slugify(hw["gpu_name"])
    json_path = out_dir / f"latency_{slug}.json"
    md_path = out_dir / f"latency_{slug}.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_text = format_markdown(report)
    md_path.write_text(md_text, encoding="utf-8")
    print(f"\nSaved:\n  {json_path}\n  {md_path}\n")
    print(md_text)


if __name__ == "__main__":
    main()
