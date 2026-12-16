# -*- coding: utf-8 -*-
"""One-command helper for independent reproduction collaborators.

Subcommands:
  init   Auto-detect hardware/software/git commit and create
         verifications/<yyyymmdd>_<handle>/verification_report.yaml
         + subfolders for the assigned studies.
  check  Validate branch, baseline integrity, file types/sizes (<= 5 MB),
         YAML completeness, and optionally --autofill metrics from
         summary.json / opt_summary.json inside each study subfolder.
"""
import argparse
import datetime
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
VERIF_ROOT = REPO_ROOT / "verifications"

FORBIDDEN_EXTS = {
    ".pt", ".pth", ".ckpt", ".h5", ".hdf5", ".bin", ".npy", ".npz",
    ".mat", ".tfrecord", ".fst", ".arpa", ".wav", ".mp3", ".zip", ".tar", ".gz",
}
MAX_FILE_BYTES = 5 * 1024 * 1024  # 5 MB

STUDY_META = {
    "20210512_willett":   {"trials": 63,   "days": 5,  "kind": "text", "metric": "CER"},
    "20230831_willett":   {"trials": 880,  "days": 24, "kind": "text", "metric": "PER"},
    "20231201_fan":       {"trials": 60,   "days": 10, "kind": "text", "metric": "CER"},
    "20240815_card":      {"trials": 1426, "days": 41, "kind": "text", "metric": "PER"},
    "20250612_wairagkar": {"trials": None, "days": 2,  "kind": "vocoder", "metric": "mel_pearson_r"},
    "20250821_kunz":      {"trials": 290,  "days": 4,  "kind": "text", "metric": "PER"},
    "20260316_jude":      {"trials": 275,  "days": 16, "kind": "text", "metric": "CER"},
    "20260428_jude":      {"trials": 417,  "days": 12, "kind": "text", "metric": "PER"},
}


def run_cmd(cmd):
    try:
        out = subprocess.check_output(cmd, cwd=str(REPO_ROOT), stderr=subprocess.DEVNULL)
        return out.decode("utf-8", errors="replace").strip()
    except Exception:
        return ""


def detect_machine_and_software():
    info = {
        "repo_commit": run_cmd(["git", "rev-parse", "--short", "HEAD"]) or "unknown",
        "git_branch": run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"]) or "unknown",
    }

    # OS & execution mode
    sys_name = platform.system()
    os_str = platform.platform()
    if sys_name == "Windows":
        wsl_check = run_cmd(["wsl", "lsb_release", "-ds"])
        mode = "windows_plus_wsl2" if wsl_check else "windows_only"
        if wsl_check:
            os_str = f"{os_str} + WSL2 {wsl_check}"
    else:
        mode = "native_linux"

    # CPU & RAM
    cpu_model = platform.processor() or "unknown"
    ram_gb = None
    if sys_name == "Windows":
        c = run_cmd(["powershell", "-NoProfile", "-Command",
                     "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)"])
        if c:
            cpu_model = c
        r = run_cmd(["powershell", "-NoProfile", "-Command",
                     "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)"])
        try:
            ram_gb = float(r)
        except Exception:
            pass
    else:
        for line in run_cmd(["lscpu"]).splitlines():
            if "Model name:" in line:
                cpu_model = line.split(":", 1)[1].strip()
                break
        try:
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        ram_gb = round(int(line.split()[1]) / (1024 * 1024), 1)
                        break
        except Exception:
            pass

    # GPU via nvidia-smi + torch
    gpu_model, gpu_driver, gpu_vram_gb = "none", "none", 0.0
    smi = run_cmd(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    if smi:
        parts = [p.strip() for p in smi.splitlines()[0].split(",")]
        if len(parts) >= 3:
            gpu_model, gpu_driver = parts[0], parts[1]
            try:
                gpu_vram_gb = round(float(parts[2].split()[0]) / 1024.0, 2)
            except Exception:
                pass

    def pkg_ver(name):
        try:
            return str(importlib.metadata.version(name))
        except Exception:
            return None

    sw = {
        "conda_env": os.environ.get("CONDA_DEFAULT_ENV", "unknown"),
        "python": str(platform.python_version()),
        "pytorch": pkg_ver("torch"),
        "cuda_runtime": None,
        "tensorflow": pkg_ver("tensorflow"),
        "transformers": pkg_ver("transformers"),
        "kenlm_source": "TODO (built_from_source_wsl | built_from_source_linux | not_used)",
        "g5_lm_source": "TODO (hf_G5_trie_bin | rebuilt_from_G_fst | not_used)",
    }
    if sw["pytorch"] and "+cu" in sw["pytorch"]:
        cu = sw["pytorch"].split("+cu", 1)[1]
        sw["cuda_runtime"] = f"{cu[:-1]}.{cu[-1]}" if len(cu) >= 2 and cu.isdigit() else cu
    if sw["cuda_runtime"] is None or gpu_model == "none":
        try:
            import torch
            sw["pytorch"] = str(torch.__version__)
            sw["cuda_runtime"] = str(torch.version.cuda) if torch.version.cuda else None
            if torch.cuda.is_available() and gpu_model == "none":
                p = torch.cuda.get_device_properties(0)
                gpu_model = str(p.name)
                gpu_vram_gb = round(p.total_memory / (1024**3), 2)
        except Exception:
            pass

    machine = {
        "os": os_str,
        "execution_mode": mode,
        "cpu_model": cpu_model,
        "cpu_cores_logical": os.cpu_count(),
        "ram_gb": ram_gb,
        "gpu_model": gpu_model,
        "gpu_vram_gb": gpu_vram_gb,
        "gpu_driver": gpu_driver,
        "storage_type": "TODO (NVMe SSD | SATA SSD | HDD)",
    }
    return info, machine, sw


def make_study_entry(sid):
    meta = STUDY_META[sid]
    return {
        "study_id": sid,
        "status": "TODO (completed | partial | blocked)",
        "reproduction_tier": "TODO (full_from_scratch | reader_length_train | pretrained_eval_only | stage2_lm_only)",
        "architecture_or_arm": "TODO (e.g. unidirectional_p4_gru / bigru_48k / t12_mixed)",
        "seed": None,
        "train_steps_or_epochs": None,
        "n_eval_trials": meta["trials"],
        "n_eval_days": meta["days"],
        "decoding_stack": {
            "stage2a_lm": "none" if meta["kind"] == "vocoder" else "kenlm_5gram_G5.trie.bin",
            "stage2b_llm": "none" if meta["kind"] == "vocoder" else "facebook/opt-6.7b",
            "stage2b_dtype": None if meta["kind"] == "vocoder" else "float16",
            "stage2b_weights_mode": "none" if meta["kind"] == "vocoder" else "fixed_default",
        },
        "metrics": {
            "stage1_greedy_metric_name": meta["metric"],
            "stage1_greedy_pooled": None,
            "stage1_greedy_equal_day_mean": None,
            "stage1_greedy_equal_day_sd": None,
            "stage2a_kenlm_pooled_wer": None,
            "stage2a_kenlm_equal_day_mean": None,
            "stage2a_kenlm_equal_day_sd": None,
            "stage2b_llm_fixed_pooled_wer": None,
            "stage2b_llm_fixed_equal_day_mean": None,
            "stage2b_llm_fixed_equal_day_sd": None,
            "per_subgroup": {},
        },
        "resources": {
            "stage1_train_wall_min": None,
            "stage1_infer_wall_min": None,
            "stage1_peak_vram_gb": None,
            "stage1_peak_ram_gb": None,
            "stage2a_kenlm_wall_min": None,
            "stage2a_peak_ram_gb": None,
            "stage2b_llm_wall_min": None,
            "stage2b_peak_vram_gb": None,
        },
        "committed_artifacts": [],
        "deviations_and_issues": [],
    }


def cmd_init(args):
    handle = args.handle.strip().lower()
    date_tag = args.date or datetime.date.today().strftime("%Y%m%d")
    studies = [s.strip() for s in args.studies.split(",") if s.strip()]
    bad = [s for s in studies if s not in STUDY_META]
    if bad:
        print(f"[ERROR] Unknown study_id(s): {bad}\nValid IDs: {list(STUDY_META.keys())}")
        sys.exit(1)

    out_dir = VERIF_ROOT / f"{date_tag}_{handle}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for sid in studies:
        (out_dir / sid).mkdir(exist_ok=True)

    info, machine, sw = detect_machine_and_software()
    report = {
        "schema_version": "1.0",
        "verifier": {
            "handle": handle,
            "name": args.name or "TODO",
            "date_completed": datetime.date.today().isoformat(),
            "repo_commit": info["repo_commit"],
            "git_branch": info["git_branch"],
        },
        "machine": machine,
        "software": sw,
        "studies": [make_study_entry(sid) for sid in studies],
        "readme_feedback": {
            "followed_doc": "README_cn.md",
            "clarity_rating_1_to_5": None,
            "issues_found": [],
            "suggestions": [],
        },
    }
    yml_path = out_dir / "verification_report.yaml"
    if yml_path.exists() and not args.force:
        print(f"[ERROR] {yml_path} already exists. Pass --force to overwrite.")
        sys.exit(1)
    with open(yml_path, "w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(report, f, allow_unicode=True, sort_keys=False)

    print(f"[OK] Created: {out_dir}")
    print(f"[OK] Auto-filled machine/software -> {yml_path}")
    print(f"     GPU={machine['gpu_model']} ({machine['gpu_vram_gb']} GB) | RAM={machine['ram_gb']} GB | commit={info['repo_commit']}")
    print("\nNext steps:")
    print("  1. Auto-pack each study's small text results (skips weights/binaries/>5MB nbest.tsv):")
    for sid in studies:
        print(f"       python verifications/collect_and_check.py pack --dir {out_dir.relative_to(REPO_ROOT).as_posix()} --study {sid} --from <your_result_folder>")
    print(f"  2. Open {yml_path.relative_to(REPO_ROOT).as_posix()} and fill remaining TODOs (reproduction_tier / train time / peak VRAM).")
    print(f"  3. Re-run check, then git add / commit / push:")
    print(f"       python verifications/collect_and_check.py check --dir {out_dir.relative_to(REPO_ROOT).as_posix()}")


def try_autofill_study(study_entry, study_dir: Path):
    if not study_dir.exists():
        return []
    changes = []
    # List committed artifacts (relative to verification dir)
    files = sorted(
        p.relative_to(study_dir.parent).as_posix()
        for p in study_dir.rglob("*")
        if p.is_file() and p.suffix.lower() not in FORBIDDEN_EXTS and p.stat().st_size <= MAX_FILE_BYTES
    )
    if files:
        study_entry["committed_artifacts"] = files
        changes.append(f"artifacts={len(files)}")

    m = study_entry["metrics"]
    # Auto-read KenLM summary.json
    s_path = study_dir / "summary.json"
    if s_path.exists():
        try:
            s = json.loads(s_path.read_text(encoding="utf-8"))
            if "pooled_wer" in s:
                m["stage2a_kenlm_pooled_wer"] = round(float(s["pooled_wer"]), 4)
            dm = s.get("equal_day_wer_mean", s.get("day_mean_wer"))
            ds = s.get("equal_day_wer_sd", s.get("day_sd_wer"))
            if dm is not None:
                m["stage2a_kenlm_equal_day_mean"] = round(float(dm), 4)
            if ds is not None:
                m["stage2a_kenlm_equal_day_sd"] = round(float(ds), 4)
            if "wall_sec" in s:
                study_entry["resources"]["stage2a_kenlm_wall_min"] = round(float(s["wall_sec"]) / 60.0, 2)
            if "peak_rss_gb" in s:
                study_entry["resources"]["stage2a_peak_ram_gb"] = round(float(s["peak_rss_gb"]), 2)
            if "n_trials" in s:
                study_entry["n_eval_trials"] = int(s["n_trials"])
            if "n_days" in s:
                study_entry["n_eval_days"] = int(s["n_days"])
            if "per_group" in s:
                for g, gv in s["per_group"].items():
                    m.setdefault("per_subgroup", {}).setdefault(g, {})["kenlm_wer"] = round(float(gv.get("pooled_wer", 0)), 4)
            changes.append("summary.json")
        except Exception as e:
            changes.append(f"summary.json_parse_err({e})")

    # Auto-read LLM summary (*_summary.json, preferring opt_summary.json)
    llm_cands = [study_dir / "opt_summary.json"] + sorted(
        p for p in study_dir.glob("*_summary.json") if p.name != "opt_summary.json"
    )
    for lp in llm_cands:
        if not lp.exists():
            continue
        try:
            o = json.loads(lp.read_text(encoding="utf-8"))
            fx = o.get("fixed_acs030_a055") or o.get("opt_fixed_a05") or o.get("fixed_a05") or o.get("fixed")
            if isinstance(fx, dict):
                if "pooled_wer" in fx:
                    m["stage2b_llm_fixed_pooled_wer"] = round(float(fx["pooled_wer"]), 4)
                if "equal_day_wer_mean" in fx:
                    m["stage2b_llm_fixed_equal_day_mean"] = round(float(fx["equal_day_wer_mean"]), 4)
                if "equal_day_wer_sd" in fx:
                    m["stage2b_llm_fixed_equal_day_sd"] = round(float(fx["equal_day_wer_sd"]), 4)
                if "per_group" in fx:
                    for g, gv in fx["per_group"].items():
                        m.setdefault("per_subgroup", {}).setdefault(g, {})["llm_fixed_wer"] = round(float(gv.get("pooled_wer", 0)), 4)
                if "model" in o:
                    study_entry["decoding_stack"]["stage2b_llm"] = str(o["model"])
                if "dtype" in o:
                    study_entry["decoding_stack"]["stage2b_dtype"] = str(o["dtype"])
                if "peak_vram_gb" in o:
                    study_entry["resources"]["stage2b_peak_vram_gb"] = float(o["peak_vram_gb"])
                if "elapsed_sec" in o:
                    study_entry["resources"]["stage2b_llm_wall_min"] = round(float(o["elapsed_sec"]) / 60.0, 2)
                changes.append(lp.name)
                break
        except Exception as e:
            changes.append(f"{lp.name}_parse_err({e})")
    return changes


def find_todos(obj, prefix=""):
    found = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            found.extend(find_todos(v, f"{prefix}.{k}" if prefix else k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found.extend(find_todos(v, f"{prefix}[{i}]"))
    elif isinstance(obj, str) and "TODO" in obj:
        found.append(prefix)
    return found


def cmd_check(args):
    vdir = Path(args.dir)
    if not vdir.is_absolute():
        vdir = (REPO_ROOT / vdir).resolve()
    yml_path = vdir / "verification_report.yaml"
    if not yml_path.exists():
        print(f"[FAIL] Missing {yml_path}")
        sys.exit(1)

    report = yaml.safe_load(yml_path.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        print(f"[FAIL] Empty or invalid YAML: {yml_path}")
        sys.exit(1)
    errors, warns = [], []

    # Optional autofill
    if args.autofill:
        for st in report.get("studies", []):
            ch = try_autofill_study(st, vdir / st["study_id"])
            if ch:
                print(f"[AUTOFILL] {st['study_id']}: {', '.join(ch)}")
        report["verifier"]["git_branch"] = run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"]) or report["verifier"].get("git_branch")
        with open(yml_path, "w", encoding="utf-8", newline="\n") as f:
            yaml.safe_dump(report, f, allow_unicode=True, sort_keys=False)

    # 1. Git branch check
    branch = run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    if branch in ("main", "master"):
        errors.append(f"Current git branch is '{branch}'. Create a personal branch first: git checkout -b verify/{report['verifier'].get('handle', 'name')}")

    # 2. Baseline integrity check
    touched = run_cmd(["git", "diff", "--name-only", "studies/"])
    if touched:
        errors.append(f"Modified tracked files under studies/ (DO NOT touch baselines): {touched.splitlines()[:5]}")

    # 3. File extension & size check
    for p in vdir.rglob("*"):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        sz = p.stat().st_size
        rel = p.relative_to(vdir).as_posix()
        if ext in FORBIDDEN_EXTS:
            errors.append(f"Forbidden binary/archive file: {rel} ({sz/1e6:.2f} MB) -> remove before commit!")
        elif sz > MAX_FILE_BYTES:
            errors.append(f"Oversized file (>5 MB): {rel} ({sz/1e6:.2f} MB) -> remove (e.g. large nbest.tsv) before commit!")

    # 4. Study checks
    for st in report.get("studies", []):
        sid = st.get("study_id")
        sdir = vdir / sid
        if not sdir.exists():
            errors.append(f"Missing study folder: {sid}/")
            continue
        files = [p.name for p in sdir.rglob("*") if p.is_file()]
        if not files:
            warns.append(f"{sid}/ has no result files yet.")
        exp_tr = STUDY_META.get(sid, {}).get("trials")
        got_tr = st.get("n_eval_trials")
        if exp_tr and got_tr and got_tr != exp_tr:
            warns.append(f"{sid}: n_eval_trials={got_tr} differs from standard {exp_tr} (explain in deviations_and_issues if intentional).")

    # 5. Remaining TODOs
    todos = find_todos(report)
    if todos:
        warns.append(f"Unfilled TODO fields in YAML: {', '.join(todos)}")

    print("\n=== VERIFICATION CHECK SUMMARY ===")
    for w in warns:
        print(f"  [WARN] {w}")
    for e in errors:
        print(f"  [FAIL] {e}")

    rel_vdir = vdir.relative_to(REPO_ROOT).as_posix()
    handle = report.get("verifier", {}).get("handle", "handle")
    if errors:
        print(f"\nResult: FAILED ({len(errors)} error(s)). Fix above items and re-run check.")
        sys.exit(1)
    print(f"\nResult: PASSED ({len(warns)} warning(s)). Ready to commit & push:")
    print(f"  git add {rel_vdir}/")
    print(f'  git commit -m "verify({handle}): add independent reproduction results"')
    print(f"  git push -u origin verify/{handle}")


ALLOWED_PACK_EXTS = {".json", ".tsv", ".csv", ".yaml", ".yml", ".txt"}


def cmd_pack(args):
    vdir = Path(args.dir)
    if not vdir.is_absolute():
        vdir = (REPO_ROOT / vdir).resolve()
    sid = args.study.strip()
    if sid not in STUDY_META:
        print(f"[ERROR] Unknown study_id: {sid}. Valid: {list(STUDY_META.keys())}")
        sys.exit(1)
    dst_dir = vdir / sid
    dst_dir.mkdir(parents=True, exist_ok=True)

    copied, skipped_big, skipped_ext = [], [], []
    for raw_src in args.src_dirs:
        src = Path(raw_src)
        if not src.is_absolute():
            src = (REPO_ROOT / src).resolve()
        if not src.exists():
            print(f"[ERROR] Source path does not exist: {src}")
            sys.exit(1)
        cand_files = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.is_file())
        for p in cand_files:
            ext = p.suffix.lower()
            sz = p.stat().st_size
            if ext in FORBIDDEN_EXTS or ext not in ALLOWED_PACK_EXTS:
                skipped_ext.append(p.name)
                continue
            if sz > MAX_FILE_BYTES:
                skipped_big.append(f"{p.name} ({sz/1e6:.1f} MB)")
                continue
            shutil.copy2(p, dst_dir / p.name)
            copied.append(p.name)

    print(f"[PACK] {sid} -> {dst_dir.relative_to(REPO_ROOT).as_posix()}")
    print(f"  Copied ({len(copied)}): {', '.join(copied) if copied else 'NONE'}")
    if skipped_big:
        print(f"  Skipped >5 MB: {', '.join(skipped_big)}")
    if skipped_ext:
        print(f"  Skipped non-text/binary ({len(skipped_ext)}): {', '.join(skipped_ext[:6])}{' ...' if len(skipped_ext) > 6 else ''}")

    # Automatically autofill & check right after packing
    args.autofill = True
    cmd_check(args)


def main():
    ap = argparse.ArgumentParser(description="Collect and verify independent BCI reproduction results.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Auto-detect hardware/software and create report template")
    p_init.add_argument("--handle", required=True, help="Your short English handle (e.g. zhangsan)")
    p_init.add_argument("--name", default="", help="Your display name")
    p_init.add_argument("--studies", required=True, help="Comma-separated study IDs (e.g. 20240815_card,20260316_jude)")
    p_init.add_argument("--date", default="", help="Optional YYYYMMDD override (default today)")
    p_init.add_argument("--force", action="store_true", help="Overwrite existing YAML")

    p_pack = sub.add_parser("pack", help="Auto-copy allowed small text results from run folder(s), autofill YAML, and check")
    p_pack.add_argument("--dir", required=True, help="Path to verifications/<yyyymmdd>_<handle>")
    p_pack.add_argument("--study", required=True, help="Study ID (e.g. 20240815_card)")
    p_pack.add_argument("--from", dest="src_dirs", nargs="+", required=True,
                        help="One or more result folder/file paths (e.g. Stage 1 folder + Stage 2 folder)")

    p_chk = sub.add_parser("check", help="Validate files/sizes/git status and optionally autofill metrics")
    p_chk.add_argument("--dir", required=True, help="Path to verifications/<yyyymmdd>_<handle>")
    p_chk.add_argument("--autofill", action="store_true", help="Auto-fill metrics & artifact list from summary.json / *_summary.json")

    args = ap.parse_args()
    if args.cmd == "init":
        cmd_init(args)
    elif args.cmd == "pack":
        cmd_pack(args)
    else:
        cmd_check(args)


if __name__ == "__main__":
    main()
