# -*- coding: utf-8 -*-
"""Unified phoneme-level CTC beam search wrapper around native C++ ctc_phoneme_kenlm.

Reads any speech-study HDF5 (session/trial/log_probs (T, 41) + sentence_label),
packs trials into a compact binary stream, invokes the native C++ KenLM decoder
(/home/yixuanli/bin/ctc_phoneme_kenlm) under `/usr/bin/time -v` to measure true
peak host RSS, and emits:
  - final.tsv   (key TAB ref TAB hyp TAB score — compatible with opt_rescore.py --ref-tsv)
  - nbest.tsv   (key TAB rank TAB ac_logp TAB raw_lm_logp TAB hyp — compatible with opt_rescore.py)
  - trials.csv  (per-trial metrics: key, session, day, ref, hyp, edits, n_ref, wer, exact, n_cands, ms)
  - summary.json (pooled WER, equal-day mean +/- SD, oracle WER, latency, peak RSS)
"""

import argparse
import csv
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import editdistance
import h5py
import numpy as np


def norm_words(s):
    """Case-fold, strip punctuation while retaining apostrophes, split on whitespace."""
    s = re.sub(r"[^A-Za-z' ]", " ", s).upper()
    return [w for w in s.split() if w != "'"]


def extract_day(session_name):
    """Extract YYYY.MM.DD or YYYY-MM-DD date tag from session name."""
    m = re.search(r"(\d{4}[.\-]\d{2}[.\-]\d{2})", session_name)
    return m.group(1).replace("-", ".") if m else session_name


def pack_hdf5(h5_path, bin_path, limit=0, sessions_filter=None):
    """Pack HDF5 session/trial log_probs into binary format for ctc_phoneme_kenlm."""
    meta = []
    arrays = []
    with h5py.File(h5_path, "r") as f:
        for sess_name in f.keys():
            if sessions_filter and sess_name not in sessions_filter:
                continue
            sess = f[sess_name]
            for tr_name in sess.keys():
                tr = sess[tr_name]
                lp = np.asarray(tr["log_probs"][...], dtype=np.float32)
                if lp.ndim != 2 or lp.shape[1] != 41:
                    raise ValueError(f"Expected (T, 41) in {sess_name}/{tr_name}, got {lp.shape}")
                ref = tr.attrs["sentence_label"]
                if isinstance(ref, bytes):
                    ref = ref.decode("utf-8", errors="replace")
                key = f"{len(meta):04d}"
                meta.append({
                    "key": key,
                    "session": sess_name,
                    "day": extract_day(sess_name),
                    "trial": tr_name,
                    "ref": ref,
                    "T": int(lp.shape[0]),
                })
                arrays.append(lp)
                if limit and len(meta) >= limit:
                    break
            if limit and len(meta) >= limit:
                break

    with open(bin_path, "wb") as out:
        out.write(struct.pack("<II", 0x4B4C4D31, len(meta)))
        for m, lp in zip(meta, arrays):
            kb = m["key"].encode("utf-8")
            out.write(struct.pack("<I", len(kb)))
            out.write(kb)
            out.write(struct.pack("<II", lp.shape[0], lp.shape[1]))
            out.write(np.ascontiguousarray(lp, dtype=np.float32).tobytes())
    return meta


def parse_rss_kb(stderr_text):
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", stderr_text)
    return int(m.group(1)) if m else None


def evaluate_outputs(meta, raw_final_path, nbest_path, out_dir):
    """Score 1-best & n-best oracle, write standardized final.tsv, trials.csv, summary.json."""
    by_key = {}
    with open(raw_final_path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 7:
                continue
            by_key[parts[0]] = {
                "hyp": parts[1],
                "ac_logp": float(parts[2]),
                "raw_lm": float(parts[3]),
                "score": float(parts[4]),
                "n_cands": int(parts[5]),
                "ms": float(parts[6]),
            }

    nbest_by_key = defaultdict(list)
    if nbest_path and os.path.exists(nbest_path):
        with open(nbest_path, encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 5:
                    nbest_by_key[parts[0]].append(parts[4])

    total_edits = 0
    total_ref = 0
    total_oracle_edits = 0
    exact_cnt = 0
    empty_cnt = 0
    total_cands = 0
    total_ms = 0.0
    total_frames = 0
    day_stats = defaultdict(lambda: [0, 0])  # [edits, n_ref]

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final_tsv = out_dir / "final.tsv"
    trials_csv = out_dir / "trials.csv"

    with open(final_tsv, "w", encoding="utf-8", newline="\n") as ff, \
         open(trials_csv, "w", encoding="utf-8", newline="") as fc:
        cw = csv.writer(fc)
        cw.writerow(["key", "session", "day", "trial", "ref", "hyp",
                     "edits", "n_ref", "wer", "exact", "n_cands", "ms", "T"])
        for m in meta:
            k = m["key"]
            r = by_key.get(k, {"hyp": "", "ac_logp": 0.0, "raw_lm": 0.0,
                               "score": 0.0, "n_cands": 0, "ms": 0.0})
            ref_w = norm_words(m["ref"])
            hyp_w = norm_words(r["hyp"])
            ed = editdistance.eval(ref_w, hyp_w)
            nr = len(ref_w)
            total_edits += ed
            total_ref += nr
            if ed == 0:
                exact_cnt += 1
            if not hyp_w:
                empty_cnt += 1
            total_cands += r["n_cands"]
            total_ms += r["ms"]
            total_frames += m["T"]
            day_stats[m["day"]][0] += ed
            day_stats[m["day"]][1] += nr

            # Oracle across n-best
            best_ed = ed
            for chyp in nbest_by_key.get(k, []):
                ced = editdistance.eval(ref_w, norm_words(chyp))
                if ced < best_ed:
                    best_ed = ced
            total_oracle_edits += best_ed

            ff.write(f"{k}\t{' '.join(ref_w)}\t{' '.join(hyp_w)}\t{r['score']:.4f}\n")
            cw.writerow([k, m["session"], m["day"], m["trial"],
                         " ".join(ref_w), " ".join(hyp_w),
                         ed, nr, f"{100.0 * ed / max(1, nr):.2f}",
                         int(ed == 0), r["n_cands"], f"{r['ms']:.2f}", m["T"]])

    daily_wers = [100.0 * e / max(1, n) for _, (e, n) in sorted(day_stats.items())]
    day_mean = float(np.mean(daily_wers)) if daily_wers else 0.0
    day_sd = float(np.std(daily_wers, ddof=1)) if len(daily_wers) > 1 else 0.0
    pooled_wer = 100.0 * total_edits / max(1, total_ref)
    oracle_wer = 100.0 * total_oracle_edits / max(1, total_ref)
    exact_pct = 100.0 * exact_cnt / max(1, len(meta))

    return {
        "n_trials": len(meta),
        "n_days": len(daily_wers),
        "total_words": total_ref,
        "total_edits": total_edits,
        "pooled_wer": round(pooled_wer, 4),
        "day_mean_wer": round(day_mean, 4),
        "day_sd_wer": round(day_sd, 4),
        "oracle_wer": round(oracle_wer, 4),
        "exact_match_pct": round(exact_pct, 2),
        "exact_match_count": exact_cnt,
        "empty_count": empty_cnt,
        "avg_cands": round(total_cands / max(1, len(meta)), 2),
        "avg_cpu_ms_per_trial": round(total_ms / max(1, len(meta)), 2),
        "avg_cpu_ms_per_frame": round(total_ms / max(1, total_frames), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="/home/yixuanli/bin/ctc_phoneme_kenlm")
    ap.add_argument("--lm", required=True)
    ap.add_argument("--lexicon", required=True)
    ap.add_argument("--logits", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ac-scale", type=float, default=0.325)
    ap.add_argument("--blank-penalty", type=float, default=90.0)
    ap.add_argument("--word-bonus", type=float, default=0.0)
    ap.add_argument("--sil-bonus", type=float, default=0.0)
    ap.add_argument("--smear", type=float, default=1.0)
    ap.add_argument("--boundary", default="strict", choices=["strict", "blank", "free"])
    ap.add_argument("--free-close-penalty", type=float, default=100.0)
    ap.add_argument("--beam", type=int, default=500)
    ap.add_argument("--beam-margin", type=float, default=17.0)
    ap.add_argument("--topk", type=int, default=12)
    ap.add_argument("--phone-margin", type=float, default=15.0)
    ap.add_argument("--max-per-ctx", type=int, default=8)
    ap.add_argument("--nbest", type=int, default=100)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sessions", default="", help="Optional comma-separated session names")
    ap.add_argument("--lazy", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sess_filter = set(args.sessions.split(",")) if args.sessions else None

    with tempfile.TemporaryDirectory(prefix="phoneme_kenlm_") as tmpd:
        bin_path = os.path.join(tmpd, "trials.bin")
        raw_final = os.path.join(tmpd, "raw_final.tsv")
        nbest_path = str(out_dir / "nbest.tsv")

        t0 = time.time()
        meta = pack_hdf5(args.logits, bin_path, limit=args.limit, sessions_filter=sess_filter)
        t_pack = time.time() - t0
        print(f"[pack] {len(meta)} trials packed in {t_pack:.2f}s", flush=True)

        cmd = [
            "/usr/bin/time", "-v",
            args.binary,
            "--lm", args.lm,
            "--lexicon", args.lexicon,
            "--trials-bin", bin_path,
            "--out-final", raw_final,
            "--out-nbest", nbest_path,
            "--ac-scale", str(args.ac_scale),
            "--blank-penalty", str(args.blank_penalty),
            "--word-bonus", str(args.word_bonus),
            "--sil-bonus", str(args.sil_bonus),
            "--smear", str(args.smear),
            "--boundary", args.boundary,
            "--free-close-penalty", str(args.free_close_penalty),
            "--beam", str(args.beam),
            "--beam-margin", str(args.beam_margin),
            "--topk", str(args.topk),
            "--phone-margin", str(args.phone_margin),
            "--max-per-ctx", str(args.max_per_ctx),
            "--nbest", str(args.nbest),
            "--threads", str(args.threads),
        ]
        if args.lazy:
            cmd.append("--lazy")

        t_run0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        wall_s = time.time() - t_run0
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
            raise SystemExit(proc.returncode)

        for line in proc.stderr.splitlines():
            if "[ctc_phoneme_kenlm]" in line or "Maximum resident" in line:
                print(" ", line.strip(), flush=True)

        rss_kb = parse_rss_kb(proc.stderr)
        summary = evaluate_outputs(meta, raw_final, nbest_path, out_dir)
        summary.update({
            "wall_sec": round(wall_s, 2),
            "peak_rss_kb": rss_kb,
            "peak_rss_gb": round(rss_kb / (1024.0 * 1024.0), 3) if rss_kb else None,
            "params": {
                "lm": args.lm,
                "logits": args.logits,
                "ac_scale": args.ac_scale,
                "blank_penalty": args.blank_penalty,
                "word_bonus": args.word_bonus,
                "sil_bonus": args.sil_bonus,
                "smear": args.smear,
                "boundary": args.boundary,
                "free_close_penalty": args.free_close_penalty,
                "beam": args.beam,
                "beam_margin": args.beam_margin,
                "topk": args.topk,
                "phone_margin": args.phone_margin,
                "max_per_ctx": args.max_per_ctx,
                "nbest": args.nbest,
                "threads": args.threads,
            },
        })
        with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print(
            f"[RESULT] WER={summary['pooled_wer']:.2f}% "
            f"(day={summary['day_mean_wer']:.2f}+/-{summary['day_sd_wer']:.2f}%) | "
            f"Oracle={summary['oracle_wer']:.2f}% | Exact={summary['exact_match_pct']:.1f}% | "
            f"Cands={summary['avg_cands']:.1f} | Empty={summary['empty_count']} | "
            f"Wall={summary['wall_sec']:.1f}s | CPU={summary['avg_cpu_ms_per_trial']:.1f}ms/tr | "
            f"RSS={summary['peak_rss_gb']} GB",
            flush=True,
        )


if __name__ == "__main__":
    main()
