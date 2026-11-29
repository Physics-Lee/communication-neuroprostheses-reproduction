# -*- coding: utf-8 -*-
"""Greedy-PER re-evaluation of the archived P4 checkpoint (2026-11-28 reproduction).

Run A of the full-chain Card24 reproduction: verbatim ``eval_val_per.py``
semantics (same greedy CTC decode, same official sum(editdistance)/sum(len)
aggregation, same 41-day val split) with the model pointed at this run's
read-only hardlinked shadow of the archived ``run_p4_20261013`` checkpoint and
the per-trial CSV plus summary written under this run's ``runtime`` directory.
The archived checkout that owns the original checkpoint stays untouched.

Usage: python repro_eval_p4_20261128.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "shared"))
from study_paths import run_output, study_path  # noqa: E402

sys.path.insert(0, study_path("20240815_card", 'code'))

import eval_val_per as base  # noqa: E402

RUN = Path(run_output("20240815_card",
                      default_id="20261128_dryad_dncjsxm85__hdf5__ctc_greedy__repro_p4_eval"))
base.MODEL_PATH = str(RUN / "runtime")
base.OUT_CSV = str(RUN / "runtime" / "val_greedy_per_trial.csv")
base.OUT_SUMMARY = str(RUN / "runtime" / "val_greedy_summary.json")

if __name__ == "__main__":
    base.main()
