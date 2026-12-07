# -*- coding: utf-8 -*-
"""Score greedy phoneme error rate (PER) from dumped validation logits.

Reads a ``t15_logits_fixed.hdf5`` produced by ``infer.py`` (i.e.
``dump_logits_fixed.py`` in plain mode) and recomputes the official greedy
CTC metric WITHOUT any language model:

- greedy fold: argmax per frame -> unique_consecutive -> drop class 0
  (the CTC blank; class order is ``[BLANK, phonemes..., SIL]``), exactly as
  in the ``rnn_trainer.py`` validation loop
- PER aggregation: ``sum(edit distance) / sum(true token count)``, pooled
  over trials, plus a per-session breakdown

Because the day-index-corrected logits are already on disk, this scorer
needs no GPU, no model rebuild, and none of the upstream imports: it is a
pure NumPy pass over the HDF5 file.

Usage
-----
From the repository root::

    python studies/20240815_card/code/score_logits_per.py RUN_DIRECTORY
    python studies/20240815_card/code/score_logits_per.py path/to/t15_logits_fixed.hdf5 [--json OUT]

``RUN_DIRECTORY`` is the run folder that contains ``t15_logits_fixed.hdf5``
(e.g. the output of ``infer.py``, or the extracted released RNN baseline
``data/checkpoints/dryad_dncjsxm85/t15_pretrained_rnn_baseline``).

Self-check
----------
Scoring the dumped logits of a training run matches that run's final
printed ``Best avg val PER`` to well under half a percent relative (the
trainer validates batched trials; the dump runs one trial at a time, so
bf16 matmul rounding differs slightly). Verified on the 2026-12-07 reader
smoke: scorer 1.18651 vs trainer print 1.19037.
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

try:  # editdistance is the upstream scorer; rapidfuzz gives identical
    import editdistance as _ed  # Levenshtein token distances

    def token_distance(a, b):
        return _ed.eval(list(a), list(b))
except ImportError:  # pragma: no cover - fallback for environments without
    from rapidfuzz.distance import Levenshtein  # a buildable editdistance wheel

    def token_distance(a, b):
        return Levenshtein.distance(list(a), list(b))


def greedy_decode(log_probs):
    """Apply the official greedy CTC fold to one trial's log-probs.

    Parameters
    ----------
    log_probs : numpy.ndarray
        ``(T, 41)`` per-frame log-probabilities over the CTC classes
        (``0 = blank``, ``1..39`` phonemes, ``40 = SIL``).

    Returns
    -------
    numpy.ndarray
        The decoded token sequence with consecutive repeats collapsed and
        blank frames removed.
    """
    decoded = np.argmax(log_probs, axis=-1)
    decoded = decoded[np.concatenate(([True], decoded[1:] != decoded[:-1]))]
    return np.array([i for i in decoded if i != 0])


def score_file(hdf5_path, json_out=None):
    """Score every trial in a dumped-logits HDF5 file.

    Parameters
    ----------
    hdf5_path : pathlib.Path
        A ``t15_logits_fixed.hdf5`` with ``<session>/tr<NNNN>`` groups,
        each holding a ``log_probs`` dataset, a ``seq_class_ids`` dataset
        (the reference tokens), and a ``seq_len`` attribute.
    json_out : pathlib.Path, optional
        If given, also write ``{pooled_per, sessions: {...}}`` as JSON.

    Returns
    -------
    float
        The pooled greedy PER over all trials in the file.
    """
    total_edits = 0
    total_tokens = 0
    sessions = {}
    with h5py.File(hdf5_path, "r") as h5:
        for session in sorted(h5.keys()):
            s_edits = s_tokens = s_trials = 0
            for trial in h5[session]:
                g = h5[session][trial]
                reference = np.asarray(g["seq_class_ids"][:], dtype=np.int64)
                decoded = greedy_decode(np.asarray(g["log_probs"][:]))
                s_edits += token_distance(decoded, reference)
                s_tokens += len(reference)
                s_trials += 1
            sessions[session] = {
                "trials": s_trials,
                "per": (s_edits / s_tokens) if s_tokens else float("nan"),
            }
            total_edits += s_edits
            total_tokens += s_tokens

    pooled = total_edits / total_tokens if total_tokens else float("nan")
    print(f"greedy PER (no language model): {pooled:.5f}")
    print(f"  pooled over {len(sessions)} sessions, "
          f"{total_edits} edits / {total_tokens} reference tokens")
    for session, s in sessions.items():
        print(f"  {session:16s} n={s['trials']:3d}  PER {s['per']:7.4f}")
    if json_out:
        json_out.write_text(json.dumps(
            {"pooled_per": pooled, "sessions": sessions}, indent=1),
            encoding="utf-8")
    return pooled


def main():
    """CLI entry: resolve the logits file from a run dir and score it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("target", type=Path,
                        help="run directory containing t15_logits_fixed.hdf5, "
                             "or the HDF5 file itself")
    parser.add_argument("--json", type=Path, default=None,
                        help="optional path for a JSON summary")
    args = parser.parse_args()
    target = args.target
    if target.is_dir():
        target = target / "t15_logits_fixed.hdf5"
    if not target.is_file():
        raise SystemExit(f"logits file not found: {target}")
    score_file(target, args.json)


if __name__ == "__main__":
    main()
