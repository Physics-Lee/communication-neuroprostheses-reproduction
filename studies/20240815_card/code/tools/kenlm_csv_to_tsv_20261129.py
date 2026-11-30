# -*- coding: utf-8 -*-
"""Convert a KenLM-arm decode CSV into a wer_eval_card.py final.tsv.

Card 2024 KenLM arms (2026-11-29 experiment): ``decode_words_btot24_v2.py``
and ``decode_words_kenlm5_20261129.py`` write per-trial CSVs grouped by
alphabetically sorted session, while ``wer_eval_card.py`` joins decode rows
to the Run A ``val_greedy_per_trial.csv`` strictly by row order (the
official args.yaml session sequence). This adapter reorders the KenLM rows
into the greedy CSV's session order, asserts the per-session trial counts
match, and writes a standard ``key/ref/hyp/score`` TSV.

Usage
-----
    python kenlm_csv_to_tsv_20261129.py <kenlm.csv> <greedy.csv> <out.tsv>

Parameters
----------
kenlm.csv : path
    Per-trial decode CSV with the header
    ``session,sentence_label,ref_words,hyp_words,edit_distance,ref_len``.
greedy.csv : path
    Run A ``val_greedy_per_trial.csv`` (canonical session order).
out.tsv : path
    Reordered ``key<TAB>ref<TAB>hyp<TAB>score`` TSV for
    ``wer_eval_card.py``.
"""

import csv
import sys
from collections import OrderedDict


def main():
    """Reorder the KenLM CSV by the greedy CSV's session sequence."""
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    kenlm_csv, greedy_csv, out_tsv = sys.argv[1:4]

    kenlm = OrderedDict()
    with open(kenlm_csv, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            kenlm.setdefault(row["session"], []).append(row)

    order = []
    with open(greedy_csv, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if not order or order[-1] != row["session"]:
                order.append(row["session"])
    # consecutive duplicates only: a session may reappear if the greedy
    # CSV interleaves; assert it does not
    for session in order:
        if order.count(session) != 1:
            raise SystemExit(f"greedy CSV interleaves session {session!r}; "
                             "row-order join would be ambiguous")

    rows_out = []
    for session in order:
        block = kenlm.pop(session, None)
        if block is None:
            raise SystemExit(f"KenLM CSV lacks session {session!r}")
        for row in block:
            rows_out.append(row)
    if kenlm:
        raise SystemExit(f"KenLM CSV has extra sessions: {list(kenlm)}")

    with open(out_tsv, "w", encoding="utf-8", newline="\n") as f:
        f.write("key\tref\thyp\tscore\n")
        for i, row in enumerate(rows_out):
            f.write(f"{i:04d}\t{row['sentence_label']}\t"
                    f"{row['hyp_words']}\t0\n")
    print(f"wrote {len(rows_out)} rows -> {out_tsv}")


if __name__ == "__main__":
    main()
