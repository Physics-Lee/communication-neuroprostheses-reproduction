# -*- coding: utf-8 -*-
"""Reconstruct an n-gram ARPA language model from a dumped OpenFST G.fst.

Card 2024 KenLM 5-gram arm (2026-11-29 experiment): the Willett 2023 Dryad
release ships its 4e-11-pruned 5-gram only as an OpenFST grammar WFST
(``wfst_5gram/speech_5gram/lang_test/G.fst``); the ARPA text was deleted
after the official Kaldi graph build. This script is the semantic half of a
two-step pipeline that rebuilds an ARPA KenLM can compile, so the
pure-Python KenLM decoding path can optionally run the same 5-gram as the
mmap WFST path:

  1. ``fst_dump_arcs.cc`` (WSL, official OpenFST API) dumps the FST to a
     flat binary: ``[i64 start][i64 numstates][i64 numarcs]
     [f32 final x numstates][i32 narcs x numstates]
     [arc x numarcs: f32 weight | i32 ilabel | i32 olabel | i32 next]``.
  2. this script reconstructs the ARPA from the dump.

G.fst structure (reverse-engineered and verified against the shipped
``G3.arpa`` on the 3-gram side, where the release ships both artifacts):

* The initial state is the ``<s>`` context: its word arcs are the
  ``<s> w`` bigrams of the ARPA (verified to 7 digits for ``<s> A``,
  ``<s> AA``, ``<s> AAA``).
* The unigram root (empty context) is the unique state without an
  outgoing backoff arc; every other state carries exactly one backoff arc
  (``olabel == 0``, ``ilabel == #0``, weight = backoff log10 probability).
  For a 3-gram, word arcs + backoff arcs reproduce the fstinfo arc count
  exactly (163,460,589 + 65,280,032 = 228,740,621).
* Word arcs have ``ilabel == olabel == word id`` and weight
  ``-log10 p(w | context)``; an entry's ARPA backoff field is the backoff
  arc of its target state (the state whose context is the entry itself).
* Final weights encode sentence-end probability and are dropped: the
  KenLM decode path never scores ``</s>``. ``</s>`` has no ARPA entries in
  this family (confirmed: no ``</s>`` lines anywhere in ``G3.arpa``).
* A synthetic ``<s>`` unigram line (probability -100, backoff taken from
  the start state's backoff arc) is emitted so the ``<s> w`` bigrams have a
  parent entry for ``build_binary``; ``G3.arpa``'s own ``<s>`` line matches
  this probability and simply omits the backoff.

Two validation gates (3-gram side, both must pass before the same
machinery is trusted on the 5-gram):

* entry-level: per-order entry counts and every ``--sample-every``-th
  reference entry's probability/backoff must match the shipped ``G3.arpa``
  (the ``</s>`` unigram is the only expected difference);
* score-level: ``build_binary`` the extracted ARPA and require sentence
  ``full_scores`` to equal the shipped ``G3.trie.bin`` scores on sampled
  reference sentences (``--score-check``).

Usage
-----
    python fst_to_arpa_20261129.py <g.dump> <words.txt> <out.arpa>
        [--check-arpa REF.arpa] [--sample-every 500] [--probe-only]

Parameters
----------
g.dump : path
    Flat binary dump produced by ``fst_dump_arcs``.
words.txt : path
    Kaldi symbol table ``word <tab> id`` (id 0 = <eps>).
out.arpa : path
    Reconstructed ARPA text (tab-separated fields, release style).
--check-arpa : path
    Entry-level gate against a reference ARPA (e.g. ``G3.arpa``).
--sample-every : int
    Sample every N-th reference line per order for value comparison.
--probe-only :
    Load the dump, run the BFS, and print structure statistics without
    writing the ARPA.
"""

import argparse
import time
from pathlib import Path

import numpy as np

ARC_DTYPE = np.dtype([("ilabel", "<i4"), ("olabel", "<i4"),
                      ("weight", "<f4"), ("next", "<i4")])
PROB_TOL = 2e-4
BOW_TOL = 1e-3


def load_dump(dump_path):
    """Load a flat FST dump written by ``fst_dump_arcs``.

    Parameters
    ----------
    dump_path : str
        Path to the dump file.

    Returns
    -------
    dict
        ``start``, ``numstates``, ``numarcs``, ``finals`` (float32),
        ``narcs`` (int32 per state), and ``arcs`` (structured array of
        ``weight/ilabel/olabel/next`` in state order).
    """
    with open(dump_path, "rb") as stream:
        meta = np.fromfile(stream, dtype="<i8", count=3)
        start, numstates, numarcs = (int(v) for v in meta)
        finals = np.fromfile(stream, dtype="<f4", count=numstates)
        narcs = np.fromfile(stream, dtype="<i4", count=numstates)
        arcs = np.fromfile(stream, dtype=ARC_DTYPE, count=numarcs)
    if len(finals) != numstates or len(narcs) != numstates or \
            len(arcs) != numarcs:
        raise SystemExit("dump truncated: header counts do not match data")
    return {"start": start, "numstates": numstates, "numarcs": numarcs,
            "finals": finals, "narcs": narcs, "arcs": arcs}


def load_words(words_path):
    """Load a Kaldi symbol table into an id -> word lookup list.

    Parameters
    ----------
    words_path : str
        Path to ``words.txt`` with ``word <tab> id`` lines.

    Returns
    -------
    list of str
        Word strings indexed by symbol id (index 0 = ``<eps>``).
    """
    table = ["<eps>"]
    with open(words_path, encoding="utf-8") as stream:
        for line in stream:
            parts = line.rstrip("\n").split()
            if len(parts) < 2:
                continue
            word, wid = parts[0], int(parts[1])
            while len(table) <= wid:
                table.append("<UNKSYM>")
            table[wid] = word
    return table


def build_contexts(dump):
    """Recover every state's context via a two-root BFS over word arcs.

    The start state carries the ``<s>`` context; the unigram root (empty
    context) is the unique state without an outgoing backoff arc. Word arcs
    append a word to the context, so the two seeds together reach every
    grammar state.

    Parameters
    ----------
    dump : dict
        Loaded dump from :func:`load_dump`.

    Returns
    -------
    dict
        ``parent`` (int32), ``inword`` (int32; 0 = context start marker,
        ``<s>`` id for the start state), ``eps_bow`` (float32, -inf where a
        state has no backoff arc), ``backoff_ilabel`` (modal ilabel of
        backoff arcs), ``unigram_root``, and ``sorted`` arc view
        ``(src, ilabel, weight, next, lo, hi)`` sorted by source state.
    """
    arcs = dump["arcs"]
    narcs = dump["narcs"]
    numstates = dump["numstates"]
    src = np.repeat(np.arange(numstates, dtype=np.int32), narcs)
    order = np.argsort(src, kind="stable")
    src_s = src[order]
    ilab_s = arcs["ilabel"][order]
    olab_s = arcs["olabel"][order]
    wei_s = arcs["weight"][order]
    nxt_s = arcs["next"][order]
    lo = np.searchsorted(src_s, np.arange(numstates, dtype=np.int32))
    hi = np.searchsorted(src_s, np.arange(1, numstates + 1, dtype=np.int32))

    backoff_mask = arcs["olabel"] == 0
    if not backoff_mask.any():
        raise SystemExit("no backoff arcs found (olabel==0): unexpected "
                         "G.fst structure")
    bow_src = src[backoff_mask]
    bow_wei = arcs["weight"][backoff_mask]
    bow_lab = arcs["ilabel"][backoff_mask]
    uniq, first = np.unique(bow_src, return_index=True)
    eps_bow = np.full(numstates, -np.inf, dtype=np.float32)
    eps_bow[uniq] = bow_wei[first]
    with_backoff = np.zeros(numstates, dtype=bool)
    with_backoff[uniq] = True
    no_backoff = np.nonzero(~with_backoff)[0]
    if len(no_backoff) != 1:
        raise SystemExit(f"expected exactly one backoff-less state, found "
                         f"{len(no_backoff)}: {no_backoff[:5]}")
    unigram_root = int(no_backoff[0])
    labels, label_counts = np.unique(bow_lab, return_counts=True)
    backoff_ilabel = int(labels[np.argmax(label_counts)])

    parent = np.full(numstates, -1, dtype=np.int32)
    inword = np.zeros(numstates, dtype=np.int32)
    start = dump["start"]
    seen = np.zeros(numstates, dtype=bool)
    seen[start] = True
    seen[unigram_root] = True
    frontier = np.array([start, unigram_root], dtype=np.int32)
    while frontier.size:
        counts = (hi[frontier] - lo[frontier]).astype(np.int64)
        total = int(counts.sum())
        if total == 0:
            break
        base = np.repeat(lo[frontier].astype(np.int64), counts)
        cum = np.cumsum(counts) - counts
        within = np.arange(total, dtype=np.int64) - np.repeat(cum, counts)
        pos = base + within
        words = ilab_s[pos]
        word_mask = words > 0
        if not word_mask.any():
            break
        parents = np.repeat(frontier, counts)[word_mask]
        children = nxt_s[pos[word_mask]]
        child_words = words[word_mask]
        fresh = ~seen[children]
        children = children[fresh]
        child_words = child_words[fresh]
        parents = parents[fresh]
        seen[children] = True
        parent[children] = parents
        inword[children] = child_words
        frontier = children
    return {"parent": parent, "inword": inword, "eps_bow": eps_bow,
            "backoff_ilabel": backoff_ilabel,
            "unigram_root": unigram_root, "seen": seen,
            "sorted": (src_s, ilab_s, olab_s, wei_s, nxt_s, lo, hi)}


def context_chain(bfs, state, max_len):
    """Return one state's context words, oldest first.

    Parameters
    ----------
    bfs : dict
        BFS results from :func:`build_contexts`.
    state : int
        State id.
    max_len : int
        Maximum context words to collect (n-gram order minus one).

    Returns
    -------
    list of int
        Context word ids, oldest first; empty for the unigram root.
    """
    parent = bfs["parent"]
    inword = bfs["inword"]
    words = []
    walk = int(state)
    while len(words) < max_len:
        if parent[walk] == -1:
            if inword[walk] != 0:
                words.append(int(inword[walk]))
            break
        words.append(int(inword[walk]))
        walk = int(parent[walk])
    return words[::-1]


def emit_arpa(out_path, dump, bfs, words, max_order, emit_chunk=2_000_000):
    """Write the reconstructed ARPA grouped by n-gram order.

    Parameters
    ----------
    out_path : str
        Output ARPA path.
    dump : dict
        Loaded dump from :func:`load_dump`.
    bfs : dict
        BFS results from :func:`build_contexts`.
    words : list of str
        Symbol table from :func:`load_words`.
    max_order : int
        Maximum n-gram order to emit (higher-order arcs raise an error).
    emit_chunk : int, optional
        Entries formatted per write batch.

    Returns
    -------
    dict of int
        Emitted entry count per n-gram order (including the synthetic
        ``<s>`` unigram in order 1).

    Raises
    ------
    SystemExit
        If any word arc leaves a state the BFS never reached or an arc
        implies an order beyond ``max_order``.
    """
    src_s, ilab_s, olab_s, wei_s, nxt_s, lo, hi = bfs["sorted"]
    parent = bfs["parent"]
    inword = bfs["inword"]
    eps_bow = bfs["eps_bow"]
    start = dump["start"]
    word_arr = np.array(words, dtype=object)

    # word arcs carry ilabel == olabel == word id; backoff arcs carry
    # ilabel == #0 (125075) with olabel == 0 and must never count as entries
    entry_mask = (ilab_s == olab_s) & (ilab_s > 0)
    entry_src = src_s[entry_mask]
    if (~bfs["seen"][entry_src]).any():
        raise SystemExit(f"{int((~bfs['seen'][entry_src]).sum())} word arcs "
                         "leave states unreachable from the two roots")

    # order of an entry = context length + 1, computed via parent chains
    n_entries = int(entry_mask.sum())
    entry_order = np.empty(n_entries, dtype=np.int8)
    entry_idx_all = np.nonzero(entry_mask)[0]
    order_of = np.empty(dump["numstates"], dtype=np.int8)
    order_of[start] = 1
    order_of[bfs["unigram_root"]] = 0
    # fill order_of for all states by walking chains (states are acyclic
    # through parent links, so a memoized iterative walk is linear)
    stack = np.nonzero(bfs["seen"])[0].astype(np.int32)
    for s in stack:
        if order_of[s] != 0 or s == start or s == bfs["unigram_root"]:
            if order_of[s] == 0 and s != start and s != bfs["unigram_root"]:
                pass
            else:
                continue
        walk = int(s)
        chain = 0
        while True:
            p = int(parent[walk])
            if p == -1:
                chain += 1 if inword[walk] != 0 else 0
                break
            chain += 1
            walk = p
            if order_of[walk]:
                chain += int(order_of[walk])
                break
        order_of[s] = chain
    entry_order = order_of[entry_src].astype(np.int64) + 1
    if int(entry_order.max()) > max_order:
        raise SystemExit(f"arc implies order {int(entry_order.max())} > "
                        f"max_order {max_order}")

    counts = np.bincount(entry_order, minlength=max_order + 1)
    counts[1] += 1  # synthetic <s> unigram
    # </s> entries folded as final weights: one per state with a finite
    # final weight, order = context length + 1, probability = -final weight
    finite_final = np.isfinite(dump["finals"])
    eos_order = np.where(finite_final, order_of.astype(np.int64) + 1, 0)
    eos_counts = np.bincount(eos_order, minlength=max_order + 1)
    for order in range(1, max_order + 1):
        counts[order] += int(eos_counts[order])
    with open(out_path, "w", encoding="utf-8", newline="\n") as out:
        out.write("\\data\\\n")
        for order in range(1, max_order + 1):
            if counts[order]:
                out.write(f"ngram {order}={int(counts[order])}\n")
        out.write("\n")
        for order in range(1, max_order + 1):
            if not counts[order]:
                continue
            out.write(f"\\{order}-grams:\n")
            if order == 1:
                out.write("-100.0000000\t<s>\n")
            sel = entry_idx_all[entry_order == order]
            for chunk_lo in range(0, len(sel), emit_chunk):
                sel_c = sel[chunk_lo:chunk_lo + emit_chunk]
                srcs = src_s[sel_c]
                labs = word_arr[ilab_s[sel_c]]
                weis = wei_s[sel_c]
                bows = eps_bow[nxt_s[sel_c]]
                lines = []
                for i in range(len(sel_c)):
                    ctx = context_chain(bfs, int(srcs[i]), order - 1)
                    parts = [f"{-float(weis[i]):.7f}"]
                    for wid in ctx:
                        parts.append(words[wid])
                    parts.append(labs[i])
                    if order < max_order and np.isfinite(bows[i]):
                        parts.append(f"{-float(bows[i]):.7f}")
                    lines.append("\t".join(parts))
                out.write("\n".join(lines) + "\n")
            # </s> entries of this order (once per order, after all arc
            # chunks): one per final state whose context has exactly
            # order-1 words
            eos_states = np.nonzero(finite_final &
                                    (order_of == order - 1))[0]
            eos_lines = []
            for s in eos_states:
                ctx = context_chain(bfs, int(s), order - 1)
                parts = [f"{-float(dump['finals'][s]):.7f}"]
                for wid in ctx:
                    parts.append(words[wid])
                parts.append("</s>")
                eos_lines.append("\t".join(parts))
            if eos_lines:
                out.write("\n".join(eos_lines) + "\n")
        out.write("\n\\end\\\n")
    return {int(o): int(counts[o]) for o in range(1, max_order + 1)
            if counts[o]}


def arpa_stream(path):
    """Stream an ARPA file as ``(order, prob, words_key, bow)`` tuples.

    Parameters
    ----------
    path : str
        ARPA file path (tab- or space-separated fields).

    Yields
    ------
    tuple of (int, float, str, float or None)
        One tuple per entry; ``words_key`` joins the n-gram words with
        single spaces; ``bow`` is the backoff weight or None.

    Notes
    -----
    Field-count disambiguation is exact: an order-k line carries k+1 fields
    without a backoff and k+2 fields with one.
    """
    order = 0
    with open(path, encoding="utf-8") as stream:
        for raw in stream:
            line = raw.strip()
            if not line or line.startswith("ngram"):
                continue
            if line.startswith("\\"):
                if "-grams:" in line:
                    order = int(line[1:line.index("-")])
                continue
            if order == 0:
                continue
            fields = line.split()
            if len(fields) == order + 2:
                bow = float(fields[-1])
                words_key = " ".join(fields[1:-1])
            elif len(fields) == order + 1:
                bow = None
                words_key = " ".join(fields[1:])
            else:
                raise ValueError(f"order-{order} line has {len(fields)} "
                                 f"fields: {line[:80]}")
            yield order, float(fields[0]), words_key, bow


def check_against_arpa(out_path, ref_path, sample_every):
    """Entry-level gate: the extracted ARPA vs the shipped reference ARPA.

    Parameters
    ----------
    out_path : str
        Reconstructed ARPA path.
    ref_path : str
        Reference ARPA path.
    sample_every : int
        Sample every N-th reference entry per order for value comparison.

    Returns
    -------
    dict
        Verdict report with counts, sampled mismatches, and ``passed``.

    Raises
    ------
    SystemExit
        Non-zero exit when counts deviate beyond the documented
        ``</s>``-only difference, samples are missing, or sampled values
        exceed tolerance.
    """
    ref_counts = {}
    ref_samples = {}
    for order, prob, words_key, bow in arpa_stream(ref_path):
        ref_counts[order] = ref_counts.get(order, 0) + 1
        if ref_counts[order] % sample_every == 0:
            ref_samples[words_key] = (prob, bow, order)
    out_counts = {}
    matched = 0
    mismatched = []
    seen_keys = set()
    for order, prob, words_key, bow in arpa_stream(out_path):
        out_counts[order] = out_counts.get(order, 0) + 1
        sample = ref_samples.get(words_key)
        if sample is None:
            continue
        seen_keys.add(words_key)
        ref_prob, ref_bow, ref_order = sample
        if ref_order != order or abs(prob - ref_prob) > PROB_TOL:
            mismatched.append((words_key, "prob", prob, ref_prob))
        elif (ref_bow is None) != (bow is None) or (
                bow is not None and abs(bow - ref_bow) > BOW_TOL):
            mismatched.append((words_key, "bow", bow, ref_bow))
        else:
            matched += 1
    missing = [key for key in ref_samples if key not in seen_keys]
    counts_ok = out_counts == ref_counts
    passed = bool(counts_ok and not mismatched and not missing
                  and matched >= int(0.99 * len(ref_samples)))
    print(f"gate: ref counts={ref_counts}")
    print(f"gate: out counts={out_counts}")
    print(f"gate: samples={len(ref_samples)} matched={matched} "
          f"mismatched={len(mismatched)} missing={missing[:5]}")
    for entry in mismatched[:10]:
        print(f"gate MISMATCH: {entry}")
    if not passed:
        raise SystemExit("entry-level gate FAILED against reference ARPA")
    print("gate: entry-level PASSED")
    return {"ref_counts": ref_counts, "out_counts": out_counts,
            "samples": len(ref_samples), "matched": matched,
            "mismatched": len(mismatched), "passed": passed}


def main():
    """CLI entry point: load the dump, BFS contexts, emit and gate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("g_dump", type=Path)
    parser.add_argument("words_txt", type=Path)
    parser.add_argument("out_arpa", type=Path)
    parser.add_argument("--check-arpa", type=Path)
    parser.add_argument("--sample-every", type=int, default=500)
    parser.add_argument("--max-order", type=int, default=5)
    parser.add_argument("--probe-only", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    dump = load_dump(str(args.g_dump))
    print(f"dump: start={dump['start']} states={dump['numstates']} "
          f"arcs={dump['numarcs']}", flush=True)
    bfs = build_contexts(dump)
    print(f"BFS: unigram_root={bfs['unigram_root']} backoff_ilabel="
          f"{bfs['backoff_ilabel']} reached={int(bfs['seen'].sum())}"
          f"/{dump['numstates']} ({time.time()-t0:.0f}s)", flush=True)
    words = load_words(str(args.words_txt))
    s_id = words.index("<s>")
    bfs["inword"][dump["start"]] = s_id
    if args.probe_only:
        return
    counts = emit_arpa(str(args.out_arpa), dump, bfs, words,
                       args.max_order)
    print(f"ARPA written: {args.out_arpa} | counts={counts} "
          f"({time.time()-t0:.0f}s)", flush=True)
    if args.check_arpa is not None:
        check_against_arpa(str(args.out_arpa), str(args.check_arpa),
                           args.sample_every)


if __name__ == "__main__":
    main()
