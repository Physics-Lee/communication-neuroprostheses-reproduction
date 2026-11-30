# -*- coding: utf-8 -*-
"""KenLM 5-gram joint CTC beam search on Card 2024 logits (2026-11-29 arm).

Card 2024 KenLM 5-gram arm: the pure-Python joint lexicon-constrained beam
search of ``studies/20230831_willett/code/decode_words_btot24_v2.py``
adapted to score words with the reconstructed 5-gram
(``data/language_models/kenlm_5gram/G5.trie.bin``, built from the official
4e-11-pruned ``lang_test/G.fst`` by ``fst_dump_arcs.cc.txt`` +
``fst_to_arpa_20261129.py``). The Willett 3-gram decoder itself stays
untouched; this variant is a self-contained Card experiment tool.

The scoring already delegates to KenLM's own incremental state
(``BaseFullScore``), which tracks the full n-gram context for any model
order, so the only structural change versus the 3-gram decoder is the
beam-state dedup key: states merge on the last FOUR closed words plus the
trie node (5-gram shape) instead of the last two (3-gram shape).

Usage: decode_words_kenlm5_20261129.py [--lm TRIE] [--alpha A] [--beta B]
       [--beam N] [--limit N] [--workers K] [--out path.csv]
       [--grid A:B,A:B,...] [--logits H5]

Parameters
----------
--lm : path
    KenLM trie to score with (default: the Card experiment's G5 trie).
--logits : path
    Per-trial CTC log-prob HDF5 (default: the Run A
    ``t15_logits_fixed.hdf5``).
--alpha, --beta, --beam, --boundary
    Same semantics as the 3-gram decoder (LM weight, per-word insertion
    bonus, beam size cap, word-boundary mode).
--limit, --workers, --grid, --out
    Same semantics as the 3-gram decoder (subset size, fork pool size,
    alpha:beta sweep on the subset, per-trial CSV output).
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "studies" / "20230831_willett" / "code"))
import decode_words_btot24_v2 as base  # noqa: E402

import editdistance  # noqa: E402
import h5py  # noqa: E402
import kenlm  # noqa: E402

LM_PATH_DEFAULT = str(
    REPO / "studies" / "20240815_card" / "data" / "language_models" /
    "kenlm_5gram" / "G5.trie.bin")
H5_DEFAULT = str(
    REPO / "studies" / "20240815_card" / "results" /
    "20261128_dryad_dncjsxm85__hdf5__ctc_greedy__repro_p4_eval" /
    "runtime" / "t15_logits_fixed.hdf5")
NEG_INF = base.NEG_INF
_ladd = base._ladd
ROOT_ID = base.ROOT_ID
BLANK, SEP, NCLS = base.BLANK, base.SEP, base.NCLS
TOPK, LM_BEAM_PENALTY = base.TOPK, base.LM_BEAM_PENALTY


class State5(base.State):
    """Beam hypothesis carrying a FOUR-word history for dedup.

    Extends the 3-gram decoder's state with ``ctx3``/``ctx4`` so beam
    merging can distinguish 5-gram contexts. The KenLM state still owns
    the actual scoring context.
    """

    __slots__ = ("ctx3", "ctx4")

    def __init__(self, p_nb, p_b, node, lm_state, lm_score, nwords,
                 parent, word, ctx1, ctx2, ctx3="<s>", ctx4="<s>"):
        """Create a 5-gram beam state.

        Parameters
        ----------
        p_nb, p_b : float
            CTC prefix log-probabilities (non-blank / blank ending).
        node : base.Node
            Pronunciation-trie position of the ongoing word.
        lm_state : kenlm.State
            KenLM context state after the last closed word.
        lm_score : float
            Accumulated ``alpha*logP + beta*nwords``.
        nwords : int
            Closed-word count.
        parent : State5 or None
            Backpointer at the last word close.
        word : str or None
            Word closed relative to ``parent``.
        ctx1, ctx2, ctx3, ctx4 : str
            Last four closed words (``"<s>"`` padding before sentence
            start).
        """
        super().__init__(p_nb, p_b, node, lm_state, lm_score, nwords,
                         parent, word, ctx1, ctx2)
        self.ctx3 = ctx3
        self.ctx4 = ctx4


class JointDecoder5(base.JointDecoder):
    """Joint CTC beam search whose beam merges on 5-gram contexts.

    Same frame loop, CTC prefix semantics, word-close rules and pruning
    as the 3-gram decoder; only the state dedup key widens from
    ``(ctx2, ctx1, node)`` to ``(ctx4, ctx3, ctx2, ctx1, node)`` so
    hypotheses differing in the third or fourth history word stay
    separate, letting KenLM's 5-gram scores steer the beam.
    """

    def decode(self, logp):
        """Decode one trial's frame log-probs into the best word sequence.

        Parameters
        ----------
        logp : numpy.ndarray
            (T, 41) float32 frame log-probabilities over CTC classes.

        Returns
        -------
        list of str
            Decoded word sequence (empty when no hypothesis survives).
        """
        import numpy as np
        boundary = self.boundary
        T = logp.shape[0]
        keep = np.full((T, NCLS), NEG_INF, dtype=np.float32)
        keep[:, BLANK] = logp[:, BLANK]
        keep[:, SEP] = logp[:, SEP]
        top = np.argpartition(logp[:, 1:SEP], -TOPK, axis=1)[:, -TOPK:] + 1
        rows = np.arange(T)[:, None]
        keep[rows, top] = logp[rows, top]

        beg = kenlm.State()
        self.lm.BeginSentenceWrite(beg)
        beams = {0: State5(NEG_INF, 0.0, self.root, beg, 0.0, 0, None,
                           None, "<s>", "<s>", "<s>", "<s>")}
        root = self.root

        for t in range(T):
            frame = keep[t]
            new = {}

            def push(key, st):
                """Merge a state under its 5-gram dedup key or add it."""
                cur = new.get(key)
                if cur is None:
                    new[key] = st
                    return
                if _ladd(st.p_nb, st.p_b) > _ladd(cur.p_nb, cur.p_b):
                    cur.p_nb, st.p_nb = st.p_nb, cur.p_nb
                    cur.p_b, st.p_b = st.p_b, cur.p_b
                    cur.lm_state = st.lm_state
                    cur.lm_score = st.lm_score
                    cur.nwords = st.nwords
                    cur.parent = st.parent
                    cur.word = st.word
                    cur.ctx3 = st.ctx3
                    cur.ctx4 = st.ctx4
                cur.p_nb = _ladd(cur.p_nb, st.p_nb)
                cur.p_b = _ladd(cur.p_b, st.p_b)

            for st in beams.values():
                tot = _ladd(st.p_nb, st.p_b)
                node = st.node
                nid = id(node) if node is not root else ROOT_ID
                base_key = (st.ctx4, st.ctx3, st.ctx2, st.ctx1, nid)

                push(base_key, State5(NEG_INF, tot + frame[BLANK], node,
                                       st.lm_state, st.lm_score, st.nwords,
                                       st.parent, st.word, st.ctx1,
                                       st.ctx2, st.ctx3, st.ctx4))

                lp = frame[SEP]
                if node.words:
                    for w, nst, delta in self._close_words(st):
                        push((st.ctx3, st.ctx2, st.ctx1, w, ROOT_ID),
                             State5(tot + lp, NEG_INF, root, nst,
                                    st.lm_score + delta, st.nwords + 1,
                                    st, w, w, st.ctx1, st.ctx2, st.ctx3))
                elif node is root:
                    push(base_key, State5(st.p_nb + lp, NEG_INF, node,
                                          st.lm_state, st.lm_score,
                                          st.nwords, st.parent, st.word,
                                          st.ctx1, st.ctx2, st.ctx3,
                                          st.ctx4))

                for p in range(1, SEP):
                    lp = frame[p]
                    if lp == NEG_INF:
                        continue
                    child = node.children.get(p)
                    if p == node.last_ph:
                        push(base_key, State5(st.p_nb + lp, NEG_INF, node,
                                              st.lm_state, st.lm_score,
                                              st.nwords, st.parent, st.word,
                                              st.ctx1, st.ctx2, st.ctx3,
                                              st.ctx4))
                        if child is not None:
                            push((st.ctx4, st.ctx3, st.ctx2, st.ctx1,
                                  id(child)),
                                 State5(st.p_b + lp, NEG_INF, child,
                                        st.lm_state, st.lm_score, st.nwords,
                                        st.parent, st.word, st.ctx1,
                                        st.ctx2, st.ctx3, st.ctx4))
                    elif child is not None:
                        push((st.ctx4, st.ctx3, st.ctx2, st.ctx1, id(child)),
                             State5(tot + lp, NEG_INF, child, st.lm_state,
                                    st.lm_score, st.nwords, st.parent,
                                    st.word, st.ctx1, st.ctx2, st.ctx3,
                                    st.ctx4))
                    if node.words and node is not root:
                        if boundary == "strict":
                            pass
                        elif p == node.last_ph:
                            if boundary in ("free", "blank"):
                                ch2 = root.children.get(p)
                                if ch2 is not None:
                                    for w, nst, delta in self._close_words(
                                            st):
                                        push((st.ctx3, st.ctx2, st.ctx1, w,
                                              id(ch2)),
                                             State5(st.p_b + lp, NEG_INF,
                                                    ch2, nst,
                                                    st.lm_score + delta,
                                                    st.nwords + 1, st, w,
                                                    w, st.ctx1, st.ctx2,
                                                    st.ctx3))
                        else:
                            mass = st.p_b if boundary == "blank" else tot
                            ch2 = root.children.get(p)
                            if ch2 is not None:
                                for w, nst, delta in self._close_words(st):
                                    push((st.ctx3, st.ctx2, st.ctx1, w,
                                          id(ch2)),
                                         State5(mass + lp, NEG_INF, ch2,
                                                nst, st.lm_score + delta,
                                                st.nwords + 1, st, w, w,
                                                st.ctx1, st.ctx2,
                                                st.ctx3))
            if not new:
                break
            scored = sorted(((-_ladd(s.p_nb, s.p_b) - s.lm_score, i, s)
                             for i, s in enumerate(new.values())))
            best = -scored[0][0]
            beams = {}
            for neg, _, s in scored:
                if -neg < best - LM_BEAM_PENALTY or len(beams) >= self.beam:
                    break
                beams[id(s)] = s

        best_tot, best_st = NEG_INF, None
        for st in beams.values():
            tot = _ladd(st.p_nb, st.p_b)
            if st.node is self.root:
                cands = [(None, st.lm_state, 0.0, tot)]
            elif st.node.words:
                cands = [(w, nst, delta, tot)
                         for w, nst, delta in self._close_words(st)]
            else:
                continue
            for w, nst, delta, mass in cands:
                end = kenlm.State()
                r = self.lm.BaseFullScore(nst, "</s>", end)
                tot_final = (mass + st.lm_score + delta
                             + self.alpha * r.log_prob)
                if tot_final > best_tot:
                    best_tot = tot_final
                    best_st = State5(mass, NEG_INF, self.root, nst,
                                     st.lm_score + delta, st.nwords + 1,
                                     st, w, w, st.ctx1, st.ctx2, st.ctx3)
        if best_st is None:
            return []
        words = []
        node = best_st
        while node is not None:
            if node.word:
                words.append(node.word)
            node = node.parent
        words.reverse()
        return words


TRIALS = []
DEC = None


def decode_one(tno):
    """Decode one fork-shared trial with the module-global decoder.

    Parameters
    ----------
    tno : int
        Index into the module-global ``TRIALS``.

    Returns
    -------
    tuple of (int, list of str)
        Trial index and its decoded word sequence.
    """
    _, _, logp, _ = TRIALS[tno]
    return tno, DEC.decode(logp)


def main():
    """Load the 5-gram trie and logits, then grid or decode the full set."""
    global TRIALS, DEC
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lm", default=LM_PATH_DEFAULT)
    ap.add_argument("--alpha", type=float, default=2.5)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--beam", type=int, default=300)
    ap.add_argument("--boundary", default="free",
                    choices=["free", "blank", "strict"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--grid", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--logits", default=H5_DEFAULT)
    args = ap.parse_args()

    print("building trie...", flush=True)
    base.LM_DIR = os.environ.get(
        "W3_LM_DIR",
        str(REPO.parent / "20261106_communication_neuroprostheses_reproduction"
            / "studies" / "20230831_willett" / "data" / "language_models" /
            "kenlm_3gram"))
    root, n_lines = base.build_trie()
    print(f"trie built from {n_lines} lexicon lines", flush=True)
    lm = kenlm.LanguageModel(args.lm)
    print(f"kenlm 5-gram loaded from {args.lm}", flush=True)

    TRIALS = []
    with h5py.File(args.logits, "r") as f:
        for sess in sorted(f.keys()):
            for key in sorted(f[sess].keys()):
                g = f[sess][key]
                TRIALS.append((sess, key,
                               g["log_probs"][:].astype("float32"),
                               g.attrs["sentence_label"]))
    if args.limit:
        TRIALS = TRIALS[: args.limit]
    print(f"{len(TRIALS)} trials", flush=True)

    def run_once(alpha, beta):
        """Decode all trials at one (alpha, beta) and return (wer, hyps)."""
        global DEC
        DEC = JointDecoder5(root, lm, alpha, beta, args.beam,
                            args.boundary)
        if args.workers > 1:
            from multiprocessing import get_context
            ctx = get_context("fork")
            with ctx.Pool(args.workers) as pool:
                res = pool.map(decode_one, range(len(TRIALS)), chunksize=4)
        else:
            res = [decode_one(i) for i in range(len(TRIALS))]
        tot_ed = tot_ref = 0
        hyps = {}
        for tno, words in res:
            ref = base.norm_ref(TRIALS[tno][3])
            hyps[tno] = words
            tot_ed += editdistance.eval(ref, words)
            tot_ref += len(ref)
        return tot_ed / max(1, tot_ref), hyps

    if args.grid:
        for spec in args.grid.split(","):
            a, b = map(float, spec.split(":"))
            t0 = time.time()
            wer, _ = run_once(a, b)
            print(f"alpha={a:<5} beta={b:<4} WER={100*wer:6.2f}%  "
                  f"({time.time()-t0:.0f}s)", flush=True)
        return

    t0 = time.time()
    wer, hyps = run_once(args.alpha, args.beta)
    print(f"\n=== Card 5-gram KenLM WER (alpha={args.alpha} "
          f"beta={args.beta} beam={args.beam}): {100*wer:.2f}% over "
          f"{len(TRIALS)} sentences ({time.time()-t0:.0f}s) ===",
          flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="") as fo:
            w = csv.writer(fo)
            w.writerow(["session", "sentence_label", "ref_words",
                        "hyp_words", "edit_distance", "ref_len"])
            for tno, (sess, _, _, sent) in enumerate(TRIALS):
                ref = base.norm_ref(sent)
                hyp = hyps[tno]
                w.writerow([sess, sent, " ".join(ref), " ".join(hyp),
                            editdistance.eval(ref, hyp), len(ref)])
        print(f"saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
