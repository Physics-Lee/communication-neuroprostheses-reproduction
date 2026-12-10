#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified character-level lexicon-constrained CTC beam search with shared word-level KenLM.

Supports sharing the 125k-word English KenLM models (3-gram ``G3.trie.bin`` or
5-gram ``G5.trie.bin``, both in natural-log / nats units) across all three
character-level neuroprosthesis studies by swapping only the character-to-index
specification:

  - ``jude26a``  : Touch typing (T17/T18), 31-class CTC (no apostrophe key;
                   apostrophes stripped in trie spelling so ``ITS`` maps to
                   both ``ITS`` and ``IT'S``, matching ``Typing5gramPunc``).
  - ``fan23``    : Handwriting CORP (T5), 32-class CTC (includes apostrophe).
  - ``willett21``: Handwriting (T5), 32-column pre-CTC normalized log-prob
                   ``kaldiMat_*.txt`` matrices (includes apostrophe).

Outputs 1-best ``final.tsv``, OPT-compatible ``nbest.tsv`` (with pure acoustic
log-prob and pure unweighted KenLM log-prob in nats), and ``summary.json``
including n-best oracle WER, greedy baselines, timing, and peak RSS.
"""

import argparse
import csv
import glob
import json
import math
import multiprocessing as mp
import os
import re
import resource
import time
from collections import defaultdict
from pathlib import Path

import editdistance
import kenlm
import numpy as np

NEG_INF = -math.inf
ROOT_ID = 0


def _ladd(a, b):
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a)) if b > NEG_INF else a


def _logsumexp_list(vals):
    m = max(vals)
    if m == NEG_INF:
        return NEG_INF
    return m + math.log(sum(math.exp(v - m) for v in vals))


def norm_words(text):
    """Common WER normalization: uppercase, keep letters/apostrophes, strip punct."""
    s = str(text).replace(">", " ").replace("~", ".").replace("#", "")
    return re.sub(r"[^A-Za-z' ]", " ", s).upper().split()


def norm_chars(text):
    """Character-level normalization (lowercase, strip sentence punct, collapse spaces)."""
    s = str(text).replace(">", " ").replace("~", ".").replace("#", "")
    s = re.sub(r"[^A-Za-z' ]", " ", s).lower()
    return " ".join(s.split())


def log_softmax(logits):
    x = np.asarray(logits, dtype=np.float32)
    m = x.max(axis=1, keepdims=True)
    z = x - m
    lse = np.log(np.exp(z).sum(axis=1, keepdims=True))
    return z - lse


# ------------------------------------------------------------------ study specs
STUDY_SPECS = {
    "jude26a": {
        "blank_idx": 30,
        "sep_idx": 0,
        "punct_idxs": (1, 2, 3),  # , ? .
        "char_to_idx": {chr(ord("A") + i): 4 + i for i in range(26)},
        "strip_apostrophe": True,
        "is_log_probs": False,
        "greedy_id2ch": [">", ",", "?", "."] + [chr(ord("a") + i) for i in range(26)] + [""],
    },
    "fan23": {
        "blank_idx": 31,
        "sep_idx": 26,
        "punct_idxs": (27, 29, 30),  # , ~ ?
        "char_to_idx": {
            **{chr(ord("A") + i): i for i in range(26)},
            "'": 28,
        },
        "strip_apostrophe": False,
        "is_log_probs": False,
        "greedy_id2ch": [chr(ord("a") + i) for i in range(26)] + [">", ",", "'", ".", "?", ""],
    },
    "willett21": {
        "blank_idx": 0,
        "sep_idx": 1,
        "punct_idxs": (3, 4, 5),  # , . ?
        "char_to_idx": {
            **{chr(ord("A") + i): 6 + i for i in range(26)},
            "'": 2,
        },
        "strip_apostrophe": False,
        "is_log_probs": True,
        "greedy_id2ch": ["", " ", "'", ",", ".", "?"] + [chr(ord("a") + i) for i in range(26)],
    },
}


def ctc_greedy_text(logp, spec):
    idx = np.argmax(logp, axis=1)
    blank = spec["blank_idx"]
    id2ch = spec["greedy_id2ch"]
    out = []
    prev = -1
    for i in idx:
        ii = int(i)
        if ii != prev:
            if ii != blank:
                out.append(id2ch[ii])
            prev = ii
    return "".join(out).replace(">", " ").strip()


# ------------------------------------------------------------------ char trie
class TrieNode:
    __slots__ = ("children", "words", "last_ch")

    def __init__(self, last_ch=None):
        self.children = {}
        self.words = None
        self.last_ch = last_ch


def build_char_trie(words_path, spec):
    """Build character spelling trie from a word-level symbol table (words.txt)."""
    c2i = spec["char_to_idx"]
    strip_apos = spec["strip_apostrophe"]
    root = TrieNode()
    n_words = 0
    n_skipped = 0

    with open(words_path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            word = parts[0]
            if word.startswith("<") or word.startswith("#"):
                continue
            w_up = word.upper()
            spell_str = w_up.replace("'", "") if strip_apos else w_up
            if not spell_str:
                n_skipped += 1
                continue
            ids = []
            ok = True
            for ch in spell_str:
                cid = c2i.get(ch)
                if cid is None:
                    ok = False
                    break
                ids.append(cid)
            if not ok:
                n_skipped += 1
                continue
            node = root
            for cid in ids:
                nxt = node.children.get(cid)
                if nxt is None:
                    nxt = node.children[cid] = TrieNode(cid)
                node = nxt
            if node.words is None:
                node.words = [w_up]
            elif w_up not in node.words:
                node.words.append(w_up)
            n_words += 1
    return root, n_words, n_skipped


# ------------------------------------------------------------------ decoder
class BeamState:
    __slots__ = (
        "p_nb",
        "p_b",
        "node",
        "lm_state",
        "raw_lm",
        "weighted_lm",
        "nwords",
        "words",
    )

    def __init__(self, p_nb, p_b, node, lm_state, raw_lm, weighted_lm, nwords, words):
        self.p_nb = p_nb
        self.p_b = p_b
        self.node = node
        self.lm_state = lm_state
        self.raw_lm = raw_lm            # pure KenLM logP (nats), unweighted
        self.weighted_lm = weighted_lm  # alpha * raw_lm + beta * nwords
        self.nwords = nwords
        self.words = words              # immutable tuple of closed uppercase words


class CharKenLMDecoder:
    """Lexicon-constrained CTC prefix beam search with word-level KenLM and n-best."""

    def __init__(
        self,
        root,
        lm,
        spec,
        alpha=1.0,
        beta=0.5,
        beam=200,
        topk=8,
        beam_margin=20.0,
        boundary="strict",
        free_close_penalty=0.0,
        score_eos=True,
        nbest=100,
        ac_scale=1.0,
        blank_penalty=0.0,
    ):
        self.root = root
        self.lm = lm
        self.spec = spec
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.beam = int(beam)
        self.topk = int(topk)
        self.beam_margin = float(beam_margin)
        self.boundary = boundary  # strict | blank | free
        self.free_close_penalty = float(free_close_penalty)
        self.score_eos = bool(score_eos)
        self.nbest = int(nbest)
        self.ac_scale = float(ac_scale)
        self.blank_penalty = float(blank_penalty)
        self.letter_idxs = sorted(set(spec["char_to_idx"].values()))
        self.blank_idx = spec["blank_idx"]
        self.sep_group = [spec["sep_idx"]] + list(spec["punct_idxs"])

    def _close_words(self, st):
        out = []
        for w in st.node.words:
            nst = kenlm.State()
            r = self.lm.BaseFullScore(st.lm_state, w, nst)
            lp_nat = float(r.log_prob)
            out.append((w, nst, lp_nat, self.alpha * lp_nat + self.beta))
        return out

    def decode(self, logp):
        """Decode one trial's (T, C) log-probabilities and return top-K hypotheses.

        Returns
        -------
        list of tuple
            Up to ``self.nbest`` entries ``(sentence, ac_logp, raw_lm_logp,
            search_score)``, sorted best-first by ``search_score``.
        """
        T = logp.shape[0]
        letter_idxs = self.letter_idxs
        blank_idx = self.blank_idx
        sep_group = self.sep_group
        ac_scale = self.ac_scale
        blank_pen = self.blank_penalty
        topk = min(self.topk, len(letter_idxs))
        boundary = self.boundary
        fcp = self.free_close_penalty
        root = self.root

        # Precompute per-frame blank, combined separator/punct, and top-k letters
        frame_blank = logp[:, blank_idx].astype(np.float64) * ac_scale - blank_pen
        sep_mat = logp[:, sep_group].astype(np.float64)
        sep_max = sep_mat.max(axis=1, keepdims=True)
        frame_sep = (sep_max[:, 0] + np.log(np.exp(sep_mat - sep_max).sum(axis=1))) * ac_scale

        letter_mat = logp[:, letter_idxs].astype(np.float64) * ac_scale
        if topk < len(letter_idxs):
            top_pos = np.argpartition(letter_mat, -topk, axis=1)[:, -topk:]
        else:
            top_pos = None

        beg = kenlm.State()
        self.lm.BeginSentenceWrite(beg)
        beams = {
            ((), ROOT_ID): BeamState(NEG_INF, 0.0, root, beg, 0.0, 0.0, 0, ())
        }

        for t in range(T):
            fb = float(frame_blank[t])
            fs = float(frame_sep[t])
            row = letter_mat[t]
            if top_pos is not None:
                active = [(letter_idxs[j], float(row[j])) for j in top_pos[t]]
            else:
                active = [(letter_idxs[j], float(row[j])) for j in range(len(letter_idxs))]

            new = {}

            def push(key, st):
                cur = new.get(key)
                if cur is None:
                    new[key] = st
                    return
                # Same (words, node) => identical lm_state/raw_lm/weighted_lm;
                # exact CTC prefix marginalization via logaddexp.
                cur.p_nb = _ladd(cur.p_nb, st.p_nb)
                cur.p_b = _ladd(cur.p_b, st.p_b)

            for st in beams.values():
                tot = _ladd(st.p_nb, st.p_b)
                node = st.node
                nid = id(node) if node is not root else ROOT_ID
                words = st.words
                base_key = (words, nid)

                # 1) Blank transition: linguistic state unchanged, mass -> p_b
                push(
                    base_key,
                    BeamState(
                        NEG_INF,
                        tot + fb,
                        node,
                        st.lm_state,
                        st.raw_lm,
                        st.weighted_lm,
                        st.nwords,
                        words,
                    ),
                )

                # 2) Separator / punctuation transition
                if node.words:
                    for w, nst, lp_nat, delta in self._close_words(st):
                        nw = words + (w,)
                        push(
                            (nw, ROOT_ID),
                            BeamState(
                                tot + fs,
                                NEG_INF,
                                root,
                                nst,
                                st.raw_lm + lp_nat,
                                st.weighted_lm + delta,
                                st.nwords + 1,
                                nw,
                            ),
                        )
                elif node is root:
                    # Stay in inter-word separator/punct state (handles repeated space,
                    # comma + space, trailing periods, leading spaces).
                    push(
                        base_key,
                        BeamState(
                            tot + fs,
                            NEG_INF,
                            root,
                            st.lm_state,
                            st.raw_lm,
                            st.weighted_lm,
                            st.nwords,
                            words,
                        ),
                    )

                # 3) Character emissions
                for cid, lp in active:
                    child = node.children.get(cid)
                    if cid == node.last_ch:
                        # Same char without blank => CTC collapse keeps node
                        if st.p_nb > NEG_INF:
                            push(
                                base_key,
                                BeamState(
                                    st.p_nb + lp,
                                    NEG_INF,
                                    node,
                                    st.lm_state,
                                    st.raw_lm,
                                    st.weighted_lm,
                                    st.nwords,
                                    words,
                                ),
                            )
                        # Same char separated by blank => advances to double-letter child
                        if child is not None and st.p_b > NEG_INF:
                            push(
                                (words, id(child)),
                                BeamState(
                                    st.p_b + lp,
                                    NEG_INF,
                                    child,
                                    st.lm_state,
                                    st.raw_lm,
                                    st.weighted_lm,
                                    st.nwords,
                                    words,
                                ),
                            )
                    elif child is not None:
                        push(
                            (words, id(child)),
                            BeamState(
                                tot + lp,
                                NEG_INF,
                                child,
                                st.lm_state,
                                st.raw_lm,
                                st.weighted_lm,
                                st.nwords,
                                words,
                            ),
                        )

                    # Optional spaceless word boundary (handles missed spaces)
                    if boundary != "strict" and node.words and node is not root:
                        ch2 = root.children.get(cid)
                        if ch2 is not None:
                            if cid == node.last_ch:
                                mass = st.p_b
                            else:
                                mass = st.p_b if boundary == "blank" else tot
                            if mass > NEG_INF:
                                for w, nst, lp_nat, delta in self._close_words(st):
                                    nw = words + (w,)
                                    push(
                                        (nw, id(ch2)),
                                        BeamState(
                                            mass + lp - fcp,
                                            NEG_INF,
                                            ch2,
                                            nst,
                                            st.raw_lm + lp_nat,
                                            st.weighted_lm + delta,
                                            st.nwords + 1,
                                            nw,
                                        ),
                                    )

            if not new:
                break

            scored = []
            for key, s in new.items():
                sc = _ladd(s.p_nb, s.p_b) + s.weighted_lm
                scored.append((sc, key, s))
            scored.sort(key=lambda x: x[0], reverse=True)
            best_sc = scored[0][0]
            cutoff = best_sc - self.beam_margin
            beams = {}
            for sc, key, s in scored:
                if sc < cutoff or len(beams) >= self.beam:
                    break
                beams[key] = s

        # Finalize all surviving complete hypotheses into deduplicated n-best
        final_map = {}  # sentence -> (search_sc, ac_logp, raw_lm_logp)
        for st in beams.values():
            ac = _ladd(st.p_nb, st.p_b)
            if st.node is root:
                cands = [(st.words, st.lm_state, st.raw_lm, st.weighted_lm)]
            elif st.node.words:
                cands = [
                    (st.words + (w,), nst, st.raw_lm + lp_nat, st.weighted_lm + delta)
                    for w, nst, lp_nat, delta in self._close_words(st)
                ]
            else:
                continue

            for words_tup, nst, raw_lm, w_lm in cands:
                if self.score_eos:
                    end = kenlm.State()
                    eos_lp = float(self.lm.BaseFullScore(nst, "</s>", end).log_prob)
                else:
                    eos_lp = 0.0
                raw_tot = raw_lm + eos_lp
                sc_tot = ac + w_lm + self.alpha * eos_lp
                sent = " ".join(words_tup)
                # Undo ac_scale so exported ac_logp is pure acoustic log-prob (nats)
                pure_ac = ac / ac_scale if ac_scale != 0 else ac
                prev = final_map.get(sent)
                if prev is None or sc_tot > prev[0]:
                    final_map[sent] = (sc_tot, pure_ac, raw_tot)

        if not final_map:
            return []

        ranked = sorted(
            ((sent, ac, raw_lm, sc) for sent, (sc, ac, raw_lm) in final_map.items()),
            key=lambda x: x[3],
            reverse=True,
        )
        return ranked[: self.nbest]


# ------------------------------------------------------------------ data loaders
def load_jude26a_trials(data_root, participant="all"):
    """Load Jude 2026a multisession test_logits.npz trials."""
    base = Path(data_root)
    parts = ["t17", "t18"] if participant == "all" else [participant]
    trials = []
    for part in parts:
        pdir = base / part
        if not pdir.exists():
            continue
        for sdir in sorted(pdir.iterdir()):
            npz = sdir / "test_logits.npz"
            if not npz.is_file():
                continue
            sess = sdir.name
            z = np.load(npz, allow_pickle=True)
            logits_list = list(z["logits"])
            trues = [str(s) for s in z["true_sentences"]]
            for i, (lg, ref) in enumerate(zip(logits_list, trues)):
                key = f"{sess}__{i:03d}"
                lp = log_softmax(lg)
                trials.append((key, sess, part, lp, ref))
    return trials


def load_fan23_trials(manifest_path):
    """Load Fan 2023 held-out CORP logits from logits_manifest.json."""
    mp_path = Path(manifest_path)
    base = mp_path.parent
    manifest = json.loads(mp_path.read_text(encoding="utf-8"))
    trials = []
    for row in manifest["trials"]:
        sess = row["session"]
        tidx = int(row["heldout_trial_index"])
        key = f"{sess}__trial_{tidx:03d}"
        lp_file = base / row["logits"]
        z = np.load(lp_file)
        lp = log_softmax(z["logits"])
        ref = row["reference"]
        trials.append((key, sess, "t5", lp, ref))
    return trials


def _load_kaldi_mat(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        next(f)
        for line in f:
            s = line.strip()
            if not s or s == "]":
                continue
            rows.append([float(x) for x in s.split()])
    return np.asarray(rows, dtype=np.float32)


def load_willett21_trials(data_root, cv_part="HeldOutTrials"):
    """Load Willett 2021 Step6 KaldiMatrices validation trials (from manifest JSON or raw .mat)."""
    p = Path(data_root)
    if p.suffix == ".json" and p.is_file():
        manifest = json.loads(p.read_text(encoding="utf-8"))
        base = Path(manifest["kaldi_root"])
        trials = []
        for row in manifest["trials"]:
            mf = base / row["mat_rel"]
            if not mf.is_file():
                continue
            mat = _load_kaldi_mat(mf)
            trials.append((row["key"], row["session"], "t5", mat, row["ref"]))
        return trials

    import scipy.io

    root = p
    sessions = [
        "t5.2019.05.08",
        "t5.2019.11.25",
        "t5.2019.12.09",
        "t5.2019.12.11",
        "t5.2019.12.18",
        "t5.2019.12.20",
        "t5.2020.01.06",
        "t5.2020.01.08",
        "t5.2020.01.13",
        "t5.2020.01.15",
    ]
    part = scipy.io.loadmat(root / "RNNTrainingSteps" / f"trainTestPartitions_{cv_part}.mat")
    trials = []
    for sess in sessions:
        vi = part[sess + "_test"]
        if vi.size == 0:
            continue
        val_idx = [int(x) for x in vi[0, :].tolist()]
        sdat = scipy.io.loadmat(root / "Datasets" / sess / "sentences.mat")
        mats_dir = root / "RNNTrainingSteps" / "Step6_ApplyBigramLM" / cv_part / "KaldiMatrices" / sess
        for sidx in val_idx:
            mf = mats_dir / f"kaldiMat_{sidx}.txt"
            if not mf.is_file():
                continue
            mat = _load_kaldi_mat(mf)
            ref_raw = str(sdat["sentencePrompt"][sidx, 0][0])
            ref = ref_raw.replace(">", " ").replace("~", ".").replace("#", "")
            key = f"{sess}__{sidx:03d}"
            trials.append((key, sess, "t5", mat, ref))
    return trials


# ------------------------------------------------------------------ worker pool
_G_TRIALS = []
_G_DEC = None


def _decode_worker(i):
    _, _, _, lp, _ = _G_TRIALS[i]
    return i, _G_DEC.decode(lp)


def evaluate_predictions(trials, preds_nbest, spec):
    """Compute greedy + 1-best + oracle WER/CER and per-session stats."""
    tot_we = tot_nw = 0
    tot_ce = tot_nc = 0
    tot_gwe = tot_gce = 0
    tot_ora_we = 0
    n_exact = 0
    n_empty = 0
    cand_counts = []

    sess_stats = defaultdict(lambda: [0, 0, 0, 0, 0])  # we, nw, gwe, ce, nc
    group_stats = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # group -> sess -> [we, nw]
    rows = []

    for (key, sess, grp, lp, ref), cands in zip(trials, preds_nbest):
        ref_w = norm_words(ref)
        ref_c = norm_chars(ref)

        g_txt = ctc_greedy_text(lp, spec)
        g_w = norm_words(g_txt)
        g_c = norm_chars(g_txt)
        gwe = editdistance.eval(ref_w, g_w)
        gce = editdistance.eval(ref_c, g_c)

        cand_counts.append(len(cands))
        if cands:
            hyp, ac, raw_lm, sc = cands[0]
            ora_we = min(editdistance.eval(ref_w, norm_words(c[0])) for c in cands)
        else:
            hyp, ac, raw_lm, sc = "", NEG_INF, NEG_INF, NEG_INF
            ora_we = len(ref_w)
            n_empty += 1

        hyp_w = norm_words(hyp)
        hyp_c = norm_chars(hyp)
        we = editdistance.eval(ref_w, hyp_w)
        ce = editdistance.eval(ref_c, hyp_c)
        if we == 0:
            n_exact += 1

        tot_we += we
        tot_nw += len(ref_w)
        tot_ce += ce
        tot_nc += len(ref_c)
        tot_gwe += gwe
        tot_gce += gce
        tot_ora_we += ora_we

        ss = sess_stats[sess]
        ss[0] += we
        ss[1] += len(ref_w)
        ss[2] += gwe
        ss[3] += ce
        ss[4] += len(ref_c)

        gs = group_stats[grp][sess]
        gs[0] += we
        gs[1] += len(ref_w)

        rows.append(
            {
                "key": key,
                "session": sess,
                "group": grp,
                "ref": ref,
                "hyp": hyp,
                "greedy": g_txt,
                "score": sc,
                "ac_logp": ac,
                "raw_lm_logp": raw_lm,
                "we": we,
                "nw": len(ref_w),
                "ce": ce,
                "nc": len(ref_c),
                "gwe": gwe,
                "ora_we": ora_we,
                "n_cands": len(cands),
            }
        )

    day_wers = [100.0 * v[0] / max(1, v[1]) for v in sess_stats.values()]
    equal_day_mean = float(np.mean(day_wers)) if day_wers else 0.0
    equal_day_sd = float(np.std(day_wers, ddof=1)) if len(day_wers) > 1 else 0.0

    per_group = {}
    for grp, sdict in sorted(group_stats.items()):
        g_we = sum(v[0] for v in sdict.values())
        g_nw = sum(v[1] for v in sdict.values())
        g_days = [100.0 * v[0] / max(1, v[1]) for v in sdict.values()]
        per_group[grp] = {
            "n_sessions": len(sdict),
            "pooled_wer": round(100.0 * g_we / max(1, g_nw), 4),
            "equal_day_mean": round(float(np.mean(g_days)), 4),
            "equal_day_sd": round(float(np.std(g_days, ddof=1)) if len(g_days) > 1 else 0.0, 4),
            "word_errors": g_we,
            "ref_words": g_nw,
        }

    summary = {
        "n_trials": len(trials),
        "n_sessions": len(sess_stats),
        "n_empty": n_empty,
        "ref_words": tot_nw,
        "ref_chars": tot_nc,
        "greedy_wer": round(100.0 * tot_gwe / max(1, tot_nw), 4),
        "greedy_cer": round(100.0 * tot_gce / max(1, tot_nc), 4),
        "pooled_wer": round(100.0 * tot_we / max(1, tot_nw), 4),
        "pooled_cer": round(100.0 * tot_ce / max(1, tot_nc), 4),
        "equal_day_wer_mean": round(equal_day_mean, 4),
        "equal_day_wer_sd": round(equal_day_sd, 4),
        "exact_match_trials": n_exact,
        "exact_match_pct": round(100.0 * n_exact / max(1, len(trials)), 2),
        "oracle_nbest_wer": round(100.0 * tot_ora_we / max(1, tot_nw), 4),
        "mean_nbest_cands": round(float(np.mean(cand_counts)) if cand_counts else 0.0, 2),
        "word_errors": tot_we,
        "char_errors": tot_ce,
        "per_group": per_group,
        "per_session": {
            s: {
                "wer": round(100.0 * v[0] / max(1, v[1]), 4),
                "greedy_wer": round(100.0 * v[2] / max(1, v[1]), 4),
                "cer": round(100.0 * v[3] / max(1, v[4]), 4),
                "we": v[0],
                "nw": v[1],
            }
            for s, v in sorted(sess_stats.items())
        },
    }
    return summary, rows


def main():
    global _G_TRIALS, _G_DEC

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", required=True, choices=["jude26a", "fan23", "willett21"])
    ap.add_argument("--input", required=True, help="Data root or manifest path")
    ap.add_argument("--lm", required=True, help="Path to KenLM binary (.trie.bin)")
    ap.add_argument("--words", required=True, help="Path to 125k words.txt")
    ap.add_argument("--out-dir", default="", help="Output directory for final.tsv, nbest.tsv, summary.json")
    ap.add_argument("--cv-part", default="HeldOutTrials", choices=["HeldOutTrials", "HeldOutBlocks"])
    ap.add_argument("--participant", default="all", choices=["all", "t17", "t18"])
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--beam", type=int, default=200)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--beam-margin", type=float, default=20.0)
    ap.add_argument("--boundary", default="strict", choices=["strict", "blank", "free"])
    ap.add_argument("--free-close-penalty", type=float, default=2.0)
    ap.add_argument("--ac-scale", type=float, default=1.0)
    ap.add_argument("--blank-penalty", type=float, default=0.0)
    ap.add_argument("--no-eos", action="store_true")
    ap.add_argument("--nbest", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--grid", default="", help="Comma-separated alpha:beta pairs to sweep")
    ap.add_argument("--print-samples", type=int, default=0)
    args = ap.parse_args()

    spec = STUDY_SPECS[args.study]
    t_load0 = time.time()
    print(f"[{args.study}] building char trie from {args.words} ...", flush=True)
    root, n_words, n_skipped = build_char_trie(args.words, spec)
    print(f"  trie: {n_words} words inserted, {n_skipped} skipped (strip_apos={spec['strip_apostrophe']})", flush=True)

    print(f"[{args.study}] loading KenLM {args.lm} ...", flush=True)
    lm = kenlm.LanguageModel(args.lm)
    print(f"  KenLM order={lm.order} loaded in {time.time() - t_load0:.1f}s", flush=True)

    if args.study == "jude26a":
        trials = load_jude26a_trials(args.input, args.participant)
    elif args.study == "fan23":
        trials = load_fan23_trials(args.input)
    else:
        trials = load_willett21_trials(args.input, args.cv_part)

    if args.limit > 0:
        trials = trials[: args.limit]
    _G_TRIALS = trials
    print(f"[{args.study}] loaded {len(trials)} trials", flush=True)

    def run_config(alpha, beta):
        global _G_DEC
        t0 = time.time()
        _G_DEC = CharKenLMDecoder(
            root=root,
            lm=lm,
            spec=spec,
            alpha=alpha,
            beta=beta,
            beam=args.beam,
            topk=args.topk,
            beam_margin=args.beam_margin,
            boundary=args.boundary,
            free_close_penalty=args.free_close_penalty,
            score_eos=not args.no_eos,
            nbest=args.nbest,
            ac_scale=args.ac_scale,
            blank_penalty=args.blank_penalty,
        )
        n = len(trials)
        if args.workers > 1 and n > 1:
            ctx = mp.get_context("fork")
            with ctx.Pool(min(args.workers, n)) as pool:
                out = pool.map(_decode_worker, range(n))
        else:
            out = [_decode_worker(i) for i in range(n)]
        out.sort(key=lambda x: x[0])
        preds = [x[1] for x in out]
        dt = time.time() - t0
        summary, rows = evaluate_predictions(trials, preds, spec)
        rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
        summary.update(
            {
                "study": args.study,
                "lm_path": args.lm,
                "lm_order": lm.order,
                "alpha": alpha,
                "beta": beta,
                "beam": args.beam,
                "topk": args.topk,
                "boundary": args.boundary,
                "free_close_penalty": args.free_close_penalty,
                "ac_scale": args.ac_scale,
                "blank_penalty": args.blank_penalty,
                "score_eos": not args.no_eos,
                "nbest_cap": args.nbest,
                "runtime_sec": round(dt, 2),
                "peak_rss_gb": round(rss_gb, 2),
            }
        )
        print(
            f"  a={alpha:.2f} b={beta:.2f} [{args.boundary}] | "
            f"WER={summary['pooled_wer']:.2f}% (day={summary['equal_day_wer_mean']:.2f}±{summary['equal_day_wer_sd']:.2f}%) | "
            f"CER={summary['pooled_cer']:.2f}% | greedy_WER={summary['greedy_wer']:.2f}% | "
            f"oracle_WER={summary['oracle_nbest_wer']:.2f}% (mean_cands={summary['mean_nbest_cands']:.1f}) | "
            f"empty={summary['n_empty']} | {dt:.1f}s | RSS={rss_gb:.2f}GB",
            flush=True,
        )
        return summary, rows, preds

    if args.grid:
        best = None
        for pair in args.grid.split(","):
            a, b = map(float, pair.split(":"))
            s, r, p = run_config(a, b)
            if best is None or s["pooled_wer"] < best[0]["pooled_wer"]:
                best = (s, r, p)
        summary, rows, preds = best
        print(
            f"BEST GRID: a={summary['alpha']} b={summary['beta']} WER={summary['pooled_wer']:.2f}%",
            flush=True,
        )
    else:
        summary, rows, preds = run_config(args.alpha, args.beta)

    if args.print_samples > 0:
        for r in rows[: args.print_samples]:
            print(f"  [{r['key']}] ref={r['ref']!r}")
            print(f"     greedy={r['greedy']!r}")
            print(f"     hyp   ={r['hyp']!r} (we={r['we']}/{r['nw']}, ora={r['ora_we']}, n_cands={r['n_cands']})")

    if args.out_dir:
        od = Path(args.out_dir)
        od.mkdir(parents=True, exist_ok=True)
        # 1) final.tsv (compatible with opt_rescore.py --ref-tsv and wer_from_tsv.py)
        with open(od / "final.tsv", "w", encoding="utf-8", newline="") as f:
            f.write("key\tref\thyp\tscore\ted\tref_len\n")
            for r in rows:
                f.write(
                    f"{r['key']}\t{r['ref']}\t{r['hyp']}\t{r['score']:.4f}\t{r['we']}\t{r['nw']}\n"
                )
        # 2) nbest.tsv (NO header; key TAB rank TAB ac_logp TAB graph_logp TAB sentence)
        with open(od / "nbest.tsv", "w", encoding="utf-8", newline="") as f:
            for (key, _, _, _, _), cands in zip(trials, preds):
                for rank, (sent, ac, raw_lm, _sc) in enumerate(cands):
                    f.write(f"{key}\t{rank}\t{ac:.6f}\t{raw_lm:.6f}\t{sent}\n")
        # 3) trials.csv
        with open(od / "trials.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        # 4) summary.json
        (od / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"SAVED outputs -> {od}", flush=True)


if __name__ == "__main__":
    main()
