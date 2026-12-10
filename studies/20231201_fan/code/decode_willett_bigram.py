"""Decode Fan CTC logits with the Willett 2021 50k bigram and GPT-2 XL.

This is a substitution baseline, not Fan's original approximately 130k-word
3-gram decoder. Fan's native 32-class CTC output is reordered into Willett's
Kaldi columns without fake-blank construction or temporal downsampling.
"""

import argparse
import csv
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import editdistance
import numpy as np


STUDY = Path(__file__).resolve().parents[1]
REPO = STUDY.parents[1]
FIGURE_CODE = REPO / "figures" / "code"
WILLETT_CODE = REPO / "studies" / "20210512_willett" / "code"
sys.path.insert(0, str(FIGURE_CODE))
sys.path.insert(0, str(WILLETT_CODE))
from extract_online_trials import words  # noqa: E402


# Fan: a-z, >, comma, apostrophe, ~, ?, blank.
# Kaldi: blank, >, apostrophe, comma, ., ?, a-z.
IDX_TO_KALDI = np.array(
    [31, 26, 28, 27, 29, 30, *range(26)], dtype=np.int64,
)
TRIAL_FIELDS = (
    "session", "online_trial_index", "heldout_trial_index", "reference",
    "online_text", "greedy_text", "beam_text", "bigram_text", "gpt2_text",
    "candidate_count", "bigram_status", "reference_words", "online_word_errors",
    "greedy_word_errors", "beam_word_errors", "bigram_word_errors",
    "gpt2_word_errors",
)
CANDIDATE_FIELDS = (
    "session", "heldout_trial_index", "rank", "text", "acoustic_cost",
    "graph_cost", "bigram_selection_cost", "gpt2_nll", "gpt2_selection_cost",
    "selected_bigram", "selected_gpt2",
)
DECODERS = ("online", "greedy", "beam", "bigram", "gpt2")


def fan_logits_to_kaldi(logits):
    """Convert native Fan CTC logits to Willett's Kaldi log-probabilities.

    Parameters
    ----------
    logits : numpy.ndarray
        Array with shape ``[time, 32]``. Columns 0--30 are Fan's characters
        and column 31 is its native CTC blank.

    Returns
    -------
    numpy.ndarray
        Log-softmax matrix in Willett's 32-column Kaldi order. No temporal
        resampling or synthetic blank is applied.
    """
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 2 or logits.shape[1] != 32:
        raise ValueError(f"Expected [T, 32] Fan logits, got {logits.shape}")
    if logits.shape[0] == 0 or not np.isfinite(logits).all():
        raise ValueError("Fan logits must be nonempty and finite")
    normalized = logits - logits.max(axis=1, keepdims=True)
    normalized -= np.log(np.exp(normalized).sum(axis=1, keepdims=True))
    matrix = normalized[:, IDX_TO_KALDI]
    np.testing.assert_allclose(np.logaddexp.reduce(matrix, axis=1), 0.0,
                               atol=1e-10, rtol=0.0)
    return matrix


def write_kaldi_matrix(path, matrix):
    """Write one matrix in the text format accepted by ``latgen_nbest``.

    Parameters
    ----------
    path : pathlib.Path
        Destination text file.
    matrix : numpy.ndarray
        Frame-by-pdf log-probability matrix.

    Returns
    -------
    None
    """
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("0 [\n")
        np.savetxt(stream, matrix, fmt="%.9f")
        stream.write("]\n")


def wsl_path(path):
    """Translate a Windows path to its absolute WSL representation.

    Parameters
    ----------
    path : pathlib.Path
        Existing Windows-accessible path.

    Returns
    -------
    str
        Absolute Linux path, or the original path on non-Windows hosts.
    """
    path = str(path.resolve())
    if os.name != "nt":
        return path
    return subprocess.check_output(
        ["wsl.exe", "--exec", "wslpath", "-a", "-u", path],
        text=True, encoding="utf-8", errors="replace",
    ).strip()


def load_word_symbols(path):
    """Load Willett's Kaldi word symbol table.

    Parameters
    ----------
    path : pathlib.Path
        ``BigramLM/words.txt`` path.

    Returns
    -------
    dict of int to str
        Word IDs mapped to their text symbols.
    """
    symbols = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            symbol, identifier = line.rsplit(maxsplit=1)
            symbols[int(identifier)] = symbol
    return symbols


def word_ids_to_text(identifiers, symbols):
    """Convert Kaldi word IDs to normally spaced display text.

    Parameters
    ----------
    identifiers : list of int
        Word IDs emitted on the HCL-by-G path.
    symbols : dict of int to str
        Kaldi word symbol table.

    Returns
    -------
    str
        Detokenized sentence with terminal punctuation attached.
    """
    tokens = [symbols[value] for value in identifiers
              if symbols[value] not in {"<eps>", "<s>", "</s>"}]
    return re.sub(r"\s+([.,?]+)", r"\1", " ".join(tokens)).strip()


def decode_nbest(matrix_path, lm_dir, symbols, nbest, acoustic_scale, graph_weight):
    """Run Willett's lazy HCL-by-G decoder on one Fan matrix.

    Parameters
    ----------
    matrix_path : pathlib.Path
        Converted Kaldi text matrix.
    lm_dir : pathlib.Path
        Willett ``BigramLM`` directory containing HCL, G, and the model.
    symbols : dict of int to str
        Kaldi word symbol table loaded from ``words.txt``.
    nbest : int
        Maximum number of distinct candidate transcripts.
    acoustic_scale, graph_weight : float
        Willett decoder scales.

    Returns
    -------
    tuple of (list of dict, str)
        Parsed candidates and the decoder's diagnostic stderr.
    """
    paths = [lm_dir / name for name in ("HCL.fst", "G.fst", "model")]
    paths = [wsl_path(path) for path in [*paths, matrix_path]]
    command = "exec \"$HOME/bin/latgen_nbest\" " + shlex.join([
        *paths, "--acscale", str(acoustic_scale), "--graphw", str(graph_weight),
        "--nbest", str(nbest),
    ])
    if os.name == "nt":
        command = ["wsl.exe", "--exec", "bash", "-c", command]
    else:
        command = [str(Path.home() / "bin" / "latgen_nbest"), *paths,
                   "--acscale", str(acoustic_scale), "--graphw", str(graph_weight),
                   "--nbest", str(nbest)]
    result = subprocess.run(command, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=600, check=False)
    if result.returncode == 2 and "no endpoint" in result.stderr:
        return [], result.stderr
    if result.returncode != 0:
        raise RuntimeError(f"latgen_nbest failed ({result.returncode}): {result.stderr}")
    candidates = []
    for line in result.stdout.splitlines():
        rank, acoustic, graph, labels = line.split("\t", maxsplit=3)
        ids = [int(value) for value in labels.split()]
        unknown = sorted(set(ids) - set(symbols))
        if unknown:
            raise ValueError(f"Unexpected Kaldi word IDs: {unknown}")
        text = word_ids_to_text(ids, symbols)
        candidates.append({
            "rank": int(rank), "text": text, "acoustic_cost": float(acoustic),
            "graph_cost": float(graph),
        })
    return candidates, result.stderr


def load_gpt2(model_path, fp32):
    """Load the local GPT-2 XL model and tokenizer for second-pass scoring.

    Parameters
    ----------
    model_path : pathlib.Path
        Complete local Hugging Face model directory.
    fp32 : bool
        Use FP32 instead of the default FP16 inference.

    Returns
    -------
    tuple
        Model, tokenizer, device string, and the imported scoring function.
    """
    import torch
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    from step7_rescore_gpt2 import gpt2_nll_batch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32 if fp32 else torch.float16
    tokenizer = GPT2TokenizerFast.from_pretrained(
        str(model_path), local_files_only=True,
    )
    model = GPT2LMHeadModel.from_pretrained(
        str(model_path), torch_dtype=dtype, local_files_only=True,
    ).to(device).eval()
    return model, tokenizer, device, gpt2_nll_batch


def error_count(reference_words, hypothesis):
    """Compute word edit distance using the matched-trial normalization.

    Parameters
    ----------
    reference_words : list of str
        Normalized reference tokens.
    hypothesis : str
        Decoder output.

    Returns
    -------
    int
        Word edit distance.
    """
    return int(editdistance.eval(reference_words, words(hypothesis)))


def pooled_summary(trials, include_gpt2=True):
    """Aggregate pooled WER for all requested decoder arms.

    Parameters
    ----------
    trials : list of dict
        Completed per-trial result rows.
    include_gpt2 : bool, optional
        Include the GPT-2 arm only when rescoring was requested.

    Returns
    -------
    dict
        Reference token total and pooled WER fractions.
    """
    denominator = sum(int(row["reference_words"]) for row in trials)
    result = {"reference_words": denominator, "matched_trials": len(trials)}
    decoders = DECODERS if include_gpt2 else DECODERS[:-1]
    result["pooled_wer"] = {
        decoder: (
            sum(int(row[f"{decoder}_word_errors"]) for row in trials) / denominator
            if denominator else None
        )
        for decoder in decoders
    }
    return result


def main():
    """Decode a saved Fan logit manifest and optionally rescore with GPT-2 XL."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="logits_manifest.json written by reproduce_paired_wer.py")
    parser.add_argument("--bigram-lm", type=Path, required=True,
                        help="Willett BigramLM directory")
    parser.add_argument("--output", type=Path, required=True,
                        help="Fresh output directory")
    parser.add_argument("--gpt2-xl", type=Path,
                        help="Optional local GPT-2 XL directory for N-best rescoring")
    parser.add_argument("--nbest", type=int, default=128)
    parser.add_argument("--limit", type=int,
                        help="Decode only the first N manifest trials for a smoke test")
    parser.add_argument("--resume", action="store_true",
                        help="Resume an existing partial run from its CSV files")
    parser.add_argument("--acoustic-scale", type=float, default=1.79)
    parser.add_argument("--graph-weight", type=float, default=2.0)
    parser.add_argument("--fp32", action="store_true",
                        help="Use FP32 GPT-2 inference instead of FP16")
    args = parser.parse_args()
    if args.nbest < 1:
        parser.error("--nbest must be positive")

    manifest_path = args.manifest.resolve()
    source_dir = manifest_path.parent
    trials = json.loads(manifest_path.read_text(encoding="utf-8"))["trials"]
    if args.limit is not None:
        trials = trials[:args.limit]
    if not trials:
        parser.error("No trials selected")
    lm_dir = args.bigram_lm.resolve()
    for name in ("HCL.fst", "G.fst", "model", "words.txt"):
        if not (lm_dir / name).is_file():
            parser.error(f"Missing BigramLM file: {lm_dir / name}")
    symbols = load_word_symbols(lm_dir / "words.txt")
    args.output.mkdir(parents=True, exist_ok=args.resume)
    matrices = args.output / "matrices"
    logs = args.output / "decoder_logs"
    matrices.mkdir(exist_ok=args.resume)
    logs.mkdir(exist_ok=args.resume)

    completed = []
    if args.resume:
        trials_path = args.output / "trials.csv"
        with trials_path.open(encoding="utf-8", newline="") as stream:
            completed = list(csv.DictReader(stream))
        if completed and "bigram_status" not in completed[0]:
            for row in completed:
                row["bigram_status"] = (
                    "ok" if int(row["candidate_count"]) else "no_endpoint"
                )
            with trials_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=TRIAL_FIELDS, lineterminator="\n")
                writer.writeheader()
                writer.writerows(completed)
    completed_keys = {
        (row["session"], row["heldout_trial_index"]) for row in completed
    }

    gpt = None
    if args.gpt2_xl:
        print(f"Loading local GPT-2 XL from {args.gpt2_xl}", flush=True)
        gpt = load_gpt2(args.gpt2_xl.resolve(), args.fp32)
        print(f"GPT-2 XL is ready on {gpt[2]}", flush=True)

    csv_mode = "a" if args.resume else "x"
    with (args.output / "candidates.csv").open(csv_mode, encoding="utf-8", newline="") as candidate_stream, \
            (args.output / "trials.csv").open(csv_mode, encoding="utf-8", newline="") as trial_stream:
        candidate_writer = csv.DictWriter(candidate_stream, fieldnames=CANDIDATE_FIELDS,
                                          lineterminator="\n")
        trial_writer = csv.DictWriter(trial_stream, fieldnames=TRIAL_FIELDS,
                                      lineterminator="\n")
        if not args.resume:
            candidate_writer.writeheader()
            trial_writer.writeheader()
        for index, record in enumerate(trials, start=1):
            record_key = (record["session"], str(record["heldout_trial_index"]))
            if record_key in completed_keys:
                print(f"[{index}/{len(trials)}] {record['session']} trial "
                      f"{record['heldout_trial_index']}: resumed", flush=True)
                continue
            logits_path = source_dir / record["logits"]
            with np.load(logits_path) as bundle:
                matrix = fan_logits_to_kaldi(bundle["logits"])
            matrix_path = matrices / f"{Path(record['logits']).stem}.txt"
            write_kaldi_matrix(matrix_path, matrix)
            candidates, diagnostics = decode_nbest(
                matrix_path, lm_dir, symbols, args.nbest,
                args.acoustic_scale, args.graph_weight,
            )
            (logs / f"{matrix_path.stem}.log").write_text(diagnostics, encoding="utf-8")
            if candidates:
                bigram_best = min(
                    candidates,
                    key=lambda row: row["acoustic_cost"] + args.graph_weight * row["graph_cost"],
                )
                bigram_text = bigram_best["text"]
            else:
                bigram_text = ""

            gpt2_text = ""
            if gpt and candidates:
                model, tokenizer, device, score_batch = gpt
                nlls = score_batch(model, tokenizer, [row["text"] for row in candidates],
                                   device, chunk=16)
                gpt_best = int(np.argmin(
                    np.array([row["acoustic_cost"] for row in candidates]) + 2.0 * nlls
                ))
                gpt2_text = candidates[gpt_best]["text"]
            else:
                nlls = np.full(len(candidates), np.nan)
                gpt_best = -1

            reference_words = words(record["reference"])
            hypotheses = {
                "online": record["online_text"], "greedy": record["greedy_text"],
                "beam": record["beam_text"], "bigram": bigram_text, "gpt2": gpt2_text,
            }
            row = {key: record[key] for key in (
                "session", "online_trial_index", "heldout_trial_index", "reference",
                "online_text", "greedy_text", "beam_text",
            )}
            row.update({
                "bigram_text": bigram_text, "gpt2_text": gpt2_text,
                "candidate_count": len(candidates),
                "bigram_status": "ok" if candidates else "no_endpoint",
                "reference_words": len(reference_words),
                **{f"{decoder}_word_errors": error_count(reference_words, text)
                   for decoder, text in hypotheses.items()},
            })
            trial_writer.writerow(row)
            for candidate_index, (candidate, nll) in enumerate(zip(candidates, nlls, strict=True)):
                candidate_writer.writerow({
                    "session": record["session"],
                    "heldout_trial_index": record["heldout_trial_index"],
                    **candidate,
                    "bigram_selection_cost": (
                        candidate["acoustic_cost"] + args.graph_weight * candidate["graph_cost"]
                    ),
                    "gpt2_nll": nll,
                    "gpt2_selection_cost": (
                        candidate["acoustic_cost"] + 2.0 * nll if np.isfinite(nll) else np.nan
                    ),
                    "selected_bigram": bool(candidates and candidate is bigram_best),
                    "selected_gpt2": candidate_index == gpt_best,
                })
            completed.append(row)
            summary = pooled_summary(completed, include_gpt2=bool(args.gpt2_xl))
            summary.update({
                "configuration": "Willett-50k-bigram substitution; native Fan CTC blank; no downsampling",
                "source_manifest": str(manifest_path), "bigram_lm": str(lm_dir),
                "gpt2_xl": str(args.gpt2_xl.resolve()) if args.gpt2_xl else None,
                "nbest": args.nbest, "acoustic_scale": args.acoustic_scale,
                "graph_weight": args.graph_weight,
                "gpt2_rescoring_effective": any(
                    int(item["candidate_count"]) > 1 for item in completed
                ),
                "decode_failures": [
                    {"session": item["session"],
                     "heldout_trial_index": int(item["heldout_trial_index"]),
                     "status": item.get("bigram_status", "no_endpoint")}
                    for item in completed if int(item["candidate_count"]) == 0
                ],
                "failure_policy": "No-endpoint trials remain in WER with an empty hypothesis",
            })
            (args.output / "summary.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8",
            )
            candidate_stream.flush()
            trial_stream.flush()
            print(f"[{index}/{len(trials)}] {record['session']} trial "
                  f"{record['heldout_trial_index']}: {len(candidates)} candidates\n"
                  f"  bigram: {bigram_text!r}\n  gpt2:   {gpt2_text!r}", flush=True)
    if gpt and not any(int(row["candidate_count"]) > 1 for row in completed):
        print("WARNING: every trial has only one candidate; GPT-2 plumbing ran, "
              "but no N-best reselection was possible.", flush=True)
    print(json.dumps(pooled_summary(completed, include_gpt2=bool(args.gpt2_xl)), indent=2),
          flush=True)


if __name__ == "__main__":
    main()
