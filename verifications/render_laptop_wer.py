"""Plot laptop verification WER against archived runs using the same LM family.

Notes
-----
Run from any directory. The printed Markdown rows accompany the PNG.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SMOL = ROOT / "20261219_yixuanli_3060laptop"
GPT = ROOT / "20261216_treeirdxx1"
FAN = "20231201_fan"
JUD = "20260316_jude"
ARMS = [
    ("20210512_willett", "Willett 2021", "t5"),
    ("20230831_willett", "Willett 2023", "t12"),
    (FAN, "Fan 2023", "t5"),
    ("20240815_card", "Card 2024", "t15"),
    *(("20250821_kunz", "Kunz 2025", t) for t in ("t12", "t15", "t16")),
    (JUD, "Jude 2026a", "t17"),
    (JUD, "Jude 2026a", "t18"),
    ("20260428_jude", "Jude 2026b", "t17"),
]


def read(path):
    """Read a single study's word counts.

    Parameters
    ----------
    path : Path
        CSV or TSV file.

    Returns
    -------
    list of dict
        Rows with the original column names.
    """
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t" if path.suffix == ".tsv" else ","))


def pooled(rows, errors="ed", words="ref_len"):
    """Compute pooled error rate.

    Parameters
    ----------
    rows : list of dict
        Trial or session counts.
    errors, words : str
        Numerator and denominator fields.

    Returns
    -------
    float
        Word error rate in percent.
    """
    return 100 * sum(int(r[errors]) for r in rows) / sum(int(r[words]) for r in rows)


def results(source):
    """Pair laptop scores with the fixed-weight archive.

    Parameters
    ----------
    source : Path
        Laptop submission directory.

    Yields
    ------
    tuple
        Study, participant, trials, KenLM, laptop and archive WER.
    """
    for study, label, participant in ARMS:
        if source == GPT and study not in (FAN, JUD):
            continue
        suffix = "_" + participant if study.endswith("kunz") else ""
        if study.startswith("2021"):
            suffix = "_trials"
        model = "smollm2_1p7b" if source == SMOL else "gpt2_medium"
        base = ROOT.parent / "studies" / study / "results"
        archive, = base.glob(f"*__kenlm_5gram__*unified{suffix}/{model}_fixed.tsv")
        ref = read(archive)
        folder = source / study
        if study.endswith("kunz"):
            folder /= participant
        trials = read(folder / "trials.csv")
        if study == JUD:
            ref = [r for r in ref if r["key"].startswith(participant + ".")]
            trials = [r for r in trials if r["key"].startswith(participant + ".")]
        keys = {r["key"]: int(r["ref_len"]) for r in ref}
        if len(keys) != len(ref):
            raise ValueError(f"Duplicate keys in {archive}")
        if source == SMOL:
            path, = folder.glob("smollm2*.tsv")
            scored = read(path)
            if study == JUD:
                scored = [r for r in scored if r["key"].startswith(participant + ".")]
            if len(scored) != len(ref) or keys != {r["key"]: int(r["ref_len"]) for r in scored}:
                raise ValueError(f"Rescored trial mismatch in {path}")
            errors, words = ("we", "nw") if "we" in trials[0] else ("edits", "n_ref")
            first = pooled(trials, errors, words)
            final = pooled(scored)
        else:
            words = "words"
            if study == FAN:
                trials = [r for r in trials if r["run"] == "torch"]
                daily = [r for r in read(folder / "daily.csv") if r["source"] == "torch-cuda"]
                if sum(int(r["words"]) for r in daily) != sum(keys.values()):
                    raise ValueError("Fan reference length mismatch")
            else:
                daily = trials
            first = pooled(daily, "kenlm_errors", words)
            final = pooled(daily, "gpt2_errors", words)
        if len(trials) != len(ref) or {r.get("key", r.get("trial")) for r in trials} != keys.keys():
            raise ValueError(f"Trial mismatch in {folder}")
        yield label, participant.upper(), len(ref), first, final, pooled(ref)


def render():
    """Write a comparison plot and print accessible table rows.

    Notes
    -----
    The signed differences use full precision before rounding.
    """
    fig, ax = plt.subplots(figsize=(11, 8.2))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set(xlim=(0, 110), ylim=(0, 82))
    ax.axis("off")
    ink, mute = "#142c43", "#4d6377"
    ax.text(3, 77, "Laptop runs compared with the archive", fontsize=21, weight="bold", color=ink)
    ax.text(3, 73.5, "Pooled word error rate (%)   /   Lower is better. Each row uses the same language model family.", color=mute, fontsize=11)
    for x, title in [(3, "Study"), (21, "ID"), (34, "Trials"), (45, "KenLM"), (56, "Laptop"), (67, "Archive"), (106, "Laptop − archive (pp)")]:
        ax.text(x, 69, title, color=ink, weight="bold", ha="left" if x < 30 else "right")
    for source, top, title, color in [
        (SMOL, 66, "RTX 3060   /   6 GB     •     SmolLM2-1.7B     /     PR #5", "#006e70"),
        (GPT, 23, "RTX 3050 Ti   /   4 GB     •     GPT-2 medium     /     PRs #6–7", "#444fa2"),
    ]:
        ax.axhspan(top-1.8, top+1.8, xmin=.02, xmax=.98, color=color, alpha=.09, lw=0)
        ax.text(3, top, title, va="center", color=color, weight="bold", fontsize=11)
        rows = list(results(source))
        ax.vlines(83, top-3.8*len(rows)-1.6, top-2, color="#9caebb", lw=1)
        for i, (label, pid, n, first, final, ref) in enumerate(rows, 1):
            y = top - 3.8*i
            delta = final-ref
            print(f"| {label} | {pid} | {n:,} | {first:.2f} | {final:.2f} | {ref:.2f} | {delta:+.2f} |")
            ax.hlines(y-1.9, 3, 107, color="#e1e8ed", lw=.7)
            for x, value in [(3, label), (21, pid), (34, f"{n:,}"), (45, f"{first:.2f}"), (56, f"{final:.2f}"), (67, f"{ref:.2f}"), (106, f"{delta:+.2f}")]:
                ax.text(x, y, value, ha="left" if x < 30 else "right", va="center", fontsize=10.5,
                        color=color if x in (56, 106) else ink, weight="bold" if x == 56 else "normal")
            ax.plot([83, 83+6*delta], [y, y], lw=3, color=color, marker="o", markevery=[1], ms=5)
    ax.text(3, 5.5, "KenLM is the laptop first pass. Laptop and archive columns show rescored WER. The vertical rule marks zero.", color=mute)
    ax.text(3, 2.7, "Training, checkpoint selection and rescoring settings vary by run. Differences cannot be attributed to hardware alone.", color=mute)
    fig.savefig(ROOT / "laptop_wer.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    render()
