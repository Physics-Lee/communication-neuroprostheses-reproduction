"""Render submitted WERs using the manuscript evaluation dates and equal-day weighting.

Notes
-----
The published reproduction and the verification runs use different decoders.
The historical filename is retained for links to the former Table 2.
"""
from statistics import mean, stdev

from render_laptop_wer import ARMS, FAN, GPT, JUD, ROOT, SMOL, plt, read

BUNDLE = ROOT.parent / "figures/results/20261124_repository_migration"
CARD = "20240815_card"
XIAO = ROOT / "20261216_xiaodongpo" / CARD
CHANG = ROOT / "20261216_changh999"
DASH = "—"


def summary(rates):
    """Format equal-day WER.

    Parameters
    ----------
    rates : list of float
        Daily percentages.

    Returns
    -------
    str
        Mean and sample SD, omitting SD for one day.
    """
    if not rates:
        return DASH
    return f"{mean(rates):.2f}" + (f" ± {stdev(rates):.2f}" if len(rates) > 1 else "")


def daily_counts(folder, pattern, pid):
    """Join a rescored TSV to its session metadata by trial key.

    Parameters
    ----------
    folder : Path
        Submission arm.
    pattern, pid : str
        Score filename pattern and participant.

    Returns
    -------
    dict
        ISO date to trial, reference word and error counts.
    """
    trials = read(folder / "trials.csv")
    sessions = {r["key"]: r["session"].split("_")[0] for r in trials}
    path, = folder.glob(pattern)
    scores = read(path)
    if (len(sessions) != len(trials) or len(scores) != len(trials)
            or sessions.keys() != {r["key"] for r in scores}):
        raise ValueError(f"Trial keys differ in {folder}")
    days = {}
    for row in scores:
        person, date = sessions[row["key"]].split(".", 1)
        if person.lower() != pid:
            continue
        counts = days.setdefault(date.replace(".", "-"), [0, 0, 0])
        counts[0] += 1
        counts[1] += int(row["ref_len"])
        counts[2] += int(row["ed"])
    return days


def matched(days, expected):
    """Check daily coverage before averaging.

    Parameters
    ----------
    days, expected : dict
        Submitted counts and required (trial, word) counts by date.

    Returns
    -------
    str
        Matched-date WER summary.
    """
    rates = []
    for date, pair in expected.items():
        n, words, edits = days[date]
        if (n, words) != pair:
            raise ValueError(f"{date} expected {pair}, found {(n, words)}")
        rates.append(100 * edits / words)
    return summary(rates)


def rows():
    """Assemble verification results in publication order.

    Yields
    ------
    list of str
        Display cells for one participant split.
    """
    online = read(BUNDLE / "figure2cd_daily.csv")
    for study, name, pid in ARMS:
        series = name.lower().replace(" 20", "") + "_" + pid
        dates = [r["day"] for r in online if r["series"] == series]
        if not dates or len(set(dates)) != len(dates):
            raise ValueError(f"Missing or duplicated online dates for {series}")
        results = ROOT.parent / "studies" / study / "results"
        pattern = "*__kenlm_5gram__*unified"
        if study.startswith("2021"):
            pattern = "*__pytorch_kaldimat__kenlm_5gram__char_unified_trials"
        elif study.endswith("kunz"):
            pattern += "_" + pid
        archive, = results.glob(pattern)
        scores = "opt_swept_best.tsv" if study.endswith("kunz") else "opt_fixed*.tsv"
        reference = daily_counts(archive, scores, pid)
        expected = {day: tuple(reference[day][:2]) for day in dates}
        baseline = matched(reference, expected)
        folder = SMOL / study
        if study.endswith("kunz"):
            folder /= pid
        smol = daily_counts(folder, "smollm2*.tsv", pid)
        opt = gpt = DASH
        if study in (JUD, CARD, "20230831_willett", "20260428_jude"):
            source = CHANG / study if study == JUD else GPT / study
            if study == CARD:
                source = XIAO
            opt = matched(daily_counts(source, "opt_fixed*.tsv", pid), expected)
        if study in (FAN, JUD):
            local = {}
            for r in read(GPT / study / "daily.csv"):
                if r["source"] != ("torch-cuda" if study == FAN else "local"):
                    continue
                person, date = r["session"].split(".", 1)
                if person == pid:
                    local[date.replace(".", "-")] = (
                        int(r.get("trials", 6)), int(r["words"]), int(r["gpt2_errors"]))
            gpt = matched(local, expected)
        yield [name, pid.upper(), str(len(expected)), str(sum(n for n, _ in expected.values())),
               baseline, opt, matched(smol, expected), gpt]
        if study == CARD:
            yield ["Wairagkar 2025", "T15", *["n/a"] * 6]


def render():
    """Draw the table and print the equivalent Markdown rows.

    Notes
    -----
    Missing scores are shown as dashes and never included as zeros.
    """
    fig = plt.figure(figsize=(12, 7.2), facecolor="white")
    ink, muted = "#142c43", "#476077"
    fig.text(.03, .925, "Word error rates on matched evaluation dates", size=21, weight="bold", color=ink)
    fig.text(.03, .87, "Daily WER (%)   /   Equal-day mean ± sample SD   /   Single-day runs show the mean only", size=12, color=muted)
    xs = [.03, .195, .26, .33, .445, .60, .755, .91]
    headers = ["Study", "ID", "Days", "Trials", "Manuscript\n16 GB OPT", "24 GB\nOPT-6.7B", "6 GB\nSmolLM2-1.7B", "4 GB\nGPT-2 medium"]
    colors = [ink]*5 + ["#804519", "#006e70", "#444fa2"]
    for i, title in enumerate(headers):
        fig.text(xs[i], .785, title, color=colors[i], weight="bold", size=11,
                 ha="left" if i == 0 else "center", va="center")
    for j, row in enumerate(rows()):
        print("| " + " | ".join(row) + " |")
        y = .715 - .052*j
        if j % 2 == 0:
            fig.add_artist(plt.Rectangle((.02, y-.026), .96, .052, transform=fig.transFigure,
                                         color="#edf3f7", lw=0, zorder=-1))
        for i, value in enumerate(row):
            fig.text(xs[i], y, value, size=11, va="center", ha="left" if i == 0 else "center",
                     color=colors[i] if value != DASH else "#8395a6", weight="bold" if i == 4 else "normal")
    fig.text(.03, .105, "Trials count offline sentences. Wairagkar reports 43.8% online listener WER. Offline text WER does not apply.", color=muted, size=11)
    fig.text(.03, .062, "Card uses GRU-120k for both OPT columns and a pretrained GRU for SmolLM2. Protocols vary across columns.", color=muted, size=11)
    fig.savefig(ROOT / "table2_wer.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    render()
