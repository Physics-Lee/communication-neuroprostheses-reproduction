"""Build Figure 2 laptop data from archived trials in the reproduction repository.

Notes
-----
Run in bci-repro. Panel f uses matched dates. Other panels use all available
offline trials, with Card represented by its reported pooled PER only.
"""
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
import json
import sys
import re

import editdistance
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "20261106_communication_neuroprostheses_reproduction"
sys.path.insert(0, str(ROOT / "verifications"))
from render_table2_wer import ARMS, SMOL, daily_counts, read, rows


def normalize(text):
    """Apply the character decoder's scoring convention.

    Returns
    -------
    str
        Lowercase characters with punctuation removed and spaces collapsed.
    """
    text = text.replace(">", " ").replace("~", ".").replace("#", "")
    return " ".join(re.sub(r"[^A-Za-z' ]", " ", text).lower().split())


def build():
    """Aggregate laptop trials for the manuscript.

    Returns
    -------
    dict
        Matched WER, acoustic summaries and paired session observations.
    """
    report = yaml.safe_load((SMOL / "verification_report.yaml").read_text(encoding="utf8"))
    data = dict(acoustic=[], matched=[], speech={}, character={})
    chars = words = 0
    table = list(rows())
    for study, name, pid in ARMS:
        folder = SMOL / study
        if study.endswith("kunz"):
            folder /= pid
        row, = [r for r in table if r[:2] == [name, pid.upper()]]
        result = list(map(float, row[6].split(" ± ")))
        label = name.replace(" 20", " et al., 20") + " (" + pid.upper() + ")"
        note = f"SmolLM2-1.7B, {row[2]} matched date(s), {row[3]} trials"
        data["matched"].append(dict(label=label, ours=result[0],
                                    ours_sd=result[1] if len(result)>1 else None, note=note))
        if study.endswith("kunz"):
            data["acoustic"].append([None, None, "Greedy PER unavailable"])
            continue
        days = daily_counts(folder, "smollm2*.tsv", pid)
        trials = [t for t in read(folder / "trials.csv") if t["session"].startswith(pid+".")]
        raw = defaultdict(lambda: [0,0,0])
        metric = "cer" if "greedy" in trials[0] else "per"
        if metric == "cer":
            for t in trials:
                a = raw[t["session"]]
                assert len(normalize(t["ref"])) == int(t["nc"])
                a[0] += editdistance.eval(normalize(t["ref"]), normalize(t["greedy"]))
                a[1] += int(t["nc"])
                a[2] += 1
            chars += sum(a[1] for a in raw.values())
            words += sum(d[1] for d in days.values())
        elif not study.endswith("card"):
            path, = folder.glob("*greedy_per_trial.csv")
            for t in read(path):
                a = raw[t["session"]]
                a[0] += int(t["edit_distance"])
                a[1] += int(t["true_len"])
                a[2] += 1
        sessions = []
        for session, (errors, length, count) in sorted(raw.items()):
            n, nw, ed = days[session.split(".",1)[1].replace(".","-")]
            assert n == count
            sessions.append(dict(session=session, n=n, wer=100*ed/nw,
                                 **{metric:100*errors/length}))
        if sessions:
            assert len(days) == len(sessions)
            rate = 100*sum(a[0] for a in raw.values())/sum(a[1] for a in raw.values())
            rates = [s[metric] for s in sessions]
            data["acoustic"].append([mean(rates), stdev(rates), "Equal-day mean and sample SD"])
        else:
            card, = [r for r in report["studies"] if r["study_id"] == study]
            rate = card["metrics"]["stage1_greedy_pooled"]
            scores, = folder.glob("smollm2*.tsv")
            data["card_exact"] = sum(int(t["ed"]) == 0 for t in read(scores))
            data["acoustic"].append([rate, None, "Reported pooled PER, pretrained GRU"])
        pooled = {metric:rate, "wer":100*sum(d[2] for d in days.values())/sum(d[1] for d in days.values())}
        key = name + " (" + pid.upper() + ")" if "2026b" not in name else "Jude 2026 (LIS, T17)"
        data["speech" if metric=="per" else "character"][key] = dict(pooled=pooled, sessions=sessions)
        
    voice = json.loads((SMOL/"20250612_wairagkar/tier2_mel_full_trial.json").read_text())
    gap = [100*(1-d["mel_band_r_mean"]) for d in voice["days"].values()]
    data["acoustic"].insert(4,[mean(gap), stdev(gap), "Whole-trial Mel correlation gap, alignment unverified"])
    data["character"]["_meta"] = dict(chars_per_word_pooled=chars/words)
    pairs = [s for arm in data["speech"].values() for s in arm["sessions"]]
    print("Speech WER below PER:", sum(s["wer"] < s["per"] for s in pairs), "/", len(pairs))
    print("Card exact sentences:", data["card_exact"])
    return data


if __name__ == "__main__":
    (HERE/"data_fig2_laptop.json").write_text(json.dumps(build(), indent=2)+"\n", encoding="utf8")

