from pathlib import Path
import json
base = Path.cwd()
def read(name):
    return Path(name).read_text(encoding="utf8")
def save(name,text):
    Path(name).write_text(text, encoding="utf8",newline="\n")
def section(t,a,b,new):
    i=t.index(a)
    return t[:i]+new+t[t.index(b,i):]
p="main_fig_2.py"
f=read(p).replace("a 16 GB consumer GPU","a 6 GB laptop GPU")
f=section(f,'FIG2F_KENLM =','sys.path.insert', '''LAPTOP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_fig2_laptop.json")
''')
f=section(f,'    apply_reproduction_metrics(data)','    return data','''    with open(LAPTOP, encoding="utf-8") as stream:
        laptop = json.load(stream)
    acoustic = data["panel_e_repro_acoustic"]
    for row, (value, sd, note) in zip(acoustic, laptop["acoustic"], strict=True):
        row.update(ours=value, ours_sd=sd, note=note)
    matched = {r["label"]: r for r in laptop["matched"]}
    assert list(matched) == [r["label"] for r in acoustic if r["metric"] != "mel1r"]
    for row in data["panel_f_repro_full_wer"]:
        row.update(matched[row["label"]] if row["label"] in matched else
                   dict(ours=None, ours_sd=None, note="Voice synthesis, text WER inapplicable"))
    data["speech"] = laptop["speech"]
    data["character"] = laptop["character"]
''').replace('import apply_daily_metrics, apply_reproduction_metrics','import apply_daily_metrics')
f=f.replace('        ax_e.bar(xe', '''        if p["ours"] is None and p["paper"] is None:
            ax_e.text(xe, 4, "n/r", ha="center", va="bottom", fontsize=6.6, color="#777777")
            continue
        ax_e.bar(xe''').replace('xo - 0.05, 6, "n/r"','xo - 0.05, 6, "n/a"')
f=section(f,'    with open(FIG2G_KENLM','    def _phase_panel','''    per_sess = data["speech"]
    cer_old = data["character"]
    cpw_old = cer_old["_meta"]["chars_per_word_pooled"]

''')
f=section(f,'    ax_g.axvline(25.0','    ax_g.text(58.5','')
f=section(f,'    # (h) typing:', '    style_h =','    # (h) Typing sessions with paired greedy and rescored outputs.\n')
f=section(f,'    # (i) handwriting:', '    style_i =','    # (i) Handwriting sessions on the same axes as typing.\n')
f=f.replace('3 studies, 77 sessions','36 sessions plus pooled Card').replace('Independently evaluated on a home PC (64 GB RAM / 16 GB VRAM)','RTX 3060 Laptop (16 GB RAM / 6 GB VRAM)').replace('35.0, cpw_old','49.0, cpw_old').replace(':.1f}", 30.0,',':.1f}", 42.0,').replace('[0, 10, 20, 30], [0, 10, 20, 30]', '[0, 10, 20, 30, 40], [0, 10, 20, 30, 40]').replace('ax_h.text(6.0, 24.0','ax_h.text(9.0, 32.0').replace('ax_i.text(6.0, 25.5','ax_i.text(9.0, 32.0').replace('ax_i.text(12.0, 12.4','ax_i.text(18.0, 18.4').replace('ax_h.text(17.0, 16.2','ax_h.text(23.0, 22.2')
f=f.replace('41.0, 93.0, 3.4','60.0, 93.0, 3.4')
save(p,f)
p="main_fig_3.py"
f=section(read(p),'    # 2026-12-03 perfect-sentence','    rows_g =', '''    # Card 2024 offline copy trials versus Card 2026 home-use agreement.
    import json as laptop_json
    from pathlib import Path as LaptopPath
    exact = laptop_json.loads(LaptopPath(__file__).with_name("data_fig2_laptop.json").read_text())["card_exact"]
''').replace('74.40, OPEN_C[2]', '100 * exact / 1426, OPEN_C[2]')
save(p,f)
p="make_source_data.py"
f=read(p).replace('import _load_figure2_data, S13_SNAPSHOT','import _load_figure2_data')
f=section(f,'        clusters = cluster_bars(bars)\n        assert len(clusters) == len(rows_yaml)','        # error bars per bar','''        rows = []
        for i, r in enumerate(rows_yaml):
            center = p.ticks[i][0]
            online = online_by_label[r["label"]]
            for offset, series, value, note in (
                (-0.18, "RTX 3060 Laptop", r["ours"], r["note"]),
                (0.18, "paper anchor" if letter == "e" else "online WER from panel (c)",
                 r["paper"] if letter == "e" else online["wer_mean"],
                 r["metric"] if letter == "e" else online["wer_caliber"])):
                x = round(center + offset, 3)
                if value is not None:
                    assert any(abs(bx-x)<0.001 and abs(h-value)<1e-6 for bx,h,_,_ in bars)
                rows.append(_row(x=x, category=p.category(center), series=series,
                                 value=value if value is not None else "",
                                 value_display="" if value is not None else ("n/a" if letter=="f" else "n/r"),
                                 notes=note))
''')
f=section(f,'    # (g)/(h)/(i) session-level','    for letter, fname, xkey','    # Session and pooled points use the same data as the rendered figure.\n')
f=section(f,'        path = (os.path.join(repro_json_dir','        rows = []','''        data = bench["speech" if letter == "g" else "character"]
        meta = data.get("_meta", {})
''')
f=f.replace('    audit = []\n    for n, builder','    if len(sys.argv) > 1:\n        builders = {int(k): builders[int(k)] for k in sys.argv[1:]}\n    audit = []\n    for n, builder')
save(p,f)

