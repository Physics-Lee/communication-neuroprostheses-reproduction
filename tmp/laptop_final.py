from pathlib import Path
import json
import csv
def patch(path, transform):
    p=Path(path)
    raw=p.read_bytes()
    p.write_text(transform(raw.decode('utf8').replace('\r\n','\n')), encoding='utf8', newline='\r\n' if b'\r\n' in raw else '\n')
def export(s):
    s=s.replace("import hashlib","import sys\nimport hashlib")
    s=s.replace('doc = pymupdf.open(PDF)','''doc = pymupdf.open(PDF)
# Use upright text and rule coordinates for landscape supplementary tables.
for page in doc:
    if page.rotation:
        page.remove_rotation()
requested = set(sys.argv[1:])
''')
    s=s.replace('exported_stems = set()', '''if requested:
    tables = [entry for entry in tables if entry[0] in requested]
    assert len(tables) == len(requested), "Unknown table designator"
exported_stems = set()''').replace('if old_file.stem not in exported_stems:', 'if not requested and old_file.stem not in exported_stems:')
    return s
patch("export_tables.py",export)
def manuscript(s):
    a=s.index('In this section, we independently reproduce')
    b=s.index(r'\subsection{Shared preprocessing',a)
    s=s[:a]+r'''We evaluated seven brain-to-text studies and one brain-to-voice study
on an RTX 3060 laptop (Supplementary Fig.~\ref{fig:s1}). We describe
their shared processing steps, explain how we selected a language model
for the laptop, and compare offline and online performance on matched
dates (Table~\ref{tab:repro}). We then examine how often language
modeling reduced word error below the raw phoneme or character error
rate (Fig.~\ref{fig:vocab}g--i).

'''+s[b:]
    s=s.replace('of the original 15 sessions','of the original 15 sessions')
    s=s.replace('using a combination of training, recalibration and inference with released\nmodels.', 'using training, recalibration or inference with released models.')
    s=s.replace('The diagonal marks the stricter criterion that WER falls\nbelow the underlying phoneme or character error rate.', 'Points below the diagonal meet a stricter criterion, with WER below\nthe underlying phoneme or character error rate.')
    s=s.replace('71.5\\% of the 1{,}426 offline validation copy sentences decoded without','1{,}020 of 1{,}426 offline validation copy sentences (71.5\\%) decoded without')
    s=s.replace('greedy and rescored outputs. The curve',r'''greedy and rescored outputs. We computed PER from archived phoneme
edit counts and CER from lowercased strings with punctuation removed
except for apostrophes and with repeated spaces collapsed. We pooled
edits and reference lengths within each session. The curve''')
    return s
patch("main.tex",manuscript)
patch("supplementary_body.tex",lambda s:s.replace("Memory requirements of the desktop reference runs used for model selection.", "Memory requirements of the original desktop reference pipeline.").replace("The OPT-6.7B row preserves the original desktop results.", "The OPT-6.7B row reports the original desktop results.").replace("The desktop and laptop SmolLM2 estimates therefore need not agree.", "Differences between desktop and laptop WER also reflect these changes.").replace("Audits the offline evaluation protocols behind", "This audit describes the data partitions used in").replace(" (No across all eight releases).", " during our runs. For released models the audit covers the documented split only."))
d=json.loads(Path('../figures/data_fig2_laptop.json').read_text())
with open('source_data/SourceData_Figure3g.csv','w',encoding='utf8',newline='') as stream:
    w=csv.writer(stream)
    w.writerow(['Study','Task','Correct (%)','Correct sentences','Sentences','Definition'])
    w.writerow(['Card 2024','Offline copy',100*d['card_exact']/1426,d['card_exact'],1426,'No word edits after KenLM and SmolLM2-1.7B rescoring'])
    w.writerow(['Card 2026','Home use',53.3,'','','No user edit or transcript disagreement (100% minus 46.7%)'])

