from pathlib import Path
p=Path("main_fig_2.py")
s=p.read_text(encoding='utf8')
for a,b in [("    # same 30x35", "    ax_i.text"),("    # no-LM formula inline beside the curve at h", "    ax_i.text"),("    # diagonal is exactly", "    ax_h.text"),("# 2026-11-24 the sister repo migrated","# 2026-11-13 star sync")]:
    s=s[:s.index(a)]+s[s.index(b,s.index(a)):]
s=s.replace('ha="left", va="bottom", rotation=45, rotation_mode="anchor")\n    ax_i.set_xlabel','ha="left", va="top", rotation=45, rotation_mode="anchor")\n    ax_i.set_xlabel')
s=s.replace('cer_old','cer_data').replace('cpw_old','cpw')
p.write_text(s,encoding='utf8',newline='\n')
p=Path('../latex/export_tables.py')
s=p.read_text(encoding='utf8')
s=s.replace('for page in doc:\n    if page.rotation:', 'landscape_tables = set()\nfor page in doc:\n    if page.rotation:\n        landscape_tables.add(page.number)')
s=s.replace('    for prev, cur in zip(rules, rules[1:]):','    # A landscape table occupies its own page. Bold cells can exceed 9 pt.\n    for prev, cur in zip(rules, rules[1:]):\n        if page.number in landscape_tables:\n            break')
p.write_text(s,encoding='utf8',newline='\n')

