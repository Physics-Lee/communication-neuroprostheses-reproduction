from pathlib import Path
import json
def sec(s,a,b,v):
    i=s.index(a)
    return s[:i]+v+s[s.index(b,i):]
p=Path("main.tex")
s=p.read_text(encoding='utf8')
s=s.replace("from-scratch reproductions","offline reproductions").replace("using a single consumer-grade personal computer, we then conduct\nfrom-scratch offline evaluations","using a single consumer laptop, we then conduct\noffline evaluations")
s=sec(s,r'Using a single 16\,GB',r'\emph{(iii)',r'''On a laptop with 16\,GB of RAM and an
RTX 3060 Laptop GPU with 6\,GB of VRAM, we evaluated eight public datasets
using a combination of training, recalibration and inference with released
models. We decoded text with a shared 5-gram KenLM and SmolLM2-1.7B.
On matched evaluation days, offline word error rates ranged from
2.45\% to 12.22\% for handwriting and typing and from 91.40\% to
98.13\% for inner speech. We evaluated voice synthesis separately
using acoustic correlations.
''')
s=s.replace(r'a single 16\,GB consumer GPU',r'an RTX 3060 laptop with 6\,GB of VRAM')
s=sec(s,'(e) Pre-language-model','Values and SDs for',r'''(e) Laptop results before language modeling (blue) and published
benchmarks (teal). Bars show mean daily greedy PER or CER, or the
Mel correlation gap $100(1-r)$ for voice. Whiskers show sample SD.
Card reports pooled PER only. Neither source reports Kunz PER.
(f) Offline WER with 5-gram KenLM and SmolLM2-1.7B (blue) and online
WER from (c) (teal) on matched dates (Table~\ref{tab:repro}).
Voice synthesis has no offline text WER.
(g) Greedy PER versus post-LM WER for 24 Willett 2023 and 12 Jude
2026b sessions. Open markers denote sessions and stars denote pooled
results, including Card 2024 (pooled point only).
(h,i) Greedy CER versus post-LM WER for typing (16 sessions) and
handwriting (20 sessions). Panels (g)--(i) use all available paired
offline sessions. Dashed lines show equality and dash-dotted curves show
the independent-error reference $1-(1-p)^L$ for error rate $p$ and
$L=3.4$ phonemes or $4.9$ normalized characters per word.
''')
s=s.replace('a single KenLM on a consumer PC','a single KenLM on a laptop')
s=sec(s,'All eight reproductions ran',r'\begin{table}',r'''We ran the eight offline evaluations on one laptop with 16\,GB of system
RAM and an NVIDIA GeForce RTX 3060 Laptop GPU with 6\,GB of VRAM.
We trained neural decoders for Willett et al., 2023, Kunz et al., 2025
and both Jude studies, and recalibrated the Fan et al., 2023 decoder
with 500 updates per day. We used released decoding matrices for
Willett et al., 2021, a pretrained GRU for Card et al., 2024 and
released voice encoders for Wairagkar et al., 2025.

Loading a full WeNet WFST graph can require up to $\sim$300\,GB of
host RAM (Supplementary Fig.~\ref{fig:s11}). For all seven text studies
we used one 3.1\,GB, 125{,}074-word 5-gram KenLM \cite{heafield2011}
with lexicon prefix tries. We ran neural decoding and language-model
rescoring in separate processes. Peak GPU memory reached 5.8\,GB during
the Willett 2023 run and 3.6\,GB during rescoring.

To choose a rescoring model, we compared language models on fixed
candidate lists using an RTX 5060 Ti with 16\,GB of VRAM
(Supplementary Table~\ref{tab:supp_llm}). We selected SmolLM2-1.7B
for the laptop because it had the smallest median WER increase among
the sub-2B models, 0.20 percentage points relative to OPT-6.7B \cite{opt}
across ten participant splits, and fit in memory without quantization.

''')
s=sec(s,'and day sets differ', 'Voice WER is',r'''and day sets differ. All reproduced text WERs use the RTX 3060 Laptop,
5-gram KenLM and SmolLM2-1.7B. We fixed rescoring weights except for
Kunz et al., 2025, where validation data determined the weights
(T15 and T16 include only 125k-word sessions).
For Fan et al., 2023$^{\dagger}$, the shared decoder replaces the
unreleased 130k-word 3-gram and GPT-2 XL. ''')
d=json.loads(Path('../figures/data_fig2_laptop.json').read_text())
lines=s.splitlines(True)
for r in d['matched']:
    name,pid=r['label'].split(' (')
    i,=[i for i,line in enumerate(lines) if line.startswith(name) and ' & '+pid[:-1]+' & ' in line and line.count(' & ')==11 and i>s[:s.index(r'\label{tab:repro}')].count('\n')]
    cells=lines[i].split(' & ')
    assert int(cells[9])==int(r['note'].split()[-2])
    v=f"{r['ours']:.2f}"
    cells[7]=v if r['ours_sd'] is None else "$"+v+r"{\pm}"+f"{r['ours_sd']:.2f}$"
    lines[i]=' & '.join(cells)
s=''.join(lines)
s=sec(s,'Table~\\ref{tab:repro} and Fig.~\\ref{fig:vocab}e,f summarize',r'\subsection{When language',r'''Table~\ref{tab:repro} and Fig.~\ref{fig:vocab}f compare daily WER on
the same dates. The sentence sets can differ, so the differences do
not estimate the effect of substituting a decoder. Supplementary
Table~\ref{tab:leakage} describes the splits and checkpoint selection.

For attempted speech, offline WER was $18.92\pm4.19$\% for Willett
et al., 2023 and $7.99\pm6.38$\% for Card et al., 2024, compared with
online means of 23.8\% and 4.9\%. For intended speech in Jude et al.,
2026b, offline WER was $48.23\pm24.21$\% compared with 66.5\% online.
For voice synthesis, mean Mel correlation across two days was 0.652
(40 trials, whole-trial script, Fig.~\ref{fig:vocab}e). We did not
independently verify frame alignment. This acoustic measure does not
estimate listener intelligibility.

Handwriting WER was $2.45\pm1.73$\% on 33 held-out sentences in
Willett et al., 2021 and $8.23\pm6.33$\% on 60 sentences in Fan et al.,
2023. The latter release covers ten of the original 15 sessions and
omits the online 3-gram model. For typing in Jude et al., 2026a,
offline WER was $12.22\pm7.71$\% for T17 and $3.43\pm1.67$\% for T18,
compared with 10.5\% and 3.5\% online.

Inner speech showed the largest gaps. Across the three Kunz et al.,
2025 splits, offline WER ranged from 91.40\% to 98.13\%, compared
with 22.9--44.4\% online. The release includes only one to three
inner-speech sessions per participant and lacks the longitudinal
training data and pretrained online checkpoints. These differences
and the change in language model limit attribution of the gap.

''')
s=sec(s,r'Figure~\ref{fig:phase_memory}g compares',r'\section{Clinical maturity',r'''Figure~\ref{fig:phase_memory}g--i uses all offline sessions with paired
greedy and rescored outputs. The curve $1-(1-p)^L$ estimates the chance
of at least one error in a word of length $L$ under independent unit
errors with probability $p$. It provides a reference for word-length
effects. The diagonal marks the stricter criterion that WER falls
below the underlying phoneme or character error rate.

All 36 paired speech sessions fell below the independent-error curve,
but only 12 had WER below PER. Pooled PER and WER were 22.66\% and
23.80\% for Willett et al., 2023 and 39.53\% and 47.00\% for Jude
et al., 2026b. Card et al., 2024 had pooled PER of 10.18\% and WER of
7.76\%. The laptop archive provides no session-level PER for Card,
so we excluded its sessions from these counts. The available pairs
do not establish a general PER threshold. WER fell below greedy CER
in all 16 typing sessions and 18 of 20 handwriting sessions.

''')
s=s.replace(r'74.4\%',r'71.5\%').replace('5-gram WFST + LLM\nrescoring, 7.02','5-gram KenLM and SmolLM2-1.7B\nrescoring, 7.76').replace('consumer PC. The evidence','consumer laptop. The evidence').replace('the gap primarily reflects the fact that essential','attribution is limited because essential').replace('available), compounded by language-model substitution and offline evaluation.', 'available). Language-model substitution and offline evaluation also differ from the original protocol.')
s=s.replace('the entire decoding software stack now fits on a\nsingle consumer graphics card.', 'the decoding stages can run sequentially on a\nlaptop with 6\\,GB of GPU memory.')
p.write_text(s,encoding='utf8',newline='\n')
p=Path('supplementary_body.tex')
s=p.read_text(encoding='utf8')
s=sec(s,r'\textbf{LM / OPT}',r'\textbf{Causality}',r'''\textbf{LM tuning} indicates fixed rescoring weights or validation selection for Kunz et al., 2025. $^{\dagger}$Fan uses the shared decoder. Fixed weights do not imply independent model selection, as the rescoring comparison in Supplementary Table~\ref{tab:supp_llm} uses the same evaluation dates.
''')
s=s.replace('LM / OPT','LM').replace('No (100k)','Released').replace('0/67 blk) & Yes (PER)','0/67 blk) & Released').replace('Val OPT','Val')
s=sec(s,r'\caption{\textbf{Sub-2B', 'Rows are ordered',r'''\caption{\textbf{Rescoring model selection on an RTX 5060 Ti with 16\,GB of VRAM.}
The OPT-6.7B row preserves the original desktop results. We selected SmolLM2-1.7B for its 3.6\,GB peak memory and median WER difference of $+0.20$ percentage points versus OPT. Each model rescored the same desktop candidates within each split. The laptop runs in \ifdefined\inMainDoc Table~\ref{tab:repro}\else Table~3\fi{} use the same dates but regenerate candidates with study-specific training or released models. The two SmolLM2 rows therefore need not agree. ''').replace('The two SmolLM2 rows','The desktop and laptop SmolLM2 estimates')
s=s.replace('The memory wall of the reproduction stack.', 'Memory requirements of the desktop reference runs used for model selection. These measurements exclude the laptop runs.')
p.write_text(s,encoding='utf8',newline='\n')

