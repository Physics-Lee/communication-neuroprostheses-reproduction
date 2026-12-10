# Fan 2023 official-CORP alignment plan

## Objective

Replace the simplified batch replay with a leakage-free, trial-by-trial CORP reproduction. Separate three claims that are currently easy to confuse:

1. **Recorded-label online replay:** the RNN is recalibrated with the authors' released online pseudo-labels. This isolates preprocessing and optimizer fidelity without requiring a language model.
2. **Full-pipeline offline replay:** our RNN logits are decoded by a character-level word LM and rescored by an LLM, but adaptation still uses the recorded pseudo-labels. This measures the decoder contribution without closing the self-training loop.
3. **Self-generated-label CORP:** our own LM/LLM output becomes the next pseudo-label. Only this stage is an end-to-end independent CORP reproduction.

Do not overwrite the archived v4–v8 results. Keep v6 as a leaky diagnostic and v7 as a simplified batch ablation, not as the faithful online reproduction.

## Verified starting point

### Reproduction gaps to fix

- v6 allowed the final six scored trials into adaptation; v7 removed that leakage but retained the simplified batch protocol.
- The evaluation TFRecords contain unnormalized features. The official simulator rolling-normalizes each current trial using up to ten preceding trials; v6/v7 omitted this transform.
- The official simulator decodes a trial before updating on it, uses batch size 64, learning rate 0.01, 60% current-day data, up to about 200 updates per trial, a mean-loss threshold of 4, and white-noise augmentation with SD 0.8.
- v6/v7 instead used 500 single-trial updates per session, learning rate 5e-5, 70% current-day data, a small seed-only replay bank, and no augmentation.

### WSL and LLM inventory checked on 2026-12-09

| Resource | Verified location | Fan compatibility |
|---|---|---|
| Speech 5-gram TLG | WSL `~/tg5/TLG.fst`, about 42 GB, plus a 5.2 GB `.idx`; `words.txt` has 125,078 rows including special symbols | **Not directly compatible.** It is a phoneme-to-word graph, while Fan emits 31 character classes plus CTC blank. |
| Typing TLG | WSL `~/typing_tg/TLG.fst`, about 16 GB; 134,379 word-table rows | **Not the Fan graph.** Do not substitute it for the paper's character-level 3-gram. |
| Shared C++ decoders | WSL `~/bin/tlg_viterbi`, `~/bin/wenet_lattice`, and related binaries | The mmap/N-best infrastructure is reusable, but the current source is hard-coded for 41 speech classes and speech-specific label remapping. A character-input adapter is required. |
| Willett 2021 character bigram | Official `BigramLM/` package; `studies/20210512_willett/code/step6_decode_bigram.py` implements lazy HCL×G decoding with WSL `~/bin/latgen_lazy2` | **Reusable now as a 50,000-word character-LM baseline.** It is much stronger than the current 629-sentence character 5-gram, but it is a substitution/ablation, not Fan's approximately 130,000-word 3-gram. Fan's 32-class CTC logits require an input adapter. |
| OPT-6.7B | `/mnt/d/repositories/20260710_Design_of_Large_Corpus/LLM/opt-6.7b`, complete sharded PyTorch weights and tokenizer, about 13 GB | Useful for a clearly labelled rescorer ablation; it is not the paper's GPT-2 XL. |
| English GPT-2 XL | Previously used successfully by `studies/20210512_willett/code/step7_rescore_gpt2.py` for 128-best rescoring; the exact active environment/cache still needs locating | First locate and reuse the existing Hugging Face cache or environment. Do not assume a new download is required. Pin the model revision once located. |
| Fan character 3-gram package | Dryad says a language model is provided, but the GitHub `download the language model` link is empty and no graph was found in the inspected CORP release or WSL graph directories | Public availability is incomplete/inconsistent. Request the original package from the authors. If unavailable, rebuild a documented approximation from OpenWebText2 with the CMU Pronouncing Dictionary's approximately 130,000-word vocabulary; do not call the rebuilt graph the original artifact. |

WSL has about 839 GB free on its Linux filesystem. The D: drive has about 133 GB free. Keep large graph files in WSL and use mmap; do not preload an unpruned speech graph.

## Stage 1 — Implement the official trial-by-trial RNN replay

Create a new entry point, tentatively `code/replay_official_corp.py`, rather than changing the archived v4–v8 implementations.

### Data and alignment

- Restore `pretrained_seed_model/ckpt-12500` and preserve the released seed-session features as shipped.
- Join each TFRecord trial to its MAT row by source position, not by unique sentence text. Retain duplicate prompts and the original chronological order.
- For current-session inference and adaptation, reproduce the official rolling normalization: trial `i` uses the current and preceding history exactly as the official `num_norm_sentences=10` implementation specifies.
- When previous evaluation sessions enter replay, apply the official whole-session normalization used for previous-session data. Keep seed, previous-evaluation, and current-evaluation preprocessing paths explicit and separately tested.
- Copy the preceding session's input layer into the new session and carry the shared GRU state forward across sessions.

### Online order

For every trial, in chronological order:

1. Normalize the current features using only information available at that time.
2. Run the current model and save logits, greedy text, and the pre-update score.
3. Read the recorded `lm_decoded` pseudo-label for Stage 1; never read the ground-truth prompt as a training label.
4. Update the model using only this and earlier trials plus eligible historical replay.
5. Save the number of updates, mean loss, pseudo-label, and model/checkpoint provenance.

This order makes every scored trial genuinely pre-update and avoids a special final-six holdout.

### Optimizer fidelity

Start from the released configuration:

- batch size 64;
- learning rate 0.01;
- current-day fraction 0.60;
- minimum 1 and maximum about 200 updates per trial;
- stop after the recent mean total loss falls below 4;
- white-noise SD 0.8, constant-offset SD 0, random-walk SD 0;
- full shared GRU plus current-day input-layer training;
- global gradient-norm clipping at 10;
- replay from all eligible seed and previous evaluation data, not a 72-trial subsample.

Run neural training and any large LLM in separate processes.

## Stage 2 — Smoke test and gap decomposition

Use `t5.2022.09.29` first, then all ten released recalibration sessions.

### Required smoke checks

- Verify `[T, 192]` inputs and `[T/2, 32]` logits, with blank last for the Keras path.
- Verify that no current or future trial appears in its own pre-update training buffer.
- Verify rolling statistics against a small reference example from the official implementation.
- Verify Keras/CUDA logits on the same probe before using the CUDA trainer.
- Save per-trial outputs and counts in a new dated run directory.

### Ablations

Run short, matched controls to quantify rather than guess the contribution of each fix:

1. v7-style adaptation plus rolling normalization only.
2. Official sequential updates without augmentation.
3. Official sequential updates with the full historical replay buffer.
4. Complete official preprocessing and optimizer protocol.

Use the authors' `rnn_decoded` output on the same trials as the primary anchor. The present matched-60-trial reference is 3.24% pooled raw CER for the released online RNN versus 12.29% for the simplified CUDA replay. Do not use the paper's 15-session 6.35% as a same-trial target.

## Stage 3 — Recorded-label reproduction across ten sessions

- Run the complete official-style replay on all ten released sessions.
- Use three seeds for debugging and stability checks; use ten seeds for the final offline comparison if computationally practical.
- Report pooled and equal-day CER, per-trial outputs, update counts, runtime, and peak RAM/VRAM.
- Compare against the authors' online RNN on identical trials and against the paper's full-cohort numbers only as separate context.
- Freeze these outputs before introducing LM hyperparameter choices.

**Stage gate:** the preprocessing/optimizer gap is considered addressed only if the matched-trial raw-CER gap is substantially reduced and no leakage or normalization mismatch remains. If it is not, stop LM work and diagnose the RNN path first.

## Stage 4 — Add the character-level Kaldi/LLM pipeline

### First baseline — reuse the Willett 2021 character pipeline

Do not wait for the original Fan LM before testing full decoding. Reuse the official Willett 2021 50,000-word character bigram and GPT-2 XL 1558M rescorer as a clearly labelled substitute baseline:

1. Locate the existing `BigramLM/` package and the GPT-2 XL environment/cache used by the Willett 2021 reproduction.
2. Adapt Fan's `[T, 32]` CTC log-probabilities to the Willett decoder interface. Keep Fan's 31-character alphabet and blank mapping explicit; do not reuse Willett's HMM transition matrices, fake-blank construction, or five-fold downsampling unchanged.
3. Run 50k-bigram decoding and GPT-2 XL N-best rescoring on frozen Fan logits. Report this arm as `Willett-50k-bigram + GPT-2-XL substitution`, never as the original Fan decoder.
4. Compare it with the current 629-sentence character 5-gram on identical trials to isolate the value of the existing large-corpus resource.

**Implemented matched-trial baseline (2026-12-09):** `reproduce_paired_wer.py --save-logits` exports the held-out native CTC logits, and `decode_willett_bigram.py` performs the separate bigram/GPT-2 stages. All 60 held-out trials use the same simplified v7 adaptation protocol, with 500 reference words in total:

| Decoder arm | Word errors | Pooled WER |
|---|---:|---:|
| Released online output | 8 / 500 | 1.60% |
| Greedy v7 replay | 235 / 500 | 47.00% |
| 629-sentence character 5-gram | 219 / 500 | 43.80% |
| Willett 50k bigram substitution | 174 / 500 | 34.80% |
| GPT-2 XL after the bigram | 174 / 500 | 34.80% |

The Willett arm improves over the small character LM by 9.0 percentage points, but does not close the dominant RNN/adaptation gap. Five trials produced no final decoding endpoint (`t5.2022.10.18` trial 37, `t5.2022.10.27` trial 34, `t5.2022.11.01` trial 34, and `t5.2022.12.08` trials 34 and 39). They remain in the primary WER with empty hypotheses, contributing 47 reference-word deletions. Among the other 55 trials, bigram WER is 28.04% (127/453); this is a secondary diagnostic, not a replacement for the all-60-trial result.

The current WSL `latgen_nbest` returned only one distinct final-endpoint candidate per successful trial. GPT-2 XL loaded and scored successfully, but with one candidate it cannot perform meaningful reselection. The run summary therefore marks `gpt2_rescoring_effective=false`; genuine lattice N-best enumeration and the five no-endpoint searches remain separate decoder fixes.

Outputs are in `results/20261209_dryad_hqbzkh1p6__tfrecord__char_5gram_beam__paired_v7_logits/` and `results/20261209_dryad_hqbzkh1p6__tfrecord__willett_50k_bigram_gpt2__paired_v7/`. The decoder supports `--resume` for interrupted runs. These are substitution-baseline results, not an official-CORP or original-Fan-LM reproduction.

### Faithful route

1. Ask the authors for the original handwriting LM package expected by `ngram_dir`, citing the empty download link in `LanguageModelDecoder/README.md`. If obtained, record its provenance, checksum, character map, word vocabulary, and whether `G_no_prune.fst` is present.
2. If the original package remains unavailable, rebuild an explicitly labelled approximation: train a Kaldi word 3-gram on OpenWebText2, restrict it to the CMU Pronouncing Dictionary's approximately 130,000-word vocabulary, and construct the character-to-word lexicon/graph for Fan's 31 characters plus blank. Record corpus snapshot, text normalization, vocabulary version, pruning, and graph checksums. This reproduces the published method but cannot guarantee bit-for-bit recovery of the authors' LM.
3. Reuse the located English `gpt2-xl`; pin the exact model revision and tokenizer files.
4. Reproduce the released decoding settings: acoustic scale 0.8, blank penalty 11, 10 N-best candidates, GPT-2 acoustic scale 0.5, and alpha 1.0.
5. Decode saved logits after RNN training has finished. First run LM-only decoding, then GPT-2 XL rescoring on the same N-best lists. Keep original-LM and rebuilt-LM results in separate arms.

### Consumer-memory route

If the original graph exceeds the memory budget, implement a generic character version of the indexed decoder:

- accept `[T, 32]` log-probability matrices;
- make blank and character-label mapping explicit rather than using the speech SIL/phone remapping;
- preserve mmap graph access and N-best acoustic/graph scores;
- validate 1-best and N-best outputs against the official decoder on a small trial set before replacing it.

The existing 41-class speech binaries and `~/tg5/TLG.fst` must not be presented as a Fan decode merely by changing file paths.

### Optional ablation

Use the existing OPT-6.7B rescorer only after the faithful GPT-2 XL route works, or label it explicitly as `OPT-6.7B ablation`. Do not mix its WER into the paper-faithful result.

## Stage 5 — Close the self-generated-label loop

After Stages 3 and 4 pass independently:

- replace recorded `lm_decoded` labels with our own LM/LLM output after each pre-update decode;
- feed that output back as the pseudo-label under the same online update protocol;
- retain the recorded-label run as an upper-reference control and a greedy/self-label run as a stress control;
- report pseudo-label CER/WER alongside final decoding CER/WER to reveal error-feedback effects.

## Stage 6 — Reporting and repository cleanup

- Store every new run under `results/20261209_<release>__<format>__<decoder>__<experiment>/` or a newer actual run date; never overwrite imported archives.
- Update the study README and benchmark YAML only from saved per-trial outputs.
- Keep the paper's 15-session online metrics, released-ten-session metrics, matched-trial replay metrics, pooled rates, and equal-day rates explicitly separate.
- Restore a reproduced-WER entry for Fan only after Stage 5 or clearly label a Stage 4 recorded-label result as not fully independent.
- Add a short final table: official online, v6 leaky diagnostic, v7 simplified batch ablation, official-style recorded-label replay, full self-generated CORP.

## Immediate execution order

1. Implement rolling normalization and source-row alignment tests.
2. Implement the sequential recorded-label replay and run the first-session smoke test.
3. Run the four gap-decomposition controls.
4. Run all ten sessions and freeze raw-RNN outputs.
5. Locate the Willett 2021 `BigramLM/` package and existing GPT-2 XL cache; run the labelled 50k-bigram substitution baseline on frozen Fan logits.
6. Obtain and validate the Fan character 3-gram, run the paper-faithful decoder, then close the self-generated-label loop.
