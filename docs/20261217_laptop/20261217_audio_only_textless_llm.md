# Audio-Only (Textless) LLMs: Trained Completely on Audio, No Text

**Date:** 2026-12-17

## What They Are
**Textless NLP / Spoken Language Models (SLMs)** are autoregressive language models trained **purely on raw audio**—with **no text transcripts, no BPE text vocabulary, and no pretrained text LLM backbone**.

Instead of written words, they convert speech waveforms into **discrete audio tokens** (via self-supervised speech encoders + $k$-means clustering, or neural audio codecs) and train a GPT-style Transformer to predict the next audio token.

## Notable 100% Audio-Only Models
- **GSLM** — *On Generative Spoken Language Modeling from Raw Audio* (Meta AI, 2021): First landmark textless pipeline (self-supervised speech encoder → discrete pseudo-phonetic units → unit language model → waveform decoder). [arXiv:2102.01192](https://arxiv.org/abs/2102.01192)
- **dGSLM** — *Generative Spoken Dialogue Language Modeling* (Meta AI, 2022): Dual-tower Transformer trained on 2,000 hours of raw two-channel conversations; generates naturalistic turn-taking, overlaps, and laughter without text. [arXiv:2203.16502](https://arxiv.org/abs/2203.16502)
- **AudioLM** — *a Language Modeling Approach to Audio Generation* (Google Research, 2022): Uses hierarchical **semantic tokens** (structure/grammar) + **acoustic tokens** (speaker identity/timbre) to generate coherent speech and piano continuations purely from audio. [arXiv:2209.03143](https://arxiv.org/abs/2209.03143)
- **Dessa** (Block, 2026 research preview): Full-duplex speech-to-speech model trained from scratch strictly on human conversational audio with no text or pretrained text LLMs. [block.xyz/dessa](https://block.xyz/dessa)

## What They Are (and Aren't) Useful For
- **Strengths:** Capturing prosody, emotion, laughter, speaker identity, and full-duplex turn-taking that text strips away; modeling infant-like speech acquisition; potential target for **Brain-to-Speech** (audio synthesis) BCIs.
- **Unwritten / low-resource languages (with a catch):** Useful in theory when a language has lots of spoken audio but no standard orthography (e.g., Taiwanese Hokkien), but pure audio LMs are extremely data-hungry (needing tens of thousands of hours of speech), which truly endangered languages rarely have.
- **Practical reality for everyday users:** Currently **research demos only**—there are no mainstream consumer apps powered purely by a no-text audio LLM because audio-only training yields weak factual knowledge and reasoning. Everyday real-time voice tools (e.g., [moshi.chat](https://moshi.chat/), ChatGPT Voice, Gemini Live) use **audio+text multimodal models** instead.
- **Connection to Brain-to-Text BCIs:** Systems like BIT ([arXiv:2511.21740](https://arxiv.org/abs/2511.21740)) need **audio-text multimodal LLMs** (e.g., `Aero1-Audio`, `Qwen2-Audio`) rather than pure audio-only LMs, because the output must be written text tokens.
