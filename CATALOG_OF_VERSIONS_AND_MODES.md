# Chronological Catalog of All Versions, Iterations & Modes

This document catalogs every model mode and architectural iteration developed across the **Music Research (`Jazz-Analyzer`)** project in chronological order, along with empirical metrics and practitioner-in-the-loop ear-test findings.

---

## Stage 1 — Phase 0: Corpus Sourcing & Canonical Harmony (`jazz_corpus/`)
- **Source Prompts:** `PROMPT_1_GEMINI_ARGON_DATA_SOURCING.md`
- **Artifacts:** `jazz_corpus/CORPUS_AUDIT_REPORT.md`, `jazz_corpus/scripts/`, `jazz_corpus/00_canonical_chords/canonical_chord_dictionary.json`, normalized MusicXML & aligned phrase Parquets for `01_charlie_parker`, `02_dexter_gordon`, `03_sonny_rollins`.

---

## Stage 2 — Phase 1 Baseline: 7-Model Multi-Artist Architecture (`jazz_lab/`)
- **Source Prompts:** `PROMPT_2_GEMINI_ARGON_HIGH_CODE_CREATION.md`, `PROMPT_2_OPUS_HIGH_CODE_CREATION.md`
- **Report:** `jazz_lab/reports/FINAL_RESEARCH_REPORT.md`
- **Trained Checkpoints (`21` total across 3 artists):** `jazz_lab/checkpoints/{01_charlie_parker,02_dexter_gordon,03_sonny_rollins}/`
- **Modes Included:**
  1. `1A_markov_note` — Bi-directional Note-Level Markov
  2. `1B_markov_cell` — Sub-Bar Cell Markov
  3. `1C_markov_phrase` — Whole-Phrase Markov
  4. `1D_markov_hierarchical` — Coupled Hierarchical Markov
  5. `2A_llm_cell` — Sub-Bar Musical-BPE Cell Transformer
  6. `2B_llm_phrase` — Whole-Phrase Archetype Transformer
  7. `3_neuro_symbolic_hybrid` — Rule-Viterbi Neuro-Symbolic Hybrid (baseline *Blues for Alice* reference: `50.0%` verbatim bar copy, `16` avoid clashes, `66.7%` phrase completeness, `80.0%` half-bar chord spelling)
- **Generated Outputs:** `jazz_lab/outputs/{01_charlie_parker,02_dexter_gordon,03_sonny_rollins}/`

---

## Stage 3 — Phase 2 Blueprint Upgrades (Charlie Parker — *Blues for Alice*)
- **Report:** `jazz_lab/reports/PARKER_BLUEPRINT_REANALYSIS_REPORT.md`
- **Core Upgrades:**
  - Unblended Weimar micro-timing extraction (`swing_bur = 1.258` / `1.283` at `<200 BPM`, `beat_lag_ms = 20.32 ms`) in `jazz_lab/core/gold_corpus_loader.py` & `jazz_lab/evaluation/artist_stylometry.py`.
  - Fixed chord parsing & pitch-role classification (`GUIDE_3_7`, `ROOT_5`, `DIATONIC_TENSION`, `ALTERED_OR_CHROMATIC`) in `jazz_lab/core/harmony.py`.
  - Wired `target_macro_key` into `jazz_lab/dictionary/phrase_codebook.py` and `jazz_lab/core/voice_leading.py`.
  - Built expressive stereo quartet `.wav` renderer in `jazz_lab/export/audio_wav.py`.

### Iteration History on *Blues for Alice* (`01_charlie_parker/Blues_For_Alice/`)

| Iteration | Mode #1 (`blues_for_alice__1_NEW_BLUEPRINT_PURE_LEARNED`) | Mode #2 (`blues_for_alice__2_NEW_HYBRID_VERBATIM_ANCHORS`) | Practitioner Ear-Test Verdict & Root-Cause Diagnosis |
| :--- | :--- | :--- | :--- |
| **Iteration #1** | Note-by-note Functional AST Operator synthesis (`0%` verbatim) | Verbatim anchor bars (`19.4%`) with single-note avoid snapping | **Verdict:** #1 > #2, neither sounded good. **Causes:** `41.5%` stuttering short fragments ($\le 5$ notes), `82.6%` monotonous 8th notes, single-note avoid snapping warped Parker's internal intervals (`12.5%` jagged reversals), choppy sine-organ audio. |
| **Iteration #2** | 4-Bar Sawtooth-Arch + 8-Stage Sub-Bar Functional Viterbi Lattice (`0%` verbatim) | Un-warped verbatim anchors (`25%`) + Harmonic-Sequence Extrapolation | **Verdict:** #2 sounded better only towards the end (Choruses 5–6); lines still incomplete & disconnected; #1 didn't hear changes; #2 barely heard changes at start. **Causes:** Bar-4/8/12 mid-sentence guillotine cut off phrases before every `V7`; `572` (`13.4%`) Omnibook written-head bars contaminated early choruses; Blues `I7/IV7` contaminated `Fmaj7` (`MAJ`); piano comping played natural `9` over `V7b9`. |
| **Iteration #3 (Current HEAD)** | **Approach A:** Head-filtered 6-Function **Target-Locked Guide-Tone Wave Lattice + Cross-Cadence Sentence Resolution** (`100.0%` half-bar chord spelling, `94.4%` phrase completeness, `0.0%` jagged reversals, `1.4%` verbatim) | **Approach B:** Head-filtered **Target-Locked Improvised Verbatim Pillars (`22.2%`) + Decompiled Pole-to-Pole Bebop Guide-Tone & Enclosure Compiler (`77.8%`)** (`100.0%` phrase completeness, `100.0%` strong-beat concordance, `0` avoid clashes, `97.4%` chord spelling) | **Upgrades:** Stripped `572` written-head bars (`3,688` pure improvised bars), enforced exact historical target locking (`p_0 + delta_target == next_p_0`), cross-cadence sentences landing on sustained `1.25b–1.75b` target chord tones + over-the-barline `V7` pickups, and Bud Powell voice-led `b9`/`b5` piano comping. Ready for practitioner listening evaluation. |
