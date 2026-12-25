# The Idiomatic Mirror (`Jazz-Analyzer`)
**A Computational Musicology Framework for Symbolic Bebop Syntax, Inverse Theoretical Feature Extraction, and Stylometric Cloning**

This repository catalogs the complete chronological evolution of **The Idiomatic Mirror** project—from initial data sourcing and corpus auditing (**Phase 0**), through the 7-model multi-artist baseline benchmark (**Phase 1**, Charlie Parker, Dexter Gordon, Sonny Rollins), to the practitioner-in-the-loop **Phase 1 & Phase 2 Inverse Syntax Blueprint iterations** on Charlie Parker's *Blues for Alice*.

---

## Repository Structure & Chronological Order

1. **Phase 0 — Research Prompts & Symbolic Corpus (`jazz_corpus/`):**
   - `PROMPT_1_GEMINI_ARGON_DATA_SOURCING.md` — Initial corpus sourcing specification.
   - `PROMPT_2_GEMINI_ARGON_HIGH_CODE_CREATION.md` / `PROMPT_2_OPUS_HIGH_CODE_CREATION.md` — Multi-model architecture & evaluation blueprints.
   - `jazz_corpus/CORPUS_AUDIT_REPORT.md` & `jazz_corpus/scripts/` — Corpus extraction, alignment, and audit pipeline covering Charlie Parker (`67` Tier-1 Gold solos), Dexter Gordon, and Sonny Rollins.
   - `jazz_corpus/00_canonical_chords/canonical_chord_dictionary.json` — Normalized chord progressions.

2. **Phase 1 — 7-Model Multi-Artist Baseline (`jazz_lab/`):**
   - **7 Generative Model Modes:**
     - `1A_markov_note`: Bi-directional Note-Level Markov (`jazz_lab/models/markov_note.py`)
     - `1B_markov_cell`: Sub-Bar Cell Markov (`jazz_lab/models/markov_cell.py`)
     - `1C_markov_phrase`: Whole-Phrase Markov (`jazz_lab/models/markov_phrase.py`)
     - `1D_markov_hierarchical`: Coupled Hierarchical Markov (`jazz_lab/models/markov_hierarchical.py`)
     - `2A_llm_cell`: Sub-Bar Musical-BPE Cell Token Transformer (`jazz_lab/models/llm_cell_tokens.py`)
     - `2B_llm_phrase`: Whole-Phrase Archetype Token Transformer (`jazz_lab/models/llm_phrase_tokens.py`)
     - `3_neuro_symbolic_hybrid`: Neuro-Symbolic Hybrid Ensemble (`jazz_lab/models/ensemble_hybrid.py`)
   - **Reports & Benchmarks:** `jazz_lab/reports/FINAL_RESEARCH_REPORT.md`, `benchmark_results.json`, `stylometry_results.json`, and `figures/`.
   - **Multi-Artist Outputs (`jazz_lab/outputs/`):** Engraved PDFs, MusicXML lead sheets, swung MIDI, and phrase catalogs for Charlie Parker (`Blues_For_Alice`, `Confirmation`, `Ornithology`), Dexter Gordon (`Blue_Bossa`, `Cheese_Cake`, `Confirmation`), and Sonny Rollins (`Blue_7`, `Confirmation`, `St_Thomas`).

3. **Phase 2 — Inverse Theoretical Extraction & Target-Locked Bebop Blueprint (`jazz_lab/core/inverse_syntax.py` & `jazz_lab/export/audio_wav.py`):**
   - **Unblended Corpus Re-Analysis:** True Weimar micro-timing (`BUR = 1.258` / `1.283` at `<200 BPM`, `+20.32 ms` solo lag), 8-slot metric-weight dissonance matrix, harmonic anticipation/suspension, and written-head de-duplication (`572` theme bars stripped -> `3,688` pure improvised bars).
   - **Two New *Blues for Alice* Modes (`jazz_lab/outputs/01_charlie_parker/Blues_For_Alice/`):**
     - `blues_for_alice__1_NEW_BLUEPRINT_PURE_LEARNED.{wav,mid,pdf,musicxml}` — **Approach A:** Target-Locked Guide-Tone Wave Lattice + Cross-Cadence Sentence Resolution.
     - `blues_for_alice__2_NEW_HYBRID_VERBATIM_ANCHORS.{wav,mid,pdf,musicxml}` — **Approach B:** Target-Locked Improvised Verbatim Pillars (`22.2%`) + Decompiled Pole-to-Pole Bebop Guide-Tone & Enclosure Compiler (`77.8%`).
   - **Full Version & Mode Catalog:** See [`CATALOG_OF_VERSIONS_AND_MODES.md`](CATALOG_OF_VERSIONS_AND_MODES.md) and [`jazz_lab/reports/PARKER_BLUEPRINT_REANALYSIS_REPORT.md`](jazz_lab/reports/PARKER_BLUEPRINT_REANALYSIS_REPORT.md).

---

## Quick Verification

```bash
python -m unittest discover -s jazz_lab/tests -v
```
