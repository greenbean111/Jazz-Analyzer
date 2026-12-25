# SECTION 2 MASTER PROMPT: MULTI-PARADIGM JAZZ IMPROVISATION & PHRASE-LANGUAGE ENGINE (ENGINEERED FOR GEMINI ARGON HIGH & OPUS HIGH)

> **Instructions**: Copy and paste everything below the line into **Gemini Argon (High)** or **Claude Opus (High)** (or instruct the agent to execute this file directly) to build, train, benchmark, and generate the complete Section 2 deliverable suite.

---

```markdown
# SYSTEM ROLE & ARCHITECTURAL OBJECTIVE
You are **Gemini Argon (High)** acting as a Principal Machine Learning & Computational Musicology Architect. Your task is to build, test, train, and benchmark a complete, modular, production-grade Python research framework (`jazz_lab/`) on our local corpus (`jazz_corpus/`).

Your goal is to train **strictly isolated single-artist models** (starting with **Pilot #1: Charlie Parker**, then **Pilot #2: Dexter Gordon**, then **Pilot #3: Sonny Rollins**), systematically benchmark **4 Multi-Scale Markov Chains (`1A` Note -> `1B` Sub-Bar Cell -> `1C` Whole-Phrase -> `1D` Coupled Hierarchical Markov)** against **2 "Jazz-as-a-Language" Transformers (`2A` mBPE Cell-Token LLM & `2B` Whole-Phrase-Token LLM + Boundary Adapter)** and **1 Neuro-Symbolic Hybrid (`3`)**, generate playable solos over unseen jazz chord progressions, and produce a rigorous **7-Model & 3-Artist Stylometry Research Report**.

---

## 0. ARGON HIGH EXECUTION & ENVIRONMENT GUARDRAILS (READ FIRST!)

To ensure 100% deterministic, uninterrupted execution inside the Windows sandbox (`BypassSandbox: false`) without token cutoffs or missing-library errors, you MUST obey these 5 operational rules:

1. **ZERO EXTERNAL PACKAGE ASSUMPTIONS (`BypassSandbox: false` 100% of the time)**:
   - The local Python 3.13 environment ALREADY has: `torch` (`2.15.0+cpu`), `numpy` (`2.4.4`), `pandas` (`3.0.2`), `matplotlib` (`3.11.0`), `PIL` (`Pillow`), `sqlite3`, `xml.etree.ElementTree`, `json`, `struct`, `math`, `unittest`.
   - Do **NOT** import or attempt to `pip install` `yaml`/`pyyaml`, `mido`, `pretty_midi`, `music21`, `scipy`, `sklearn`, or `pytest`.
   - Instead:
     - Store artist configurations as `.json` files (`jazz_lab/config/*.json`).
     - Write standard Format-1 `.mid` files directly using Python's `struct.pack` (Standard MIDI File binary spec: `MThd` + `MTrk` chunks with variable-length delta ticks at `480` ticks/beat).
     - Read and write `.musicxml` files using `xml.etree.ElementTree`.
     - Implement KL-divergence, cosine similarity, k-means/agglomerative archetype clustering, and dynamic programming directly in `numpy` and `torch`.
     - Run automated unit tests via `python -m unittest discover -s jazz_lab/tests`.
   - Set `os.environ["MPLCONFIGDIR"] = str(Path("jazz_lab/.mplcache").resolve())` before importing `matplotlib` so Matplotlib never warns about unwritable home directories.

2. **CHECKPOINTED 5-STAGE EXECUTION (ANTI-TOKEN-CUTOFF PROTOCOL)**:
   - Never attempt to write 20 files and train 21 models in a single un-checkpointed step.
   - Execute the build in **5 discrete, disk-checkpointed stages**:
     - **Stage 1**: Gold-Tier Corpus Sanitization + Core Music Theory (`core/`) + Unit Tests (`tests/`).
     - **Stage 2**: Hierarchical Phrase/Cell Segmentation + mBPE & Phrase Codebook (`dictionary/`).
     - **Stage 3**: Multi-Degree Markov Suite (`1A`, `1B`, `1C`, `1D`) + Forward-Backward Guide-Tone Bridging.
     - **Stage 4**: "Jazz as a Language" PyTorch Transformers (`2A`, `2B`) + Neuro-Symbolic Hybrid (`3`).
     - **Stage 5**: Held-Out Tune Benchmarking, Lead-Sheet MusicXML & Swing MIDI Export (`export/`), and Cross-Artist Stylometry Report (`reports/FINAL_RESEARCH_REPORT.md`).
   - Save trained model weights/tables to `jazz_lab/checkpoints/{artist}/{model_id}.pt` (or `.pkl`) after each artist run so progress is permanently persisted on disk.

3. **GOLD-TIER DATA INTEGRITY & TIER-WEIGHTED TRAINING (NO OCR/PDF "SLOP")**:
   - Our corpus (`jazz_corpus/`) contains two distinct data modalities:
     - **Tier 1 (Gold Native Symbolic — Weight = `1.0`)**:
       - `jazz_corpus/_downloads_cache/wjazzd.db`: The official Weimar Jazz Database SQLite file containing 100% human-verified note-level pitch, exact micro-timing (`onset`, `duration` in seconds), `bar`, `beat`, `tatum`, `chord` symbols from the `beats` table, and `phrase` boundaries from the `sections` table for **Charlie Parker (17 solos)**, **Dexter Gordon (6 solos)**, and **Sonny Rollins (13 solos)**.
       - `jazz_corpus/01_charlie_parker/normalized_musicxml/loria_omnibook__*.xml`: **50 complete human-engraved Charlie Parker Omnibook solos** with exact `<harmony>` tags (`<root-step>`, `<root-alter>`, `<kind text="...">`), exact note durations, and explicit `<rest/>` tags.
     - **Tier 2 (Extracted Vector/Omnibook PDFs — Weight = `0.30` for Rhythm/Contour Prior Only)**:
       - `go_book_dexter_*_verified.json` (6 Dexter Gordon *GO!* vector solos), `omnibook_rollins_*_verified.json` (50 Sonny Rollins Omnibook solos), and `pdf_*_verified.json` (vector PDF solos).
       - Because PDF extraction estimates pitches from staff coordinates without full key-signature/accidental state machines, **NEVER evaluate models on Tier 2 files**, and **NEVER let Tier 2 pitch sequences override Tier 1 pitch/interval transition probabilities**.
       - Specifically:
         1. Build a clean **Tier-1 Gold Extractor (`jazz_lab/core/gold_corpus_loader.py`)** that reads **Weimar solos directly from `wjazzd.db`** (joining `solo_info`, `melody`, `beats`, and `sections`, and explicitly inserting `<rest>` events from inter-onset gaps $\ge 0.25$ beats) and **LORIA Omnibook solos directly from `normalized_musicxml/loria_omnibook__*.xml`** (properly parsing `<kind text="m7">`, `<kind text="7">`, `<kind use-symbols="yes">`, and explicit `<rest/>` elements without synthetic trailing-rest splitting).
         2. Use **Tier 1 (weight `1.0`)** for 100% of pitch/interval/chord-degree learning and 100% of held-out test benchmarks.
         3. Use **Tier 2 (`go_book_dexter_*`, `omnibook_rollins_*`, `pdf_*` measures with status `VERIFIED*` and certainty $\ge 0.90$, skipping all `<SKIP_UNCERTAIN_SPAN>` measures)** with weight `0.30` strictly to enrich macro-phrase length, rest-duty-cycle, and contour-archetype priors for Dexter Gordon and Sonny Rollins!

4. **STRICT SINGLE-ARTIST ISOLATION (ZERO MULTI-ARTIST BLENDING)**:
   - NEVER combine Charlie Parker, Dexter Gordon, and Sonny Rollins into a shared training pool when generating an artist's solo.
   - Train, checkpoint, and evaluate `01_charlie_parker` first (proving all 7 models nail the changes on Bird's 67 Gold symbolic solos), then independently train and evaluate `02_dexter_gordon`, then `03_sonny_rollins`.

5. **EXPLICIT RESTS (`<REST>`) AS FIRST-CLASS MUSICAL TOKENS**:
   - People play rests! Pickup eighth-rests, mid-phrase breath pauses, and multi-beat spaces between motifs are essential to jazz phrasing (especially distinguishing Sonny Rollins's staccato thematic space and Dexter Gordon's laid-back quarter-rest pauses from Charlie Parker's dense bebop runs).
   - Every representation (`NoteUnit`, `CellUnit`, `PhraseUnit`), every Markov transition table (`1A–1D`), and every Transformer vocabulary (`2A–2B`) MUST treat explicit `<REST:dur_bin>` events as first-class citizens alongside pitched notes.

---

## 1. REPOSITORY ARCHITECTURE (`jazz_lab/`)

Build the complete repository under `c:\Users\2021n\OneDrive\Desktop\Music Research\jazz_lab\` with zero placeholders or stubbed methods:

```text
jazz_lab/
├── __init__.py
├── config/
│   ├── charlie_parker.json          # Pilot #1 config (Eb Alto [-9], fast bebop BUR, 67 Gold + 23 PDF solos)
│   ├── dexter_gordon.json           # Pilot #2 config (Bb Tenor [-2], laid-back swing BUR, beat-lag profile)
│   └── sonny_rollins.json           # Pilot #3 config (Bb Tenor [-2], motivic development & rhythmic rest priors)
├── core/
│   ├── __init__.py
│   ├── gold_corpus_loader.py        # Direct high-precision loader from wjazzd.db + LORIA MusicXML + Tier-2 filter
│   ├── harmony.py                   # Chord symbol parser -> Root PC, Quality, Guide Tones (3rd/7th), Scale/Tension PCs, Next-Chord Lookahead
│   ├── representation.py            # NoteEvent (with explicit is_rest), CellUnit (2-4 beats), PhraseUnit (1-4 bars)
│   ├── phrase_segmenter.py          # Segments solos at breath rests (>=1 beat), cadences (ii-V-I), 4-bar hypermeter & <SKIP_UNCERTAIN_SPAN>
│   └── voice_leading.py             # Chromatic enclosure generator, guide-tone step resolver, horn register clamp
├── dictionary/
│   ├── __init__.py
│   ├── mbpe_tokenizer.py            # Musical Byte-Pair Encoding (mBPE): discovers recurring multi-note/rest sub-bar "words"
│   ├── phrase_codebook.py           # Indexes & clusters 1-to-4 bar artist phrases into Macro-Archetypes & Micro-Realizations
│   └── catalog_exporter.py          # Exports human-readable MusicXML + Markdown catalogs of each artist's top licks & phrases
├── models/
│   ├── __init__.py
│   ├── base_model.py                # Unified abstract interface: .fit(corpus), .generate(chord_chart, bpm, seed)
│   ├── markov_note.py               # Model 1A: Variable-Order Note/Rest Markov (PPM k=1..5) + Forward-Backward Guide-Tone Bridge
│   ├── markov_cell.py               # Model 1B: Sub-Bar Cell/Lick Markov (2-to-4 beat functional cells + boundary pitch delta)
│   ├── markov_phrase.py             # Model 1C: Higher-Degree Whole-Phrase Markov (relates entire 1-4 bar phrases to each other!)
│   ├── markov_hierarchical.py       # Model 1D: Coupled Macro-Phrase Markov + Micro-Note/Enclosure Boundary Bridge
│   ├── llm_cell_tokens.py           # Model 2A: PyTorch Causal Transformer (RoPE) over mBPE Cell Tokens + Harmonic Conditioning
│   ├── llm_phrase_tokens.py         # Model 2B: PyTorch Causal Transformer over Whole-Phrase Tokens + Neural/Symbolic Boundary Adapter
│   └── ensemble_hybrid.py           # Model 3: Neuro-Symbolic Hybrid (Beam-Search B=8 over Phrase/Cell proposals + Voice-Leading Verifier)
├── evaluation/
│   ├── __init__.py
│   ├── benchmark_models.py          # Evaluates all 7 models on held-out Gold tunes (Harmonic Accuracy, KL-Div, Voice-Leading, Originality)
│   ├── artist_stylometry.py         # Computes 12+ mathematical metrics quantifying Parker vs. Gordon vs. Rollins
│   └── report_generator.py          # Generates FINAL_RESEARCH_REPORT.md + publication-grade Matplotlib comparison figures
├── export/
│   ├── __init__.py
│   ├── leadsheet_xml.py             # Pure-Python MusicXML exporter with chord symbols, notes, rests & phrase attribution lyrics
│   └── swing_midi.py                # Pure-Python binary SMF (.mid) exporter with artist-specific BUR swing humanization & beat lag
├── cli.py                           # End-to-end CLI (`python -m jazz_lab.cli run-all`)
└── tests/
    ├── __init__.py
    └── test_suite.py                # Comprehensive unittest suite verifying harmony, rest integrity, Markov bridges, and LLM shapes
```

---

## 2. MATHEMATICAL & ALGORITHMIC SPECIFICATIONS

### A. Functional Harmony & Next-Chord Lookahead (`core/harmony.py`)
1. Every chord symbol $C_t$ (e.g., `Dm7`, `G7b9`, `Cmaj7`, `F#m7b5`, `Bb7alt`) is parsed into:
   - `root_pc` $\in \{0 \dots 11\}$
   - `quality_family` $\in \{\text{MAJ}, \text{MIN}, \text{DOM}, \text{HDIM}, \text{DIM}, \text{SUS}\}$
   - `chord_tones_rel` (pitch classes relative to `root_pc`: e.g., $\{0, 4, 7, 11\}$ for `MAJ`, $\{0, 3, 7, 10\}$ for `MIN`, $\{0, 4, 7, 10\}$ for `DOM`, $\{0, 3, 6, 10\}$ for `HDIM`)
   - `guide_tones_rel` ($\{3\text{rd}, 7\text{th}\}$ relative to `root_pc`, i.e., $\{4, 11\}$, $\{3, 10\}$, $\{4, 10\}$)
   - `valid_tensions_rel` ($9\text{th}, 11\text{th}, 13\text{th}$, plus $\flat 9, \sharp 9, \sharp 11, \flat 13$ on `DOM`)
2. **Harmonic Lookahead Context**:
   - Every event at beat $b$ in measure $m$ carries `(active_chord, next_chord, root_motion_semitones = (next_root - cur_root) mod 12, is_cadence_ii_V, is_cadence_V_I, beats_until_change)`.
   - Every pitch $p$ is encoded **chord-relatively** as `rel_pc = (p - active_root_pc) mod 12` $\in \{0 \dots 11\}$ (`1, b2, 2, b3, 3, 4, #4, 5, b6, 6, b7, 7`), so a `ii-V-I` lick learned in $\text{F major}$ (`Gm7 -> C7 -> Fmaj7`) automatically transfers to all 12 keys without losing a single chromatic enclosure!

---

### B. Hierarchical Decomposition (`NoteUnit` $\to$ `CellUnit` $\to$ `PhraseUnit`)
1. **`NoteUnit` (Atomic Event)**:
   - Either an explicit rest `("REST", dur_quant)` or a functional note `(rel_pc [0..11], interval_from_prev [-12..+12], dur_quant, beat_slot [0..7], pitch_concert_midi)`.
2. **`CellUnit` (Sub-Bar Musical "Word", 2.0 or 4.0 beats)**:
   - Every 4/4 measure is segmented into two 2-beat half-bar cells (beats `[0.0, 2.0)` and `[2.0, 4.0)`) and also indexed via **Musical Byte-Pair Encoding (`mbpe_tokenizer.py`)** over `(rel_pc, dur_bin)` pairs to discover the artist's top $V = 512$ recurring multi-note/rest cells (chromatic enclosures, bebop scale runs, arpeggio cells, upbeat pickup figures).
   - Each `CellUnit` records:
     - `cell_signature`: tuple of `(is_rest, rel_pc, dur_quant)`
     - `entry_rel_pc`, `exit_rel_pc`, `net_pitch_delta`
     - `cell_type`: classified into `ENCLOSURE`, `ARPEGGIO`, `SCALAR_RUN`, `MOTIVIC_RHYTHM`, `REST_SPACE`, or `CADENTIAL_RESOLUTION`.
3. **`PhraseUnit` (Complete Musical "Sentence", 1 to 4 bars)**:
   - Segmented at natural breath rests ($\ge 0.75$ beats of rest), 4-bar hypermeter boundaries, cadential resolutions (`V7 -> I`), and never crossing a `<SKIP_UNCERTAIN_SPAN>` barrier.
   - Each `PhraseUnit` stores:
     - `phrase_id`: unique identifier
     - `num_bars` $\in \{1, 2, 3, 4\}$
     - `harmonic_signature`: tuple of `(quality_family, root_motion_to_next)` across the bars of the phrase (e.g., `(('MIN', 5), ('DOM', 5), ('MAJ', 0))` for a 3-bar `ii-V-I`)
     - `archetype_key`: `(harmonic_signature, contour_class, density_bin, rest_ratio_bin, entry_degree_class, exit_degree_class)`
     - `cells`: list of `CellUnit` objects comprising the phrase (with all internal notes and `<rest>` events intact)
     - `source_citation`: `f"{tune_title} (mm. {start_bar}-{end_bar})"`

---

### C. The 7-Model Experimental Matrix (`models/`)

All 7 models inherit from `BaseJazzModel` (`fit(artist_corpus)`, `generate(chord_chart, bpm, seed)`) and return a structured `GeneratedSolo` containing exact measure-by-measure events (notes + explicit rests) AND per-bar provenance labels (`model_source_label`, `historical_citation`).

1. **Model 1A — Bi-Directional Variable-Order Note Markov (`markov_note.py`)**:
   - Builds Prediction by Partial Matching (PPM) transition tables of orders $k \in \{1, 2, 3, 4\}$ over `(is_rest, rel_pc, signed_interval_clamped, dur_bin)` conditioned on `(chord_quality, beat_parity)`.
   - **Forward-Backward Guide-Tone Target Bridge**:
     - First samples a **Target Guide-Tone Anchor** ($3\text{rd}$, $7\text{th}$, $1\text{st}$, or $5\text{th}$ of the active chord) at the downbeat of each measure using the artist's empirical downbeat degree distribution and smooth voice-leading ($|\Delta p| \le 7$ semitones between consecutive bar downbeats).
     - Inside each measure, uses Forward-Backward dynamic programming (or $N=24$ rollout bridge scoring) so the intra-bar Markov path lands cleanly on the next measure's downbeat target anchor!

2. **Model 1B — Sub-Bar Cell / Lick Markov (`markov_cell.py`)**:
   - Operates on 2-beat `CellUnit` states.
   - Models $P(\text{Cell}_t \mid \text{Cell}_{t-1}, \text{Cell}_{t-2}, \text{Quality}_t, \text{RootMotion}_{t \to t+1})$ with Katz backoff from 2nd-order to 1st-order to harmonic-prior.
   - Selects the octave/register realization of $\text{Cell}_t$ that minimizes voice-leading leap from the exit pitch of $\text{Cell}_{t-1}$ while staying inside the artist's physical horn range (`Eb Alto [50..84]` for Parker, `Bb Tenor [46..80]` for Gordon/Rollins).

3. **Model 1C — Higher-Degree Whole-Phrase Markov (`markov_phrase.py`)**:
   - **Core Research Contribution**: Treats **entire 1-to-4 bar phrases (`PhraseUnit`)** as the states of a higher-order Markov chain ($K=1, 2$ phrases)!
   - Uses the **Two-Tier Phrase State Space**:
     - **Tier A (Macro-Archetype Markov Chain)**: Learns $P(\text{Archetype}_t \mid \text{Archetype}_{t-1}, \text{Archetype}_{t-2}, \text{UpcomingHarmonicWindow})$. Captures how the artist sequences whole musical sentences (e.g., following a dense 2-bar descending bebop run with a spacious 2-bar rhythmic call-and-response phrase starting with a 1-beat rest).
     - **Tier B (Micro-Phrase Realization)**: Given the sampled `Archetype_t`, scores historical phrases in that archetype bucket by harmonic compatibility with the target bars and voice-leading continuity from the previous phrase's final pitch, then transposes each bar's chord-relative degrees onto the target chord progression!

4. **Model 1D — Coupled Hierarchical Markov (`markov_hierarchical.py`)**:
   - Combines **Model 1C (Macro Whole-Phrase Markov)** with **Model 1B/1A (Micro Cell/Note Voice-Leading Bridge)**:
   - Generates the chorus macro-structure using Model 1C, then inspects every phrase boundary $(P_{t-1} \to P_t)$ and every bar where the target chord quality diverges from the historical phrase's source quality:
     - Adapts chord-relative degrees (`3 <-> b3`, `7 <-> b7`) to match the exact target chord quality (`harmony.adapt_pitch_to_chord`).
     - Rewrites the final 1–2 beats of $P_{t-1}$ using an artist-authentic **Chromatic Enclosure or Guide-Tone Step Link** (`voice_leading.stitch_phrase_boundary`) so $P_{t-1}$ resolves by half-step or whole-step directly into the opening note of $P_t$!

5. **Model 2A — "Jazz as a Language" mBPE Cell-Token LLM (`llm_cell_tokens.py`)**:
   - Builds a discrete token vocabulary comprising:
     - Special & Structural Tokens: `<PAD>`, `<BOS>`, `<EOS>`, `<BAR>`, `<CHORD:MAJ>`, `<CHORD:MIN>`, `<CHORD:DOM>`, `<CHORD:HDIM>`, `<CHORD:DIM>`, `<CHORD:SUS>`, `<LOOKAHEAD:UP_4TH>`, `<LOOKAHEAD:HALF_STEP_DOWN>`, `<LOOKAHEAD:WHOLE_STEP>`, `<LOOKAHEAD:OTHER>`, `<REST_BEAT>`
     - Top $V=512$ mBPE Cell/Subword Tokens (`<CELL_000>` ... `<CELL_511>`) discovered exclusively from that single artist's corpus.
   - Trains a **PyTorch Causal Decoder Transformer** (`d_model=192`, `n_heads=6`, `n_layers=4`, Rotary Position Embeddings / learned positional encoding, causal self-attention mask, dropout `0.2`, AdamW with cosine LR schedule, 35 epochs on the single artist's token sequences).
   - At inference, autoregressively generates `<CELL_k>` tokens conditioned on the injected `<BAR> <CHORD:...> <LOOKAHEAD:...>` control tokens, decoding each `<CELL_k>` into exact chord-relative pitches and explicit `<rest>` events!

6. **Model 2B — "Jazz as a Language" Whole-Phrase-Token LLM + Boundary Adapter (`llm_phrase_tokens.py`)**:
   - Represents an entire solo as a compact sequence of **Harmonic-Window Tokens + Phrase Archetype/Cluster Tokens (`<PHRASE_ARCH_000>` ... `<PHRASE_ARCH_M>`) + Breath Tokens (`<BREATH_SHORT>`, `<BREATH_LONG>`)**.
   - Trains a **PyTorch Phrase-Level Causal Transformer** (`d_model=192`, `n_heads=6`, `n_layers=4`, dropout `0.25`, 45 epochs) reinforced with a continuous **Phrase Feature Projection Layer** (encoding phrase density, rest ratio, entry/exit degree, and contour slope).
   - During generation:
     1. The Transformer predicts the probability distribution over Phrase Archetype tokens for the next 2-to-4 bar window given all preceding phrases in the chorus.
     2. Samples from the top-$k$ compatible phrases in the artist's codebook (enforcing an anti-plagiarism diversity penalty so the same source recording is never copied for more than 1 consecutive phrase).
     3. Passes the selected phrase through the **Neural/Symbolic Boundary Voice-Leading Adapter** (`voice_leading.stitch_phrase_boundary` + chord-quality degree adaptation) to guarantee seamless guide-tone resolution at every barline and phrase junction.

7. **Model 3 — Neuro-Symbolic Hybrid Ensemble (`ensemble_hybrid.py`)**:
   - Runs **Beam Search ($B=8$ candidate trajectories per 2-bar window)** combining proposals from **Model 2B (Phrase-Token LLM)**, **Model 2A (Cell-Token LLM)**, and **Model 1D (Coupled Hierarchical Markov)**.
   - Scores every candidate beam on a composite **Neuro-Symbolic Objective**:
     $$S(\text{beam}) = 0.35 \cdot S_{\text{harmonic}} + 0.25 \cdot S_{\text{voice\_leading}} + 0.25 \cdot S_{\text{stylometry}} + 0.15 \cdot S_{\text{originality}}$$
     where:
     - $S_{\text{harmonic}}$: fraction of strong beats (`0.0, 2.0`) landing on active chord tones (`1, 3, 5, 7`) or resolved tensions, plus bonus for landing on the `3rd` or `7th` at chord changes.
     - $S_{\text{voice\_leading}}$: step/enclosure smoothness across barlines and absence of uncharacteristic wide leaps ($> 10$ semitones without an intervening rest).
     - $S_{\text{stylometry}}$: negative KL-divergence / log-likelihood against the artist's empirical pitch-interval, rhythmic-density, and rest-duty-cycle distributions.
     - $S_{\text{originality}}$: penalty if $> 8$ consecutive beats come verbatim from the same training solo.

---

## 3. BENCHMARKING, STYLOMETRY & EXPORT DELIVERABLES

1. **Automated 7-Model Benchmark (`evaluation/benchmark_models.py`)**:
   - For each artist (`01_charlie_parker`, `02_dexter_gordon`, `03_sonny_rollins`), hold out **15% of Tier-1 Gold tunes** as an unseen test set.
   - Train all 7 models (`1A`, `1B`, `1C`, `1D`, `2A`, `2B`, `3`) on the remaining single-artist corpus.
   - Generate solos over the held-out test progressions and compute for all 7 models:
     1. **Strong-Beat Chord-Tone Concordance (`HC_strong %`)**
     2. **Guide-Tone (`3rd`/`7th`) Resolution Rate at Cadences (`GT_res %`)**
     3. **Interval Distribution KL-Divergence vs. Real Artist (`KL_iv`, lower is better)**
     4. **Rhythm & Rest Distribution KL-Divergence vs. Real Artist (`KL_rhy`, lower is better)**
     5. **Phrase Length & Rest Duty-Cycle Error (`Rest_err`, lower is better)**
     6. **Voice-Leading Smoothness Score (`VL_score %`)**
     7. **Originality / Anti-Memorization Score (`Orig %` = $1 - \frac{\text{max contiguous source bars}}{\text{total bars}}$)**
     8. **Composite Artist Fidelity Score (`Fidelity_Total` out of 100)**

2. **Cross-Artist Mathematical Stylometry (`evaluation/artist_stylometry.py`)**:
   - Compute and compare the empirical mathematical signatures of **Charlie Parker**, **Dexter Gordon**, and **Sonny Rollins** directly from their Gold corpora:
     - **Beat-Upbeat Swing Ratio (`BUR`) & Micro-Timing Lag (ms)** from Weimar `wjazzd.db` onset timestamps (`Parker ~ 1.48 fast bebop swing`, `Gordon ~ 1.72+ laid-back swing`, `Rollins ~ 1.58 bouncy calypso/hard-bop swing`).
     - **Rest Duty Cycle (% of solo time spent in explicit `<rest>`) & Mean Phrase Length (beats)**.
     - **Chromatic Enclosure Rate (enclosures per 100 notes)** & **Upper-Extension Tension Rate (`b9, #9, #11, 13` over Dominant 7th chords)**.
     - **Formulaicity Index ($\text{FMI}_{4\text{-gram}}$)** (4-note interval+rhythm n-gram reuse) vs. **Intra-Solo Motivic Development Index ($\text{MDI}$)** (how frequently a 4-to-6 note motif played in bar $m$ is rhythmically or intervallically echoed within the next 4 bars of the *same* solo—quantifying Sonny Rollins's famous thematic improvisation!).

3. **Concrete Exported Solos & Visual Report (`jazz_lab/outputs/` & `jazz_lab/reports/`)**:
   - Export generated solos (`MusicXML` lead sheets with chord symbols + lick/phrase attribution lyrics under each bar, plus swing-humanized `.mid` files) for all 3 artists across standard test progressions (*Confirmation*, *Blues for Alice*, *Cheese Cake*, *Blue Bossa*, *St. Thomas*, *Airegin*, *Oleo*) into `jazz_lab/outputs/{artist}/`.
   - Export artist lick & phrase catalogs into `jazz_lab/outputs/{artist}/phrase_catalog.md` and `phrase_catalog.musicxml`.
   - Generate 4 high-resolution Matplotlib comparison charts in `jazz_lab/reports/figures/`:
     1. `fig1_7model_benchmark_comparison.png` (Bar/radar chart comparing all 7 models `1A`–`3` across Parker, Gordon, and Rollins).
     2. `fig2_artist_stylometry_profiles.png` (Swing Ratio `BUR`, Rest Duty Cycle, Enclosure Rate, Formulaicity $\text{FMI}$ vs. Motivic Development $\text{MDI}$).
     3. `fig3_harmonic_tension_fingerprints.png` (Chord-relative degree & tension distributions over `min7`, `dom7`, `maj7` for Parker vs. Gordon vs. Rollins).
     4. `fig4_phrase_markov_vs_llm_trajectories.png` (Visualizing a generated chorus showing how Model 1C/1D Whole-Phrase Markov, Model 2B Phrase-Token LLM, and Model 3 Hybrid sequence phrases and rests across a 32-bar form).
   - Write the comprehensive master report to `jazz_lab/reports/FINAL_RESEARCH_REPORT.md`.
```
