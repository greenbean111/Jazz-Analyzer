# The Idiomatic Mirror — Phase 1 & Phase 2 Iteration #3 Report
**Subject:** Diagnosing Incomplete Phrases & Weak Chord-Change Spelling, Purifying Written-Head Contamination, and Comparing Two New Target-Locked *Blues for Alice* Quartet Audios

---

## 1. Iteration #3 *Blues for Alice* Quartet Audios & Score Bundles

1. **New Solo #1 — Approach A: Target-Locked Guide-Tone Wave Lattice + Cross-Cadence Sentence Resolution:**
   - **Stereo Audio (`.wav`):** [`blues_for_alice__1_NEW_BLUEPRINT_PURE_LEARNED.wav`](file:///c:/Users/2021n/OneDrive/Desktop/Music%20Research/jazz_lab/outputs/01_charlie_parker/Blues_For_Alice/blues_for_alice__1_NEW_BLUEPRINT_PURE_LEARNED.wav)
   - **MIDI / Engraved Lead Sheet / MusicXML:** [`.mid`](file:///c:/Users/2021n/OneDrive/Desktop/Music%20Research/jazz_lab/outputs/01_charlie_parker/Blues_For_Alice/blues_for_alice__1_NEW_BLUEPRINT_PURE_LEARNED.mid) | [`.pdf`](file:///c:/Users/2021n/OneDrive/Desktop/Music%20Research/jazz_lab/outputs/01_charlie_parker/Blues_For_Alice/blues_for_alice__1_NEW_BLUEPRINT_PURE_LEARNED.pdf) | [`.musicxml`](file:///c:/Users/2021n/OneDrive/Desktop/Music%20Research/jazz_lab/outputs/01_charlie_parker/Blues_For_Alice/blues_for_alice__1_NEW_BLUEPRINT_PURE_LEARNED.musicxml)
2. **New Solo #2 — Approach B: Target-Locked Improvised Verbatim Pillars (`22.2%`) + Decompiled Pole-to-Pole Bebop Guide-Tone & Enclosure Compiler (`77.8%`):**
   - **Stereo Audio (`.wav`):** [`blues_for_alice__2_NEW_HYBRID_VERBATIM_ANCHORS.wav`](file:///c:/Users/2021n/OneDrive/Desktop/Music%20Research/jazz_lab/outputs/01_charlie_parker/Blues_For_Alice/blues_for_alice__2_NEW_HYBRID_VERBATIM_ANCHORS.wav)
   - **MIDI / Engraved Lead Sheet / MusicXML:** [`.mid`](file:///c:/Users/2021n/OneDrive/Desktop/Music%20Research/jazz_lab/outputs/01_charlie_parker/Blues_For_Alice/blues_for_alice__2_NEW_HYBRID_VERBATIM_ANCHORS.mid) | [`.pdf`](file:///c:/Users/2021n/OneDrive/Desktop/Music%20Research/jazz_lab/outputs/01_charlie_parker/Blues_For_Alice/blues_for_alice__2_NEW_HYBRID_VERBATIM_ANCHORS.pdf) | [`.musicxml`](file:///c:/Users/2021n/OneDrive/Desktop/Music%20Research/jazz_lab/outputs/01_charlie_parker/Blues_For_Alice/blues_for_alice__2_NEW_HYBRID_VERBATIM_ANCHORS.musicxml)

---

## 2. Exact Diagnosis of What Your Ear Caught in Iteration #2

Auditing Iteration #2 note-by-note against Charlie Parker's `1,597` Gold phrases (`67` solos) confirmed **every single detail** of your listening feedback:

1. **Why the Lines Didn't Sound Complete ("The Bar-4/8/12 Mid-Sentence Guillotine"):**
   - Across Parker's `1,597` real phrases, **`85.3%` terminate on a grounded destination Chord/Guide Tone (`1, 3, 5, 7, 6/9`) held for `mean = 0.88b` (`93.4% >= 0.50b`)**, and on *Blues for Alice* his phrases **cross `V7 -> Target` boundaries** (e.g., launching as an `F7` pickup in Bar 4 Beat 2.75 into `Bb7` Bar 5; launching as a `Db7` pickup in Bar 8 Beat 3.0 into `Gm7` Bar 9; driving across `Gm7 -> C7` to **land & hold on `Fmaj7` in Bar 11**).
   - Iteration #2 chopped every 4-bar box off at **Beat 2.0 of Bar 4 (`Cm7 | F7`), Bar 8 (`Abm7 | Db7`), and Bar 12 (`Gm7 | C7`)**—stopping dead in mid-air on short `0.25b–0.50b` unresolved passing tones (`Db4`, `B3`, `E4`) right *before* every `V7` chord, and **never resolving `Gm7 -> C7 -> Fmaj7` onto Bar 11**!
2. **Why Iteration #2's Solo #1 Didn't Hear the Changes (and Solo #2 Barely Heard Them at the Beginning, Yet Improved Near the End):**
   - **Omnibook Written-Head Contamination (`572 / 4,260` bars = `13.4%`):** `50` of the `67` transcriptions contained repeated written-theme ("head") choruses at the beginning/end. In Chorus 1 Bar 2 (`Em7b5 | A7b9`), Iteration #2's Solo #2 pulled `An Oscar For Treadwell (m.13)`—a major-key written-head riff with zero `C#` and zero `Bb`—whereas by Choruses 5–6 (`Marmaduke m.15`, `Kim 2 m.35`), it reached genuine improvised solo bars!
   - **Blues-Contaminated `MAJ` & Merged `DOM` Pools:** Bare `"F"` / `"Bb"` blues bars (`F7` with `Eb` and `Ab` blue notes) were previously lumped into `MAJ` (`Fmaj7`), causing Bar 1 (`Fmaj7`) to play `Ab4-Bb4-G4-Ab4` (`Fm`!) in Solo #1 and `Eb4-F4-Eb4` (`F7`!) in Solo #2 right against `Fmaj7`! Likewise, `Bb7` (`IV7`) wasn't separated from altered `V7b9` (`A7b9`, `D7b9`).
   - **Non-Target-Locked Half-Bar Slicing + Piano `b9` Comping Bug:** Slicing 2-beat bricks without locking each brick's **historical next-downbeat resolution target (`p_0 + delta_to_target == next_p_0`)** redirected Parker's enclosures away from the chord tone they were originally aiming at. In addition, `audio_wav.py` previously added a natural `9th` (`+2`) to piano shell voicings even on `A7b9`, `D7b9`, and `Em7b5`.

---

## 3. How We Re-Analyzed Parker's Corpus & Built Two Distinct Iteration #3 Engines

1. **Written-Head De-Duplication (`_detect_head_bar_indices` in [`inverse_syntax.py`](file:///c:/Users/2021n/OneDrive/Desktop/Music%20Research/jazz_lab/core/inverse_syntax.py#L172-L194)):**
   Strips all `572` (`13.4%`) intra-tune repeated theme bars, isolating **`3,688` pure improvised Charlie Parker solo measures**.
2. **6-Way Strict Functional Harmony & Differential Guide-Tone Purity (`_classify_strict_chord_function` & `_check_cell_spells_chord_strict`):**
   Separates `MAJ_TONIC` (`Fmaj7`), `HDIM_II` (`Em7b5`), `MIN_II` (`Dm7`, `Cm7`, `Bbm7`, `Am7`, `Abm7`, `Gm7`), `DOM_IV_BLUES` (`Bb7`), `DOM_V_CAD` (`G7`, `F7`, `Eb7`, `C7`), and `DOM_V_ALT_b9` (`A7b9`, `D7b9`, `Db7`). Every 2-beat unit must articulate its chord's defining guide tone (`3rd`/`7th`/`b5`/`b9`) and resolve every internal chromatic passing note by `±1` half-step.
3. **Bud Powell / Al Haig Voice-Led Piano Shell Comping ([`audio_wav.py`](file:///c:/Users/2021n/OneDrive/Desktop/Music%20Research/jazz_lab/export/audio_wav.py#L270-L335)):**
   Voices `[b3, b5, b7]` on `m7b5` and `[3rd, b7, b9]` on `V7b9` smoothly in `F3..G4`, with `b5` walking bass on `Em7b5`.

### The Two New Approaches:
- **New Solo #1 — Approach A (`Target-Locked Guide-Tone Wave Lattice + Cross-Cadence Sentence Resolution`):**
  Indexes Parker's improvised 2-beat cells as **Directed Morphisms** `[p_entry @ 0.0 ---> ParkerGesture ---> p_historical_target @ 2.0]` and solves complete **cross-cadence bebop sentences** via **Exact Target-Locked Viterbi DP (`p_0 + delta_to_target == next_p_0`)** with alternating **Wave-Counterweight Polarity** (`DESC` on `ii` $\leftrightarrow$ `ASC/TURN` on `V7`). Every sentence launches cleanly (often via an `F7`, `Db7`, or `C7` over-the-barline pickup), hits **`100.0%` half-bar chord spelling** (e.g. `D4 -> Db4` on `Bb7 -> Bbm7`, `F4 -> E4 -> F4` across `Gm7 -> C7 -> Fmaj7`), and terminates on a sustained `1.25b–1.75b` destination chord tone + breath.
- **New Solo #2 — Approach B (`Target-Locked Improvised Verbatim Pillars 22.2% + Decompiled Pole-to-Pole Bebop Compiler 77.8%`):**
  Places **`16/72` (`22.2%`) 100% un-warped, head-filtered improvised Parker verbatim bars** (`Billie's Bounce m.32`, `Celerity m.29`, `Kim 2 m.17`, etc.) on structural pillars, **target-locks both the lead-in bar INTO each verbatim pillar and the historical target pitch OUT OF each verbatim pillar**, decompiles what the verbatim bar just did (exit polarity + 16th-note ornament family), and uses a **Generative Pole-to-Pole Bebop Guide-Tone & Enclosure Compiler** to compose answering `ii–V` continuations all the way to **`100.0%` sustained chord-tone sentence resolutions** (`G4` on `Cm7`, `B4/Cb5` on `Abm7`, `A3/F4` on `Fmaj7`).

---

## 4. Quantitative Post-Hoc Audit Across All 72 Bars

| Metric (`72` Bars / `6` Choruses of *Blues for Alice*) | Prior Model 3 (Old Copy-Paste) | **Iter #3 NEW Solo 1** (Approach A: Target-Locked Wave Lattice) | **Iter #3 NEW Solo 2** (Approach B: Verbatim Pillars + Pole Compiler) |
| :--- | :---: | :---: | :---: |
| **Half-Bar Chord Spelling Rate (`3rd`/`7th`/`b5`/`b9`)** | `80.0%` | **`100.0%`** | **`97.4%`** |
| **Phrase Completeness Rate (Held Target Tone $\ge 0.5$b)** | `66.7%` | **`94.4%`** | **`100.0%`** |
| **Strong-Beat Chord Concordance (%)** | `91.15%` | **`99.15%`** | **`100.00%`** |
| **Sustained Avoid-Note Clashes** | `16` | `1` | **`0`** |
| **Stuttering Short Phrases ($\le 5$ notes)** | `30.6%` | **`0.0%`** | **`5.3%`** |
| **Mean Notes per Phrase** | `10.9` | **`27.9`** | **`27.4`** |
| **Jagged Leap Reversals ($\ge 3$st flip)** | `7.1%` | **`0.0%`** | **`1.7%`** |
| **Ping-Pong Oscillation (`p[i]==p[i-2]`)** | `17.3%` | **`4.4%`** | **`9.4%`** (Real Bird = `9.4%`) |
| **Verbatim Full-Bar Copy Rate** | `50.0%` (raw) | **`1.4%`** (`1/72` bars) | **`22.2%`** (`16/72` pure improvised pillars) |
| **Connected Cross-Barline Voice-Leading ($\le 4$st)** | `95.7%` | **`96.8%`** (`1.81`st mean) | **`100.0%`** (`1.57`st mean) |
| **Upbeat / Downbeat Altered Dissonance Ratio** | `1.45x` | **`1.56x`** | **`2.12x`** |
