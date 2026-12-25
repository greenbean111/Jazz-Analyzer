# JAZZ CORPUS SOURCING & MULTI-TEST VERIFICATION AUDIT REPORT (EXPANDED)

Workspace Root: `C:\Users\2021n\OneDrive\Desktop\Music Research\jazz_corpus`

## 1. Strict Single-Artist Corpus Summary (With Full Omnibooks & Explicit `<rest>` Preservation)

| Priority | Artist | Isolated Folder | Raw Symbolic Files | Raw Sheet PDFs | Unique Verified Solos | Verified High-Certainty Measures | Skipped Uncertain Measures (`<SKIP_UNCERTAIN_SPAN>`) | Total Verified Notes | Total Verified Rests (`<rest>`) | Mean Harmonic Concordance |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pilot #1** | **Charlie Parker** | `01_charlie_parker/` | 213 | 74 | **90** | **6,470** | 54 | **43,178** | **5,499** | `82.4%` |
| **Pilot #2** | **Dexter Gordon** | `02_dexter_gordon/` | 36 | 31 | **21** | **2,320** | 53 | **12,708** | **3,326** | `94.3%` |
| **Pilot #3** | **Sonny Rollins** | `03_sonny_rollins/` | 81 | 27 | **71** | **6,574** | 1,190 | **29,601** | **9,232** | `91.9%` |

## 2. Canonical Chord Progression Database (`00_canonical_chords/`)
- **Parsed Jazz Standard Chord Progressions**: **1,453 standards** (saved to `canonical_chord_dictionary.json`).

## 3. Quality, Rest Preservation, & Anti-Contamination Guarantees
1. **Explicit Rest (`<rest>`) Preservation**: Every verified measure across all 3 artists explicitly encodes `<rest>` events (`is_rest: True`) with exact `beat_onset` and `dur_beats`, capturing Sonny Rollins's staccato rhythmic space, Dexter Gordon's laid-back phrase pauses, and Charlie Parker's upbeat eighth-rest pickups.
2. **100% Single-Artist Isolation**: Zero cross-artist contamination.
3. **Multi-Test PDF & Rhythm Certainty Filter (`<SKIP_UNCERTAIN_SPAN>`)**: Uncertain measures or tuplets are marked `<SKIP_UNCERTAIN_SPAN>` while retaining all high-certainty measures in full harmonic context.
4. **OneDrive Sync Compliance**: All temporary unpacked paths > 220 characters were purged so Windows/OneDrive syncs cleanly with zero `MAX_PATH` errors.