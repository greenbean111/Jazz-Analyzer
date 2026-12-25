# Sonny Rollins (`03_sonny_rollins`) — Extracted Musical Vocabulary & Phrase Codebook

## 1. Corpus & Segmentation Summary
- **Tier-1 Gold Native Symbolic Solos (`weight=1.0`)**: `13`
- **Tier-2 Verified Vector/Omnibook PDF Solos (`weight=0.30`)**: `58`
- **Total Sub-Bar 2-Beat Functional Cells (`CellUnit`)**: `8862`
- **Total Multi-Bar Complete Phrases (`PhraseUnit`, 1–4 bars)**: `2020`
- **Discovered mBPE Sub-Event Merges**: `96`
- **Indexed Canonical Cell Vocabulary (`<CELL_k>`)**: `384`
- **Indexed Macro-Phrase Archetypes (`<PHRASE_ARCH_k>`)**: `96`

## 2. Functional Cell Distribution (with Explicit `<REST>` Preservation)
| Cell Type | Count | Percentage | Musical Role |
| :--- | ---: | ---: | :--- |
| `MOTIVIC_RHYTHM` | `2715` | `30.6%` | Syncopated rhythmic motif or mixed interval figure |
| `ARPEGGIO` | `2542` | `28.7%` | Chord-tone / upper-structure tertian arpeggio figure |
| `REST_SPACE` | `1412` | `15.9%` | Intentional breath pause, pickup rest, or thematic silence |
| `CADENTIAL` | `1167` | `13.2%` | Sustained resolution target tone |
| `ENCLOSURE` | `636` | `7.2%` | Chromatic/diatonic upper-lower neighbor target enclosure |
| `SCALAR_RUN` | `390` | `4.4%` | Bebop 8th-note scalar or chromatic passing line |

## 3. Top 15 Signature Sub-Bar Cells (`<CELL_000>` – `<CELL_014>`)
| Token | Cell Type | Note Count | Rest Ratio | Net Delta | Chord-Relative Signature `(Type, RelPC, Dur)` | Source Citation |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| `<CELL_000>` | `REST_SPACE` | `0` | `1.00` | `+0` | `REST:2.0b` | Airegin [Weimar #378, m.1] |
| `<CELL_001>` | `REST_SPACE` | `1` | `0.75` | `+0` | `REST:1.5b, deg(7):0.5b` | Airegin [Weimar #378, m.59] |
| `<CELL_002>` | `MOTIVIC_RHYTHM` | `2` | `0.00` | `+12` | `deg(0):1.0b, deg(0):1.0b` | Tenor Madness [Weimar #387, m.12] |
| `<CELL_003>` | `MOTIVIC_RHYTHM` | `2` | `0.00` | `-2` | `deg(0):1.0b, deg(10):1.0b` | Airegin [Weimar #378, m.91] |
| `<CELL_004>` | `REST_SPACE` | `1` | `0.75` | `+0` | `deg(7):0.5b, REST:1.5b` | Airegin [Weimar #378, m.92] |
| `<CELL_005>` | `REST_SPACE` | `1` | `0.75` | `+0` | `REST:1.5b, deg(0):0.5b` | St. Thomas [Weimar #386, m.43] |
| `<CELL_006>` | `REST_SPACE` | `1` | `0.75` | `+0` | `REST:1.5b, deg(5):0.5b` | Airegin [Weimar #378, m.9] |
| `<CELL_007>` | `REST_SPACE` | `1` | `0.75` | `+0` | `REST:1.5b, deg(4):0.5b` | Airegin [Weimar #378, m.85] |
| `<CELL_008>` | `CADENTIAL` | `1` | `0.00` | `+0` | `deg(0):2.0b` | Airegin [Weimar #378, m.85] |
| `<CELL_009>` | `REST_SPACE` | `1` | `0.88` | `+0` | `REST:1.5b, deg(7):0.25b` | Airegin [Weimar #378, m.24] |
| `<CELL_010>` | `REST_SPACE` | `1` | `0.88` | `+0` | `REST:1.5b, deg(2):0.25b` | Blue Seven [Weimar #379, m.1] |
| `<CELL_011>` | `REST_SPACE` | `1` | `0.75` | `+0` | `deg(0):0.5b, REST:1.5b` | I'll Remember April [Weimar #382, m.92] |
| `<CELL_012>` | `REST_SPACE` | `1` | `0.88` | `+0` | `REST:1.5b, deg(5):0.25b` | Airegin [Weimar #378, m.64] |
| `<CELL_013>` | `REST_SPACE` | `1` | `0.88` | `+0` | `REST:1.5b, deg(0):0.25b` | Airegin [Weimar #378, m.50] |
| `<CELL_014>` | `CADENTIAL` | `1` | `0.62` | `+0` | `deg(0):0.75b, REST:1.0b` | Playin' in the Yard [Weimar #383, m.19] |

## 4. Top 12 Macro-Phrase Archetypes (`<PHRASE_ARCH_000>` – `<PHRASE_ARCH_011>`)
| Archetype Token | Contour Class | Density | Rest Duty Bin | Exit Target | Weighted Count | Representative Citation |
| :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| `<PHRASE_ARCH_000>` | `SPACIOUS_MOTIF` | `SPARSE` | `HIGH_SPACE` | `REST_BOUNDARY` | `109.7` | Airegin (mm.1-2) |
| `<PHRASE_ARCH_001>` | `SPACIOUS_MOTIF` | `SPARSE` | `HIGH_SPACE` | `TENSION_CHROM` | `68.0` | Blue Seven (mm.18-21) |
| `<PHRASE_ARCH_002>` | `SPACIOUS_MOTIF` | `SPARSE` | `HIGH_SPACE` | `ROOT_5` | `34.2` | Blue Seven (mm.12-15) |
| `<PHRASE_ARCH_003>` | `SPACIOUS_MOTIF` | `SPARSE` | `HIGH_SPACE` | `GUIDE_3_7` | `27.2` | Airegin (mm.62-65) |
| `<PHRASE_ARCH_004>` | `ARCH` | `MEDIUM` | `BALANCED_REST` | `ROOT_5` | `23.5` | Playin' in the Yard (mm.9-12) |
| `<PHRASE_ARCH_005>` | `ARCH` | `MEDIUM` | `BALANCED_REST` | `TENSION_CHROM` | `22.0` | Playin' in the Yard (mm.1-4) |
| `<PHRASE_ARCH_006>` | `ARCH` | `MEDIUM` | `LOW_REST` | `TENSION_CHROM` | `17.4` | I'll Remember April (mm.64-67) |
| `<PHRASE_ARCH_007>` | `ARCH` | `MEDIUM` | `LOW_REST` | `ROOT_5` | `14.5` | Airegin (mm.9-12) |
| `<PHRASE_ARCH_008>` | `DESCENDING` | `MEDIUM` | `BALANCED_REST` | `TENSION_CHROM` | `14.5` | Tenor Madness (mm.46-49) |
| `<PHRASE_ARCH_009>` | `DESCENDING` | `MEDIUM` | `BALANCED_REST` | `REST_BOUNDARY` | `14.3` | Airegin (mm.5-7) |
| `<PHRASE_ARCH_010>` | `ARCH` | `MEDIUM` | `BALANCED_REST` | `GUIDE_3_7` | `13.6` | Airegin (mm.50-53) |
| `<PHRASE_ARCH_011>` | `ARCH` | `MEDIUM` | `BALANCED_REST` | `REST_BOUNDARY` | `13.2` | Airegin (mm.70-72) |
