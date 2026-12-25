# Charlie Parker (`01_charlie_parker`) — Extracted Musical Vocabulary & Phrase Codebook

## 1. Corpus & Segmentation Summary
- **Tier-1 Gold Native Symbolic Solos (`weight=1.0`)**: `67`
- **Tier-2 Verified Vector/Omnibook PDF Solos (`weight=0.30`)**: `23`
- **Total Sub-Bar 2-Beat Functional Cells (`CellUnit`)**: `12588`
- **Total Multi-Bar Complete Phrases (`PhraseUnit`, 1–4 bars)**: `1967`
- **Discovered mBPE Sub-Event Merges**: `96`
- **Indexed Canonical Cell Vocabulary (`<CELL_k>`)**: `384`
- **Indexed Macro-Phrase Archetypes (`<PHRASE_ARCH_k>`)**: `96`

## 2. Functional Cell Distribution (with Explicit `<REST>` Preservation)
| Cell Type | Count | Percentage | Musical Role |
| :--- | ---: | ---: | :--- |
| `ARPEGGIO` | `4017` | `31.9%` | Chord-tone / upper-structure tertian arpeggio figure |
| `MOTIVIC_RHYTHM` | `3287` | `26.1%` | Syncopated rhythmic motif or mixed interval figure |
| `ENCLOSURE` | `2037` | `16.2%` | Chromatic/diatonic upper-lower neighbor target enclosure |
| `SCALAR_RUN` | `1397` | `11.1%` | Bebop 8th-note scalar or chromatic passing line |
| `REST_SPACE` | `1125` | `8.9%` | Intentional breath pause, pickup rest, or thematic silence |
| `CADENTIAL` | `725` | `5.8%` | Sustained resolution target tone |

## 3. Top 15 Signature Sub-Bar Cells (`<CELL_000>` – `<CELL_014>`)
| Token | Cell Type | Note Count | Rest Ratio | Net Delta | Chord-Relative Signature `(Type, RelPC, Dur)` | Source Citation |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| `<CELL_000>` | `REST_SPACE` | `0` | `1.00` | `+0` | `REST:2.0b` | Billie's Bounce [Weimar #52, m.4] |
| `<CELL_001>` | `CADENTIAL` | `1` | `0.50` | `+0` | `deg(7):1.0b, REST:1.0b` | Billie's Bounce [Weimar #52, m.28] |
| `<CELL_002>` | `CADENTIAL` | `1` | `0.50` | `+0` | `deg(0):1.0b, REST:1.0b` | Donna Lee [Weimar #55, m.27] |
| `<CELL_003>` | `REST_SPACE` | `1` | `0.75` | `+0` | `REST:1.5b, deg(0):0.5b` | My Little Suede Shoes [Weimar #60, m.2] |
| `<CELL_004>` | `REST_SPACE` | `1` | `0.75` | `+0` | `REST:1.5b, deg(7):0.5b` | Donna Lee [Weimar #55, m.2] |
| `<CELL_005>` | `SCALAR_RUN` | `4` | `0.00` | `-5` | `deg(7):0.5b, deg(5):0.5b, deg(4):0.5b, deg(2):0.5b` | Donna Lee [Weimar #55, m.17] |
| `<CELL_006>` | `CADENTIAL` | `1` | `0.00` | `+0` | `deg(0):2.0b` | Ko-Ko [Weimar #59, m.70] |
| `<CELL_007>` | `CADENTIAL` | `1` | `0.50` | `+0` | `deg(10):1.0b, REST:1.0b` | Donna Lee [Weimar #55, m.32] |
| `<CELL_008>` | `REST_SPACE` | `1` | `0.75` | `+0` | `REST:1.5b, deg(2):0.5b` | Billie's Bounce [Weimar #52, m.41] |
| `<CELL_009>` | `CADENTIAL` | `1` | `0.50` | `+0` | `deg(4):1.0b, REST:1.0b` | Ornithology [Weimar #61, m.27] |
| `<CELL_010>` | `SCALAR_RUN` | `4` | `0.00` | `-5` | `deg(0):0.5b, deg(10):0.5b, deg(9):0.5b, deg(7):0.5b` | Ko-Ko [Weimar #59, m.35] |
| `<CELL_011>` | `SCALAR_RUN` | `4` | `0.00` | `-5` | `deg(10):0.5b, deg(9):0.5b, deg(7):0.5b, deg(5):0.5b` | Ko-Ko [Weimar #59, m.14] |
| `<CELL_012>` | `CADENTIAL` | `1` | `0.00` | `+0` | `deg(7):2.0b` | Billie's Bounce [Weimar #52, m.36] |
| `<CELL_013>` | `MOTIVIC_RHYTHM` | `3` | `0.00` | `-12` | `deg(0):0.667b, deg(10):0.667b, deg(8):0.667b` | bluenboogie [web_pdf, m.7] |
| `<CELL_014>` | `ARPEGGIO` | `4` | `0.00` | `+7` | `deg(4):0.5b, deg(7):0.5b, deg(9):0.5b, deg(11):0.5b` | Ko-Ko [Weimar #59, m.26] |

## 4. Top 12 Macro-Phrase Archetypes (`<PHRASE_ARCH_000>` – `<PHRASE_ARCH_011>`)
| Archetype Token | Contour Class | Density | Rest Duty Bin | Exit Target | Weighted Count | Representative Citation |
| :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| `<PHRASE_ARCH_000>` | `ARCH` | `MEDIUM` | `BALANCED_REST` | `REST_BOUNDARY` | `90.0` | Billie's Bounce (mm.32-35) |
| `<PHRASE_ARCH_001>` | `ARCH` | `DENSE_BEBOP` | `LOW_REST` | `TENSION_CHROM` | `78.5` | Blues for Alice (mm.1-2) |
| `<PHRASE_ARCH_002>` | `SPACIOUS_MOTIF` | `SPARSE` | `HIGH_SPACE` | `REST_BOUNDARY` | `70.0` | Donna Lee (mm.1-3) |
| `<PHRASE_ARCH_003>` | `ARCH` | `MEDIUM` | `BALANCED_REST` | `TENSION_CHROM` | `64.0` | Billie's Bounce (mm.13-16) |
| `<PHRASE_ARCH_004>` | `ARCH` | `DENSE_BEBOP` | `LOW_REST` | `ROOT_5` | `51.0` | Billie's Bounce (mm.45-48) |
| `<PHRASE_ARCH_005>` | `ARCH` | `MEDIUM` | `LOW_REST` | `TENSION_CHROM` | `49.2` | Donna Lee (mm.43-46) |
| `<PHRASE_ARCH_006>` | `ARCH` | `MEDIUM` | `BALANCED_REST` | `ROOT_5` | `48.0` | Billie's Bounce (mm.36-39) |
| `<PHRASE_ARCH_007>` | `ARCH` | `MEDIUM` | `LOW_REST` | `ROOT_5` | `37.8` | Ko-Ko (mm.1-2) |
| `<PHRASE_ARCH_008>` | `DESCENDING` | `MEDIUM` | `BALANCED_REST` | `REST_BOUNDARY` | `36.0` | Donna Lee (mm.33-36) |
| `<PHRASE_ARCH_009>` | `ARCH` | `DENSE_BEBOP` | `LOW_REST` | `GUIDE_3_7` | `33.8` | Don't Blame Me (mm.7-10) |
| `<PHRASE_ARCH_010>` | `SPACIOUS_MOTIF` | `MEDIUM` | `HIGH_SPACE` | `REST_BOUNDARY` | `32.0` | Billie's Bounce (mm.17-20) |
| `<PHRASE_ARCH_011>` | `ARCH` | `MEDIUM` | `LOW_REST` | `REST_BOUNDARY` | `30.0` | Billie's Bounce (mm.1-3) |
