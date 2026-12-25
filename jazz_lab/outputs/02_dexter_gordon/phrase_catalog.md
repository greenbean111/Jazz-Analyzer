# Dexter Gordon (`02_dexter_gordon`) — Extracted Musical Vocabulary & Phrase Codebook

## 1. Corpus & Segmentation Summary
- **Tier-1 Gold Native Symbolic Solos (`weight=1.0`)**: `6`
- **Tier-2 Verified Vector/Omnibook PDF Solos (`weight=0.30`)**: `15`
- **Total Sub-Bar 2-Beat Functional Cells (`CellUnit`)**: `4524`
- **Total Multi-Bar Complete Phrases (`PhraseUnit`, 1–4 bars)**: `661`
- **Discovered mBPE Sub-Event Merges**: `96`
- **Indexed Canonical Cell Vocabulary (`<CELL_k>`)**: `384`
- **Indexed Macro-Phrase Archetypes (`<PHRASE_ARCH_k>`)**: `95`

## 2. Functional Cell Distribution (with Explicit `<REST>` Preservation)
| Cell Type | Count | Percentage | Musical Role |
| :--- | ---: | ---: | :--- |
| `MOTIVIC_RHYTHM` | `1586` | `35.1%` | Syncopated rhythmic motif or mixed interval figure |
| `ARPEGGIO` | `1291` | `28.5%` | Chord-tone / upper-structure tertian arpeggio figure |
| `ENCLOSURE` | `572` | `12.6%` | Chromatic/diatonic upper-lower neighbor target enclosure |
| `REST_SPACE` | `386` | `8.5%` | Intentional breath pause, pickup rest, or thematic silence |
| `SCALAR_RUN` | `370` | `8.2%` | Bebop 8th-note scalar or chromatic passing line |
| `CADENTIAL` | `319` | `7.1%` | Sustained resolution target tone |

## 3. Top 15 Signature Sub-Bar Cells (`<CELL_000>` – `<CELL_014>`)
| Token | Cell Type | Note Count | Rest Ratio | Net Delta | Chord-Relative Signature `(Type, RelPC, Dur)` | Source Citation |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| `<CELL_000>` | `REST_SPACE` | `0` | `1.00` | `+0` | `REST:2.0b` | Cheese Cake [Weimar #121, m.16] |
| `<CELL_001>` | `CADENTIAL` | `1` | `0.00` | `+0` | `deg(0):2.0b` | Society Red [Weimar #124, m.70] |
| `<CELL_002>` | `MOTIVIC_RHYTHM` | `3` | `0.00` | `-12` | `deg(0):0.667b, deg(0):0.667b, deg(0):0.667b` | iwantmore [web_pdf, m.8] |
| `<CELL_003>` | `MOTIVIC_RHYTHM` | `3` | `0.00` | `-4` | `deg(0):0.667b, deg(10):0.667b, deg(8):0.667b` | iwantmore [web_pdf, m.9] |
| `<CELL_004>` | `MOTIVIC_RHYTHM` | `2` | `0.00` | `-2` | `deg(0):1.5b, deg(10):0.667b` | cheesecake [web_pdf, m.5] |
| `<CELL_005>` | `MOTIVIC_RHYTHM` | `2` | `0.00` | `+0` | `deg(0):1.5b, deg(0):0.667b` | cheesecake [web_pdf, m.19] |
| `<CELL_006>` | `CADENTIAL` | `1` | `0.50` | `+0` | `deg(7):1.0b, REST:1.0b` | Montmartre [Weimar #123, m.27] |
| `<CELL_007>` | `CADENTIAL` | `1` | `0.50` | `+0` | `deg(0):1.0b, REST:1.0b` | Montmartre [Weimar #123, m.53] |
| `<CELL_008>` | `CADENTIAL` | `1` | `0.25` | `+0` | `deg(7):1.5b, REST:0.5b` | Cheese Cake [Weimar #121, m.43] |
| `<CELL_009>` | `CADENTIAL` | `1` | `0.25` | `+0` | `deg(0):1.5b, REST:0.5b` | Montmartre [Weimar #123, m.107] |
| `<CELL_010>` | `REST_SPACE` | `1` | `0.88` | `+0` | `REST:1.5b, deg(2):0.25b` | Cheese Cake [Weimar #121, m.4] |
| `<CELL_011>` | `CADENTIAL` | `1` | `0.62` | `+0` | `deg(0):0.75b, REST:1.0b` | Montmartre [Weimar #123, m.105] |
| `<CELL_012>` | `REST_SPACE` | `1` | `0.75` | `+0` | `REST:1.5b, deg(5):0.5b` | Cheese Cake [Weimar #121, m.72] |
| `<CELL_013>` | `SCALAR_RUN` | `3` | `0.00` | `+3` | `deg(0):0.667b, deg(1):0.667b, deg(3):0.667b` | iwantmore [web_pdf, m.2] |
| `<CELL_014>` | `MOTIVIC_RHYTHM` | `2` | `0.00` | `+1` | `deg(0):1.5b, deg(1):0.667b` | cheesecake [web_pdf, m.3] |

## 4. Top 12 Macro-Phrase Archetypes (`<PHRASE_ARCH_000>` – `<PHRASE_ARCH_011>`)
| Archetype Token | Contour Class | Density | Rest Duty Bin | Exit Target | Weighted Count | Representative Citation |
| :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| `<PHRASE_ARCH_000>` | `SPACIOUS_MOTIF` | `SPARSE` | `HIGH_SPACE` | `REST_BOUNDARY` | `27.5` | Cheese Cake (mm.15-16) |
| `<PHRASE_ARCH_001>` | `DESCENDING` | `MEDIUM` | `BALANCED_REST` | `REST_BOUNDARY` | `12.1` | Montmartre (mm.39-41) |
| `<PHRASE_ARCH_002>` | `ARCH` | `MEDIUM` | `LOW_REST` | `TENSION_CHROM` | `11.5` | Cheese Cake (mm.31-34) |
| `<PHRASE_ARCH_003>` | `ARCH` | `MEDIUM` | `BALANCED_REST` | `TENSION_CHROM` | `9.3` | Montmartre (mm.25-26) |
| `<PHRASE_ARCH_004>` | `ARCH` | `MEDIUM` | `BALANCED_REST` | `REST_BOUNDARY` | `8.0` | Cheese Cake (mm.79-80) |
| `<PHRASE_ARCH_005>` | `ARCH` | `MEDIUM` | `BALANCED_REST` | `ROOT_5` | `7.9` | Cheese Cake (mm.7-10) |
| `<PHRASE_ARCH_006>` | `ARCH` | `DENSE_BEBOP` | `LOW_REST` | `TENSION_CHROM` | `7.7` | Cheese Cake (mm.17-18) |
| `<PHRASE_ARCH_007>` | `ASCENDING` | `MEDIUM` | `BALANCED_REST` | `TENSION_CHROM` | `7.7` | Cheese Cake (mm.57-58) |
| `<PHRASE_ARCH_008>` | `ARCH` | `MEDIUM` | `LOW_REST` | `GUIDE_3_7` | `7.1` | Cheese Cake (mm.93-96) |
| `<PHRASE_ARCH_009>` | `ARCH` | `DENSE_BEBOP` | `LOW_REST` | `GUIDE_3_7` | `6.8` | Cheese Cake (mm.37-40) |
| `<PHRASE_ARCH_010>` | `DESCENDING` | `MEDIUM` | `LOW_REST` | `TENSION_CHROM` | `6.7` | Cheese Cake (mm.107-108) |
| `<PHRASE_ARCH_011>` | `DESCENDING` | `MEDIUM` | `BALANCED_REST` | `TENSION_CHROM` | `6.3` | Cheese Cake (mm.13-14) |
