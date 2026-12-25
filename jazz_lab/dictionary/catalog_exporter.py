"""
Artist Lick & Phrase Catalog Exporter (`catalog_exporter.py`).
Exports human-readable Markdown summaries of each artist's discovered mBPE sub-bar cells
and 1-to-4 bar Phrase Codebook archetypes.
"""

from __future__ import annotations
import collections
from pathlib import Path
from typing import Sequence

from jazz_lab.core.representation import SoloDocument
from jazz_lab.dictionary.mbpe_tokenizer import MusicalBPETokenizer
from jazz_lab.dictionary.phrase_codebook import ArtistPhraseCodebook


def export_artist_phrase_catalog(
    artist_id: str,
    artist_name: str,
    solos: Sequence[SoloDocument],
    tokenizer: MusicalBPETokenizer,
    codebook: ArtistPhraseCodebook,
    output_dir: Path,
) -> Path:
    """Write `phrase_catalog.md` summarizing the artist's discovered vocabulary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / "phrase_catalog.md"

    tier1_solos = [s for s in solos if s.source_tier == 1]
    tier2_solos = [s for s in solos if s.source_tier == 2]
    total_cells = sum(len(s.cells) for s in solos)
    total_phrases = sum(len(s.phrases) for s in solos)

    cell_type_counts = collections.Counter(c.cell_type for s in solos for c in s.cells)
    contour_counts = collections.Counter(p.contour_class for s in solos for p in s.phrases)

    lines = [
        f"# {artist_name} (`{artist_id}`) — Extracted Musical Vocabulary & Phrase Codebook",
        "",
        "## 1. Corpus & Segmentation Summary",
        f"- **Tier-1 Gold Native Symbolic Solos (`weight=1.0`)**: `{len(tier1_solos)}`",
        f"- **Tier-2 Verified Vector/Omnibook PDF Solos (`weight=0.30`)**: `{len(tier2_solos)}`",
        f"- **Total Sub-Bar 2-Beat Functional Cells (`CellUnit`)**: `{total_cells}`",
        f"- **Total Multi-Bar Complete Phrases (`PhraseUnit`, 1–4 bars)**: `{total_phrases}`",
        f"- **Discovered mBPE Sub-Event Merges**: `{len(tokenizer.bpe_merges)}`",
        f"- **Indexed Canonical Cell Vocabulary (`<CELL_k>`)**: `{len(tokenizer.cell_entries)}`",
        f"- **Indexed Macro-Phrase Archetypes (`<PHRASE_ARCH_k>`)**: `{len(codebook.clusters)}`",
        "",
        "## 2. Functional Cell Distribution (with Explicit `<REST>` Preservation)",
        "| Cell Type | Count | Percentage | Musical Role |",
        "| :--- | ---: | ---: | :--- |",
    ]
    role_desc = {
        "ENCLOSURE": "Chromatic/diatonic upper-lower neighbor target enclosure",
        "SCALAR_RUN": "Bebop 8th-note scalar or chromatic passing line",
        "ARPEGGIO": "Chord-tone / upper-structure tertian arpeggio figure",
        "MOTIVIC_RHYTHM": "Syncopated rhythmic motif or mixed interval figure",
        "REST_SPACE": "Intentional breath pause, pickup rest, or thematic silence",
        "CADENTIAL": "Sustained resolution target tone",
    }
    for c_type, cnt in cell_type_counts.most_common():
        pct = 100.0 * cnt / max(1, total_cells)
        lines.append(f"| `{c_type}` | `{cnt}` | `{pct:.1f}%` | {role_desc.get(c_type, 'Functional unit')} |")

    lines.extend([
        "",
        "## 3. Top 15 Signature Sub-Bar Cells (`<CELL_000>` – `<CELL_014>`)",
        "| Token | Cell Type | Note Count | Rest Ratio | Net Delta | Chord-Relative Signature `(Type, RelPC, Dur)` | Source Citation |",
        "| :--- | :--- | ---: | ---: | ---: | :--- | :--- |",
    ])
    for idx, (tok_str, entry) in enumerate(list(tokenizer.cell_entries.items())[:15]):
        sig_str = ", ".join(
            f"REST:{d}b" if t == "REST" else f"deg({pc}):{d}b"
            for t, pc, d in entry.signature[:5]
        )
        lines.append(
            f"| `{tok_str}` | `{entry.cell_type}` | `{entry.note_count}` | `{entry.rest_ratio:.2f}` | "
            f"`{entry.net_pitch_delta:+d}` | `{sig_str}` | {entry.example_citation} |"
        )

    lines.extend([
        "",
        "## 4. Top 12 Macro-Phrase Archetypes (`<PHRASE_ARCH_000>` – `<PHRASE_ARCH_011>`)",
        "| Archetype Token | Contour Class | Density | Rest Duty Bin | Exit Target | Weighted Count | Representative Citation |",
        "| :--- | :--- | :--- | :--- | :--- | ---: | :--- |",
    ])
    for tok_str, cluster in list(codebook.clusters.items())[:12]:
        contour, density, rest_bin, exit_deg = cluster.macro_key
        rep = cluster.tier1_phrases[0].source_citation if cluster.tier1_phrases else "Corpus"
        lines.append(
            f"| `{tok_str}` | `{contour}` | `{density}` | `{rest_bin}` | `{exit_deg}` | "
            f"`{cluster.weighted_count:.1f}` | {rep} |"
        )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path
