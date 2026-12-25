"""
Musical Byte-Pair Encoding (mBPE) & Sub-Bar Cell Tokenizer (`mbpe_tokenizer.py`).
Treats Jazz as a Language:
  - Discovers recurring multi-note/rest sub-bar "words" (chromatic enclosures, bebop scalar runs,
    guide-tone arpeggios, rhythmic rest-pickup figures) exclusively from a single artist's corpus.
  - Encodes every solo into a sequence of Bar/Harmonic-Lookahead control tokens + `<CELL_k>` tokens
    for Model 2A (Causal Transformer LLM over Cell Tokens).
"""

from __future__ import annotations
import collections
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from jazz_lab.core.harmony import ChordSpec
from jazz_lab.core.representation import CellUnit, NoteEvent, SoloDocument
from jazz_lab.core.voice_leading import realize_events_over_chord


SPECIAL_TOKENS = [
    "<PAD>",
    "<BOS>",
    "<EOS>",
    "<BAR>",
    "<HALF_1>",
    "<HALF_2>",
    "<CHORD:MAJ>",
    "<CHORD:MIN>",
    "<CHORD:DOM>",
    "<CHORD:HDIM>",
    "<CHORD:DIM>",
    "<CHORD:SUS>",
    "<LOOKAHEAD:STAY>",
    "<LOOKAHEAD:UP_4TH>",
    "<LOOKAHEAD:HALF_STEP_DOWN>",
    "<LOOKAHEAD:WHOLE_STEP>",
    "<LOOKAHEAD:TERTIAN_SHIFT>",
    "<LOOKAHEAD:OTHER>",
]


@dataclass
class CellVocabEntry:
    token_id: int
    token_str: str
    signature: Tuple[Tuple[str, int, float], ...]
    cell_type: str
    prototype_events: List[NoteEvent]
    weighted_count: float
    rest_ratio: float
    note_count: int
    net_pitch_delta: int
    example_citation: str


class MusicalBPETokenizer:
    """
    Learns both:
      1. Iterative BPE merges over atomic `(is_rest, rel_pc, dur_bin)` sub-events (discovering recurring
         2-to-5 note/rest motifs).
      2. A canonical codebook of the top `vocab_size` (default 384) 2-beat `CellUnit` signatures
         for lossless bar-synchronous Causal Transformer generation (`Model 2A`).
    """

    def __init__(self, vocab_size: int = 384, num_bpe_merges: int = 128) -> None:
        self.vocab_size = vocab_size
        self.num_bpe_merges = num_bpe_merges
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        self.cell_entries: Dict[str, CellVocabEntry] = {}
        self.sig_to_cell_token: Dict[Tuple[Tuple[str, int, float], ...], str] = {}
        self.bpe_merges: List[Tuple[Tuple[object, ...], Tuple[object, ...], float]] = []
        self._init_special_tokens()

    def _init_special_tokens(self) -> None:
        for idx, tok in enumerate(SPECIAL_TOKENS):
            self.token_to_id[tok] = idx
            self.id_to_token[idx] = tok

    def fit(self, solos: Sequence[SoloDocument]) -> "MusicalBPETokenizer":
        """Fit mBPE merges and the top-V CellUnit vocabulary strictly on one artist's corpus."""
        # Step 1: Deduplicate measure event sequences with summed weights for fast O(U) BPE merging
        uniq_seq_weights: Dict[Tuple[Tuple[object, ...], ...], float] = collections.defaultdict(float)
        for s in solos:
            weight = 1.0 if s.source_tier == 1 else 0.15
            for m in s.measures:
                if m.is_uncertain_skip:
                    continue
                seq_t: Tuple[Tuple[object, ...], ...] = tuple(e.token_tuple for e in m.events)
                if len(seq_t) >= 2:
                    uniq_seq_weights[seq_t] += weight

        sequences: List[Tuple[List[Tuple[object, ...]], float]] = [
            (list(k), w) for k, w in uniq_seq_weights.items()
        ]

        self.bpe_merges = []
        for _ in range(self.num_bpe_merges):
            pair_counts: Dict[Tuple[Tuple[object, ...], Tuple[object, ...]], float] = collections.defaultdict(float)
            for seq, w in sequences:
                for i in range(len(seq) - 1):
                    pair_counts[(seq[i], seq[i + 1])] += w
            if not pair_counts:
                break
            best_pair, best_score = max(pair_counts.items(), key=lambda kv: kv[1])
            if best_score < 2.0:
                break
            self.bpe_merges.append((best_pair[0], best_pair[1], round(best_score, 2)))
            merged_sym = ("MERGED", best_pair[0], best_pair[1])
            new_sequences: List[Tuple[List[Tuple[object, ...]], float]] = []
            for seq, w in sequences:
                new_seq: List[Tuple[object, ...]] = []
                i = 0
                while i < len(seq):
                    if i < len(seq) - 1 and seq[i] == best_pair[0] and seq[i + 1] == best_pair[1]:
                        new_seq.append(merged_sym)
                        i += 2
                    else:
                        new_seq.append(seq[i])
                        i += 1
                new_sequences.append((new_seq, w))
            sequences = new_sequences

        # Step 2: Rank 2-beat CellUnit signatures (strongly prioritizing Tier-1 Gold pitch accuracy)
        sig_weights: Dict[Tuple[Tuple[str, int, float], ...], float] = collections.defaultdict(float)
        sig_proto: Dict[Tuple[Tuple[str, int, float], ...], CellUnit] = {}

        for s in solos:
            w = 1.0 if s.source_tier == 1 else 0.20
            for c in s.cells:
                sig = c.cell_signature
                sig_weights[sig] += w
                # Prefer Tier-1 prototype if available
                if sig not in sig_proto or (sig_proto[sig].source_tier > c.source_tier):
                    sig_proto[sig] = c

        ranked_sigs = sorted(sig_weights.items(), key=lambda kv: kv[1], reverse=True)[: self.vocab_size]
        base_id = len(SPECIAL_TOKENS)

        for rank_idx, (sig, w_count) in enumerate(ranked_sigs):
            tok_str = f"<CELL_{rank_idx:03d}>"
            tok_id = base_id + rank_idx
            self.token_to_id[tok_str] = tok_id
            self.id_to_token[tok_id] = tok_str
            proto = sig_proto[sig]
            self.sig_to_cell_token[sig] = tok_str
            self.cell_entries[tok_str] = CellVocabEntry(
                token_id=tok_id,
                token_str=tok_str,
                signature=sig,
                cell_type=proto.cell_type,
                prototype_events=list(proto.events),
                weighted_count=round(w_count, 2),
                rest_ratio=proto.rest_ratio,
                note_count=proto.note_count,
                net_pitch_delta=proto.net_pitch_delta,
                example_citation=proto.source_citation,
            )

        return self

    def map_cell_to_token(self, cell: CellUnit) -> str:
        """Map any CellUnit to its exact `<CELL_k>` token or nearest structural neighbor."""
        if cell.cell_signature in self.sig_to_cell_token:
            return self.sig_to_cell_token[cell.cell_signature]

        # Nearest neighbor by (cell_type, note_count, rest_ratio, entry_rel_pc, exit_rel_pc)
        best_tok = "<CELL_000>"
        best_dist = 1e9
        for tok_str, entry in self.cell_entries.items():
            d = 0.0
            if entry.cell_type != cell.cell_type:
                d += 2.5
            d += abs(entry.note_count - cell.note_count) * 0.8
            d += abs(entry.rest_ratio - cell.rest_ratio) * 3.0
            d += abs(entry.net_pitch_delta - cell.net_pitch_delta) * 0.15
            if d < best_dist:
                best_dist = d
                best_tok = tok_str
        self.sig_to_cell_token[cell.cell_signature] = best_tok
        return best_tok

    def encode_solo_to_tokens(self, solo: SoloDocument) -> List[int]:
        """
        Convert a SoloDocument into a bar-synchronous token ID sequence for Model 2A:
        `<BOS> <BAR> <CHORD:q> <LOOKAHEAD:tag> <HALF_1> <CELL_a> <HALF_2> <CELL_b> ... <EOS>`
        """
        ids: List[int] = [self.token_to_id["<BOS>"]]
        cells_by_bar: Dict[int, List[CellUnit]] = collections.defaultdict(list)
        for c in solo.cells:
            cells_by_bar[c.bar_number].append(c)

        for m in solo.measures:
            if m.is_uncertain_skip:
                continue
            bar_cells = sorted(cells_by_bar.get(m.bar_number, []), key=lambda x: x.half_index)
            if len(bar_cells) < 2:
                continue
            q_tok = f"<CHORD:{m.chord_spec.quality_family}>"
            lk_tag = m.harmonic_context.lookahead_tag if m.harmonic_context else "OTHER"
            lk_tok = f"<LOOKAHEAD:{lk_tag}>"

            c0_tok = self.map_cell_to_token(bar_cells[0])
            c1_tok = self.map_cell_to_token(bar_cells[1])

            for t in ("<BAR>", q_tok, lk_tok, "<HALF_1>", c0_tok, "<HALF_2>", c1_tok):
                ids.append(self.token_to_id.get(t, 0))

        ids.append(self.token_to_id["<EOS>"])
        return ids

    def decode_cell_token_to_events(
        self,
        cell_token: str,
        dst_chord: ChordSpec,
        ref_midi: int,
        half_bar_offset: float,
        midi_range: Tuple[int, int] = (48, 82),
    ) -> Tuple[List[NoteEvent], int, str]:
        """Decode a `<CELL_k>` token onto `dst_chord` at `half_bar_offset` (0.0 or 2.0)."""
        entry = self.cell_entries.get(cell_token)
        if entry is None:
            entry = next(iter(self.cell_entries.values()))
        evs, new_ref = realize_events_over_chord(
            entry.prototype_events,
            dst_chord=dst_chord,
            ref_midi=ref_midi,
            midi_range=midi_range,
            half_bar_offset=half_bar_offset,
        )
        return evs, new_ref, entry.example_citation
