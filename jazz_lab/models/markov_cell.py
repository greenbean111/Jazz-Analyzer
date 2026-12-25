"""
Model 1B: Sub-Bar Functional Cell / Lick Markov (`markov_cell.py` — V2 Half-Bar Harmony & Voice-Leading).
Operates on 2-beat `CellUnit` states (`[0.0, 2.0)` on `active_chord` and `[2.0, 4.0)` on `second_half_chord`),
scoring transitions by 2nd-order Markov probability AND natural half-step/whole-step voice-leading across
half-bar `ii-V` cadences.
"""

from __future__ import annotations
import collections
import random
from typing import Dict, List, Optional, Sequence, Tuple

from jazz_lab.core.harmony import ChordSpec, build_harmonic_contexts
from jazz_lab.core.representation import (
    CellUnit,
    GeneratedBar,
    GeneratedSolo,
    NoteEvent,
    SoloDocument,
)
from jazz_lab.core.voice_leading import stitch_phrase_boundary
from jazz_lab.dictionary.mbpe_tokenizer import MusicalBPETokenizer
from jazz_lab.models.base_model import BaseJazzModel


def _dd_str_float() -> Dict[str, float]:
    return collections.defaultdict(float)


class SubBarCellMarkovModel(BaseJazzModel):
    model_id = "1B_markov_cell"
    model_name = "Model 1B: Sub-Bar Functional Cell/Lick Markov (2-Beat Half-Bar Units)"

    def __init__(self, artist_config: Dict[str, object], tokenizer: Optional[MusicalBPETokenizer] = None) -> None:
        super().__init__(artist_config)
        self.tokenizer = tokenizer or MusicalBPETokenizer(vocab_size=384)
        self.order2_counts: Dict[Tuple[str, str, str, int], Dict[str, float]] = collections.defaultdict(
            _dd_str_float
        )
        self.order1_counts: Dict[Tuple[str, str, str, int], Dict[str, float]] = collections.defaultdict(
            _dd_str_float
        )
        self.harmonic_prior: Dict[Tuple[str, int], Dict[str, float]] = collections.defaultdict(
            _dd_str_float
        )

    def fit(self, solos: Sequence[SoloDocument]) -> "SubBarCellMarkovModel":
        if not self.tokenizer.cell_entries:
            self.tokenizer.fit(solos)

        for s in solos:
            w = 1.0 if s.source_tier == 1 else 0.15
            tok_seq: List[Tuple[str, CellUnit]] = [
                (self.tokenizer.map_cell_to_token(c), c) for c in s.cells
            ]
            for idx, (tok, cell) in enumerate(tok_seq):
                self.harmonic_prior[(cell.chord_quality, cell.half_index)][tok] += w
                if idx >= 1:
                    prev1_tok = tok_seq[idx - 1][0]
                    self.order1_counts[(prev1_tok, cell.chord_quality, cell.lookahead_tag, cell.half_index)][tok] += w
                if idx >= 2:
                    prev2_tok = tok_seq[idx - 2][0]
                    prev1_tok = tok_seq[idx - 1][0]
                    self.order2_counts[(prev2_tok, prev1_tok, cell.chord_quality, cell.half_index)][tok] += w

        return self

    def _sample_cell_token(
        self,
        prev2_tok: Optional[str],
        prev1_tok: Optional[str],
        half_chord: ChordSpec,
        lookahead_tag: str,
        half_index: int,
        cur_ref_midi: int,
        recent_tokens: Sequence[str],
        rng: random.Random,
    ) -> str:
        chord_quality = half_chord.quality_family
        dist: Optional[Dict[str, float]] = None
        if prev2_tok is not None and prev1_tok is not None:
            cand2 = self.order2_counts.get((prev2_tok, prev1_tok, chord_quality, half_index))
            if cand2 and sum(cand2.values()) >= 0.8:
                dist = cand2
        if not dist and prev1_tok is not None:
            cand1 = self.order1_counts.get((prev1_tok, chord_quality, lookahead_tag, half_index))
            if cand1 and sum(cand1.values()) >= 0.8:
                dist = cand1
        if not dist:
            dist = self.harmonic_prior.get((chord_quality, half_index))
        if not dist:
            return "<CELL_000>"

        tokens: List[str] = []
        weights: List[float] = []
        for tok, w in dist.items():
            entry = self.tokenizer.cell_entries.get(tok)
            if entry is None:
                continue
            adj_w = float(w)
            if tok in recent_tokens[-3:]:
                adj_w *= 0.12

            # Voice-leading bonus if the cell's opening pitch resolves smoothly by step from cur_ref_midi
            first_p = next((e for e in entry.prototype_events if not e.is_rest and e.rel_pc is not None), None)
            if first_p is not None and first_p.rel_pc is not None:
                est_p = half_chord.rel_pc_to_pitch_near(int(first_p.rel_pc), cur_ref_midi, low=self.midi_range[0], high=self.midi_range[1])
                gap = abs(est_p - cur_ref_midi)
                if gap in (1, 2):
                    adj_w *= 2.4
                elif gap <= 4:
                    adj_w *= 1.4
                elif gap >= 7:
                    adj_w *= 0.35

            if entry.cell_type == "REST_SPACE" and prev1_tok and self.tokenizer.cell_entries.get(prev1_tok):
                if self.tokenizer.cell_entries[prev1_tok].cell_type == "REST_SPACE":
                    adj_w *= 0.05

            tokens.append(tok)
            weights.append(max(1e-4, adj_w))

        if not tokens:
            return "<CELL_000>"
        return rng.choices(tokens, weights=weights, k=1)[0]

    def generate(
        self,
        chord_symbols: Sequence[str],
        title: str = "Generated Solo",
        bpm: float = 180.0,
        seed: int = 42,
    ) -> GeneratedSolo:
        rng = random.Random(seed)
        h_contexts = build_harmonic_contexts(chord_symbols)

        bars: List[GeneratedBar] = []
        prev2_tok: Optional[str] = None
        prev1_tok: Optional[str] = None
        recent_tokens: List[str] = []
        cur_ref = sum(self.midi_range) // 2

        for idx, ctx in enumerate(h_contexts):
            bar_events: List[NoteEvent] = []
            cites: List[str] = []
            for half_idx, offset in ((0, 0.0), (1, 2.0)):
                half_chord = ctx.chord_for_half(half_idx)
                lk_tag = ctx.half_bar_lookahead_tag if (half_idx == 0 and ctx.has_two_chords) else ctx.lookahead_tag

                tok = self._sample_cell_token(
                    prev2_tok=prev2_tok,
                    prev1_tok=prev1_tok,
                    half_chord=half_chord,
                    lookahead_tag=lk_tag,
                    half_index=half_idx,
                    cur_ref_midi=cur_ref,
                    recent_tokens=recent_tokens,
                    rng=rng,
                )
                half_evs, cur_ref, cite = self.tokenizer.decode_cell_token_to_events(
                    tok,
                    dst_chord=half_chord,
                    ref_midi=cur_ref,
                    half_bar_offset=offset,
                    midi_range=self.midi_range,
                )
                bar_events.extend(half_evs)
                cites.append(f"{tok}:{cite.split('[')[0].strip()}")
                prev2_tok = prev1_tok
                prev1_tok = tok
                recent_tokens.append(tok)

            bars.append(
                GeneratedBar(
                    bar_index=idx + 1,
                    chord_symbol=ctx.display_symbol,
                    chord_spec=ctx.active_chord,
                    second_half_chord=ctx.second_half_chord,
                    events=bar_events,
                    model_source_label="1B:Cell_Markov_V2",
                    historical_citation=" | ".join(cites),
                )
            )

        for i in range(len(bars) - 1):
            nxt_pitched = [e for e in bars[i + 1].events if not e.is_rest and e.pitch_concert_midi is not None]
            next_first_midi = int(nxt_pitched[0].pitch_concert_midi) if nxt_pitched else None
            if next_first_midi is not None:
                prev_end_ch = bars[i].second_half_chord or bars[i].chord_spec
                bars[i].events = stitch_phrase_boundary(
                    prev_bar_events=bars[i].events,
                    prev_chord=prev_end_ch,
                    next_first_midi=next_first_midi,
                    midi_range=self.midi_range,
                    allow_enclosure_bridge=(i % 4 != 3),
                )

        return GeneratedSolo(
            artist_id=self.artist_id,
            artist_name=self.artist_name,
            model_id=self.model_id,
            model_name=self.model_name,
            title=title,
            tempo_bpm=bpm,
            bars=bars,
        )
