"""
Model 1D: Coupled Hierarchical Markov (`markov_hierarchical.py`).
Combines Model 1C (Higher-Degree Whole-Phrase Markov) at the Macro level with
Chromatic Enclosure & Guide-Tone Step Voice-Leading Stitching at every phrase/cadence boundary,
solving the classic boundary seam problem of pure phrase-level concatenation.
"""

from __future__ import annotations
from typing import Dict, Optional, Sequence

from jazz_lab.core.representation import GeneratedSolo, SoloDocument
from jazz_lab.core.voice_leading import stitch_phrase_boundary
from jazz_lab.dictionary.phrase_codebook import ArtistPhraseCodebook
from jazz_lab.models.base_model import BaseJazzModel
from jazz_lab.models.markov_phrase import WholePhraseMarkovModel


class CoupledHierarchicalMarkovModel(BaseJazzModel):
    model_id = "1D_markov_hierarchical"
    model_name = "Model 1D: Coupled Hierarchical Markov (Macro-Phrase + Micro-Enclosure Bridge)"

    def __init__(self, artist_config: Dict[str, object], codebook: Optional[ArtistPhraseCodebook] = None) -> None:
        super().__init__(artist_config)
        self.phrase_markov = WholePhraseMarkovModel(artist_config, codebook=codebook)

    def fit(self, solos: Sequence[SoloDocument]) -> "CoupledHierarchicalMarkovModel":
        self.phrase_markov.fit(solos)
        return self

    def generate(
        self,
        chord_symbols: Sequence[str],
        title: str = "Generated Solo",
        bpm: float = 180.0,
        seed: int = 42,
    ) -> GeneratedSolo:
        # Step 1: Generate Macro-Phrase Chorus Trajectory via Model 1C
        macro_solo = self.phrase_markov.generate(chord_symbols, title=title, bpm=bpm, seed=seed)

        # Step 2: Apply Micro Voice-Leading & Chromatic Enclosure Stitching across bar/phrase junctions
        bars = macro_solo.bars
        for i in range(len(bars) - 1):
            cur_bar = bars[i]
            nxt_bar = bars[i + 1]
            nxt_pitched = [e for e in nxt_bar.events if not e.is_rest and e.pitch_concert_midi is not None]
            next_first_midi = int(nxt_pitched[0].pitch_concert_midi) if nxt_pitched else None

            # Stitch at phrase boundaries or cadential V->I transitions
            is_boundary = (cur_bar.phrase_archetype_label != nxt_bar.phrase_archetype_label) or (i % 2 == 1)
            if is_boundary and next_first_midi is not None:
                prev_end_ch = cur_bar.second_half_chord or cur_bar.chord_spec
                cur_bar.events = stitch_phrase_boundary(
                    prev_bar_events=cur_bar.events,
                    prev_chord=prev_end_ch,
                    next_first_midi=next_first_midi,
                    midi_range=self.midi_range,
                    allow_enclosure_bridge=True,
                )
                cur_bar.model_source_label = f"1D:Hier_Markov+Enclosure({cur_bar.phrase_archetype_label})"

        macro_solo.model_id = self.model_id
        macro_solo.model_name = self.model_name
        return macro_solo
