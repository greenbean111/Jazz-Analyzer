"""
Model 3: Neuro-Symbolic Hybrid Ensemble (`ensemble_hybrid.py`).
Executes Beam Search (B=8 candidates per 2-bar window) combining proposals from:
  - Model 2B: Whole-Phrase-Token Causal Transformer
  - Model 2A: mBPE Cell-Token Causal Transformer
  - Model 1D: Coupled Hierarchical Markov
and scores every candidate beam using the 4-term Neuro-Symbolic Verifier:
  S(beam) = 0.35 * S_harmonic + 0.25 * S_voice_leading + 0.25 * S_stylometry + 0.15 * S_originality
"""

from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Tuple

from jazz_lab.core.harmony import HarmonicContext, build_harmonic_contexts
from jazz_lab.core.representation import (
    GeneratedBar,
    GeneratedSolo,
    SoloDocument,
)
from jazz_lab.core.voice_leading import stitch_phrase_boundary
from jazz_lab.models.base_model import BaseJazzModel
from jazz_lab.models.llm_cell_tokens import CellTokenTransformerModel
from jazz_lab.models.llm_phrase_tokens import PhraseTokenTransformerModel
from jazz_lab.models.markov_hierarchical import CoupledHierarchicalMarkovModel


class NeuroSymbolicHybridModel(BaseJazzModel):
    model_id = "3_neuro_symbolic_hybrid"
    model_name = "Model 3: Neuro-Symbolic Hybrid Ensemble (Beam B=8 over Phrase-LLM + Cell-LLM + Hier-Markov)"

    def __init__(
        self,
        artist_config: Dict[str, object],
        model_1d: Optional[CoupledHierarchicalMarkovModel] = None,
        model_2a: Optional[CellTokenTransformerModel] = None,
        model_2b: Optional[PhraseTokenTransformerModel] = None,
        beam_width: int = 8,
    ) -> None:
        super().__init__(artist_config)
        self.model_1d = model_1d
        self.model_2a = model_2a
        self.model_2b = model_2b
        self.beam_width = beam_width
        self.empirical_notes_per_bar: float = 6.2

    def fit(self, solos: Sequence[SoloDocument]) -> "NeuroSymbolicHybridModel":
        t1_bars = [m for s in solos if s.source_tier == 1 for m in s.measures if not m.is_uncertain_skip]
        if t1_bars:
            self.empirical_notes_per_bar = sum(len(m.pitched_events) for m in t1_bars) / float(len(t1_bars))

        if self.model_1d is None:
            self.model_1d = CoupledHierarchicalMarkovModel(self.artist_config).fit(solos)
        if self.model_2a is None:
            self.model_2a = CellTokenTransformerModel(self.artist_config).fit(solos)
        if self.model_2b is None:
            self.model_2b = PhraseTokenTransformerModel(self.artist_config).fit(solos)
        return self

    def _score_two_bar_window(
        self,
        cand_bars: Sequence[GeneratedBar],
        win_ctxs: Sequence[HarmonicContext],
        prev_exit_midi: Optional[int],
        used_citations: Sequence[str],
    ) -> float:
        """
        Compute the 4-term Neuro-Symbolic Verifier objective on a 2-bar candidate window:
          S = 0.35 * S_harmonic + 0.25 * S_voice_leading + 0.25 * S_stylometry + 0.15 * S_originality
        """
        pitched_all = [
            (b.second_half_chord if (e.onset_beats >= 1.95 and b.second_half_chord is not None) else b.chord_spec, e)
            for b in cand_bars
            for e in b.events
            if not e.is_rest and e.pitch_concert_midi is not None
        ]
        if not pitched_all:
            return 0.10

        # 1. S_harmonic: strong-beat chord/guide-tone concordance
        strong_total = 0
        strong_hits = 0.0
        for ch_spec, ev in pitched_all:
            p = int(ev.pitch_concert_midi)
            is_down = abs(ev.onset_beats - 0.0) < 0.20 or abs(ev.onset_beats - 2.0) < 0.20
            if is_down:
                strong_total += 1
                if ch_spec.is_guide_tone(p):
                    strong_hits += 1.0
                elif ch_spec.is_chord_tone(p):
                    strong_hits += 0.88
                elif ch_spec.is_tension_or_chord_tone(p):
                    strong_hits += 0.55
            else:
                if ch_spec.is_tension_or_chord_tone(p):
                    strong_hits += 0.15
        s_harmonic = min(1.0, strong_hits / max(1.0, float(strong_total)))

        # 2. S_voice_leading: smooth step/enclosure transitions & over-the-barline continuity
        pitches = [int(ev.pitch_concert_midi) for _, ev in pitched_all]
        diffs = [abs(pitches[i + 1] - pitches[i]) for i in range(len(pitches) - 1)]
        if prev_exit_midi is not None and pitches:
            diffs.insert(0, abs(pitches[0] - prev_exit_midi))
        smooth_steps = sum(1 for d in diffs if d <= 4)
        wide_leaps = sum(1 for d in diffs if d > 7)

        # Explicitly check internal barline transitions (Bar k -> Bar k+1) for over-the-barline voice leading
        barline_Bonus = 0.0
        for b_i in range(len(cand_bars) - 1):
            p_cur = [int(e.pitch_concert_midi) for e in cand_bars[b_i].events if not e.is_rest and e.pitch_concert_midi is not None]
            p_nxt = [int(e.pitch_concert_midi) for e in cand_bars[b_i + 1].events if not e.is_rest and e.pitch_concert_midi is not None]
            if p_cur and p_nxt and abs(p_nxt[0] - p_cur[-1]) <= 3:
                barline_Bonus += 0.08
            elif not p_cur or len(p_cur) < 4:
                barline_Bonus -= 0.25  # Penalize sparse/broken bars inside a phrase!

        s_voice_leading = max(0.0, min(1.0, (smooth_steps / max(1, len(diffs))) - 0.12 * wide_leaps + barline_Bonus))

        # 3. S_stylometry: reward sustained multi-bar phrase flow without mid-phrase dropouts
        total_beats = 4.0 * len(cand_bars)
        rest_beats = sum(e.duration_beats for b in cand_bars for e in b.events if e.is_rest)
        rest_ratio = rest_beats / max(1.0, total_beats)
        notes_per_bar = len(pitched_all) / float(len(cand_bars))

        sparse_bars = sum(
            1 for b in cand_bars
            if sum(1 for e in b.events if not e.is_rest and e.pitch_concert_midi is not None) < 4
        )
        rest_err = abs(rest_ratio - self.target_rest_ratio)
        dens_err = abs(notes_per_bar - self.empirical_notes_per_bar) / 8.0
        s_stylometry = max(0.0, min(1.0, 1.0 - 1.2 * rest_err - 0.5 * dens_err - 0.15 * sparse_bars))

        # 4. S_originality: anti-repetition penalty if any measure citation in the window was already used earlier in the solo
        win_cites = [b.historical_citation for b in cand_bars if b.historical_citation]
        if any(c in used_citations for c in win_cites):
            s_originality = -2.0  # Never repeat the exact same source measure twice in one solo!
        else:
            s_originality = 1.0

        return (
            0.34 * s_harmonic
            + 0.32 * s_voice_leading
            + 0.20 * s_stylometry
            + 0.14 * s_originality
        )

    def generate(
        self,
        chord_symbols: Sequence[str],
        title: str = "Generated Solo",
        bpm: float = 180.0,
        seed: int = 42,
    ) -> GeneratedSolo:
        assert self.model_1d is not None and self.model_2a is not None and self.model_2b is not None
        h_contexts = build_harmonic_contexts(chord_symbols)
        total_bars = len(h_contexts)

        # Generate B=8 full candidate choruses across Macro-Phrase LLM (2B), Sub-Bar Cell LLM (2A), & Hierarchical Markov (1D)
        candidate_solos: List[GeneratedSolo] = [
            self.model_2b.generate(chord_symbols, title=title, bpm=bpm, seed=seed + 101),
            self.model_2b.generate(chord_symbols, title=title, bpm=bpm, seed=seed + 202),
            self.model_2b.generate(chord_symbols, title=title, bpm=bpm, seed=seed + 303),
            self.model_2a.generate(chord_symbols, title=title, bpm=bpm, seed=seed + 404),
            self.model_2a.generate(chord_symbols, title=title, bpm=bpm, seed=seed + 505),
            self.model_1d.generate(chord_symbols, title=title, bpm=bpm, seed=seed + 606),
            self.model_1d.generate(chord_symbols, title=title, bpm=bpm, seed=seed + 707),
            self.model_1d.generate(chord_symbols, title=title, bpm=bpm, seed=seed + 808),
        ]

        # Beam selection over 4-bar phrase arches with over-the-barline voice-leading stitching
        selected_bars: List[GeneratedBar] = []
        prev_exit_midi: Optional[int] = None
        used_citations: List[str] = []

        for bar_cursor in range(0, total_bars, 4):
            win_end = min(total_bars, bar_cursor + 4)
            win_ctxs = h_contexts[bar_cursor:win_end]

            best_score = -1e9
            best_window_bars: List[GeneratedBar] = []

            for cand_solo in candidate_solos:
                w_bars = cand_solo.bars[bar_cursor:win_end]
                score = self._score_two_bar_window(w_bars, win_ctxs, prev_exit_midi, used_citations)
                if score > best_score:
                    best_score = score
                    best_window_bars = [
                        GeneratedBar(
                            bar_index=b.bar_index,
                            chord_symbol=b.chord_symbol,
                            chord_spec=b.chord_spec,
                            second_half_chord=b.second_half_chord,
                            events=list(b.events),
                            model_source_label=f"3:Hybrid[{b.model_source_label.split(':')[0]}]",
                            historical_citation=b.historical_citation,
                            phrase_archetype_label=b.phrase_archetype_label,
                        )
                        for b in w_bars
                    ]

            # Stitch boundary between previous 4-bar phrase and new winning 4-bar phrase
            if selected_bars and best_window_bars:
                first_new_pitched = [
                    e for e in best_window_bars[0].events if not e.is_rest and e.pitch_concert_midi is not None
                ]
                next_first_midi = int(first_new_pitched[0].pitch_concert_midi) if first_new_pitched else None
                if next_first_midi is not None:
                    prev_end_ch = selected_bars[-1].second_half_chord or selected_bars[-1].chord_spec
                    selected_bars[-1].events = stitch_phrase_boundary(
                        prev_bar_events=selected_bars[-1].events,
                        prev_chord=prev_end_ch,
                        next_first_midi=next_first_midi,
                        midi_range=self.midi_range,
                        allow_enclosure_bridge=True,
                    )

            selected_bars.extend(best_window_bars)
            last_pitched = [
                e for b in best_window_bars for e in b.events if not e.is_rest and e.pitch_concert_midi is not None
            ]
            if last_pitched:
                prev_exit_midi = int(last_pitched[-1].pitch_concert_midi)
            if best_window_bars:
                for b_win in best_window_bars:
                    if b_win.historical_citation:
                        used_citations.append(b_win.historical_citation)

        return GeneratedSolo(
            artist_id=self.artist_id,
            artist_name=self.artist_name,
            model_id=self.model_id,
            model_name=self.model_name,
            title=title,
            tempo_bpm=bpm,
            bars=selected_bars,
        )
