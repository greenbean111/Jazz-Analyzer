"""
Model 1C: Higher-Degree Whole-Phrase Markov (`markov_phrase.py`).
Treats entire 1-to-4 bar musical phrases (`PhraseUnit`) as states of a higher-order Markov chain,
relating complete musical sentences to each other via Two-Tier Macro-Archetype transitions +
Harmonic-Window Micro-Realization.
"""

from __future__ import annotations
import collections
import random
from typing import Dict, List, Optional, Sequence, Set, Tuple

from jazz_lab.core.harmony import build_harmonic_contexts
from jazz_lab.core.representation import (
    GeneratedBar,
    GeneratedSolo,
    SoloDocument,
)
from jazz_lab.dictionary.phrase_codebook import ArtistPhraseCodebook
from jazz_lab.models.base_model import BaseJazzModel


def _dd_arch_float() -> Dict[str, float]:
    return collections.defaultdict(float)


class WholePhraseMarkovModel(BaseJazzModel):
    model_id = "1C_markov_phrase"
    model_name = "Model 1C: Higher-Degree Whole-Phrase Markov (Phrase-to-Phrase Chain)"

    def __init__(self, artist_config: Dict[str, object], codebook: Optional[ArtistPhraseCodebook] = None) -> None:
        super().__init__(artist_config)
        self.codebook = codebook or ArtistPhraseCodebook(max_archetypes=96)
        # 2nd order: (prev2_arch, prev1_arch, win_tok) -> Counter[next_arch]
        self.order2_arch: Dict[Tuple[str, str, str], Dict[str, float]] = collections.defaultdict(
            _dd_arch_float
        )
        # 1st order: (prev1_arch, win_tok) -> Counter[next_arch]
        self.order1_arch: Dict[Tuple[str, str], Dict[str, float]] = collections.defaultdict(
            _dd_arch_float
        )
        # Window prior: win_tok -> Counter[next_arch]
        self.win_prior: Dict[str, Dict[str, float]] = collections.defaultdict(
            _dd_arch_float
        )

    def fit(self, solos: Sequence[SoloDocument]) -> "WholePhraseMarkovModel":
        if not self.codebook.clusters:
            self.codebook.fit(solos)

        for s in solos:
            # Tier-1 Gold weight=1.0; Tier-2 Verified PDFs weight=0.30 for macro-phrase structure
            w = 1.0 if s.source_tier == 1 else float(s.tier_weight)
            phr_seq: List[Tuple[str, str]] = []
            for p in s.phrases:
                h_ctxs = [m.harmonic_context for m in p.measures if m.harmonic_context is not None]
                win_tok = self.codebook.classify_harmonic_window_token(h_ctxs)
                arch_tok = self.codebook.map_phrase_to_token(p)
                phr_seq.append((arch_tok, win_tok))

            for idx, (arch_tok, win_tok) in enumerate(phr_seq):
                self.win_prior[win_tok][arch_tok] += w
                if idx >= 1:
                    prev1_arch = phr_seq[idx - 1][0]
                    self.order1_arch[(prev1_arch, win_tok)][arch_tok] += w
                if idx >= 2:
                    prev2_arch = phr_seq[idx - 2][0]
                    prev1_arch = phr_seq[idx - 1][0]
                    self.order2_arch[(prev2_arch, prev1_arch, win_tok)][arch_tok] += w

        return self

    def sample_next_archetype(
        self,
        prev2_arch: Optional[str],
        prev1_arch: Optional[str],
        win_tok: str,
        rng: random.Random,
    ) -> str:
        dist: Optional[Dict[str, float]] = None
        if prev2_arch is not None and prev1_arch is not None:
            cand2 = self.order2_arch.get((prev2_arch, prev1_arch, win_tok))
            if cand2 and sum(cand2.values()) >= 0.8:
                dist = cand2
        if not dist and prev1_arch is not None:
            cand1 = self.order1_arch.get((prev1_arch, win_tok))
            if cand1 and sum(cand1.values()) >= 0.8:
                dist = cand1
        if not dist:
            dist = self.win_prior.get(win_tok)
        if not dist:
            return next(iter(self.codebook.clusters.keys()), "<PHRASE_ARCH_000>")

        archs: List[str] = []
        weights: List[float] = []
        for a_tok, w in dist.items():
            adj_w = float(w)
            if a_tok == prev1_arch:
                adj_w *= 0.35  # Encourage call-and-response contrast between consecutive phrases
            archs.append(a_tok)
            weights.append(max(1e-4, adj_w))
        return rng.choices(archs, weights=weights, k=1)[0]

    def generate(
        self,
        chord_symbols: Sequence[str],
        title: str = "Generated Solo",
        bpm: float = 180.0,
        seed: int = 42,
    ) -> GeneratedSolo:
        rng = random.Random(seed)
        h_contexts = build_harmonic_contexts(chord_symbols)
        total_bars = len(h_contexts)

        bars: List[GeneratedBar] = []
        prev2_arch: Optional[str] = None
        prev1_arch: Optional[str] = None
        recent_solos: Set[str] = set()
        cur_ref = sum(self.midi_range) // 2
        self.codebook._used_measure_ids = set()  # type: ignore

        bar_cursor = 0
        while bar_cursor < total_bars:
            # Segment target progression into long 4-bar over-the-barline phrase windows (or remaining bars)
            rem = total_bars - bar_cursor
            if rem >= 4:
                win_len = 4
            elif rem >= 2:
                win_len = 2
            else:
                win_len = rem
            win_ctxs = h_contexts[bar_cursor : bar_cursor + win_len]
            win_tok = self.codebook.classify_harmonic_window_token(win_ctxs)

            arch_tok = self.sample_next_archetype(prev2_arch, prev1_arch, win_tok, rng)
            realized_bars, cur_ref, chosen_phr = self.codebook.realize_archetype_over_window(
                archetype_token=arch_tok,
                target_contexts=win_ctxs,
                ref_midi=cur_ref,
                midi_range=self.midi_range,
                recent_source_solos=recent_solos,
                rng=rng,
            )

            recent_solos = {chosen_phr.source_solo_id}
            prev2_arch = prev1_arch
            prev1_arch = arch_tok

            bar_cites = getattr(chosen_phr, "bar_citations", None)
            for local_idx, (dst_ctx, bar_evs) in enumerate(zip(win_ctxs, realized_bars)):
                cite_str = bar_cites[local_idx] if (bar_cites and local_idx < len(bar_cites)) else chosen_phr.source_citation
                bars.append(
                    GeneratedBar(
                        bar_index=bar_cursor + local_idx + 1,
                        chord_symbol=dst_ctx.display_symbol,
                        chord_spec=dst_ctx.active_chord,
                        second_half_chord=dst_ctx.second_half_chord,
                        events=bar_evs,
                        model_source_label=f"1C:Phrase_Markov({arch_tok})",
                        historical_citation=cite_str,
                        phrase_archetype_label=arch_tok,
                    )
                )
            bar_cursor += win_len

        return GeneratedSolo(
            artist_id=self.artist_id,
            artist_name=self.artist_name,
            model_id=self.model_id,
            model_name=self.model_name,
            title=title,
            tempo_bpm=bpm,
            bars=bars,
        )
