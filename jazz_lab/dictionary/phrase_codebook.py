"""
Artist Phrase Codebook (`phrase_codebook.py`).
Indexes 1-to-4 bar complete musical sentences (`PhraseUnit`) into Macro-Archetype Tokens
(`<PHRASE_ARCH_000>` ... `<PHRASE_ARCH_M>`) and provides harmonic-window retrieval +
chord-relative realization for:
  - Model 1C: Higher-Degree Whole-Phrase Markov
  - Model 1D: Coupled Hierarchical Markov
  - Model 2B: "Jazz as a Language" Whole-Phrase-Token Causal Transformer
  - Model 3:  Neuro-Symbolic Hybrid Ensemble
"""

from __future__ import annotations
import collections
from dataclasses import dataclass, field
import random
from typing import Dict, List, Optional, Sequence, Set, Tuple

from jazz_lab.core.harmony import HarmonicContext
from jazz_lab.core.representation import MeasureStream, NoteEvent, PhraseUnit, SoloDocument
from jazz_lab.core.voice_leading import assemble_viterbi_phrase_over_window

PHRASE_SPECIAL_TOKENS = [
    "<PAD>",
    "<BOS>",
    "<EOS>",
    "<WIN_MAJ>",
    "<WIN_MIN>",
    "<WIN_DOM>",
    "<WIN_II_V>",
    "<WIN_V_I>",
    "<WIN_TURNAROUND>",
    "<BREATH_SHORT>",
    "<BREATH_LONG>",
]


@dataclass
class PhraseArchetypeCluster:
    token_id: int
    token_str: str
    macro_key: Tuple[str, str, str, str]  # (contour_class, density_bin, rest_ratio_bin, exit_degree_class)
    weighted_count: float = 0.0
    phrases: List[PhraseUnit] = field(default_factory=list)

    @property
    def tier1_phrases(self) -> List[PhraseUnit]:
        t1 = [p for p in self.phrases if p.source_tier == 1]
        return t1 if t1 else self.phrases


class ArtistPhraseCodebook:
    """
    Indexes an individual artist's 1-to-4 bar phrases into discrete Macro-Archetype tokens
    and supports harmonically conditioned micro-realization over any target chord window.
    """

    def __init__(self, max_archetypes: int = 96) -> None:
        self.max_archetypes = max_archetypes
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        self.clusters: Dict[str, PhraseArchetypeCluster] = {}
        self.macro_key_to_token: Dict[Tuple[str, str, str, str], str] = {}
        self.all_phrases: List[PhraseUnit] = []
        self._init_special_tokens()

    def _init_special_tokens(self) -> None:
        for idx, tok in enumerate(PHRASE_SPECIAL_TOKENS):
            self.token_to_id[tok] = idx
            self.id_to_token[idx] = tok

    @staticmethod
    def compute_macro_key(phr: PhraseUnit) -> Tuple[str, str, str, str]:
        return (
            phr.contour_class,
            phr.density_bin,
            phr.rest_ratio_bin,
            phr.exit_degree_class,
        )

    @staticmethod
    def classify_harmonic_window_token(contexts: Sequence[HarmonicContext]) -> str:
        if not contexts:
            return "<WIN_MAJ>"
        if any(c.is_cadence_ii_V for c in contexts):
            return "<WIN_II_V>"
        if any(c.is_cadence_V_I for c in contexts):
            return "<WIN_V_I>"
        quals = [c.active_chord.quality_family for c in contexts]
        if len(set(quals)) >= 3:
            return "<WIN_TURNAROUND>"
        first_q = quals[0]
        if first_q in ("MIN", "HDIM"):
            return "<WIN_MIN>"
        if first_q == "DOM":
            return "<WIN_DOM>"
        return "<WIN_MAJ>"

    def fit(self, solos: Sequence[SoloDocument]) -> "ArtistPhraseCodebook":
        """Build the single-artist Phrase Codebook from segmented SoloDocuments."""
        key_weights: Dict[Tuple[str, str, str, str], float] = collections.defaultdict(float)
        key_phrases: Dict[Tuple[str, str, str, str], List[PhraseUnit]] = collections.defaultdict(list)
        self.all_phrases = []

        for s in solos:
            for p in s.phrases:
                self.all_phrases.append(p)
                mk = self.compute_macro_key(p)
                w = 1.0 if p.source_tier == 1 else float(p.tier_weight)
                key_weights[mk] += w
                key_phrases[mk].append(p)

        ranked_keys = sorted(key_weights.items(), key=lambda kv: kv[1], reverse=True)[: self.max_archetypes]
        base_id = len(PHRASE_SPECIAL_TOKENS)

        for rank_idx, (mk, w_tot) in enumerate(ranked_keys):
            tok_str = f"<PHRASE_ARCH_{rank_idx:03d}>"
            tok_id = base_id + rank_idx
            self.token_to_id[tok_str] = tok_id
            self.id_to_token[tok_id] = tok_str
            self.macro_key_to_token[mk] = tok_str
            self.clusters[tok_str] = PhraseArchetypeCluster(
                token_id=tok_id,
                token_str=tok_str,
                macro_key=mk,
                weighted_count=round(w_tot, 2),
                phrases=key_phrases[mk],
            )
        return self

    def map_phrase_to_token(self, phr: PhraseUnit) -> str:
        mk = self.compute_macro_key(phr)
        if mk in self.macro_key_to_token:
            return self.macro_key_to_token[mk]
        if self.clusters:
            return next(iter(self.clusters.keys()))
        return "<PHRASE_ARCH_000>"

    def encode_solo_to_phrase_tokens(self, solo: SoloDocument) -> List[int]:
        """
        Encode an entire solo as alternating Harmonic-Window + Phrase-Archetype + Breath tokens:
        `<BOS> <WIN_...> <PHRASE_ARCH_k> <BREATH_...> ... <EOS>`
        """
        ids: List[int] = [self.token_to_id["<BOS>"]]
        for phr in solo.phrases:
            h_ctxs = [m.harmonic_context for m in phr.measures if m.harmonic_context is not None]
            win_tok = self.classify_harmonic_window_token(h_ctxs)
            arch_tok = self.map_phrase_to_token(phr)
            breath_tok = "<BREATH_LONG>" if phr.total_rest_beats >= 1.5 else "<BREATH_SHORT>"
            ids.append(self.token_to_id.get(win_tok, 0))
            ids.append(self.token_to_id.get(arch_tok, 0))
            ids.append(self.token_to_id.get(breath_tok, 0))
        ids.append(self.token_to_id["<EOS>"])
        return ids

    def realize_archetype_over_window(
        self,
        archetype_token: str,
        target_contexts: Sequence[HarmonicContext],
        ref_midi: int,
        midi_range: Tuple[int, int] = (48, 82),
        recent_source_solos: Optional[Set[str]] = None,
        rng: Optional[random.Random] = None,
    ) -> Tuple[List[List[NoteEvent]], int, PhraseUnit]:
        """
        Given a predicted `archetype_token` and a target harmonic window (e.g., 2 bars),
        retrieve the highest-scoring compatible single-artist phrase and realize its
        chord-relative degrees and explicit `<REST>` events across `target_contexts`.
        """
        if rng is None:
            rng = random.Random(42)
        if recent_source_solos is None:
            recent_source_solos = set()

        cluster = self.clusters.get(archetype_token)
        t1_all = [p for p in self.all_phrases if p.source_tier == 1]
        base_pool = t1_all if t1_all else self.all_phrases

        # Collect Tier-1 Gold MeasureStreams conditioned on the predicted archetype's macro_key!
        cluster_phrases = cluster.tier1_phrases if cluster else []
        target_macro_key = cluster.macro_key if cluster else None
        seen_m_keys: Set[Tuple[str, int]] = set()
        candidate_measures: List[MeasureStream] = []

        # Prioritize measures from the predicted archetype cluster first, then compatible base_pool measures
        ordered_phrases = list(cluster_phrases)
        if len(ordered_phrases) < 28:
            for p in base_pool:
                if target_macro_key is None or p.density_bin == target_macro_key[1] or p.rest_ratio_bin == target_macro_key[2]:
                    ordered_phrases.append(p)
            if len(ordered_phrases) < 28:
                ordered_phrases.extend(base_pool)

        for phr in ordered_phrases:
            if phr.source_solo_id in recent_source_solos:
                continue
            for m in phr.measures:
                if m.is_uncertain_skip:
                    continue
                m_solo = m.source_citation.split("[")[0].strip() if m.source_citation else phr.source_solo_id
                mk = (m_solo, m.bar_number)
                if mk not in seen_m_keys:
                    seen_m_keys.add(mk)
                    candidate_measures.append(m)

        if not hasattr(self, "_used_measure_ids"):
            self._used_measure_ids: Set[Tuple[str, int]] = set()

        realized_bars, cur_ref, bar_citations = assemble_viterbi_phrase_over_window(
            candidate_measures=candidate_measures,
            target_contexts=target_contexts,
            ref_midi=ref_midi,
            midi_range=midi_range,
            used_measure_ids=self._used_measure_ids,
            rng=rng,
            target_macro_key=target_macro_key,
        )

        chosen = cluster_phrases[0] if cluster_phrases else base_pool[0]
        # Attach per-bar citation summary so each bar's exact Charlie Parker source measure is cited
        chosen_copy = PhraseUnit(
            phrase_id=chosen.phrase_id,
            source_solo_id=bar_citations[0].split("(")[0].strip() if bar_citations else chosen.source_solo_id,
            start_bar=chosen.start_bar,
            end_bar=chosen.end_bar,
            num_bars=len(target_contexts),
            harmonic_signature=chosen.harmonic_signature,
            contour_class=chosen.contour_class,
            density_bin=chosen.density_bin,
            rest_ratio_bin=chosen.rest_ratio_bin,
            entry_degree_class=chosen.entry_degree_class,
            exit_degree_class=chosen.exit_degree_class,
            archetype_key=chosen.archetype_key,
            measures=chosen.measures,
            cells=chosen.cells,
            entry_midi=chosen.entry_midi,
            exit_midi=cur_ref,
            net_pitch_delta=chosen.net_pitch_delta,
            total_notes=sum(sum(1 for e in b if not e.is_rest) for b in realized_bars),
            total_rest_beats=sum(sum(e.duration_beats for e in b if e.is_rest) for b in realized_bars),
            source_citation=" -> ".join(bar_citations[:2]) if bar_citations else chosen.source_citation,
            source_tier=1,
            tier_weight=1.0,
        )
        # Also store exact per-bar citations on `chosen_copy` for bar-level display
        chosen_copy.bar_citations = bar_citations  # type: ignore

        return realized_bars, cur_ref, chosen_copy
