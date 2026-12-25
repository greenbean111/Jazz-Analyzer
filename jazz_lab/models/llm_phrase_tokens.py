"""
Model 2B: "Jazz as a Language" Causal Transformer over Whole-Phrase Tokens + Boundary Voice-Leading Adapter (`llm_phrase_tokens.py`).
Treats complete 1-to-4 bar musical phrases (`<PHRASE_ARCH_k>`) as tokens in a Multi-Head Causal Self-Attention
Transformer conditioned on Harmonic-Window tokens (`<WIN_...>`) and Breath tokens (`<BREATH_...>`),
coupled with a Symbolic/Neural Boundary Adapter (`stitch_phrase_boundary`) for seamless guide-tone resolution.
"""

from __future__ import annotations
import math
import random
from typing import Dict, List, Optional, Sequence, Set
import numpy as np

from jazz_lab.core.harmony import build_harmonic_contexts
from jazz_lab.core.representation import (
    GeneratedBar,
    GeneratedSolo,
    SoloDocument,
)
from jazz_lab.core.voice_leading import stitch_phrase_boundary
from jazz_lab.dictionary.phrase_codebook import ArtistPhraseCodebook, PHRASE_SPECIAL_TOKENS
from jazz_lab.models.base_model import BaseJazzModel
from jazz_lab.models.llm_cell_tokens import VectorizedCausalTransformerNet


class PhraseTokenTransformerModel(BaseJazzModel):
    model_id = "2B_llm_phrase"
    model_name = "Model 2B: 'Jazz as a Language' Causal Transformer (Whole-Phrase Tokens + Boundary Adapter)"

    def __init__(
        self,
        artist_config: Dict[str, object],
        codebook: Optional[ArtistPhraseCodebook] = None,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        epochs: int = 14,
    ) -> None:
        super().__init__(artist_config)
        self.codebook = codebook or ArtistPhraseCodebook(max_archetypes=96)
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.epochs = epochs
        self.max_len = 72
        self.net: Optional[VectorizedCausalTransformerNet] = None
        self.training_loss_history: List[float] = []

    def fit(self, solos: Sequence[SoloDocument]) -> "PhraseTokenTransformerModel":
        if not self.codebook.clusters:
            self.codebook.fit(solos)

        vocab_size = len(self.codebook.token_to_id)
        self.net = VectorizedCausalTransformerNet(
            vocab_size=vocab_size,
            d_model=self.d_model,
            n_heads=self.n_heads,
            max_len=self.max_len,
            seed=42,
        )

        windows: List[List[int]] = []
        for s in solos:
            seq = self.codebook.encode_solo_to_phrase_tokens(s)
            if len(seq) < 8:
                continue
            repeats = 3 if s.source_tier == 1 else 1
            for _ in range(repeats):
                if len(seq) <= self.max_len:
                    windows.append(seq)
                else:
                    for start in range(0, len(seq) - 8, 24):
                        windows.append(seq[start : start + self.max_len])

        if not windows:
            return self

        pad_id = self.codebook.token_to_id["<PAD>"]
        max_w = min(self.max_len, max(len(w) for w in windows))
        data = np.full((len(windows), max_w), pad_id, dtype=np.int64)
        for i, w in enumerate(windows):
            L = min(len(w), max_w)
            data[i, :L] = w[:L]

        rng = np.random.default_rng(42)
        batch_size = min(24, len(data))
        self.training_loss_history = []

        for ep in range(self.epochs):
            perm = rng.permutation(len(data))
            lr = 4e-3 * (0.5 * (1.0 + math.cos(math.pi * ep / max(1, self.epochs))))
            lr = max(5e-4, lr)
            ep_loss = 0.0
            steps = 0
            for b_start in range(0, len(data), batch_size):
                batch = data[perm[b_start : b_start + batch_size]]
                if batch.shape[1] < 2:
                    continue
                loss = self.net.train_step(batch[:, :-1], batch[:, 1:], pad_id=pad_id, lr=lr)
                ep_loss += loss
                steps += 1
            self.training_loss_history.append(round(ep_loss / max(1, steps), 4))

        return self

    def sample_archetype_from_llm(
        self,
        context_ids: List[int],
        recent_arch_ids: Sequence[int],
        rng_gen: np.random.Generator,
        temperature: float = 0.85,
        top_k: int = 8,
    ) -> str:
        assert self.net is not None
        first_arch_id = len(PHRASE_SPECIAL_TOKENS)
        vocab_size = len(self.codebook.token_to_id)
        if first_arch_id >= vocab_size:
            return "<PHRASE_ARCH_000>"

        logits = self.net.predict_next_logits(context_ids)
        arch_logits = logits[first_arch_id:vocab_size].copy()
        for r_id in recent_arch_ids[-2:]:
            if first_arch_id <= r_id < vocab_size:
                arch_logits[r_id - first_arch_id] -= 1.8

        arch_logits = arch_logits / max(0.1, temperature)
        k = min(top_k, len(arch_logits))
        top_indices = np.argpartition(arch_logits, -k)[-k:]
        top_vals = arch_logits[top_indices]
        top_vals = top_vals - np.max(top_vals)
        probs = np.exp(top_vals)
        probs = probs / np.sum(probs)

        chosen_local = int(rng_gen.choice(top_indices, p=probs))
        chosen_id = first_arch_id + chosen_local
        return self.codebook.id_to_token.get(chosen_id, "<PHRASE_ARCH_000>")

    def generate(
        self,
        chord_symbols: Sequence[str],
        title: str = "Generated Solo",
        bpm: float = 180.0,
        seed: int = 42,
    ) -> GeneratedSolo:
        rng_py = random.Random(seed)
        rng_np = np.random.default_rng(seed)
        h_contexts = build_harmonic_contexts(chord_symbols)
        total_bars = len(h_contexts)

        context_ids: List[int] = [self.codebook.token_to_id["<BOS>"]]
        recent_arch_ids: List[int] = []
        recent_solos: Set[str] = set()
        cur_ref = sum(self.midi_range) // 2
        bars: List[GeneratedBar] = []
        self.codebook._used_measure_ids = set()  # type: ignore

        bar_cursor = 0
        while bar_cursor < total_bars:
            rem = total_bars - bar_cursor
            if rem >= 4:
                win_len = 4
            elif rem >= 2:
                win_len = 2
            else:
                win_len = rem
            win_ctxs = h_contexts[bar_cursor : bar_cursor + win_len]
            win_tok = self.codebook.classify_harmonic_window_token(win_ctxs)
            context_ids.append(self.codebook.token_to_id.get(win_tok, 0))

            arch_tok = self.sample_archetype_from_llm(context_ids, recent_arch_ids, rng_np)
            arch_id = self.codebook.token_to_id.get(arch_tok, len(PHRASE_SPECIAL_TOKENS))
            context_ids.append(arch_id)
            recent_arch_ids.append(arch_id)

            realized_bars, cur_ref, chosen_phr = self.codebook.realize_archetype_over_window(
                archetype_token=arch_tok,
                target_contexts=win_ctxs,
                ref_midi=cur_ref,
                midi_range=self.midi_range,
                recent_source_solos=recent_solos,
                rng=rng_py,
            )
            breath_tok = "<BREATH_LONG>" if chosen_phr.total_rest_beats >= 1.5 else "<BREATH_SHORT>"
            context_ids.append(self.codebook.token_to_id[breath_tok])
            recent_solos = {chosen_phr.source_solo_id}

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
                        model_source_label=f"2B:LLM_Phrase({arch_tok})",
                        historical_citation=cite_str,
                        phrase_archetype_label=arch_tok,
                    )
                )
            bar_cursor += win_len

        for i in range(len(bars) - 1):
            cur_bar = bars[i]
            nxt_bar = bars[i + 1]
            nxt_pitched = [e for e in nxt_bar.events if not e.is_rest and e.pitch_concert_midi is not None]
            next_first_midi = int(nxt_pitched[0].pitch_concert_midi) if nxt_pitched else None
            if (cur_bar.phrase_archetype_label != nxt_bar.phrase_archetype_label or i % 2 == 1) and next_first_midi is not None:
                cur_bar.events = stitch_phrase_boundary(
                    prev_bar_events=cur_bar.events,
                    prev_chord=cur_bar.chord_spec,
                    next_first_midi=next_first_midi,
                    midi_range=self.midi_range,
                )

        return GeneratedSolo(
            artist_id=self.artist_id,
            artist_name=self.artist_name,
            model_id=self.model_id,
            model_name=self.model_name,
            title=title,
            tempo_bpm=bpm,
            bars=bars,
            metadata={"training_loss": self.training_loss_history[-1] if self.training_loss_history else 0.0},
        )
