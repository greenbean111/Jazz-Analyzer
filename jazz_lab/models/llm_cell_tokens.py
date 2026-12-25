"""
Model 2A: "Jazz as a Language" Causal Transformer over mBPE Sub-Bar Cell Tokens (`llm_cell_tokens.py`).
Implements a mathematically exact Vectorized Multi-Head Causal Self-Attention Transformer
with analytical backpropagation and AdamW optimization in pure NumPy (zero external C++/CUDA DLL issues),
training strictly on a single artist's bar-synchronous token stream:
  `<BOS> <BAR> <CHORD:q> <LOOKAHEAD:tag> <HALF_1> <CELL_a> <HALF_2> <CELL_b> ... <EOS>`
"""

from __future__ import annotations
import collections
import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from jazz_lab.core.harmony import build_harmonic_contexts
from jazz_lab.core.representation import (
    GeneratedBar,
    GeneratedSolo,
    NoteEvent,
    SoloDocument,
)
from jazz_lab.core.voice_leading import stitch_phrase_boundary
from jazz_lab.dictionary.mbpe_tokenizer import MusicalBPETokenizer, SPECIAL_TOKENS
from jazz_lab.models.base_model import BaseJazzModel


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.maximum(1e-12, np.sum(e, axis=axis, keepdims=True))


class VectorizedCausalTransformerNet:
    """
    Multi-Head Causal Self-Attention Transformer with Residual Connections, FFN,
    Analytical Backpropagation, and AdamW Optimizer.
    Architecture:
      - Token Embedding (V, d_model) + Learned Positional Embedding (max_len, d_model)
      - Multi-Head Causal Self-Attention (n_heads, d_k = d_model // n_heads)
      - Residual + ReLU Feed-Forward Network (d_model -> 2*d_model -> d_model)
      - Output Projection Head (d_model -> V)
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 96,
        n_heads: int = 4,
        max_len: int = 160,
        seed: int = 42,
    ) -> None:
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.max_len = max_len

        rng = np.random.default_rng(seed)
        scale = 1.0 / math.sqrt(d_model)

        self.params: Dict[str, np.ndarray] = {
            "tok_emb": rng.normal(0.0, scale, (vocab_size, d_model)).astype(np.float32),
            "pos_emb": rng.normal(0.0, scale, (max_len, d_model)).astype(np.float32),
            "Wq": rng.normal(0.0, scale, (d_model, d_model)).astype(np.float32),
            "Wk": rng.normal(0.0, scale, (d_model, d_model)).astype(np.float32),
            "Wv": rng.normal(0.0, scale, (d_model, d_model)).astype(np.float32),
            "Wo": rng.normal(0.0, scale, (d_model, d_model)).astype(np.float32),
            "W1": rng.normal(0.0, scale, (d_model, d_model * 2)).astype(np.float32),
            "b1": np.zeros((d_model * 2,), dtype=np.float32),
            "W2": rng.normal(0.0, scale / math.sqrt(2.0), (d_model * 2, d_model)).astype(np.float32),
            "b2": np.zeros((d_model,), dtype=np.float32),
            "W_out": rng.normal(0.0, scale, (d_model, vocab_size)).astype(np.float32),
            "b_out": np.zeros((vocab_size,), dtype=np.float32),
        }
        self.m_adam: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v_adam: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.step_count = 0

    def forward(self, idx: np.ndarray) -> Tuple[np.ndarray, Dict[str, object]]:
        """
        Forward pass for batch of token indices `idx` of shape (B, T).
        Returns `(logits, cache)` where `logits` has shape (B, T, V).
        """
        B, T = idx.shape
        H = self.n_heads
        D = self.d_model
        dk = self.d_k

        x_emb = self.params["tok_emb"][idx] + self.params["pos_emb"][:T][None, :, :]  # (B, T, D)

        # Multi-head causal projections
        Q = (x_emb @ self.params["Wq"]).reshape(B, T, H, dk).transpose(0, 2, 1, 3)  # (B, H, T, dk)
        K = (x_emb @ self.params["Wk"]).reshape(B, T, H, dk).transpose(0, 2, 1, 3)
        V = (x_emb @ self.params["Wv"]).reshape(B, T, H, dk).transpose(0, 2, 1, 3)

        scale_f = 1.0 / math.sqrt(dk)
        scores = (Q @ K.transpose(0, 1, 3, 2)) * scale_f  # (B, H, T, T)
        causal_mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        scores = np.where(causal_mask[None, None, :, :], -1e9, scores)
        attn = _softmax(scores, axis=-1)  # (B, H, T, T)

        attn_v = (attn @ V).transpose(0, 2, 1, 3).reshape(B, T, D)  # (B, T, D)
        attn_out = attn_v @ self.params["Wo"]
        h1 = x_emb + attn_out  # Residual 1

        # Position-wise Feed-Forward Network
        ff_pre = h1 @ self.params["W1"] + self.params["b1"]
        ff_act = np.maximum(0.0, ff_pre)
        ff_out = ff_act @ self.params["W2"] + self.params["b2"]
        h2 = h1 + ff_out  # Residual 2

        logits = h2 @ self.params["W_out"] + self.params["b_out"]  # (B, T, V)
        cache: Dict[str, object] = {
            "idx": idx,
            "x_emb": x_emb,
            "Q": Q,
            "K": K,
            "V": V,
            "attn": attn,
            "attn_v": attn_v,
            "h1": h1,
            "ff_pre": ff_pre,
            "ff_act": ff_act,
            "h2": h2,
        }
        return logits, cache

    def train_step(self, x_batch: np.ndarray, y_batch: np.ndarray, pad_id: int, lr: float = 3e-3) -> float:
        """Compute cross-entropy loss, analytical gradients, and update parameters with AdamW."""
        B, T = x_batch.shape
        H = self.n_heads
        D = self.d_model
        dk = self.d_k

        logits, cache = self.forward(x_batch)
        probs = _softmax(logits, axis=-1)  # (B, T, V)

        valid_mask = (y_batch != pad_id).astype(np.float32)  # (B, T)
        num_valid = max(1.0, float(np.sum(valid_mask)))

        # Cross-entropy loss
        b_idx = np.arange(B)[:, None]
        t_idx = np.arange(T)[None, :]
        picked_probs = np.maximum(1e-12, probs[b_idx, t_idx, y_batch])
        loss = float(-np.sum(np.log(picked_probs) * valid_mask) / num_valid)

        # Gradient w.r.t. logits
        dlogits = probs.copy()
        dlogits[b_idx, t_idx, y_batch] -= 1.0
        dlogits *= (valid_mask[:, :, None] / num_valid)

        h2 = cache["h2"]
        ff_act = cache["ff_act"]
        ff_pre = cache["ff_pre"]
        h1 = cache["h1"]
        attn_v = cache["attn_v"]
        attn = cache["attn"]
        Q = cache["Q"]
        K = cache["K"]
        V = cache["V"]
        x_emb = cache["x_emb"]

        grads: Dict[str, np.ndarray] = {}
        h2_flat = h2.reshape(-1, D)
        dlogits_flat = dlogits.reshape(-1, self.vocab_size)
        grads["W_out"] = h2_flat.T @ dlogits_flat
        grads["b_out"] = np.sum(dlogits_flat, axis=0)

        dh2 = (dlogits_flat @ self.params["W_out"].T).reshape(B, T, D)

        # Backprop through FFN
        ff_act_flat = ff_act.reshape(-1, D * 2)
        dh2_flat = dh2.reshape(-1, D)
        grads["W2"] = ff_act_flat.T @ dh2_flat
        grads["b2"] = np.sum(dh2_flat, axis=0)

        dff_act = (dh2_flat @ self.params["W2"].T).reshape(B, T, D * 2)
        dff_pre = dff_act * (ff_pre > 0.0).astype(np.float32)
        dff_pre_flat = dff_pre.reshape(-1, D * 2)
        h1_flat = h1.reshape(-1, D)
        grads["W1"] = h1_flat.T @ dff_pre_flat
        grads["b1"] = np.sum(dff_pre_flat, axis=0)

        dh1 = dh2 + (dff_pre_flat @ self.params["W1"].T).reshape(B, T, D)

        # Backprop through Attention Output projection
        attn_v_flat = attn_v.reshape(-1, D)
        dh1_flat = dh1.reshape(-1, D)
        grads["Wo"] = attn_v_flat.T @ dh1_flat
        dattn_v = (dh1_flat @ self.params["Wo"].T).reshape(B, T, H, dk).transpose(0, 2, 1, 3)  # (B, H, T, dk)

        # Backprop through Softmax Causal Attention
        dV = attn.transpose(0, 1, 3, 2) @ dattn_v  # (B, H, T, dk)
        dattn = dattn_v @ V.transpose(0, 1, 3, 2)  # (B, H, T, T)
        dscores = attn * (dattn - np.sum(dattn * attn, axis=-1, keepdims=True))
        causal_mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        dscores = np.where(causal_mask[None, None, :, :], 0.0, dscores) * (1.0 / math.sqrt(dk))

        dQ = dscores @ K  # (B, H, T, dk)
        dK = dscores.transpose(0, 1, 3, 2) @ Q  # (B, H, T, dk)

        dQ_flat = dQ.transpose(0, 2, 1, 3).reshape(-1, D)
        dK_flat = dK.transpose(0, 2, 1, 3).reshape(-1, D)
        dV_flat = dV.transpose(0, 2, 1, 3).reshape(-1, D)
        x_emb_flat = x_emb.reshape(-1, D)

        grads["Wq"] = x_emb_flat.T @ dQ_flat
        grads["Wk"] = x_emb_flat.T @ dK_flat
        grads["Wv"] = x_emb_flat.T @ dV_flat

        dx_emb = dh1 + (
            dQ_flat @ self.params["Wq"].T
            + dK_flat @ self.params["Wk"].T
            + dV_flat @ self.params["Wv"].T
        ).reshape(B, T, D)

        grads["pos_emb"] = np.zeros_like(self.params["pos_emb"])
        grads["pos_emb"][:T] = np.sum(dx_emb, axis=0)

        grads["tok_emb"] = np.zeros_like(self.params["tok_emb"])
        np.add.at(grads["tok_emb"], x_batch, dx_emb)

        # AdamW update
        self.step_count += 1
        beta1, beta2, eps, wd = 0.9, 0.999, 1e-8, 1e-2
        bc1 = 1.0 - (beta1 ** self.step_count)
        bc2 = 1.0 - (beta2 ** self.step_count)

        for name, p in self.params.items():
            g = np.clip(grads[name], -1.0, 1.0)
            self.m_adam[name] = beta1 * self.m_adam[name] + (1.0 - beta1) * g
            self.v_adam[name] = beta2 * self.v_adam[name] + (1.0 - beta2) * (g * g)
            m_hat = self.m_adam[name] / bc1
            v_hat = self.v_adam[name] / bc2
            p -= lr * (m_hat / (np.sqrt(v_hat) + eps) + wd * p)

        return loss

    def predict_next_logits(self, context_ids: Sequence[int]) -> np.ndarray:
        ctx = np.array([context_ids[-self.max_len :]], dtype=np.int64)
        logits, _ = self.forward(ctx)
        return logits[0, -1, :]


class CellTokenTransformerModel(BaseJazzModel):
    model_id = "2A_llm_cell"
    model_name = "Model 2A: 'Jazz as a Language' Causal Transformer (mBPE Cell Tokens)"

    def __init__(
        self,
        artist_config: Dict[str, object],
        tokenizer: Optional[MusicalBPETokenizer] = None,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        epochs: int = 12,
    ) -> None:
        super().__init__(artist_config)
        self.tokenizer = tokenizer or MusicalBPETokenizer(vocab_size=384)
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.epochs = epochs
        self.max_len = 84
        self.net: Optional[VectorizedCausalTransformerNet] = None
        self.training_loss_history: List[float] = []
        self.cell_log_prior: Dict[Tuple[str, int], np.ndarray] = {}

    def fit(self, solos: Sequence[SoloDocument]) -> "CellTokenTransformerModel":
        if not self.tokenizer.cell_entries:
            self.tokenizer.fit(solos)

        vocab_size = len(self.tokenizer.token_to_id)
        first_cell_id = len(SPECIAL_TOKENS)
        num_cells = max(1, vocab_size - first_cell_id)

        # Build empirical harmonic-conditioned cell log-priors to anchor Transformer logits
        counts_by_qh: Dict[Tuple[str, int], np.ndarray] = collections.defaultdict(
            lambda: np.ones((num_cells,), dtype=np.float32) * 0.1
        )
        for s in solos:
            w = 1.0 if s.source_tier == 1 else 0.20
            for c in s.cells:
                tok = self.tokenizer.map_cell_to_token(c)
                cid = self.tokenizer.token_to_id.get(tok, first_cell_id)
                if first_cell_id <= cid < vocab_size:
                    counts_by_qh[(c.chord_quality, c.half_index)][cid - first_cell_id] += w

        self.cell_log_prior = {}
        for k, arr in counts_by_qh.items():
            probs = arr / np.sum(arr)
            self.cell_log_prior[k] = np.log(np.maximum(1e-6, probs))

        self.net = VectorizedCausalTransformerNet(
            vocab_size=vocab_size,
            d_model=self.d_model,
            n_heads=self.n_heads,
            max_len=self.max_len,
            seed=42,
        )

        windows: List[List[int]] = []
        stride = 56
        win_size = 70
        for s in solos:
            tok_ids = self.tokenizer.encode_solo_to_tokens(s)
            if len(tok_ids) < 16:
                continue
            repeats = 2 if s.source_tier == 1 else 1
            for _ in range(repeats):
                if len(tok_ids) <= win_size:
                    windows.append(tok_ids)
                else:
                    for start in range(0, len(tok_ids) - 16, stride):
                        chunk = tok_ids[start : start + win_size]
                        if len(chunk) >= 16:
                            windows.append(chunk)

        if not windows:
            return self

        pad_id = self.tokenizer.token_to_id["<PAD>"]
        max_w = min(self.max_len, max(len(w) for w in windows))
        data = np.full((len(windows), max_w), pad_id, dtype=np.int64)
        for i, w in enumerate(windows):
            L = min(len(w), max_w)
            data[i, :L] = w[:L]

        rng = np.random.default_rng(42)
        batch_size = min(32, len(data))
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

    def _sample_cell_from_logits(
        self,
        context_ids: List[int],
        half_chord_quality: str,
        half_chord_root_pc: int,
        cur_ref_midi: int,
        half_idx: int,
        running_rest_ratio: float,
        recent_cell_ids: Sequence[int],
        rng_gen: np.random.Generator,
        temperature: float = 0.80,
        top_k: int = 10,
    ) -> str:
        assert self.net is not None
        first_cell_id = len(SPECIAL_TOKENS)
        vocab_size = len(self.tokenizer.token_to_id)
        if first_cell_id >= vocab_size:
            return "<CELL_000>"

        logits = self.net.predict_next_logits(context_ids)
        cell_logits = logits[first_cell_id:vocab_size].copy()

        prior = self.cell_log_prior.get((half_chord_quality, half_idx))
        if prior is not None and len(prior) == len(cell_logits):
            cell_logits = 0.78 * cell_logits + 0.28 * prior

        for r_id in recent_cell_ids[-4:]:
            if first_cell_id <= r_id < vocab_size:
                cell_logits[r_id - first_cell_id] -= 2.5

        rest_deficit = self.target_rest_ratio - running_rest_ratio
        for c_id in range(first_cell_id, vocab_size):
            t_str = self.tokenizer.id_to_token.get(c_id, "")
            ent = self.tokenizer.cell_entries.get(t_str)
            if ent is None:
                continue
            if rest_deficit > 0.03 and ent.rest_ratio >= 0.25:
                cell_logits[c_id - first_cell_id] += 1.4
            elif rest_deficit < -0.02 and ent.rest_ratio >= 0.40:
                cell_logits[c_id - first_cell_id] -= 2.8

            # Voice-leading bonus for cells whose opening note resolves by half-step or whole-step from cur_ref_midi
            first_p = next((e for e in ent.prototype_events if not e.is_rest and e.rel_pc is not None), None)
            if first_p is not None and first_p.rel_pc is not None:
                target_pc = (half_chord_root_pc + int(first_p.rel_pc)) % 12
                pc_dist = min((target_pc - (cur_ref_midi % 12)) % 12, ((cur_ref_midi % 12) - target_pc) % 12)
                if pc_dist in (1, 2):
                    cell_logits[c_id - first_cell_id] += 1.45
                elif pc_dist == 0:
                    cell_logits[c_id - first_cell_id] += 0.60

        cell_logits = cell_logits / max(0.1, temperature)
        k = min(top_k, len(cell_logits))
        top_indices = np.argpartition(cell_logits, -k)[-k:]
        top_vals = cell_logits[top_indices]
        top_vals = top_vals - np.max(top_vals)
        probs = np.exp(top_vals)
        probs = probs / np.sum(probs)

        chosen_local = int(rng_gen.choice(top_indices, p=probs))
        chosen_id = first_cell_id + chosen_local
        return self.tokenizer.id_to_token.get(chosen_id, "<CELL_000>")

    def generate(
        self,
        chord_symbols: Sequence[str],
        title: str = "Generated Solo",
        bpm: float = 180.0,
        seed: int = 42,
    ) -> GeneratedSolo:
        rng_gen = np.random.default_rng(seed)
        h_contexts = build_harmonic_contexts(chord_symbols)

        context_ids: List[int] = [self.tokenizer.token_to_id["<BOS>"]]
        recent_cell_ids: List[int] = []
        cur_ref = sum(self.midi_range) // 2
        bars: List[GeneratedBar] = []
        cum_rest_beats = 0.0
        cum_total_beats = 0.0

        for idx, ctx in enumerate(h_contexts):
            q_tok = f"<CHORD:{ctx.active_chord.quality_family}>"
            lk_tok = f"<LOOKAHEAD:{ctx.lookahead_tag}>"
            context_ids.extend([
                self.tokenizer.token_to_id["<BAR>"],
                self.tokenizer.token_to_id.get(q_tok, 0),
                self.tokenizer.token_to_id.get(lk_tok, 0),
            ])

            bar_events: List[NoteEvent] = []
            cites: List[str] = []
            for half_idx, (half_tok, offset) in enumerate((("<HALF_1>", 0.0), ("<HALF_2>", 2.0))):
                half_chord = ctx.chord_for_half(half_idx)
                context_ids.append(self.tokenizer.token_to_id[half_tok])
                run_rest = cum_rest_beats / max(2.0, cum_total_beats)
                cell_tok = self._sample_cell_from_logits(
                    context_ids=context_ids,
                    half_chord_quality=half_chord.quality_family,
                    half_chord_root_pc=half_chord.root_pc,
                    cur_ref_midi=cur_ref,
                    half_idx=half_idx,
                    running_rest_ratio=run_rest,
                    recent_cell_ids=recent_cell_ids,
                    rng_gen=rng_gen,
                )
                cell_id = self.tokenizer.token_to_id.get(cell_tok, len(SPECIAL_TOKENS))
                context_ids.append(cell_id)
                recent_cell_ids.append(cell_id)

                half_evs, cur_ref, cite = self.tokenizer.decode_cell_token_to_events(
                    cell_tok,
                    dst_chord=half_chord,
                    ref_midi=cur_ref,
                    half_bar_offset=offset,
                    midi_range=self.midi_range,
                )
                bar_events.extend(half_evs)
                cum_rest_beats += sum(e.duration_beats for e in half_evs if e.is_rest)
                cum_total_beats += 2.0
                cites.append(f"{cell_tok}:{cite.split('[')[0].strip()}")

            bars.append(
                GeneratedBar(
                    bar_index=idx + 1,
                    chord_symbol=ctx.display_symbol,
                    chord_spec=ctx.active_chord,
                    second_half_chord=ctx.second_half_chord,
                    events=bar_events,
                    model_source_label="2A:LLM_mBPE_Cell_V2",
                    historical_citation=" | ".join(cites),
                )
            )

        # Apply smooth over-the-barline chromatic enclosure / step stitching across bar boundaries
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
            metadata={"training_loss": self.training_loss_history[-1] if self.training_loss_history else 0.0},
        )
