"""
Model 1A: Bi-Directional Variable-Order Note/Rest Markov (PPM k=1..3) + Half-Bar Guide-Tone Bridge (`markov_note.py` — V2).
Upgrades in V2:
  - Tracks both Beat 1 (`active_chord`) and Beat 3 (`second_half_chord`) harmony inside every measure.
  - Preserves exact 1/12-beat Standard Jazz Notation durations (including `0.333`-beat triplets).
  - Bridges smoothly across both half-bar `ii-V` changes and barline downbeats.
"""

from __future__ import annotations
import collections
import random
from typing import Dict, List, Optional, Sequence, Tuple

from jazz_lab.core.harmony import HarmonicContext, build_harmonic_contexts
from jazz_lab.core.representation import (
    GeneratedBar,
    GeneratedSolo,
    NoteEvent,
    SoloDocument,
    snap_to_jazz_grid,
)
from jazz_lab.core.voice_leading import (
    clamp_to_horn_range,
    select_best_guide_tone_pitch,
)
from jazz_lab.models.base_model import BaseJazzModel

AtomicState = Tuple[bool, int, int, float]


def _dd_atomic_float() -> Dict[AtomicState, float]:
    return collections.defaultdict(float)


def _dd_int_float() -> Dict[int, float]:
    return collections.defaultdict(float)


class BiDirectionalNoteMarkovModel(BaseJazzModel):
    model_id = "1A_markov_note"
    model_name = "Model 1A: Variable-Order Note/Rest Markov (PPM + Half-Bar Guide-Tone Bridge)"

    def __init__(self, artist_config: Dict[str, object], max_order: int = 3, num_rollouts: int = 20) -> None:
        super().__init__(artist_config)
        self.max_order = max_order
        self.num_rollouts = num_rollouts
        self.ppm_tables: Dict[int, Dict[Tuple[str, Tuple[AtomicState, ...]], Dict[AtomicState, float]]] = {
            k: collections.defaultdict(_dd_atomic_float)
            for k in range(1, max_order + 1)
        }
        self.unigram_by_quality: Dict[str, Dict[AtomicState, float]] = collections.defaultdict(
            _dd_atomic_float
        )
        self.downbeat_rel_pcs: Dict[str, Dict[int, float]] = collections.defaultdict(
            _dd_int_float
        )

    @staticmethod
    def _event_to_state(ev: NoteEvent) -> AtomicState:
        if ev.is_rest or ev.rel_pc is None:
            return (True, -1, 0, ev.dur_bin)
        iv = max(-7, min(7, int(ev.interval_from_prev)))
        return (False, int(ev.rel_pc) % 12, iv, ev.dur_bin)

    def fit(self, solos: Sequence[SoloDocument]) -> "BiDirectionalNoteMarkovModel":
        for s in solos:
            w = 1.0 if s.source_tier == 1 else 0.08
            for m in s.measures:
                if m.is_uncertain_skip or not m.events:
                    continue
                states = [self._event_to_state(e) for e in m.events]
                if not states:
                    continue

                first_pitched = next((e for e in m.events if not e.is_rest and e.rel_pc is not None), None)
                if first_pitched is not None and first_pitched.rel_pc is not None:
                    self.downbeat_rel_pcs[m.chord_spec.quality_family][int(first_pitched.rel_pc)] += w

                for idx, (ev, st) in enumerate(zip(m.events, states)):
                    q_fam = m.chord_at_beat(ev.onset_beats).quality_family
                    self.unigram_by_quality[q_fam][st] += w
                    for k in range(1, self.max_order + 1):
                        if idx >= k:
                            hist = tuple(states[idx - k : idx])
                            self.ppm_tables[k][(q_fam, hist)][st] += w
        return self

    def _sample_next_state(
        self,
        q_fam: str,
        history: List[AtomicState],
        cur_rest_beats: float,
        in_triplet_group: int,
        rng: random.Random,
    ) -> AtomicState:
        # If mid-triplet, complete the 3-note triplet group cleanly on the beat
        if in_triplet_group in (1, 2) and history:
            last_rel = history[-1][1] if not history[-1][0] else 4
            step_iv = rng.choice([-2, -1, 1, 2])
            return (False, (last_rel + step_iv) % 12, step_iv, 0.333)

        dist: Optional[Dict[AtomicState, float]] = None
        for k in range(min(self.max_order, len(history)), 0, -1):
            hist_tuple = tuple(history[-k:])
            cand = self.ppm_tables[k].get((q_fam, hist_tuple))
            if cand and sum(cand.values()) >= 1.0:
                dist = cand
                break
        if not dist:
            dist = self.unigram_by_quality.get(q_fam)
        if not dist:
            return (False, 4, 2, 0.5)

        prevent_rest = (history and history[-1][0]) or (cur_rest_beats >= 1.5)
        items: List[AtomicState] = []
        weights: List[float] = []
        for st, w in dist.items():
            if prevent_rest and st[0]:
                continue
            adj_w = float(w)
            if st[0]:
                adj_w *= (self.target_rest_ratio / 0.18)
            items.append(st)
            weights.append(max(1e-4, adj_w))

        if not items:
            return (False, 4, 2, 0.5)
        return rng.choices(items, weights=weights, k=1)[0]

    def _rollout_single_bar(
        self,
        ctx: HarmonicContext,
        start_anchor_midi: int,
        beat3_target_midi: int,
        next_bar_target_midi: int,
        init_history: List[AtomicState],
        rng: random.Random,
    ) -> Tuple[float, List[NoteEvent], List[AtomicState], int]:
        events: List[NoteEvent] = []
        history = list(init_history)
        cursor = 0.0
        cur_midi = start_anchor_midi
        cur_rest_beats = 0.0
        triplet_count = 0

        while cursor < 3.88:
            active_ch = ctx.active_chord if cursor < 1.95 else ctx.second_half_chord
            st = self._sample_next_state(active_ch.quality_family, history, cur_rest_beats, triplet_count, rng)
            is_r, rel_pc, iv, dur_bin = st

            if abs(dur_bin - 0.333) < 0.04:
                # Only start a triplet on an exact beat boundary
                if triplet_count == 0 and abs(cursor - round(cursor)) > 0.08:
                    dur_bin = 0.5
                else:
                    triplet_count = (triplet_count + 1) % 3
            else:
                triplet_count = 0

            dur = min(snap_to_jazz_grid(4.0 - cursor), max(0.25, float(dur_bin)))

            if is_r:
                events.append(NoteEvent(onset_beats=cursor, duration_beats=dur, is_rest=True))
                cur_rest_beats += dur
            else:
                if not any(not e.is_rest for e in events):
                    pitch = active_ch.rel_pc_to_pitch_near(rel_pc, start_anchor_midi, low=self.midi_range[0], high=self.midi_range[1])
                elif ctx.has_two_chords and abs(cursor - 2.0) < 0.15:
                    pitch = active_ch.rel_pc_to_pitch_near(rel_pc, beat3_target_midi, low=self.midi_range[0], high=self.midi_range[1])
                else:
                    expected = clamp_to_horn_range(cur_midi + iv, self.midi_range)
                    pitch = active_ch.rel_pc_to_pitch_near(rel_pc, expected, low=self.midi_range[0], high=self.midi_range[1])
                actual_iv = pitch - cur_midi
                events.append(
                    NoteEvent(
                        onset_beats=cursor,
                        duration_beats=dur,
                        is_rest=False,
                        pitch_concert_midi=pitch,
                        rel_pc=active_ch.pitch_to_rel_pc(pitch),
                        interval_from_prev=max(-14, min(14, actual_iv)),
                    )
                )
                cur_midi = pitch
            history.append(st)
            cursor = snap_to_jazz_grid(cursor + dur)

        bridge_gap = abs(next_bar_target_midi - cur_midi)
        bridge_score = max(0.0, 14.0 - bridge_gap * 1.5)

        pitched = [e for e in events if not e.is_rest and e.pitch_concert_midi is not None]
        strong_hits = 0.0
        for e in pitched:
            ch = ctx.active_chord if e.onset_beats < 1.95 else ctx.second_half_chord
            if abs(e.onset_beats - 0.0) < 0.15 or abs(e.onset_beats - 2.0) < 0.15:
                if ch.is_guide_tone(int(e.pitch_concert_midi)):
                    strong_hits += 1.4
                elif ch.is_chord_tone(int(e.pitch_concert_midi)):
                    strong_hits += 1.0

        rest_ratio = cur_rest_beats / 4.0
        rest_penalty = abs(rest_ratio - self.target_rest_ratio) * 6.0

        total_score = bridge_score + strong_hits * 2.5 - rest_penalty
        return total_score, events, history[-self.max_order :], cur_midi

    def generate(
        self,
        chord_symbols: Sequence[str],
        title: str = "Generated Solo",
        bpm: float = 180.0,
        seed: int = 42,
    ) -> GeneratedSolo:
        rng = random.Random(seed)
        h_contexts = build_harmonic_contexts(chord_symbols)

        downbeat_targets: List[Tuple[int, int]] = []
        ref_p = sum(self.midi_range) // 2
        for idx, ctx in enumerate(h_contexts):
            t1 = select_best_guide_tone_pitch(ctx.active_chord, ref_midi=ref_p, midi_range=self.midi_range, prefer_third=(idx % 2 == 0))
            t3 = select_best_guide_tone_pitch(ctx.second_half_chord, ref_midi=t1, midi_range=self.midi_range, prefer_third=True)
            downbeat_targets.append((t1, t3))
            ref_p = t3

        bars: List[GeneratedBar] = []
        history: List[AtomicState] = []
        cur_midi = downbeat_targets[0][0]

        for idx, ctx in enumerate(h_contexts):
            _, beat3_target = downbeat_targets[idx]
            next_bar_target, _ = downbeat_targets[(idx + 1) % len(downbeat_targets)]
            best_tuple: Optional[Tuple[float, List[NoteEvent], List[AtomicState], int]] = None
            for _ in range(self.num_rollouts):
                cand = self._rollout_single_bar(ctx, cur_midi, beat3_target, next_bar_target, history, rng)
                if best_tuple is None or cand[0] > best_tuple[0]:
                    best_tuple = cand

            assert best_tuple is not None
            _, chosen_evs, history, cur_midi = best_tuple
            bars.append(
                GeneratedBar(
                    bar_index=idx + 1,
                    chord_symbol=ctx.display_symbol,
                    chord_spec=ctx.active_chord,
                    second_half_chord=ctx.second_half_chord,
                    events=chosen_evs,
                    model_source_label="1A:PPM_GuideTone_V2",
                    historical_citation=f"PPM(k={self.max_order})->{ctx.display_symbol}",
                )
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
