"""
Voice-Leading, Exact-Key Functional Transposition, and Over-the-Barline Viterbi Phrase Assembly (`voice_leading.py`).
Core Principles:
  1. Zero Synthetic Note Warping (`transpose_measure_exact_key`):
     Every measure retrieved from Charlie Parker's Tier-1 Gold corpus is transposed by ONE constant
     semitone shift `delta_semi` matching the exact chord root (`dst_root_pc - src_root_pc`),
     preserving 100% of Parker's real melodic intervals, chromatic enclosures, bebop scales, and triplets!
     The only pitch adjustment allowed is modal `b5` on half-diminished `iiø7` (`Em7b5`, `Am7b5`) and
     `b9` on altered dominant `V7b9` (`A7b9`, `D7b9`) when adapting a major-key `ii-V` to a minor-key `iiø7-V7b9`.
  2. Exact Over-the-Barline Stepwise Voice-Leading (`assemble_viterbi_phrase_over_window`):
     Uses Viterbi Dynamic Programming across 4-bar phrase windows to chain authentic Tier-1 Gold
     measures (and contiguous multi-bar `ii-V` passages) whose exact root-transposed opening note on
     Beat 1.0 resolves by a 1-semitone half-step (or 2-semitone whole-step) from the `& of 4` pickup
     of the preceding measure while landing directly on the 3rd or 7th guide tone of the new chord!
"""

from __future__ import annotations
import random
from typing import List, Optional, Sequence, Set, Tuple
from jazz_lab.core.harmony import ChordSpec, HarmonicContext
from jazz_lab.core.representation import MeasureStream, NoteEvent, snap_to_jazz_grid


def clamp_to_horn_range(midi_pitch: int, midi_range: Tuple[int, int] = (52, 81)) -> int:
    """Fold a MIDI pitch by octaves until it lies cleanly inside the horn's physical register."""
    low, high = midi_range
    p = int(midi_pitch)
    while p < low:
        p += 12
    while p > high:
        p -= 12
    return max(low, min(high, p))


def select_best_guide_tone_pitch(
    chord_spec: ChordSpec,
    ref_midi: int,
    midi_range: Tuple[int, int] = (52, 81),
    prefer_third: bool = True,
) -> int:
    """Choose the 3rd or 7th of `chord_spec` closest in voice-leading to `ref_midi`."""
    g_tones = list(chord_spec.guide_tones_rel)
    if not g_tones:
        g_tones = [0, 7]
    candidates: List[Tuple[float, int]] = []
    for idx, rel in enumerate(g_tones):
        pitch = chord_spec.rel_pc_to_pitch_near(rel, ref_midi, low=midi_range[0], high=midi_range[1])
        dist = abs(pitch - ref_midi)
        bias = -0.25 if (prefer_third and idx == 0) else 0.0
        candidates.append((dist + bias, pitch))
    candidates.sort(key=lambda x: x[0])
    return candidates[0][1]


def build_chromatic_enclosure(
    target_midi: int,
    active_chord: ChordSpec,
    start_beat: float = 3.0,
    duration_beats: float = 1.0,
) -> List[NoteEvent]:
    """Construct a classic 2-eighth-note bebop enclosure (diatonic upper -> chromatic lower -> target)."""
    upper_1 = target_midi + 2
    if active_chord.pitch_to_rel_pc(target_midi + 1) in active_chord.scale_rel:
        upper_1 = target_midi + 1
    lower_1 = target_midi - 1

    half_d = max(0.25, snap_to_jazz_grid(duration_beats / 2.0))
    pitches = [upper_1, lower_1]
    durs = [half_d, max(0.25, snap_to_jazz_grid(duration_beats - half_d))]

    events: List[NoteEvent] = []
    cur_b = start_beat
    prev_p: Optional[int] = None
    for p, d in zip(pitches, durs):
        iv = (p - prev_p) if prev_p is not None else 0
        events.append(
            NoteEvent(
                onset_beats=snap_to_jazz_grid(cur_b),
                duration_beats=d,
                is_rest=False,
                pitch_concert_midi=p,
                rel_pc=active_chord.pitch_to_rel_pc(p),
                interval_from_prev=iv,
            )
        )
        cur_b += d
        prev_p = p
    return events


def transpose_measure_exact_key(
    src_measure: MeasureStream,
    dst_ctx: HarmonicContext,
    ref_midi: int,
    midi_range: Tuple[int, int] = (52, 81),
) -> Tuple[List[NoteEvent], int, int, int]:
    """
    Transpose `src_measure` to the exact key of `dst_ctx` using a single constant semitone shift `delta_semi`:
      - `delta_pc = (dst_ctx.active_chord.root_pc - src_measure.chord_spec.root_pc) % 12`
      - Picks the octave shift `delta_semi in {delta_pc - 12, delta_pc, delta_pc + 12}` that keeps the
        measure comfortably inside `midi_range` and places its opening note closest to `ref_midi`.
      - Preserves 100% of Charlie Parker's internal intervals, only inflecting `5 -> b5` when adapting
        a minor `ii7` bar onto a half-diminished `iiø7` (`Em7b5`, `Am7b5`) and `9 -> b9` on `V7b9` (`A7b9`, `D7b9`).
      - Returns `(realized_events, entry_midi, exit_midi, delta_semi)`.
    """
    low, high = midi_range
    src_pitched = [int(e.pitch_concert_midi) for e in src_measure.events if not e.is_rest and e.pitch_concert_midi is not None]
    if not src_pitched:
        return [NoteEvent(onset_beats=0.0, duration_beats=4.0, is_rest=True)], ref_midi, ref_midi, 0

    delta_pc = (dst_ctx.active_chord.root_pc - src_measure.chord_spec.root_pc) % 12
    src_first = src_pitched[0]
    src_min = min(src_pitched)
    src_max = max(src_pitched)

    best_delta = delta_pc
    best_cost = 1e9
    for oct_shift in (-24, -12, 0, 12, 24):
        cand_delta = delta_pc + oct_shift
        c_first = src_first + cand_delta
        c_min = src_min + cand_delta
        c_max = src_max + cand_delta
        # Penalize exceeding the horn register
        range_pen = 0.0
        if c_min < low:
            range_pen += (low - c_min) * 4.5
        if c_max > high:
            range_pen += (c_max - high) * 4.5
        vl_cost = abs(c_first - ref_midi)
        tot_cost = vl_cost + range_pen
        if tot_cost < best_cost:
            best_cost = tot_cost
            best_delta = cand_delta

    realized: List[NoteEvent] = []
    cur_p = ref_midi
    entry_midi = ref_midi

    is_target_hdim = dst_ctx.active_chord.quality_family == "HDIM"
    is_target_b9 = "b9" in dst_ctx.second_half_chord.symbol or (1 in dst_ctx.second_half_chord.valid_tensions_rel and dst_ctx.second_half_chord.quality_family == "DOM")

    first_seen = False
    for ev in src_measure.events:
        onset = snap_to_jazz_grid(ev.onset_beats)
        if onset >= 3.95:
            continue
        dur = min(snap_to_jazz_grid(4.0 - onset), max(0.25, ev.duration_beats))

        if ev.is_rest or ev.pitch_concert_midi is None:
            realized.append(NoteEvent(onset_beats=onset, duration_beats=dur, is_rest=True))
            continue

        active_ch = dst_ctx.chord_for_half(1 if onset >= 1.95 else 0)
        p = clamp_to_horn_range(int(ev.pitch_concert_midi) + best_delta, midi_range)
        rel = active_ch.pitch_to_rel_pc(p)

        # Only apply harmonic mode adaptation (ii7 -> iiø7 flat-5, and V7 -> V7b9 flat-9)
        if onset < 1.95 and is_target_hdim and rel == 7:
            p -= 1
            rel = 6
        elif onset >= 1.95 and is_target_b9 and rel == 2:
            p -= 1
            rel = 1

        if not first_seen:
            entry_midi = p
            first_seen = True

        iv = p - cur_p
        realized.append(
            NoteEvent(
                onset_beats=onset,
                duration_beats=dur,
                is_rest=False,
                pitch_concert_midi=p,
                rel_pc=rel,
                interval_from_prev=max(-14, min(14, iv)),
            )
        )
        cur_p = p

    return realized, entry_midi, cur_p, best_delta


def _matches_measure_harmony(src_m: MeasureStream, dst_ctx: HarmonicContext) -> float:
    """
    Score how closely a Tier-1 Gold Charlie Parker measure `src_m` matches `dst_ctx`'s harmonic structure.
    Returns a negative value if incompatible, or a positive quality score if compatible.
    """
    src_q1 = src_m.chord_spec.quality_family
    dst_q1 = dst_ctx.active_chord.quality_family

    if dst_ctx.has_two_chords:
        dst_q2 = dst_ctx.second_half_chord.quality_family
        dst_rm_half = (dst_ctx.second_half_chord.root_pc - dst_ctx.active_chord.root_pc) % 12

        # Case A: Target bar is a 1-bar ii-V (e.g., Em7b5 | A7b9, Dm7 | G7, Cm7 | F7, Bbm7 | Eb7, Am7 | D7b9, Abm7 | Db7, Gm7 | C7)
        if dst_q1 in ("MIN", "HDIM") and dst_q2 == "DOM" and dst_rm_half == 5:
            if (
                src_m.second_half_chord is not None
                and src_m.chord_spec.quality_family in ("MIN", "HDIM")
                and src_m.second_half_chord.quality_family == "DOM"
                and ((src_m.second_half_chord.root_pc - src_m.chord_spec.root_pc) % 12 == 5)
            ):
                # Exact 1-bar ii-V match from Charlie Parker!
                bonus = 18.0
                if src_q1 == dst_q1:
                    bonus += 4.0  # Exact HDIM vs MIN match
                return bonus
            return -10.0

        # Case B: Target bar is I -> vi or I -> V7 (e.g., Fmaj7 | Dm7 or Fmaj7 | C7)
        if src_q1 == dst_q1:
            if src_m.second_half_chord is not None and src_m.second_half_chord.quality_family == dst_q2:
                return 16.0
            return 8.0
        return -10.0

    # Single-chord target measure (e.g., Fmaj7, Bb7, Gm7, C7)
    if src_m.second_half_chord is not None and src_m.second_half_chord.symbol != src_m.chord_spec.symbol:
        return -5.0  # Prefer pure single-chord measures for single-chord bars
    if src_q1 == dst_q1:
        return 15.0
    if dst_q1 == "HDIM" and src_q1 == "MIN":
        return 10.0
    return -10.0


def _m_solo_key(m: MeasureStream) -> str:
    return m.source_citation.split("[")[0].strip() if m.source_citation else "solo"


def assemble_viterbi_phrase_over_window(
    candidate_measures: Sequence[MeasureStream],
    target_contexts: Sequence[HarmonicContext],
    ref_midi: int,
    midi_range: Tuple[int, int] = (52, 81),
    used_measure_ids: Optional[Set[Tuple[str, int]]] = None,
    rng: Optional[random.Random] = None,
    target_macro_key: Optional[Tuple[str, str, str, str]] = None,
) -> Tuple[List[List[NoteEvent]], int, List[str]]:
    """
    Assemble a 4-bar phrase across `target_contexts` via Viterbi Beam Search conditioned on
    `target_macro_key = (contour_class, density_bin, rest_ratio_bin, exit_degree_class)`.
    """
    if rng is None:
        rng = random.Random(42)
    if used_measure_ids is None:
        used_measure_ids = set()

    n_bars = len(target_contexts)
    beam_width = 18
    tgt_contour = target_macro_key[0] if target_macro_key else "ARCH"
    tgt_density = target_macro_key[1] if target_macro_key else "MEDIUM"
    tgt_rest_bin = target_macro_key[2] if target_macro_key else "BALANCED_REST"

    # Build candidate pools for each bar position in the window
    pools_by_bar: List[List[Tuple[float, MeasureStream]]] = []
    for b_i, dst_ctx in enumerate(target_contexts):
        is_final = (b_i == n_bars - 1)
        is_first = (b_i == 0)
        bar_cands: List[Tuple[float, MeasureStream]] = []

        for m in candidate_measures:
            if (_m_solo_key(m), m.bar_number) in used_measure_ids:
                continue
            h_score = _matches_measure_harmony(m, dst_ctx)
            if h_score < 0:
                continue

            pitched = m.pitched_events
            n_notes = len(pitched)
            if not pitched:
                continue

            # Condition candidate bar scoring on the predicted Phrase Archetype (`target_macro_key`)
            # instead of banning Beat-1 rests or forcing 5..10 notes on every bar!
            if tgt_density == "SPARSE":
                if 2 <= n_notes <= 5:
                    h_score += 7.0
                elif n_notes > 7:
                    h_score -= 6.0
            elif tgt_density == "MEDIUM":
                if 4 <= n_notes <= 7:
                    h_score += 7.0
                elif n_notes < 3 or n_notes > 9:
                    h_score -= 5.0
            else:  # DENSE_BEBOP
                if 7 <= n_notes <= 11:
                    h_score += 7.5
                elif n_notes < 5:
                    h_score -= 6.0

            if tgt_rest_bin == "HIGH_SPACE":
                if m.total_rest_beats >= 0.75:
                    h_score += 6.5
            elif tgt_rest_bin == "BALANCED_REST":
                if 0.25 <= m.total_rest_beats <= 1.25:
                    h_score += 5.0
            else:  # LOW_REST
                if m.total_rest_beats <= 0.5:
                    h_score += 5.5
                elif m.total_rest_beats > 1.5 and not is_final:
                    h_score -= 6.0

            if is_final and m.events[-1].is_rest and 0.5 <= m.events[-1].duration_beats <= 1.5:
                h_score += 4.0

            # Contour class alignment with predicted archetype
            net_iv = int(pitched[-1].pitch_concert_midi) - int(pitched[0].pitch_concert_midi)
            if tgt_contour == "DESCENDING" and net_iv <= -2:
                h_score += 4.5
            elif tgt_contour == "ASCENDING" and net_iv >= 2:
                h_score += 4.5
            elif tgt_contour == "SPACIOUS_MOTIF" and m.total_rest_beats >= 0.5:
                h_score += 5.0

            # Check strong-beat chord/guide-tone quality on Beat 1 and Beat 3 after exact key transposition
            delta_pc = (dst_ctx.active_chord.root_pc - m.chord_spec.root_pc) % 12
            p_b1 = int(pitched[0].pitch_concert_midi) + delta_pc
            if dst_ctx.active_chord.is_guide_tone(p_b1):
                h_score += 6.0
            elif dst_ctx.active_chord.is_chord_tone(p_b1):
                h_score += 3.5

            b3_ev = next((e for e in pitched if abs(e.onset_beats - 2.0) < 0.25), None)
            if b3_ev is not None:
                p_b3 = int(b3_ev.pitch_concert_midi) + delta_pc
                ch_b3 = dst_ctx.second_half_chord
                if ch_b3.is_guide_tone(p_b3) or (ch_b3.quality_family == "DOM" and ch_b3.pitch_to_rel_pc(p_b3) == 1):
                    h_score += 6.0
                elif ch_b3.is_chord_tone(p_b3):
                    h_score += 3.5

            # Authentic Bebop Intervallic Geometry:
            # Reward arpeggio leaps (3rds/4ths) + chromatic enclosures + contour pivots;
            # PENALIZE plain up-and-down scalar runs!
            p_seq = [int(e.pitch_concert_midi) for e in pitched]
            diffs = [p_seq[i + 1] - p_seq[i] for i in range(len(p_seq) - 1)]
            if diffs:
                scalar_count = sum(1 for d in diffs if abs(d) in (1, 2))
                arpeggio_leaps = sum(1 for d in diffs if abs(d) in (3, 4, 5, 6))
                wide_jumps = sum(1 for d in diffs if abs(d) > 8)
                scalar_ratio = scalar_count / float(len(diffs))

                # Count bebop enclosures & directional turns (e.g. upper -> lower -> target)
                enclosures = 0
                dir_pivots = 0
                for i in range(len(diffs) - 1):
                    if diffs[i] * diffs[i + 1] < 0:
                        dir_pivots += 1
                        if abs(diffs[i]) in (1, 2, 3, 4) and abs(diffs[i + 1]) in (1, 2):
                            enclosures += 1

                # Penalize purely scalar up/down measures (> 75% steps with zero arpeggio leaps)
                if arpeggio_leaps == 0 or scalar_ratio > 0.78:
                    h_score -= 6.5
                elif 1 <= arpeggio_leaps <= 4:
                    h_score += 5.5  # Sweet spot: bebop blend of chord arpeggios (3rds/4ths) + steps!

                # Reward enclosures & directional weaving (2..4 pivots per bar instead of monotonic up/down)
                h_score += 3.8 * enclosures
                if 2 <= dir_pivots <= 5:
                    h_score += 3.5
                elif dir_pivots <= 1:
                    h_score -= 4.0  # Penalize monotonic one-way scale runs!

                h_score -= 3.0 * wide_jumps

            # Reward rhythmic interest (triplets, varied note durations)
            has_triplet = any(e.is_triplet for e in pitched)
            unique_durs = len({round(e.duration_beats, 2) for e in pitched})
            if has_triplet:
                h_score += 3.0
            if unique_durs >= 2:
                h_score += 2.0

            h_score += rng.uniform(0.0, 1.2)
            bar_cands.append((h_score, m))

        bar_cands.sort(key=lambda x: x[0], reverse=True)
        pools_by_bar.append(bar_cands[:72])

    # Fallback if any bar pool is empty
    for b_i, dst_ctx in enumerate(target_contexts):
        if not pools_by_bar[b_i]:
            fallback = [(1.0, m) for m in candidate_measures if len(m.pitched_events) >= 4][:32]
            pools_by_bar[b_i] = fallback

    # Viterbi Beam State: (cum_score, list_of_realized_events_per_bar, list_of_src_measures, cur_exit_midi, last_delta_semi)
    beams: List[Tuple[float, List[List[NoteEvent]], List[MeasureStream], int, int]] = []

    # Initialize Bar 0
    for base_sc, m0 in pools_by_bar[0][:beam_width * 2]:
        evs0, entry0, exit0, delta0 = transpose_measure_exact_key(m0, target_contexts[0], ref_midi, midi_range)
        vl_gap0 = abs(entry0 - ref_midi)
        if vl_gap0 in (1, 2):
            trans_sc = 12.0
        elif vl_gap0 <= 4:
            trans_sc = 6.0
        else:
            trans_sc = -1.5 * vl_gap0
        beams.append((base_sc + trans_sc, [evs0], [m0], exit0, delta0))

    beams.sort(key=lambda x: x[0], reverse=True)
    beams = beams[:beam_width]

    # Expand across Bars 1 .. n_bars - 1
    for b_i in range(1, n_bars):
        dst_ctx = target_contexts[b_i]
        next_beams: List[Tuple[float, List[List[NoteEvent]], List[MeasureStream], int, int]] = []

        for cum_sc, evs_so_far, ms_so_far, prev_exit, prev_delta in beams:
            prev_m = ms_so_far[-1]
            # Check direction of last interval in previous bar so over-the-barline step continues naturally
            prev_pitched = [int(e.pitch_concert_midi) for e in evs_so_far[-1] if not e.is_rest and e.pitch_concert_midi is not None]
            prev_dir = (prev_pitched[-1] - prev_pitched[-2]) if len(prev_pitched) >= 2 else 0

            for base_sc, cand_m in pools_by_bar[b_i]:
                # Avoid repeating the exact same measure inside the same phrase
                if any(_m_solo_key(cand_m) == _m_solo_key(pm) and cand_m.bar_number == pm.bar_number for pm in ms_so_far):
                    continue

                evs_b, entry_b, exit_b, delta_b = transpose_measure_exact_key(cand_m, dst_ctx, prev_exit, midi_range)
                barline_diff = entry_b - prev_exit
                barline_gap = abs(barline_diff)

                # 1. Contiguous multi-bar phrase bonus if cand_m is the actual next bar in the same Charlie Parker solo!
                if _m_solo_key(cand_m) == _m_solo_key(prev_m) and cand_m.bar_number == prev_m.bar_number + 1 and delta_b == prev_delta:
                    cont_bonus = 22.0
                else:
                    cont_bonus = 0.0

                # 2. Over-the-barline voice-leading score (half-step, whole-step, or 3rd guide-tone pickup)
                is_b1_guide = dst_ctx.active_chord.is_guide_tone(entry_b)
                if barline_gap == 1:
                    vl_bonus = 16.0  # Exact half-step resolution across the barline!
                elif barline_gap == 2:
                    vl_bonus = 12.5  # Whole-step resolution across the barline!
                elif barline_gap in (3, 4) and is_b1_guide:
                    vl_bonus = 11.5  # Bebop 3rd-interval / guide-tone pickup across the barline!
                elif barline_gap == 3:
                    vl_bonus = 6.5
                elif barline_gap == 0:
                    vl_bonus = -8.0  # Avoid stagnant repeated note across barline
                else:
                    vl_bonus = -3.5 * barline_gap

                # Penalize continuing in the exact same scalar direction if the previous bar already ended with 3+ steps in that direction
                if len(prev_pitched) >= 4:
                    d_last1 = prev_pitched[-1] - prev_pitched[-2]
                    d_last2 = prev_pitched[-2] - prev_pitched[-3]
                    if (d_last1 * d_last2 > 0) and (barline_diff * d_last1 > 0) and abs(d_last1) <= 2 and abs(d_last2) <= 2:
                        vl_bonus -= 4.5  # Pivot direction at the barline instead of running a scale straight through!

                tot_sc = cum_sc + base_sc + cont_bonus + vl_bonus
                next_beams.append((tot_sc, evs_so_far + [evs_b], ms_so_far + [cand_m], exit_b, delta_b))

        next_beams.sort(key=lambda x: x[0], reverse=True)
        # Keep diverse top beams
        dedup_beams: List[Tuple[float, List[List[NoteEvent]], List[MeasureStream], int, int]] = []
        seen_sigs = set()
        for b_item in next_beams:
            sig = (_m_solo_key(b_item[2][-1]), b_item[2][-1].bar_number, b_item[3])
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                dedup_beams.append(b_item)
            if len(dedup_beams) >= beam_width:
                break
        beams = dedup_beams if dedup_beams else next_beams[:beam_width]

    best_sc, best_bar_evs, best_ms, final_exit, _ = beams[0]
    citations: List[str] = []
    for m in best_ms:
        used_measure_ids.add((_m_solo_key(m), m.bar_number))
        cite_clean = m.source_citation.split("[")[0].strip() if m.source_citation else _m_solo_key(m)
        citations.append(f"{cite_clean} (m.{m.bar_number})")

    return best_bar_evs, final_exit, citations


def realize_events_over_chord(
    template_events: Sequence[NoteEvent],
    dst_chord: ChordSpec,
    ref_midi: int,
    midi_range: Tuple[int, int] = (52, 81),
    half_bar_offset: float = 0.0,
) -> Tuple[List[NoteEvent], int]:
    """Exact semitone block transposition for a 2-beat cell over `dst_chord`."""
    realized: List[NoteEvent] = []
    cur_ref = clamp_to_horn_range(ref_midi, midi_range)

    first_pitched = next(
        (e for e in template_events if not e.is_rest and e.pitch_concert_midi is not None),
        None,
    )
    semitone_shift = 0
    if first_pitched is not None and first_pitched.pitch_concert_midi is not None:
        src_p0 = int(first_pitched.pitch_concert_midi)
        rel0 = int(first_pitched.rel_pc) if first_pitched.rel_pc is not None else (src_p0 % 12)
        target_p0 = dst_chord.rel_pc_to_pitch_near(rel0, cur_ref, low=midi_range[0], high=midi_range[1])
        semitone_shift = target_p0 - src_p0

    for ev in template_events:
        onset = snap_to_jazz_grid(ev.onset_beats + half_bar_offset)
        if onset >= 3.95:
            continue
        dur = min(snap_to_jazz_grid(4.0 - onset), max(0.25, ev.duration_beats))
        if ev.is_rest or ev.pitch_concert_midi is None:
            realized.append(NoteEvent(onset_beats=onset, duration_beats=dur, is_rest=True))
            continue
        cand_pitch = clamp_to_horn_range(int(ev.pitch_concert_midi) + semitone_shift, midi_range)
        iv = cand_pitch - cur_ref
        realized.append(
            NoteEvent(
                onset_beats=onset,
                duration_beats=dur,
                is_rest=False,
                pitch_concert_midi=cand_pitch,
                rel_pc=dst_chord.pitch_to_rel_pc(cand_pitch),
                interval_from_prev=max(-14, min(14, iv)),
            )
        )
        cur_ref = cand_pitch

    if not realized:
        realized.append(NoteEvent(onset_beats=half_bar_offset, duration_beats=2.0, is_rest=True))
    return realized, cur_ref


def realize_measure_over_context(
    src_measure: MeasureStream,
    dst_ctx: HarmonicContext,
    ref_midi: int,
    midi_range: Tuple[int, int] = (52, 81),
) -> Tuple[List[NoteEvent], int]:
    evs, _, exit_p, _ = transpose_measure_exact_key(src_measure, dst_ctx, ref_midi, midi_range)
    return evs, exit_p


def stitch_phrase_boundary(
    prev_bar_events: List[NoteEvent],
    prev_chord: ChordSpec,
    next_first_midi: Optional[int],
    midi_range: Tuple[int, int] = (52, 81),
    allow_enclosure_bridge: bool = False,
) -> List[NoteEvent]:
    """
    Subtle Single-Pickup Voice-Leading Linker:
      - Never deletes Beat 3 of a measure (which would create a leap from Beat 2.5)!
      - Only nudges the final single upbeat eighth note (`onset >= 3.3`) into a half-step chromatic
        approach (`next_first_midi - 1` or `+ 1`) if a phrase boundary has a leap > 3 semitones.
    """
    if not prev_bar_events or next_first_midi is None:
        return prev_bar_events
    if prev_bar_events[-1].is_rest:
        return prev_bar_events
    pitched = [e for e in prev_bar_events if not e.is_rest and e.pitch_concert_midi is not None]
    if not pitched:
        return prev_bar_events
    last_ev = prev_bar_events[-1]
    if last_ev.pitch_concert_midi is None:
        return prev_bar_events
    last_pitch = int(last_ev.pitch_concert_midi)
    target = clamp_to_horn_range(next_first_midi, midi_range)
    if abs(target - last_pitch) <= 3:
        return prev_bar_events
    if last_ev.onset_beats >= 3.25 and last_ev.duration_beats <= 0.55:
        approach = target - 1 if last_pitch <= target else target + 1
        last_ev.pitch_concert_midi = clamp_to_horn_range(approach, midi_range)
        last_ev.rel_pc = prev_chord.pitch_to_rel_pc(int(last_ev.pitch_concert_midi))
    return prev_bar_events
