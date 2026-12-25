"""
Hierarchical Segmenter (`phrase_segmenter.py` — V2 Half-Bar Harmony & Triplet Preservation):
Segments every SoloDocument into:
  1. Sub-Bar Functional Cells (`CellUnit`: 2-beat half-measure "words" conditioned on the exact
     active half-bar chord `Beat 1-2` vs `Beat 3-4`, preserving triplets and explicit `<REST>` tokens)
  2. Multi-Bar Musical Sentences (`PhraseUnit`: 1-to-4 bar complete jazz phrases segmented at
     breath rests >= 0.75 beats, cadential resolutions, 4-bar hypermeter, and `<SKIP_UNCERTAIN_SPAN>` barriers).
"""

from __future__ import annotations
from typing import List, Optional, Tuple
from jazz_lab.core.harmony import classify_lookahead
from jazz_lab.core.representation import (
    CellUnit,
    MeasureStream,
    NoteEvent,
    PhraseUnit,
    SoloDocument,
    snap_to_jazz_grid,
)


def classify_cell_type(events: List[NoteEvent], chord_tones_rel: Tuple[int, ...]) -> str:
    """Classify a 2-beat cell into its musical/bebop function."""
    pitched = [e for e in events if not e.is_rest and e.pitch_concert_midi is not None]
    rest_beats = sum(e.duration_beats for e in events if e.is_rest)
    total_beats = max(0.5, sum(e.duration_beats for e in events))

    if not pitched or (rest_beats / total_beats) >= 0.65:
        return "REST_SPACE"
    if len(pitched) == 1:
        return "CADENTIAL"

    pitches = [int(e.pitch_concert_midi) for e in pitched]
    diffs = [pitches[i + 1] - pitches[i] for i in range(len(pitches) - 1)]

    if len(diffs) >= 2:
        for i in range(len(diffs) - 1):
            if abs(diffs[i]) in (1, 2, 3) and abs(diffs[i + 1]) in (1, 2) and (diffs[i] * diffs[i + 1] < 0):
                return "ENCLOSURE"

    leap_count = sum(1 for d in diffs if abs(d) in (3, 4, 5))
    if leap_count >= max(1, len(diffs) // 2):
        return "ARPEGGIO"

    step_count = sum(1 for d in diffs if abs(d) in (1, 2))
    if step_count >= max(2, int(0.75 * len(diffs))):
        return "SCALAR_RUN"

    return "MOTIVIC_RHYTHM"


def extract_cells_from_measure(measure: MeasureStream, solo_id: str) -> List[CellUnit]:
    """
    Split a 4/4 measure into two 2.0-beat functional CellUnits (beats [0,2) and [2,4)),
    each conditioned on its own active half-bar chord (`chord_spec` vs `second_half_chord`).
    """
    if measure.is_uncertain_skip:
        return []

    cells: List[CellUnit] = []
    h_ctx = measure.harmonic_context

    for half_idx, (start_b, end_b) in enumerate(((0.0, 2.0), (2.0, 4.0))):
        if h_ctx is not None:
            half_chord = h_ctx.chord_for_half(half_idx)
            nxt_chord = h_ctx.next_chord_for_half(half_idx)
            root_motion, _, _, lookahead_tag = classify_lookahead(half_chord, nxt_chord)
        else:
            half_chord = measure.chord_at_beat(start_b)
            root_motion = 0
            lookahead_tag = "OTHER"

        half_events: List[NoteEvent] = []
        for ev in measure.events:
            ev_start = ev.onset_beats
            ev_end = ev.onset_beats + ev.duration_beats
            overlap_start = max(start_b, ev_start)
            overlap_end = min(end_b, ev_end)
            if overlap_end - overlap_start >= 0.15:
                rel_val = half_chord.pitch_to_rel_pc(int(ev.pitch_concert_midi)) if (not ev.is_rest and ev.pitch_concert_midi is not None) else None
                local_ev = NoteEvent(
                    onset_beats=snap_to_jazz_grid(overlap_start - start_b),
                    duration_beats=snap_to_jazz_grid(overlap_end - overlap_start),
                    is_rest=ev.is_rest,
                    pitch_concert_midi=ev.pitch_concert_midi,
                    rel_pc=rel_val,
                    interval_from_prev=ev.interval_from_prev,
                )
                half_events.append(local_ev)

        if not half_events:
            half_events.append(NoteEvent(onset_beats=0.0, duration_beats=2.0, is_rest=True))

        pitched = [e for e in half_events if not e.is_rest and e.pitch_concert_midi is not None]
        rest_beats = sum(e.duration_beats for e in half_events if e.is_rest)
        rest_ratio = min(1.0, rest_beats / 2.0)

        entry_rel = pitched[0].rel_pc if pitched else None
        exit_rel = pitched[-1].rel_pc if pitched else None
        entry_midi = pitched[0].pitch_concert_midi if pitched else None
        exit_midi = pitched[-1].pitch_concert_midi if pitched else None
        net_delta = (int(exit_midi) - int(entry_midi)) if (entry_midi is not None and exit_midi is not None) else 0

        sig = tuple(e.token_tuple for e in half_events)
        c_type = classify_cell_type(half_events, half_chord.chord_tones_rel)

        cells.append(
            CellUnit(
                cell_id=f"{solo_id}_m{measure.bar_number}_h{half_idx}",
                bar_number=measure.bar_number,
                half_index=half_idx,
                duration_beats=2.0,
                chord_quality=half_chord.quality_family,
                lookahead_tag=lookahead_tag,
                root_motion=root_motion,
                events=half_events,
                cell_signature=sig,
                entry_rel_pc=entry_rel,
                exit_rel_pc=exit_rel,
                entry_midi=entry_midi,
                exit_midi=exit_midi,
                net_pitch_delta=max(-12, min(12, net_delta)),
                cell_type=c_type,
                rest_ratio=round(rest_ratio, 3),
                note_count=len(pitched),
                source_solo_id=solo_id,
                source_citation=measure.source_citation,
                src_root_pc=half_chord.root_pc,
                source_tier=measure.source_tier,
                tier_weight=measure.tier_weight,
            )
        )
    return cells


def _classify_degree_class(rel_pc: Optional[int], chord_tones: Tuple[int, ...], guide_tones: Tuple[int, ...], is_leading_rest: bool) -> str:
    if is_leading_rest or rel_pc is None:
        return "REST_BOUNDARY"
    if rel_pc in guide_tones:
        return "GUIDE_3_7"
    if rel_pc in chord_tones:
        return "ROOT_5"
    return "TENSION_CHROM"


def _build_phrase_unit(
    solo_id: str,
    phrase_idx: int,
    measures: List[MeasureStream],
    cells: List[CellUnit],
) -> Optional[PhraseUnit]:
    """Construct a PhraseUnit from 1..4 contiguous verified measures."""
    pitched_all = [
        e for m in measures for e in m.events if not e.is_rest and e.pitch_concert_midi is not None
    ]
    if not pitched_all:
        return None

    num_bars = len(measures)
    total_beats = 4.0 * num_bars
    total_rest_beats = sum(m.total_rest_beats for m in measures)
    rest_ratio = total_rest_beats / total_beats
    notes_per_bar = len(pitched_all) / float(num_bars)

    if notes_per_bar < 4.5:
        density_bin = "SPARSE"
    elif notes_per_bar < 7.5:
        density_bin = "MEDIUM"
    else:
        density_bin = "DENSE_BEBOP"

    if rest_ratio < 0.15:
        rest_bin = "LOW_REST"
    elif rest_ratio < 0.35:
        rest_bin = "BALANCED_REST"
    else:
        rest_bin = "HIGH_SPACE"

    pitches = [int(e.pitch_concert_midi) for e in pitched_all]
    entry_midi = pitches[0]
    exit_midi = pitches[-1]
    peak_midi = max(pitches)
    net_delta = exit_midi - entry_midi

    if rest_ratio >= 0.38:
        contour_class = "SPACIOUS_MOTIF"
    elif peak_midi > max(entry_midi, exit_midi) + 3:
        contour_class = "ARCH"
    elif net_delta <= -3:
        contour_class = "DESCENDING"
    elif net_delta >= 3:
        contour_class = "ASCENDING"
    else:
        contour_class = "TERRACED"

    first_ev = measures[0].events[0] if measures[0].events else None
    last_ev = measures[-1].events[-1] if measures[-1].events else None
    last_ch = measures[-1].second_half_chord or measures[-1].chord_spec

    entry_deg = _classify_degree_class(
        pitched_all[0].rel_pc,
        measures[0].chord_spec.chord_tones_rel,
        measures[0].chord_spec.guide_tones_rel,
        bool(first_ev and first_ev.is_rest and first_ev.duration_beats >= 0.5),
    )
    exit_deg = _classify_degree_class(
        pitched_all[-1].rel_pc,
        last_ch.chord_tones_rel,
        last_ch.guide_tones_rel,
        bool(last_ev and last_ev.is_rest and last_ev.duration_beats >= 0.75),
    )

    harm_sig = tuple(
        (
            m.chord_spec.quality_family,
            m.harmonic_context.root_motion_semitones if m.harmonic_context else 0,
        )
        for m in measures
    )

    qual_summary = tuple(m.chord_spec.quality_family for m in measures)
    archetype_key = (
        num_bars,
        qual_summary,
        contour_class,
        density_bin,
        rest_bin,
        entry_deg,
        exit_deg,
    )

    start_bar = measures[0].bar_number
    end_bar = measures[-1].bar_number
    cite_base = measures[0].source_citation.split("[")[0].strip() if measures[0].source_citation else solo_id

    return PhraseUnit(
        phrase_id=f"{solo_id}_phr{phrase_idx:03d}_m{start_bar}_{end_bar}",
        source_solo_id=solo_id,
        start_bar=start_bar,
        end_bar=end_bar,
        num_bars=num_bars,
        harmonic_signature=harm_sig,
        contour_class=contour_class,
        density_bin=density_bin,
        rest_ratio_bin=rest_bin,
        entry_degree_class=entry_deg,
        exit_degree_class=exit_deg,
        archetype_key=archetype_key,
        measures=measures,
        cells=cells,
        entry_midi=entry_midi,
        exit_midi=exit_midi,
        net_pitch_delta=max(-16, min(16, net_delta)),
        total_notes=len(pitched_all),
        total_rest_beats=round(total_rest_beats, 2),
        source_citation=f"{cite_base} (mm.{start_bar}-{end_bar})",
        source_tier=measures[0].source_tier,
        tier_weight=measures[0].tier_weight,
    )


def segment_solo_document(solo: SoloDocument, target_phrase_bars: int = 2, max_phrase_bars: int = 4) -> SoloDocument:
    """Populate `solo.cells` and `solo.phrases` in place."""
    all_cells: List[CellUnit] = []
    phrases: List[PhraseUnit] = []

    buf_measures: List[MeasureStream] = []
    buf_cells: List[CellUnit] = []
    phrase_counter = 1

    def flush_buffer() -> None:
        nonlocal buf_measures, buf_cells, phrase_counter
        if buf_measures:
            phr = _build_phrase_unit(solo.solo_id, phrase_counter, list(buf_measures), list(buf_cells))
            if phr is not None:
                phrases.append(phr)
                phrase_counter += 1
        buf_measures = []
        buf_cells = []

    for m in solo.measures:
        if m.is_uncertain_skip:
            flush_buffer()
            continue
        if not m.pitched_events and not buf_measures:
            continue

        m_cells = extract_cells_from_measure(m, solo.solo_id)
        all_cells.extend(m_cells)
        buf_measures.append(m)
        buf_cells.extend(m_cells)

        ends_with_breath_rest = bool(m.events and m.events[-1].is_rest and m.events[-1].duration_beats >= 0.75)
        is_cadence_resolution = bool(m.harmonic_context and m.harmonic_context.is_cadence_V_I and len(buf_measures) >= 2)
        reached_max_bars = len(buf_measures) >= max_phrase_bars
        reached_target_with_rest = (len(buf_measures) >= target_phrase_bars) and ends_with_breath_rest
        reached_even_hypermeter = (len(buf_measures) == 2) and (m.bar_number % 2 == 0) and (ends_with_breath_rest or is_cadence_resolution)

        if reached_max_bars or reached_target_with_rest or reached_even_hypermeter or not m.pitched_events:
            flush_buffer()

    flush_buffer()
    solo.cells = all_cells
    solo.phrases = phrases
    return solo


def segment_corpus(solos: List[SoloDocument]) -> List[SoloDocument]:
    for s in solos:
        segment_solo_document(s)
    return solos
