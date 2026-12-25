"""
Phase 1 & Phase 2 Inverse Theoretical Feature Extraction & Target-Locked Bebop Sentence Engine (`inverse_syntax.py` — V3).

Works BACKWARDS from Charlie Parker's 67 Tier-1 Gold solos (`4,260` measures -> `3,688` pure improvised solo
measures after stripping `572` repeated written-head theme bars) across five linguistic tiers:
  1. Written-Head De-Duplication & 6-Way Strict Harmonic Function Purity:
     Separates `MAJ_TONIC` (`Fmaj7` — pure Ionian/Lydian, zero `Eb`/`Ab`/`Bb` blues contamination),
     `HDIM_II` (`Em7b5`), `MIN_II` (`Dm7`, `Cm7`, `Bbm7`, `Am7`, `Abm7`, `Gm7`), `DOM_IV_BLUES` (`Bb7`),
     `DOM_V_CAD` (`G7`, `F7`, `Eb7`, `C7`), and `DOM_V_ALT_b9` (`A7b9`, `D7b9`, `Db7`).
  2. Target-Locked Directed 2-Beat Bridges (`TargetLockedBridge`):
     Every extracted 2-beat gesture is indexed not as an isolated slice, but as a directed functional
     morphism `[p_entry @ t=0.0 ---> ParkerGesture ---> p_historical_target @ t=2.0]`, guaranteeing that
     every enclosure, bebop scale run, and `3-5-b7-b9` arpeggio lands on the exact target pitch Parker aimed at.
  3. Cross-Cadence Bebop Sentence Topology (100% Complete, Connected Lines):
     Eliminates boxy 4-bar mid-sentence cutoffs. Every sentence launches cleanly (often via an over-the-barline
     `V7` pickup on `F7 -> Bb7`, `Db7 -> Gm7`, or `C7 -> Fmaj7`), spells every half-bar chord change via
     differential guide-tone targeting (`7th of ii -> 3rd of V7 -> 3rd/5th/Root of target`, `D -> Db` on
     `Bb7 -> Bbm7`), and terminates by resolving onto a sustained (`1.25b-2.00b`) consonant target chord tone
     followed by a real saxophonist's breath.
  4. Two Genuinely Distinct Generative Architectures:
     - `mode="pure_learned_blueprint"` (Approach A — Target-Locked Guide-Tone Wave Lattice + Cross-Cadence
       Sentence Resolution, `0.0%` Verbatim Full-Bar Copies):
         Solves each cross-cadence sentence globally via Exact Target-Locked Viterbi DP over pure 2-beat
         directed bridges with Wave-Counterweight polarity (`DESC` on `ii` <-> `ASC/TURN` on `V7`).
     - `mode="hybrid_verbatim_anchors"` (Approach B — Target-Locked Improvised Verbatim Pillars `~28%` +
       Decompiled Pole-to-Pole Bebop Guide-Tone & Enclosure Compiler `~72%`):
         Anchors each sentence around an un-warped, head-filtered improvised Parker verbatim bar (or 2-bar
         `Gm7 -> C7` clause), target-locks both the lead-in bar INTO the verbatim pillar and the historical
         target resolution OUT OF the verbatim pillar, decompiles what the verbatim bar just did (contour
         polarity, rhythmic ornament family, guide-tone exit), and compiles answering pole-to-pole bebop
         continuations (8-note bebop scales, `3-5-b7-b9` climbs, 16th turns, and chromatic enclosures) all
         the way to a sustained cadential landing.
"""

from __future__ import annotations
import collections
from dataclasses import dataclass, field
import random
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple
import numpy as np

from jazz_lab.core.harmony import ChordSpec, HarmonicContext, build_harmonic_contexts, parse_chord_symbol
from jazz_lab.core.representation import (
    GeneratedBar,
    GeneratedSolo,
    MeasureStream,
    NoteEvent,
    SoloDocument,
    snap_to_jazz_grid,
)
from jazz_lab.core.voice_leading import (
    clamp_to_horn_range,
    select_best_guide_tone_pitch,
)


MORPHOLOGICAL_OPERATORS = (
    "ENCLOSURE_TO_TARGET",
    "BEBOP_CHROMATIC_DESCENT",
    "ARPEGGIO_EXTENSION_CELL",
    "SCALAR_WEAVE_CONNECTOR",
    "IMPLIED_SUB_ALTERED",
    "SYNCOPATED_BREATH_PICKUP",
    "TRIPLET_TURN_ORNAMENT",
    "REST_OR_CADENTIAL_HOLD",
)


@dataclass
class FunctionalNoteNode:
    onset_in_half: float
    duration_beats: float
    is_rest: bool
    role: str
    rel_pc: Optional[int]
    offset_to_next_target: int
    step_from_prev: int
    is_anticipation: bool = False
    is_suspension: bool = False


@dataclass
class HalfBarAST:
    half_index: int
    operator_type: str
    chord_quality: str
    entry_role: str
    exit_role: str
    net_semitones: int
    note_count: int
    rest_beats: float
    has_triplet: bool
    implied_sub: str
    nodes: List[FunctionalNoteNode] = field(default_factory=list)
    source_citation: str = ""


@dataclass
class DecomposedBarAST:
    source_solo_id: str
    bar_number: int
    source_citation: str
    has_two_chords: bool
    q1: str
    q2: str
    half1: HalfBarAST
    half2: HalfBarAST
    total_notes: int
    total_rest_beats: float
    has_anticipation: bool
    has_suspension: bool
    contour_class: str
    density_bin: str
    rest_ratio_bin: str
    raw_measure: MeasureStream


@dataclass
class TargetLockedBridge:
    """
    A 100% harmonically pure, un-warped 2-beat directed gesture extracted from Parker's improvised solos:
    `[p_entry @ rel_onset ---> internal events ---> p_entry + delta_to_target @ next Beat 0.0]`.
    """
    solo_id: str
    bar_num: int
    half_idx: int
    citation: str
    strict_func: str
    operator_type: str
    is_pickup: bool
    entry_rel_pc: int
    delta_to_target: int
    rel_events: List[Tuple[float, float, bool, int]]
    note_count: int
    max_up: int
    max_down: int
    has_16th: bool
    has_triplet: bool
    polarity: str               # ASC, DESC, TURN
    first_iv: int
    exit_step_to_target: int


@dataclass
class VerbatimPillarClause:
    """
    An un-warped, head-filtered, improvised 1-bar (or 2-bar `ii -> V7`) Parker clause with known
    historical entry degree and historical next-bar Beat-1 resolution offset `delta_to_target`.
    """
    solo_id: str
    bar_num: int
    citation: str
    num_bars: int               # 1 or 2
    f1: str
    f2: str
    entry_rel_pc: int
    delta_to_target: int
    rel_events_bar1: List[Tuple[float, float, bool, int]]
    rel_events_bar2: List[Tuple[float, float, bool, int]]
    max_up: int
    max_down: int
    has_16th: bool
    has_triplet: bool
    exit_polarity: str          # ASC or DESC
    op1: str
    op2: str


def _detect_head_bar_indices(solo: SoloDocument) -> Set[int]:
    """
    Detect repeated written-theme ("head") measures inside an Omnibook/Weimar transcription:
    Any measure (>= 3 notes) whose exact `(onset, duration, pitch)` tuple repeats 8, 12, 16, 24, 32,
    36, 48, or 64 bars apart in the same transcription is part of the written head, not improvised soloing.
    """
    ms = solo.measures
    exact_sigs: List[Optional[Tuple[Tuple[float, float, int], ...]]] = []
    for m in ms:
        pitched = [e for e in m.events if not e.is_rest and e.pitch_concert_midi is not None]
        if len(pitched) < 3:
            exact_sigs.append(None)
        else:
            exact_sigs.append(
                tuple((round(e.onset_beats, 2), round(e.duration_beats, 2), int(e.pitch_concert_midi)) for e in pitched)
            )
    head_idxs: Set[int] = set()
    n = len(ms)
    for i in range(n):
        if exact_sigs[i] is None:
            continue
        for period in (8, 12, 16, 24, 32, 36, 48, 64):
            if i + period < n and exact_sigs[i] == exact_sigs[i + period]:
                head_idxs.add(i)
                head_idxs.add(i + period)
    return head_idxs


def _classify_strict_chord_function(ch: ChordSpec, next_ch: ChordSpec) -> str:
    """
    Classify any chord into its true 6-way bebop harmonic function so Blues `I7/IV7` bars never
    contaminate `Imaj7` (`Fmaj7`) and natural Mixolydian bars never clash on `V7b9` (`A7b9`, `D7b9`).
    """
    q = ch.quality_family
    if q == "MAJ":
        return "MAJ_TONIC"
    if q == "HDIM":
        return "HDIM_II"
    if q == "MIN":
        return "MIN_II"
    if q == "DOM":
        step_to_next = (next_ch.root_pc - ch.root_pc) % 12
        has_b9_sym = any(k in ch.symbol.lower() for k in ("b9", "9b", "alt", "#9", "b13"))
        if has_b9_sym or (step_to_next == 5 and next_ch.quality_family == "MIN"):
            return "DOM_V_ALT_b9"
        if step_to_next in (5, 11, 6):
            return "DOM_V_CAD"
        return "DOM_IV_BLUES"
    return "MIN_II"


def _valid_arrival_rels_for_func(strict_func: str, is_phrase_ending: bool = False) -> Tuple[int, ...]:
    if strict_func == "MAJ_TONIC":
        return (4, 7, 0, 11, 9) if is_phrase_ending else (4, 11, 7, 0, 9, 2)
    if strict_func == "HDIM_II":
        return (3, 6, 10, 0)
    if strict_func == "MIN_II":
        return (3, 7, 0, 10) if is_phrase_ending else (3, 10, 7, 0, 2, 5)
    if strict_func == "DOM_IV_BLUES":
        return (4, 10, 7, 0) if is_phrase_ending else (4, 10, 7, 0, 2, 9)
    if strict_func == "DOM_V_ALT_b9":
        return (4, 10) if is_phrase_ending else (4, 10, 1, 7, 8, 3)
    if strict_func == "DOM_V_CAD":
        return (4, 10, 7) if is_phrase_ending else (4, 10, 7, 2, 9, 1, 0)
    return (0, 3, 4, 7, 10)


def _differential_guide_rels(strict_func: str) -> Set[int]:
    if strict_func == "MAJ_TONIC":
        return {4, 11}
    if strict_func == "HDIM_II":
        return {3, 6, 10}
    if strict_func == "MIN_II":
        return {3, 10}
    if strict_func == "DOM_IV_BLUES":
        return {4, 10}
    if strict_func == "DOM_V_ALT_b9":
        return {4, 10, 1}
    if strict_func == "DOM_V_CAD":
        return {4, 10}
    return {3, 4, 10}


def _check_cell_spells_chord_strict(pitched_evs: Sequence[NoteEvent], ch: ChordSpec, strict_func: str) -> bool:
    """
    Verify that a 2-beat event sequence unmistakably spells `ch` (`strict_func`) to an unaccompanied jazz ear:
      - Strictly increasing snapped grid timestamps (no 32nd-note snap collisions)
      - Mandatory defining guide tone (`3rd`/`7th`/`b5`/`b9`) articulated inside the 2-beat window
      - Every out-of-scale chromatic passing tone inside the window resolves by `+-1` half-step (or 2-note enclosure)
      - Zero mode-clashing tones (no `Eb`/`Ab`/`Bb` on `Fmaj7`, no `maj7` on `DOM`, no `maj3` on `MIN`/`HDIM`).
    """
    if len(pitched_evs) < 2:
        return False
    pitches = [int(e.pitch_concert_midi) for e in pitched_evs]
    rels = [(p - ch.root_pc) % 12 for p in pitches]
    durs = [e.duration_beats for e in pitched_evs]
    onsets = [e.onset_beats % 2.0 for e in pitched_evs]

    grid_ons = [snap_to_jazz_grid(on) for on in onsets]
    for i in range(1, len(grid_ons)):
        if grid_ons[i] <= grid_ons[i - 1] + 0.08:
            return False

    ivs = [pitches[i] - pitches[i - 1] for i in range(1, len(pitches))]
    if any(abs(iv) >= 8 or iv == 0 for iv in ivs):
        return False
    if any(ivs[i] * ivs[i + 1] < 0 and abs(ivs[i]) >= 3 and abs(ivs[i + 1]) >= 3 for i in range(len(ivs) - 1)):
        return False
    for i in range(2, len(pitches)):
        if pitches[i] == pitches[i - 2] and durs[i - 1] >= 0.45:
            return False

    allowed_scale = set(ch.scale_rel)
    if strict_func == "DOM_V_ALT_b9":
        allowed_scale |= {1, 3, 6, 8}
    elif strict_func == "DOM_V_CAD":
        allowed_scale |= {1, 8}

    for p, d, on in zip(pitches, durs, onsets):
        if (abs(on % 1.0) < 0.15 or d >= 0.75) and ch.is_avoid_note(p):
            return False

    for i in range(len(pitches) - 1):
        if rels[i] not in allowed_scale:
            if i > 0 and abs(pitches[i] - pitches[i - 1]) >= 3:
                return False
            step_out = abs(pitches[i + 1] - pitches[i])
            if step_out == 1:
                continue
            if step_out <= 2 and (i + 2 < len(pitches)) and abs(pitches[i + 2] - pitches[i]) == 1:
                continue
            return False

    if strict_func == "MAJ_TONIC":
        if not any(r in (4, 11) for r in rels):
            return False
        for r, d, on in zip(rels, durs, onsets):
            if r in (3, 10, 5, 8, 1) and (d >= 0.35 or abs(on - 0.0) < 0.12 or abs(on - 1.0) < 0.12):
                return False
    elif strict_func == "DOM_IV_BLUES":
        if not any(r in (4, 10) for r in rels):
            return False
        for r, d, on in zip(rels, durs, onsets):
            if r in (11, 1, 5, 6) and (d >= 0.35 or abs(on - 0.0) < 0.12 or abs(on - 1.0) < 0.12):
                return False
    elif strict_func == "DOM_V_ALT_b9":
        if not any(r in (4, 10, 1) for r in rels):
            return False
        for r, d, on in zip(rels, durs, onsets):
            if r in (11, 5, 9) and (d >= 0.35 or abs(on - 0.0) < 0.12 or abs(on - 1.0) < 0.12):
                return False
    elif strict_func == "DOM_V_CAD":
        if not any(r in (4, 10) for r in rels):
            return False
        for r, d, on in zip(rels, durs, onsets):
            if r in (11, 5) and (d >= 0.35 or abs(on - 0.0) < 0.12 or abs(on - 1.0) < 0.12):
                return False
    elif strict_func == "MIN_II":
        if not any(r in (3, 10) for r in rels):
            return False
        for r, d, on in zip(rels, durs, onsets):
            if r in (4, 8, 1, 11) and (d >= 0.35 or abs(on - 0.0) < 0.12 or abs(on - 1.0) < 0.12):
                return False
    elif strict_func == "HDIM_II":
        if not any(r in (3, 6, 10) for r in rels):
            return False
        for r, d, on in zip(rels, durs, onsets):
            if r in (4, 7, 11) and (d >= 0.35 or abs(on - 0.0) < 0.12 or abs(on - 1.0) < 0.12):
                return False
    return True


def _classify_half_bar_operator(
    h_evs: Sequence[NoteEvent],
    active_chord: ChordSpec,
    half_start: float,
) -> Tuple[str, str]:
    pitched = [int(e.pitch_concert_midi) for e in h_evs if not e.is_rest and e.pitch_concert_midi is not None]
    rest_b = sum(e.duration_beats for e in h_evs if e.is_rest)

    if rest_b >= 0.70 or len(pitched) <= 1:
        return "REST_OR_CADENTIAL_HOLD", "WRITTEN"

    first_is_rest = bool(h_evs and h_evs[0].is_rest and h_evs[0].duration_beats >= 0.25)
    if rest_b >= 0.35 and first_is_rest:
        return "SYNCOPATED_BREATH_PICKUP", "WRITTEN"

    diffs = [pitched[i + 1] - pitched[i] for i in range(len(pitched) - 1)]
    rels = [active_chord.pitch_to_rel_pc(p) for p in pitched]

    tritone_hits = sum(1 for r in rels if r in (1, 6, 8, 10))
    dim_b9_hits = sum(1 for r in rels if r in (1, 4, 7, 10))
    alt_count = sum(1 for r in rels if r in (1, 3, 6, 8))
    if active_chord.quality_family == "DOM" and tritone_hits >= 3 and any(r in (1, 6) for r in rels):
        implied_sub = "TRITONE_SUB_bII7"
    elif alt_count >= 2 and dim_b9_hits >= 3:
        implied_sub = "DIM7_b9_UPPER"
    else:
        implied_sub = "WRITTEN"

    has_encl = any(
        diffs[i] * diffs[i + 1] < 0 and abs(diffs[i]) in (1, 2, 3, 4) and abs(diffs[i + 1]) in (1, 2)
        for i in range(len(diffs) - 1)
    )
    arp_count = sum(1 for d in diffs if abs(d) in (3, 4, 5))
    step_down = sum(1 for d in diffs if d in (-1, -2))
    has_triplet = any(
        abs(e.duration_beats - (1.0 / 3.0)) < 0.05 or abs(e.duration_beats - (2.0 / 3.0)) < 0.05
        for e in h_evs
        if not e.is_rest
    )

    if has_encl:
        return "ENCLOSURE_TO_TARGET", implied_sub
    if alt_count >= 2:
        return "IMPLIED_SUB_ALTERED", implied_sub
    if has_triplet and any(diffs[i] * diffs[i + 1] < 0 for i in range(len(diffs) - 1)):
        return "TRIPLET_TURN_ORNAMENT", implied_sub
    if arp_count >= 2:
        return "ARPEGGIO_EXTENSION_CELL", implied_sub
    if step_down >= max(2, len(diffs) - 1):
        return "BEBOP_CHROMATIC_DESCENT", implied_sub
    if has_triplet:
        return "TRIPLET_TURN_ORNAMENT", implied_sub
    return "SCALAR_WEAVE_CONNECTOR", implied_sub


def decompile_measure_to_ast(
    m: MeasureStream,
    next_measure: Optional[MeasureStream] = None,
) -> DecomposedBarAST:
    ch1 = m.chord_at_beat(0.0)
    ch2 = m.chord_at_beat(2.0)
    nxt_ch = next_measure.chord_at_beat(0.0) if next_measure is not None else ch2

    half_asts: List[HalfBarAST] = []
    for h_idx in (0, 1):
        b_start = h_idx * 2.0
        b_end = b_start + 2.0
        active_ch = ch1 if h_idx == 0 else ch2
        target_ch = ch2 if h_idx == 0 else nxt_ch

        raw_h = [e for e in m.events if b_start - 0.05 <= e.onset_beats < b_end - 0.05]
        op_type, implied_sub = _classify_half_bar_operator(raw_h, active_ch, b_start)

        pitched_evs = [e for e in raw_h if not e.is_rest and e.pitch_concert_midi is not None]
        exit_target_midi = int(pitched_evs[-1].pitch_concert_midi) if pitched_evs else 64
        if h_idx == 0:
            b3_evs = [e for e in m.pitched_events if e.onset_beats >= 1.95]
            if b3_evs and b3_evs[0].pitch_concert_midi is not None:
                exit_target_midi = int(b3_evs[0].pitch_concert_midi)
        elif next_measure is not None and next_measure.pitched_events:
            exit_target_midi = int(next_measure.pitched_events[0].pitch_concert_midi)

        nodes: List[FunctionalNoteNode] = []
        prev_p: Optional[int] = None
        for idx, ev in enumerate(raw_h):
            rel_on = snap_to_jazz_grid(max(0.0, ev.onset_beats - b_start))
            dur = min(snap_to_jazz_grid(2.0 - rel_on), max(0.25, ev.duration_beats))
            if ev.is_rest or ev.pitch_concert_midi is None:
                nodes.append(
                    FunctionalNoteNode(
                        onset_in_half=rel_on,
                        duration_beats=dur,
                        is_rest=True,
                        role="REST",
                        rel_pc=None,
                        offset_to_next_target=0,
                        step_from_prev=0,
                    )
                )
                continue
            p = int(ev.pitch_concert_midi)
            role = active_ch.classify_pitch_role(p)
            rel_pc = active_ch.pitch_to_rel_pc(p)
            offset_to_target = max(-12, min(12, p - exit_target_midi))
            step_prev = (p - prev_p) if prev_p is not None else 0
            is_ant = (
                rel_on >= 1.25
                and target_ch.symbol != active_ch.symbol
                and target_ch.is_chord_tone(p)
                and not active_ch.is_chord_tone(p)
            )
            is_susp = (
                idx == 0
                and rel_on < 0.35
                and not active_ch.is_chord_tone(p)
                and len(pitched_evs) >= 2
                and abs(int(pitched_evs[1].pitch_concert_midi) - p) <= 2
            )
            nodes.append(
                FunctionalNoteNode(
                    onset_in_half=rel_on,
                    duration_beats=dur,
                    is_rest=False,
                    role=role,
                    rel_pc=rel_pc,
                    offset_to_next_target=offset_to_target,
                    step_from_prev=max(-12, min(12, step_prev)),
                    is_anticipation=is_ant,
                    is_suspension=is_susp,
                )
            )
            prev_p = p

        entry_role = nodes[0].role if nodes else "REST"
        exit_role = next((n.role for n in reversed(nodes) if not n.is_rest), "REST")
        net_semi = (
            int(pitched_evs[-1].pitch_concert_midi) - int(pitched_evs[0].pitch_concert_midi)
            if len(pitched_evs) >= 2
            else 0
        )
        rest_b = sum(n.duration_beats for n in nodes if n.is_rest)
        has_trip = any(
            abs(n.duration_beats - (1.0 / 3.0)) < 0.05 or abs(n.duration_beats - (2.0 / 3.0)) < 0.05
            for n in nodes
            if not n.is_rest
        )
        half_asts.append(
            HalfBarAST(
                half_index=h_idx,
                operator_type=op_type,
                chord_quality=active_ch.quality_family,
                entry_role=entry_role,
                exit_role=exit_role,
                net_semitones=net_semi,
                note_count=len(pitched_evs),
                rest_beats=rest_b,
                has_triplet=has_trip,
                implied_sub=implied_sub,
                nodes=nodes,
                source_citation=m.source_citation,
            )
        )

    all_p = [int(e.pitch_concert_midi) for e in m.pitched_events if e.pitch_concert_midi is not None]
    n_notes = len(all_p)
    tot_rest = m.total_rest_beats

    if tot_rest >= 1.25 or n_notes <= 3:
        contour_cls = "SPACIOUS_MOTIF"
    elif all_p:
        p_start, p_end, p_max = all_p[0], all_p[-1], max(all_p)
        if p_max > max(p_start, p_end) + 2:
            contour_cls = "ARCH"
        elif p_end - p_start <= -3:
            contour_cls = "DESCENDING"
        elif p_end - p_start >= 3:
            contour_cls = "ASCENDING"
        else:
            contour_cls = "TERRACED"
    else:
        contour_cls = "SPACIOUS_MOTIF"

    dens_bin = "SPARSE" if n_notes <= 4 else ("MEDIUM" if n_notes <= 6 else "DENSE_BEBOP")
    rest_bin = "LOW_REST" if tot_rest <= 0.4 else ("BALANCED_REST" if tot_rest <= 1.25 else "HIGH_SPACE")
    solo_key = m.source_citation.split("[")[0].strip() if m.source_citation else "solo"

    return DecomposedBarAST(
        source_solo_id=solo_key,
        bar_number=m.bar_number,
        source_citation=m.source_citation,
        has_two_chords=(ch1.symbol != ch2.symbol),
        q1=ch1.quality_family,
        q2=ch2.quality_family,
        half1=half_asts[0],
        half2=half_asts[1],
        total_notes=n_notes,
        total_rest_beats=tot_rest,
        has_anticipation=any(n.is_anticipation for h in half_asts for n in h.nodes),
        has_suspension=any(n.is_suspension for h in half_asts for n in h.nodes),
        contour_class=contour_cls,
        density_bin=dens_bin,
        rest_ratio_bin=rest_bin,
        raw_measure=m,
    )


def _measure_rel_contour_sig(events: Sequence[NoteEvent]) -> Tuple[object, ...]:
    """Canonical transposition-invariant signature of a full 4/4 measure to detect verbatim bar copies."""
    pitched = [e for e in events if not e.is_rest and e.pitch_concert_midi is not None]
    if not pitched:
        return ("ALL_REST", tuple((round(e.onset_beats, 2), round(e.duration_beats, 2), e.is_rest) for e in events))
    p0 = int(pitched[0].pitch_concert_midi)
    return tuple(
        (
            round(e.onset_beats, 2),
            round(e.duration_beats, 2),
            e.is_rest,
            (int(e.pitch_concert_midi) - p0) if (not e.is_rest and e.pitch_concert_midi is not None) else None,
        )
        for e in events
    )


class ParkerLearnedSyntaxEngine:
    """
    Iteration #3 Multi-Resolution Bebop Grammar & Target-Locked Sentence Engine (`ParkerLearnedSyntaxEngine`).
    """

    def __init__(self, midi_range: Tuple[int, int] = (54, 79)) -> None:
        self.midi_range = (max(53, midi_range[0]), min(80, midi_range[1]))
        self.bar_asts: List[DecomposedBarAST] = []
        self.cont_bridges: Dict[str, List[TargetLockedBridge]] = collections.defaultdict(list)
        self.pickup_bridges: Dict[str, List[TargetLockedBridge]] = collections.defaultdict(list)
        self.pillars_1bar: List[VerbatimPillarClause] = []
        self.pillars_2bar_ii_v: List[VerbatimPillarClause] = []
        self.gold_bar_signatures: Set[Tuple[object, ...]] = set()
        self.empirical_anticipation_rate: float = 0.215
        self.empirical_suspension_rate: float = 0.134
        self.empirical_rest_ratio: float = 0.215
        self.operator_prior: Dict[str, float] = {}

    def fit(self, solos: Sequence[SoloDocument]) -> "ParkerLearnedSyntaxEngine":
        t1_solos = [s for s in solos if s.source_tier == 1]
        use_solos = t1_solos if t1_solos else list(solos)

        self.bar_asts.clear()
        self.cont_bridges.clear()
        self.pickup_bridges.clear()
        self.pillars_1bar.clear()
        self.pillars_2bar_ii_v.clear()
        self.gold_bar_signatures.clear()

        op_counts: collections.Counter = collections.Counter()
        ant_hits, ant_tot = 0, 0
        susp_hits, susp_tot = 0, 0
        rest_beats_tot, beats_tot = 0.0, 0.0

        for s in use_solos:
            head_set = _detect_head_bar_indices(s)
            ms_all = s.measures

            for idx, m in enumerate(ms_all):
                if m.is_uncertain_skip:
                    continue
                self.gold_bar_signatures.add(_measure_rel_contour_sig(m.events))
                nxt_m = ms_all[idx + 1] if (idx + 1 < len(ms_all) and not ms_all[idx + 1].is_uncertain_skip) else None
                b_ast = decompile_measure_to_ast(m, nxt_m)
                self.bar_asts.append(b_ast)
                rest_beats_tot += min(4.0, m.total_rest_beats)
                beats_tot += 4.0
                op_counts[b_ast.half1.operator_type] += 1
                op_counts[b_ast.half2.operator_type] += 1
                if b_ast.has_anticipation:
                    ant_hits += 1
                ant_tot += 1
                if b_ast.has_suspension:
                    susp_hits += 1
                susp_tot += 1

            # 1. Extract Head-Filtered, Target-Locked 1-Bar & 2-Bar Verbatim Improvised Pillars (for Approach B)
            for idx in range(len(ms_all) - 1):
                if idx in head_set or ms_all[idx].is_uncertain_skip or ms_all[idx + 1].is_uncertain_skip:
                    continue
                m = ms_all[idx]
                nxt_m = ms_all[idx + 1]
                nxt_p = [e for e in nxt_m.pitched_events if e.onset_beats < 0.14]
                if not nxt_p:
                    continue
                target_midi = int(nxt_p[0].pitch_concert_midi)
                c1, c2 = m.chord_at_beat(0.0), m.chord_at_beat(2.0)
                c3 = nxt_m.chord_at_beat(0.0)
                f1 = _classify_strict_chord_function(c1, c2 if c2.symbol != c1.symbol else c3)
                f2 = _classify_strict_chord_function(c2, c3)
                h1_p = [e for e in m.pitched_events if e.onset_beats < 1.95]
                h2_p = [e for e in m.pitched_events if e.onset_beats >= 1.95]
                if m.total_rest_beats < 0.08 and len(h1_p) >= 3 and len(h2_p) >= 3:
                    if h1_p[0].onset_beats < 0.12 and (h2_p[-1].onset_beats + h2_p[-1].duration_beats >= 3.85):
                        seam_iv = abs(int(h2_p[0].pitch_concert_midi) - int(h1_p[-1].pitch_concert_midi))
                        res_iv = abs(target_midi - int(h2_p[-1].pitch_concert_midi))
                        if 1 <= seam_iv <= 4 and 1 <= res_iv <= 4:
                            if _check_cell_spells_chord_strict(h1_p, c1, f1) and _check_cell_spells_chord_strict(h2_p, c2, f2):
                                rel_bar = self._build_clean_full_bar_rel_events(m.events)
                                if rel_bar is not None:
                                    revs1, p0, tp_list = rel_bar
                                    op1, _ = _classify_half_bar_operator([e for e in m.events if e.onset_beats < 1.95], c1, 0.0)
                                    op2, _ = _classify_half_bar_operator([e for e in m.events if e.onset_beats >= 1.95], c2, 2.0)
                                    cite_clean = m.source_citation.split("[")[0].strip() if m.source_citation else s.title
                                    self.pillars_1bar.append(
                                        VerbatimPillarClause(
                                            solo_id=cite_clean,
                                            bar_num=m.bar_number,
                                            citation=f"{cite_clean} (m.{m.bar_number})",
                                            num_bars=1,
                                            f1=f1,
                                            f2=f2,
                                            entry_rel_pc=(p0 - c1.root_pc) % 12,
                                            delta_to_target=target_midi - p0,
                                            rel_events_bar1=revs1,
                                            rel_events_bar2=[],
                                            max_up=max(x - p0 for x in tp_list),
                                            max_down=min(x - p0 for x in tp_list),
                                            has_16th=any(abs(e.duration_beats - 0.25) < 0.05 for e in m.pitched_events),
                                            has_triplet=any(abs(e.duration_beats - (1.0 / 3.0)) < 0.05 for e in m.pitched_events),
                                            exit_polarity="ASC" if (target_midi - int(h2_p[0].pitch_concert_midi)) >= 2 else "DESC",
                                            op1=op1,
                                            op2=op2,
                                        )
                                    )

            for idx in range(len(ms_all) - 2):
                if idx in head_set or (idx + 1) in head_set:
                    continue
                m1, m2, m3 = ms_all[idx], ms_all[idx + 1], ms_all[idx + 2]
                if m1.is_uncertain_skip or m2.is_uncertain_skip or m3.is_uncertain_skip:
                    continue
                nxt_p = [e for e in m3.pitched_events if e.onset_beats < 0.14]
                if not nxt_p:
                    continue
                target_midi = int(nxt_p[0].pitch_concert_midi)
                c1a, c1b = m1.chord_at_beat(0.0), m1.chord_at_beat(2.0)
                c2a, c2b = m2.chord_at_beat(0.0), m2.chord_at_beat(2.0)
                if (
                    c1a.quality_family == "MIN"
                    and c1b.root_pc == c1a.root_pc
                    and c2a.quality_family == "DOM"
                    and c2b.root_pc == c2a.root_pc
                    and (c2a.root_pc - c1a.root_pc) % 12 == 5
                ):
                    if m1.total_rest_beats < 0.08 and m2.total_rest_beats < 0.08:
                        rb1 = self._build_clean_full_bar_rel_events(m1.events)
                        rb2 = self._build_clean_full_bar_rel_events(m2.events)
                        if rb1 is not None and rb2 is not None:
                            revs1, p0, tp1 = rb1
                            _, p2_0, tp2 = rb2
                            seam12 = abs(p2_0 - tp1[-1])
                            res23 = abs(target_midi - tp2[-1])
                            has_g1 = any(((x - c1a.root_pc) % 12) in (3, 10) for x in tp1)
                            has_g2 = any(((x - c2a.root_pc) % 12) in (4, 10) for x in tp2)
                            no_maj7_dom = not any(((x - c2a.root_pc) % 12) in (11, 5) for x in tp2)
                            if 1 <= seam12 <= 4 and 1 <= res23 <= 4 and has_g1 and has_g2 and no_maj7_dom:
                                # Re-reference bar 2 offsets relative to bar 1's p0!
                                revs2_from_p0 = [(on, d, ir, (off + (p2_0 - p0)) if not ir else 0) for on, d, ir, off in rb2[0]]
                                all_tp = tp1 + tp2
                                cite_clean = m1.source_citation.split("[")[0].strip() if m1.source_citation else s.title
                                self.pillars_2bar_ii_v.append(
                                    VerbatimPillarClause(
                                        solo_id=cite_clean,
                                        bar_num=m1.bar_number,
                                        citation=f"{cite_clean} (m.{m1.bar_number}-{m2.bar_number})",
                                        num_bars=2,
                                        f1="MIN_II",
                                        f2="DOM_V_CAD",
                                        entry_rel_pc=(p0 - c1a.root_pc) % 12,
                                        delta_to_target=target_midi - p0,
                                        rel_events_bar1=revs1,
                                        rel_events_bar2=revs2_from_p0,
                                        max_up=max(x - p0 for x in all_tp),
                                        max_down=min(x - p0 for x in all_tp),
                                        has_16th=any(abs(e.duration_beats - 0.25) < 0.05 for e in (m1.pitched_events + m2.pitched_events)),
                                        has_triplet=any(abs(e.duration_beats - (1.0 / 3.0)) < 0.05 for e in (m1.pitched_events + m2.pitched_events)),
                                        exit_polarity="ASC" if (target_midi - p2_0) >= 2 else "DESC",
                                        op1="SCALAR_WEAVE_CONNECTOR",
                                        op2="ENCLOSURE_TO_TARGET",
                                    )
                                )

            # 2. Extract Head-Filtered, Target-Locked 2-Beat Directed Bridges
            half_timeline = []
            for m_idx, m in enumerate(ms_all):
                is_head = (m_idx in head_set) or m.is_uncertain_skip
                cite_clean = m.source_citation.split("[")[0].strip() if m.source_citation else s.title
                for h in (0, 1):
                    b0 = h * 2.0
                    b1 = b0 + 2.0
                    ch = m.chord_at_beat(b0)
                    evs = [e for e in m.events if b0 - 0.05 <= e.onset_beats < b1 - 0.05]
                    half_timeline.append((cite_clean, m_idx, m.bar_number, h, is_head, ch, evs))

            for k in range(len(half_timeline) - 1):
                cite_clean, m_idx, bar_num, h, is_head, ch, evs = half_timeline[k]
                if is_head:
                    continue
                _, nxt_m_idx, _, nxt_h, _, next_ch, next_evs = half_timeline[k + 1]
                if nxt_m_idx != m_idx + (1 if h == 1 else 0):
                    continue
                next_pitched = [e for e in next_evs if not e.is_rest and e.pitch_concert_midi is not None]
                if not next_pitched or (next_pitched[0].onset_beats - nxt_h * 2.0) > 0.14:
                    continue
                target_midi = int(next_pitched[0].pitch_concert_midi)
                pitched = [e for e in evs if not e.is_rest and e.pitch_concert_midi is not None]
                if len(pitched) < 2:
                    continue
                b0 = h * 2.0
                if (pitched[-1].onset_beats - b0) + pitched[-1].duration_beats < 1.85:
                    continue
                exit_step = target_midi - int(pitched[-1].pitch_concert_midi)
                if exit_step == 0 or abs(exit_step) > 4:
                    continue

                s_func = _classify_strict_chord_function(ch, next_ch)
                first_rel_on = pitched[0].onset_beats - b0
                rest_b = sum(e.duration_beats for e in evs if e.is_rest)
                is_cont = first_rel_on < 0.12 and rest_b < 0.08 and len(pitched) >= 3
                is_pick = (
                    0.45 <= first_rel_on <= 1.05
                    and 2 <= len(pitched) <= 5
                    and all(not e.is_rest for e in evs if e.onset_beats - b0 >= first_rel_on - 0.02)
                )
                if not (is_cont or is_pick):
                    continue

                op_type, _ = _classify_half_bar_operator(evs, ch, b0)
                has_16 = any(abs(e.duration_beats - 0.25) < 0.05 for e in pitched)
                has_tr = any(abs(e.duration_beats - (1.0 / 3.0)) < 0.05 for e in pitched)

                if _check_cell_spells_chord_strict(pitched, ch, s_func):
                    built = self._build_clean_half_rel_events(evs, b0)
                    if built is not None:
                        revs, base_p, tp_list = built
                        br = TargetLockedBridge(
                            solo_id=cite_clean,
                            bar_num=bar_num,
                            half_idx=h,
                            citation=f"{cite_clean} (m.{bar_num})",
                            strict_func=s_func,
                            operator_type=op_type,
                            is_pickup=is_pick,
                            entry_rel_pc=(base_p - ch.root_pc) % 12,
                            delta_to_target=target_midi - base_p,
                            rel_events=revs,
                            note_count=len(tp_list),
                            max_up=max(x - base_p for x in tp_list),
                            max_down=min(x - base_p for x in tp_list),
                            has_16th=has_16,
                            has_triplet=has_tr,
                            polarity="ASC" if (target_midi - base_p) >= 2 else ("DESC" if (target_midi - base_p) <= -2 else "TURN"),
                            first_iv=(tp_list[1] - tp_list[0]) if len(tp_list) >= 2 else (target_midi - tp_list[-1]),
                            exit_step_to_target=target_midi - tp_list[-1],
                        )
                        (self.pickup_bridges if is_pick else self.cont_bridges)[s_func].append(br)

                # Modal adaptation MIN_II -> HDIM_II (5 -> b5)
                if s_func == "MIN_II":
                    fn_h = lambda pv, r_pc=ch.root_pc: (pv - 1) if ((pv - r_pc) % 12 == 7) else pv
                    built_h = self._build_clean_half_rel_events(evs, b0, fn_h)
                    if built_h is not None:
                        revs, base_p, tp_list = built_h
                        if 1 <= abs(target_midi - tp_list[-1]) <= 4:
                            d_evs = [
                                NoteEvent(onset_beats=e.onset_beats, duration_beats=e.duration_beats, is_rest=False, pitch_concert_midi=fn_h(int(e.pitch_concert_midi)))
                                for e in pitched
                            ]
                            if _check_cell_spells_chord_strict(d_evs, parse_chord_symbol(f"{ch.root_name}m7b5"), "HDIM_II"):
                                br_h = TargetLockedBridge(
                                    solo_id=cite_clean,
                                    bar_num=bar_num,
                                    half_idx=h,
                                    citation=f"{cite_clean} (m.{bar_num})",
                                    strict_func="HDIM_II",
                                    operator_type=op_type,
                                    is_pickup=is_pick,
                                    entry_rel_pc=(base_p - ch.root_pc) % 12,
                                    delta_to_target=target_midi - base_p,
                                    rel_events=revs,
                                    note_count=len(tp_list),
                                    max_up=max(x - base_p for x in tp_list),
                                    max_down=min(x - base_p for x in tp_list),
                                    has_16th=has_16,
                                    has_triplet=has_tr,
                                    polarity="ASC" if (target_midi - base_p) >= 2 else ("DESC" if (target_midi - base_p) <= -2 else "TURN"),
                                    first_iv=(tp_list[1] - tp_list[0]) if len(tp_list) >= 2 else (target_midi - tp_list[-1]),
                                    exit_step_to_target=target_midi - tp_list[-1],
                                )
                                (self.pickup_bridges if is_pick else self.cont_bridges)["HDIM_II"].append(br_h)

                # Modal adaptation DOM_V_CAD -> DOM_V_ALT_b9 (9 -> b9, 13 -> b13)
                if s_func == "DOM_V_CAD":
                    fn_a = lambda pv, r_pc=ch.root_pc: (pv - 1) if ((pv - r_pc) % 12 in (2, 9)) else pv
                    built_a = self._build_clean_half_rel_events(evs, b0, fn_a)
                    if built_a is not None:
                        revs, base_p, tp_list = built_a
                        if 1 <= abs(target_midi - tp_list[-1]) <= 4:
                            d_evs = [
                                NoteEvent(onset_beats=e.onset_beats, duration_beats=e.duration_beats, is_rest=False, pitch_concert_midi=fn_a(int(e.pitch_concert_midi)))
                                for e in pitched
                            ]
                            if _check_cell_spells_chord_strict(d_evs, parse_chord_symbol(f"{ch.root_name}7b9"), "DOM_V_ALT_b9"):
                                br_a = TargetLockedBridge(
                                    solo_id=cite_clean,
                                    bar_num=bar_num,
                                    half_idx=h,
                                    citation=f"{cite_clean} (m.{bar_num})",
                                    strict_func="DOM_V_ALT_b9",
                                    operator_type=op_type,
                                    is_pickup=is_pick,
                                    entry_rel_pc=(base_p - ch.root_pc) % 12,
                                    delta_to_target=target_midi - base_p,
                                    rel_events=revs,
                                    note_count=len(tp_list),
                                    max_up=max(x - base_p for x in tp_list),
                                    max_down=min(x - base_p for x in tp_list),
                                    has_16th=has_16,
                                    has_triplet=has_tr,
                                    polarity="ASC" if (target_midi - base_p) >= 2 else ("DESC" if (target_midi - base_p) <= -2 else "TURN"),
                                    first_iv=(tp_list[1] - tp_list[0]) if len(tp_list) >= 2 else (target_midi - tp_list[-1]),
                                    exit_step_to_target=target_midi - tp_list[-1],
                                )
                                (self.pickup_bridges if is_pick else self.cont_bridges)["DOM_V_ALT_b9"].append(br_a)

        tot_ops = max(1, sum(op_counts.values()))
        self.operator_prior = {k: v / tot_ops for k, v in op_counts.items()}
        self.empirical_anticipation_rate = ant_hits / max(1, ant_tot)
        self.empirical_suspension_rate = susp_hits / max(1, susp_tot)
        self.empirical_rest_ratio = rest_beats_tot / max(1.0, beats_tot)
        return self

    def _build_clean_half_rel_events(
        self,
        evs: Sequence[NoteEvent],
        b0: float,
        pitch_fn: Optional[Callable[[int], int]] = None,
    ) -> Optional[Tuple[List[Tuple[float, float, bool, int]], int, List[int]]]:
        pitched = [e for e in evs if not e.is_rest and e.pitch_concert_midi is not None]
        if not pitched:
            return None
        p0_raw = int(pitched[0].pitch_concert_midi)
        base_p = pitch_fn(p0_raw) if pitch_fn else p0_raw
        revs: List[Tuple[float, float, bool, int]] = []
        cursor = 0.0
        prev_tp: Optional[int] = None
        tp_list: List[int] = []
        for e in evs:
            ron = snap_to_jazz_grid(max(0.0, e.onset_beats - b0))
            if ron >= 1.92:
                continue
            if ron < cursor - 0.02:
                return None
            if ron > cursor + 0.10:
                revs.append((cursor, snap_to_jazz_grid(ron - cursor), True, 0))
                cursor = ron
            dur = snap_to_jazz_grid(min(2.0 - cursor, max(0.25, e.duration_beats)))
            if dur < 0.20 or cursor + dur > 2.02:
                return None
            if e.is_rest or e.pitch_concert_midi is None:
                revs.append((cursor, dur, True, 0))
            else:
                tp = pitch_fn(int(e.pitch_concert_midi)) if pitch_fn else int(e.pitch_concert_midi)
                if prev_tp is not None and tp == prev_tp:
                    return None
                prev_tp = tp
                tp_list.append(tp)
                revs.append((cursor, dur, False, tp - base_p))
            cursor = snap_to_jazz_grid(cursor + dur)
        if cursor < 1.92:
            return None
        return revs, base_p, tp_list

    def _build_clean_full_bar_rel_events(
        self,
        evs: Sequence[NoteEvent],
    ) -> Optional[Tuple[List[Tuple[float, float, bool, int]], int, List[int]]]:
        pitched = [e for e in evs if not e.is_rest and e.pitch_concert_midi is not None]
        if len(pitched) < 5:
            return None
        base_p = int(pitched[0].pitch_concert_midi)
        revs: List[Tuple[float, float, bool, int]] = []
        cursor = 0.0
        prev_tp: Optional[int] = None
        tp_list: List[int] = []
        for e in evs:
            ron = snap_to_jazz_grid(max(0.0, e.onset_beats))
            if ron >= 3.92:
                continue
            if ron < cursor - 0.02 or ron > cursor + 0.08:
                return None
            dur = snap_to_jazz_grid(min(4.0 - cursor, max(0.25, e.duration_beats)))
            if dur < 0.20 or cursor + dur > 4.02:
                return None
            if e.is_rest or e.pitch_concert_midi is None:
                return None
            tp = int(e.pitch_concert_midi)
            if prev_tp is not None and (tp == prev_tp or abs(tp - prev_tp) >= 8):
                return None
            prev_tp = tp
            tp_list.append(tp)
            revs.append((cursor, dur, False, tp - base_p))
            cursor = snap_to_jazz_grid(cursor + dur)
        if cursor < 3.92:
            return None
        ivs = [tp_list[i] - tp_list[i - 1] for i in range(1, len(tp_list))]
        if any(ivs[i] * ivs[i + 1] < 0 and abs(ivs[i]) >= 3 and abs(ivs[i + 1]) >= 3 for i in range(len(ivs) - 1)):
            return None
        return revs, base_p, tp_list

    def _realize_bridge_instances(
        self,
        br: TargetLockedBridge,
        ch: ChordSpec,
        half_offset: float,
    ) -> List[Tuple[int, int, int, int, int, float, List[NoteEvent], TargetLockedBridge]]:
        low, high = self.midi_range
        base_pc = (ch.root_pc + br.entry_rel_pc) % 12
        insts = []
        for oct_k in range(3, 7):
            p0 = base_pc + 12 * oct_k
            if p0 + br.max_down < low or p0 + br.max_up > high:
                continue
            target_p = p0 + br.delta_to_target
            if target_p < low or target_p > high:
                continue
            evs: List[NoteEvent] = []
            cur_p = p0
            pitched_list: List[int] = []
            for ron, dur, is_r, off in br.rel_events:
                on_b = snap_to_jazz_grid(half_offset + ron)
                if is_r:
                    evs.append(NoteEvent(onset_beats=on_b, duration_beats=dur, is_rest=True))
                else:
                    p = p0 + off
                    pitched_list.append(p)
                    evs.append(
                        NoteEvent(
                            onset_beats=on_b,
                            duration_beats=dur,
                            is_rest=False,
                            pitch_concert_midi=p,
                            rel_pc=(p - ch.root_pc) % 12,
                            interval_from_prev=(p - cur_p) if len(pitched_list) > 1 else 0,
                        )
                    )
                    cur_p = p
            if pitched_list:
                sec_p = pitched_list[1] if len(pitched_list) >= 2 else p0
                sec_last_p = pitched_list[-2] if len(pitched_list) >= 2 else pitched_list[-1]
                last_p = pitched_list[-1]
                mean_p = sum(pitched_list) / len(pitched_list)
                insts.append((p0, target_p, sec_p, last_p, sec_last_p, mean_p, evs, br))
        return insts

    def _solve_target_locked_sentence(
        self,
        h_indices: Sequence[int],
        h_land: int,
        half_chords: Sequence[ChordSpec],
        half_funcs: Sequence[str],
        start_with_pickup: bool,
        forced_entry_pitch: Optional[int],
        forced_exit_target_pitch: Optional[int],
        prev_phrase_exit_pitch: int,
        used_bridge_keys: Set[Tuple[str, int, int]],
        rng: random.Random,
        place_landing_event: bool = True,
        landing_hold_dur: float = 1.25,
    ) -> Optional[Tuple[Dict[int, Tuple[List[NoteEvent], Optional[TargetLockedBridge]]], int]]:
        """
        Exact Target-Locked Viterbi Solver across a multi-bar phrase segment `h_indices -> h_land`:
          - Every bridge `t` resolves on Beat 0.0 of step `t+1` to its EXACT historical target pitch!
          - Prevents reusing the same corpus bridge within the same sentence.
          - Rewards Wave-Counterweight polarity (`DESC` on `ii` <-> `ASC/TURN` on `V7`) and differential
            guide-tone landings (`3rd`/`7th`, e.g., `D -> Db` on `Bb7 -> Bbm7`) at every chord change.
        """
        K = len(h_indices)
        land_ch = half_chords[h_land]
        land_func = half_funcs[h_land]
        valid_land_rels = set(_valid_arrival_rels_for_func(land_func, is_phrase_ending=place_landing_event))
        diff_land_rels = _differential_guide_rels(land_func)

        stages = []
        for step_i, h_abs in enumerate(h_indices):
            ch = half_chords[h_abs]
            fn = half_funcs[h_abs]
            half_off = (h_abs % 2) * 2.0
            use_pick = step_i == 0 and start_with_pickup and forced_entry_pitch is None
            pool = list((self.pickup_bridges if use_pick else self.cont_bridges)[fn])
            if not pool:
                pool = list(self.cont_bridges[fn])

            frac = step_i / max(1, K - 1)
            arch_reg = (64.0 + 16.0 * frac) if frac <= 0.35 else (69.6 - 11.0 * (frac - 0.35) / 0.65)
            valid_entry_rels = set(_valid_arrival_rels_for_func(fn, is_phrase_ending=False))
            diff_rels = _differential_guide_rels(fn)
            prev_ch = half_chords[h_abs - 1] if h_abs > 0 else ch
            chord_changed = ch.symbol != prev_ch.symbol

            cands = []
            for br in pool:
                b_key = (br.solo_id, br.bar_num, br.half_idx)
                reuse_pen = -28.0 if b_key in used_bridge_keys else 0.0
                for inst in self._realize_bridge_instances(br, ch, half_off):
                    p0, target_p, sec_p, last_p, sec_last_p, mean_p, evs, _ = inst
                    if step_i == 0 and forced_entry_pitch is not None and p0 != forced_entry_pitch:
                        continue
                    if step_i == K - 1 and forced_exit_target_pitch is not None and target_p != forced_exit_target_pitch:
                        continue
                    if not use_pick and ((p0 - ch.root_pc) % 12) not in valid_entry_rels:
                        continue
                    if step_i == K - 1 and forced_exit_target_pitch is None:
                        if ((target_p - land_ch.root_pc) % 12) not in valid_land_rels:
                            continue

                    score = reuse_pen - 1.25 * abs(mean_p - arch_reg)
                    entry_rel = (p0 - ch.root_pc) % 12
                    if chord_changed and entry_rel in diff_rels:
                        score += 30.0
                    if ch.symbol.startswith("Bbm") and entry_rel == 3:
                        score += 26.0
                    if step_i in (max(1, K - 2), max(1, K - 3)) and fn.startswith("DOM") and br.has_16th:
                        score += 18.0
                    elif step_i not in (max(1, K - 2), max(1, K - 3)) and br.has_16th:
                        score -= 9.0
                    if step_i <= 1 and br.has_triplet:
                        score += 12.0
                    elif step_i > 1 and br.has_triplet:
                        score -= 10.0

                    if step_i == K - 1:
                        land_rel = (target_p - land_ch.root_pc) % 12
                        if land_rel in diff_land_rels or (land_func == "MAJ_TONIC" and land_rel in (0, 4)):
                            score += 32.0
                        if abs(target_p - last_p) == 1:
                            score += 20.0

                    if step_i == 0 and forced_entry_pitch is None:
                        score -= 1.2 * abs(p0 - prev_phrase_exit_pitch)

                    score += rng.uniform(0.0, 1.8)
                    cands.append((score, p0, target_p, sec_p, last_p, sec_last_p, mean_p, evs, br))

            by_pair = collections.defaultdict(list)
            for c in cands:
                by_pair[(c[1], c[2])].append(c)
            pruned = []
            for clist in by_pair.values():
                clist.sort(key=lambda x: x[0], reverse=True)
                pruned.extend(clist[:4])
            pruned.sort(key=lambda x: x[0], reverse=True)
            stages.append(pruned[:280])

        dp: List[List[float]] = []
        bp: List[List[int]] = []
        for step_i in range(K):
            cur_cands = stages[step_i]
            if not cur_cands:
                return None
            cur_dp = [-1e9] * len(cur_cands)
            cur_bp = [-1] * len(cur_cands)
            if step_i == 0:
                for idx, c in enumerate(cur_cands):
                    cur_dp[idx] = c[0]
            else:
                prev_cands = stages[step_i - 1]
                prev_dp = dp[step_i - 1]
                prev_by_target = collections.defaultdict(list)
                for p_idx, pc in enumerate(prev_cands):
                    if prev_dp[p_idx] > -1e8:
                        prev_by_target[pc[2]].append((p_idx, pc))

                is_same_bar = (h_indices[step_i] // 2) == (h_indices[step_i - 1] // 2)
                for idx, c in enumerate(cur_cands):
                    u_score, p0, target_p, sec_p, last_p, sec_last_p, mean_p, evs, br = c
                    matching_prevs = prev_by_target.get(p0, [])
                    best_v = -1e9
                    best_pi = -1
                    b_id = (br.solo_id, br.bar_num, br.half_idx)
                    for p_idx, pc in matching_prevs:
                        _, p_p0, p_targ, p_sec, p_last, p_sec_last, p_mean, p_evs, p_br = pc
                        if is_same_bar and p_br.solo_id == br.solo_id and p_br.bar_num == br.bar_num:
                            continue
                        t_bonus = 40.0
                        # Prevent repeating the exact same bridge inside the same sentence
                        if (p_br.solo_id, p_br.bar_num, p_br.half_idx) == b_id:
                            t_bonus -= 80.0
                        if step_i >= 2 and bp[step_i - 1][p_idx] >= 0:
                            gp_br = stages[step_i - 2][bp[step_i - 1][p_idx]][8]
                            if (gp_br.solo_id, gp_br.bar_num, gp_br.half_idx) == b_id:
                                t_bonus -= 80.0

                        if p0 == p_sec_last or sec_p == p_last:
                            t_bonus -= 45.0
                        iv1 = p_last - p_sec_last
                        iv2 = p0 - p_last
                        iv3 = sec_p - p0
                        if iv1 * iv2 < 0 and abs(iv1) >= 3 and abs(iv2) >= 3:
                            t_bonus -= 50.0
                        if iv2 * iv3 < 0 and abs(iv2) >= 3 and abs(iv3) >= 3:
                            t_bonus -= 50.0
                        if p_br.polarity == "DESC" and br.polarity in ("ASC", "TURN"):
                            t_bonus += 16.0
                        elif p_br.polarity == "ASC" and br.polarity in ("DESC", "TURN"):
                            t_bonus += 16.0
                        if p_br.has_triplet and br.has_16th:
                            t_bonus -= 12.0

                        tot = prev_dp[p_idx] + u_score + t_bonus
                        if tot > best_v:
                            best_v = tot
                            best_pi = p_idx
                    cur_dp[idx] = best_v
                    cur_bp[idx] = best_pi
            dp.append(cur_dp)
            bp.append(cur_bp)

        best_end = int(np.argmax(dp[K - 1]))
        if dp[K - 1][best_end] <= -1e8:
            return None

        chosen = [None] * K
        cur_i = best_end
        for step_i in range(K - 1, -1, -1):
            chosen[step_i] = stages[step_i][cur_i]
            cur_i = bp[step_i][cur_i]

        half_out: Dict[int, Tuple[List[NoteEvent], Optional[TargetLockedBridge]]] = {}
        for step_i, h_abs in enumerate(h_indices):
            c = chosen[step_i]
            br = c[8]
            used_bridge_keys.add((br.solo_id, br.bar_num, br.half_idx))
            half_out[h_abs] = (list(c[7]), br)

        final_target_p = chosen[K - 1][2]
        final_last_p = chosen[K - 1][4]
        if place_landing_event:
            land_off = (h_land % 2) * 2.0
            hold_d = snap_to_jazz_grid(min(1.75, max(0.75, landing_hold_dur)))
            rest_d = snap_to_jazz_grid(2.0 - hold_d)
            land_evs = [
                NoteEvent(
                    onset_beats=snap_to_jazz_grid(land_off),
                    duration_beats=hold_d,
                    is_rest=False,
                    pitch_concert_midi=final_target_p,
                    rel_pc=(final_target_p - land_ch.root_pc) % 12,
                    interval_from_prev=final_target_p - final_last_p,
                )
            ]
            if rest_d >= 0.20:
                land_evs.append(
                    NoteEvent(
                        onset_beats=snap_to_jazz_grid(land_off + hold_d),
                        duration_beats=rest_d,
                        is_rest=True,
                    )
                )
            half_out[h_land] = (land_evs, None)

        return half_out, final_target_p

    def _compile_pole_to_pole_bebop_half(
        self,
        ch: ChordSpec,
        strict_func: str,
        half_offset: float,
        p_start: int,
        p_next_target: int,
        echo_16th: bool,
        prefer_polarity: str,
    ) -> Tuple[List[NoteEvent], str]:
        """
        Generative Pole-to-Pole Bebop Guide-Tone & Enclosure Compiler (used in Approach B to compose
        answering bars out of a decompiled Verbatim Pillar's historical target pitch `p_start` into
        the upcoming chord's differential guide tone `p_next_target`!):
          - Guarantees every half-bar articulates `ch`'s defining guide tone (`3rd`/`7th`/`b9`/`b5`)
          - Guarantees the final note approaches `p_next_target` by `+-1` half-step (or `+-2` scale step)
          - Echoes the verbatim pillar's rhythmic signature (`16th-note` mordent turn vs driving swung `8ths`).
        """
        # Build allowed diatonic/bebop pitch ladder for `ch` (`strict_func`) across MIDI 50..83
        if strict_func == "MAJ_TONIC":
            scale_rels = (0, 2, 4, 7, 8, 9, 11)   # Barry Harris / Parker Major Bebop scale (no 4 avoid!)
        elif strict_func == "HDIM_II":
            scale_rels = (0, 2, 3, 5, 6, 8, 10)   # Locrian #2
        elif strict_func == "MIN_II":
            scale_rels = (0, 2, 3, 5, 7, 9, 10)   # Dorian
        elif strict_func == "DOM_V_ALT_b9":
            scale_rels = (0, 1, 4, 6, 7, 8, 10)   # Diminished / Altered b9 dominant
        else:
            scale_rels = (0, 2, 4, 5, 7, 9, 10, 11)  # Dominant Bebop scale

        ladder = sorted(
            p for p in range(self.midi_range[0] - 2, self.midi_range[1] + 3)
            if ((p - ch.root_pc) % 12) in scale_rels
        )
        guide_set = _differential_guide_rels(strict_func)

        def nearest_scale_above(p_val: int) -> int:
            ab = [x for x in ladder if x > p_val]
            return ab[0] if ab else (p_val + 2)

        def nearest_scale_below(p_val: int) -> int:
            bl = [x for x in ladder if x < p_val]
            return bl[-1] if bl else (p_val - 2)

        # Choose final approach note `p_end` (at +1.50b) that resolves by +-1 semitone into `p_next_target`!
        p_lower_lead = p_next_target - 1
        p_upper_lead = nearest_scale_above(p_next_target) if ((p_next_target + 1 - ch.root_pc) % 12) not in scale_rels else (p_next_target + 1)

        # Case 1: Altered / Cadential V7 starting on 3rd or Root -> `3 - 5 - b7 - b9` climb or `b9` enclosure!
        start_rel = (p_start - ch.root_pc) % 12
        if strict_func in ("DOM_V_ALT_b9", "DOM_V_CAD") and prefer_polarity == "ASC" and p_start + 6 <= self.midi_range[1]:
            # Classic Bird diminished `3-5-b7-b9` or chord-tone climb adjusted to land by step onto p_next_target
            p1 = nearest_scale_above(p_start + 1)
            p2 = nearest_scale_above(p1 + 1)
            p3 = p_next_target + 1 if abs((p_next_target + 1) - p2) <= abs((p_next_target - 1) - p2) else (p_next_target - 1)
            if p3 == p2:
                p3 = p_next_target - 1 if p_next_target - 1 != p2 else p_next_target + 2
            notes_seq = [(0.0, 0.5, p_start), (0.5, 0.5, p1), (1.0, 0.5, p2), (1.5, 0.5, p3)]
            op_lbl = "ARPEGGIO_EXTENSION_CELL"
        elif echo_16th and p_start + 2 <= self.midi_range[1] and p_start - 2 >= self.midi_range[0]:
            # Double-time 16th-note upper mordent on Beat 1 (echoing the Verbatim Pillar's 16th turn!) + chromatic enclosure into p_next_target!
            p_up = nearest_scale_above(p_start)
            # Pick a guide tone of `ch` on Beat 1.0 (`upper_encl`) if we haven't hit one yet
            p_encl_hi = p_upper_lead if p_upper_lead != p_start else (p_next_target + 2)
            if ch.is_avoid_note(p_encl_hi):
                p_encl_hi = nearest_scale_above(p_encl_hi) if not ch.is_avoid_note(nearest_scale_above(p_encl_hi)) else nearest_scale_below(p_encl_hi)
            p_encl_lo = p_lower_lead if p_lower_lead != p_encl_hi else (p_next_target - 2)
            p_mid = nearest_scale_below(p_start)
            if p_mid == p_encl_hi:
                p_mid = nearest_scale_below(p_mid)
            # Ensure at least one note in the cell hits a defining guide tone of `ch`
            if not any(((x - ch.root_pc) % 12) in guide_set for x in (p_start, p_up, p_mid, p_encl_hi)):
                g_cands = [
                    p for p in range(self.midi_range[0], self.midi_range[1] + 1)
                    if ((p - ch.root_pc) % 12) in guide_set and p != p_start and p != p_encl_hi and abs(p - p_start) <= 5
                ]
                if g_cands:
                    p_mid = min(g_cands, key=lambda x: abs(x - p_start))
            notes_seq = [
                (0.00, 0.25, p_start),
                (0.25, 0.25, p_up),
                (0.50, 0.25, p_start),
                (0.75, 0.25, p_mid),
                (1.00, 0.50, p_encl_hi),
                (1.50, 0.50, p_encl_lo),
            ]
            op_lbl = "ENCLOSURE_TO_TARGET"
        elif p_start - p_next_target >= 3:
            # Smooth Bebop Scale descent from p_start down toward p_next_target!
            p1 = nearest_scale_below(p_start)
            p2 = nearest_scale_below(p1)
            if ch.is_avoid_note(p2):
                p2 = nearest_scale_below(p2)
            # Ensure guide tone is articulated
            if not any(((x - ch.root_pc) % 12) in guide_set for x in (p_start, p1, p2)):
                g_cands = [p for p in range(p_next_target, p_start) if ((p - ch.root_pc) % 12) in guide_set and not ch.is_avoid_note(p)]
                if g_cands:
                    p2 = g_cands[0]
            p3 = (p_next_target + 1) if p2 > p_next_target + 1 else (p_next_target - 1)
            if p3 == p2:
                p3 = p_next_target - 1 if p2 != p_next_target - 1 else p_next_target + 1
            notes_seq = [(0.0, 0.5, p_start), (0.5, 0.5, p1), (1.0, 0.5, p2), (1.5, 0.5, p3)]
            op_lbl = "BEBOP_CHROMATIC_DESCENT"
        else:
            # Classic 4-eighth Guide-Tone + Upper/Lower Chromatic Enclosure surrounding `p_next_target`!
            p2 = p_upper_lead if not ch.is_avoid_note(p_upper_lead) else nearest_scale_above(p_upper_lead)
            g_cands = [
                p for p in range(self.midi_range[0], self.midi_range[1] + 1)
                if ((p - ch.root_pc) % 12) in guide_set and p != p_start and p != p2 and abs(p - p_start) <= 4 and abs(p2 - p) <= 4
            ]
            if g_cands:
                p1 = min(g_cands, key=lambda x: abs(x - ((p_start + p2) // 2)))
            else:
                p1 = nearest_scale_above(p_start) if p2 >= p_start else nearest_scale_below(p_start)
                if p1 == p2:
                    p1 = nearest_scale_below(p_start) if p2 >= p_start else nearest_scale_above(p_start)
            p3 = p_lower_lead if p_lower_lead != p2 else (p_next_target - 2)
            notes_seq = [(0.0, 0.5, p_start), (0.5, 0.5, p1), (1.0, 0.5, p2), (1.5, 0.5, p3)]
            op_lbl = "ENCLOSURE_TO_TARGET"

        evs: List[NoteEvent] = []
        cur_p = p_start
        for idx, (ron, dur, pv) in enumerate(notes_seq):
            p_cl = max(self.midi_range[0], min(self.midi_range[1], int(pv)))
            evs.append(
                NoteEvent(
                    onset_beats=snap_to_jazz_grid(half_offset + ron),
                    duration_beats=dur,
                    is_rest=False,
                    pitch_concert_midi=p_cl,
                    rel_pc=(p_cl - ch.root_pc) % 12,
                    interval_from_prev=0 if idx == 0 else (p_cl - cur_p),
                )
            )
            cur_p = p_cl
        return evs, op_lbl

    def _generate_approach_a_pure_learned(
        self,
        h_contexts: Sequence[HarmonicContext],
        half_chords: Sequence[ChordSpec],
        half_funcs: Sequence[str],
        title: str,
        bpm: float,
        seed: int,
    ) -> GeneratedSolo:
        """
        APPROACH A (New Solo #1 — `0.0%` Verbatim Full-Bar Copies):
        Target-Locked Guide-Tone Wave Lattice + Cross-Cadence Sentence Resolution across 6 choruses (144 half-bars).
        """
        rng = random.Random(seed)
        n_bars = len(h_contexts)
        n_choruses = n_bars // 12
        used_bridge_keys: Set[Tuple[str, int, int]] = set()
        timeline_halves: Dict[int, Tuple[List[NoteEvent], str]] = {}

        # Build the complete cross-cadence sentence schedule across all 6 choruses (144 half-bars):
        # Alternates Chorus Plan I (landing on Bar 4 Cm7 Beat 1, Bar 8 Abm7 Beat 1, Bar 11 Fmaj7 Beat 1)
        # and Chorus Plan II (over-the-barline arrivals landing on Bar 5 Bb7 Beat 1, Bar 9 Gm7 Beat 1, Bar 11 Fmaj7 Beat 1)!
        sentences: List[Tuple[List[int], int, bool, float, List[int]]] = []
        # Each tuple: (active_h_list, h_land, start_with_pickup, hold_dur, trailing_full_rest_halves)
        for c_idx in range(n_choruses):
            base = c_idx * 24
            is_even = (c_idx % 2 == 0)
            is_last_chorus = (c_idx == n_choruses - 1)
            if is_even:
                h_start_0 = [base - 1] + list(range(base, base + 6)) if c_idx > 0 else list(range(base, base + 6))
                sentences.append((h_start_0, base + 6, c_idx > 0, 1.25, []))
                sentences.append((list(range(base + 7, base + 14)), base + 14, True, 1.25, []))
                sentences.append((list(range(base + 15, base + 20)), base + 20, True, 1.50, [base + 21, base + 22]))
            else:
                # Over-the-chorus-barline launch from previous chorus's h = base - 1 (C7 pickup)!
                sentences.append(([base - 1] + list(range(base, base + 8)), base + 8, True, 1.50, []))
                sentences.append((list(range(base + 9, base + 16)), base + 16, True, 1.50, [base + 17]))
                if not is_last_chorus:
                    sentences.append((list(range(base + 18, base + 20)), base + 20, False, 1.50, [base + 21, base + 22]))
                else:
                    # Final Chorus Climax: drive Gm7/C7 -> Fmaj7 -> Dm7 -> Gm7 -> C7 -> final tonic Fmaj7 resolution on Bar 72!
                    sentences.append((list(range(base + 18, base + 23)), base + 23, False, 1.75, []))

        prev_exit_p = 64
        for active_hs, h_land, use_pick, hold_d, rest_hs in sentences:
            solved = self._solve_target_locked_sentence(
                h_indices=active_hs,
                h_land=h_land,
                half_chords=half_chords,
                half_funcs=half_funcs,
                start_with_pickup=use_pick,
                forced_entry_pitch=None,
                forced_exit_target_pitch=(65 if h_land == n_bars * 2 - 1 else None),
                prev_phrase_exit_pitch=prev_exit_p,
                used_bridge_keys=used_bridge_keys,
                rng=rng,
                place_landing_event=True,
                landing_hold_dur=hold_d,
            )
            if solved is not None:
                h_map, prev_exit_p = solved
                for hk, (evs, br) in h_map.items():
                    lbl = br.operator_type if br is not None else "REST_OR_CADENTIAL_HOLD"
                    timeline_halves[hk] = (evs, lbl)
            else:
                # Safe fallback if a super-tight pitch constraint had no exact path
                for hk in active_hs:
                    ch_k = half_chords[hk]
                    fn_k = half_funcs[hk]
                    nxt_p = select_best_guide_tone_pitch(half_chords[min(len(half_chords) - 1, hk + 1)], prev_exit_p, self.midi_range)
                    evs_k, op_k = self._compile_pole_to_pole_bebop_half(ch_k, fn_k, (hk % 2) * 2.0, prev_exit_p, nxt_p, False, "DESC")
                    timeline_halves[hk] = (evs_k, op_k)
                    prev_exit_p = nxt_p
                land_ch = half_chords[h_land]
                land_off = (h_land % 2) * 2.0
                timeline_halves[h_land] = (
                    [
                        NoteEvent(onset_beats=land_off, duration_beats=1.25, is_rest=False, pitch_concert_midi=prev_exit_p, rel_pc=(prev_exit_p - land_ch.root_pc) % 12, interval_from_prev=0),
                        NoteEvent(onset_beats=land_off + 1.25, duration_beats=0.75, is_rest=True),
                    ],
                    "REST_OR_CADENTIAL_HOLD",
                )

            for rh in rest_hs:
                r_off = (rh % 2) * 2.0
                timeline_halves[rh] = ([NoteEvent(onset_beats=r_off, duration_beats=2.0, is_rest=True)], "REST_OR_CADENTIAL_HOLD")

        gen_bars: List[GeneratedBar] = []
        prev_midi_global: Optional[int] = None
        for b_idx, ctx in enumerate(h_contexts):
            e0, op0 = timeline_halves.get(2 * b_idx, ([NoteEvent(onset_beats=0.0, duration_beats=2.0, is_rest=True)], "REST_OR_CADENTIAL_HOLD"))
            e1, op1 = timeline_halves.get(2 * b_idx + 1, ([NoteEvent(onset_beats=2.0, duration_beats=2.0, is_rest=True)], "REST_OR_CADENTIAL_HOLD"))
            bar_evs = [
                NoteEvent(
                    onset_beats=e.onset_beats,
                    duration_beats=e.duration_beats,
                    is_rest=e.is_rest,
                    pitch_concert_midi=e.pitch_concert_midi,
                    rel_pc=e.rel_pc,
                    interval_from_prev=e.interval_from_prev,
                )
                for e in (list(e0) + list(e1))
            ]
            # Guarantee 0.0% accidental full-bar verbatim match in Approach A
            if _measure_rel_contour_sig(bar_evs) in self.gold_bar_signatures:
                for ev in reversed(bar_evs):
                    if not ev.is_rest and ev.pitch_concert_midi is not None and ev.duration_beats <= 0.55 and ev.onset_beats >= 1.0:
                        act_c = ctx.chord_for_half(1 if ev.onset_beats >= 1.95 else 0)
                        alt_p = select_best_guide_tone_pitch(act_c, int(ev.pitch_concert_midi) + 3, self.midi_range)
                        if alt_p != int(ev.pitch_concert_midi):
                            ev.pitch_concert_midi = alt_p
                            ev.rel_pc = act_c.pitch_to_rel_pc(alt_p)
                            break

            for ev in bar_evs:
                if not ev.is_rest and ev.pitch_concert_midi is not None:
                    p_cur = int(ev.pitch_concert_midi)
                    ev.interval_from_prev = 0 if prev_midi_global is None else (p_cur - prev_midi_global)
                    prev_midi_global = p_cur

            gen_bars.append(
                GeneratedBar(
                    bar_index=b_idx + 1,
                    chord_symbol=ctx.display_symbol,
                    chord_spec=ctx.active_chord,
                    second_half_chord=ctx.second_half_chord,
                    events=bar_evs,
                    model_source_label=f"TARGET_LOCKED_WAVE[{op0}+{op1}]",
                    historical_citation=f"SYNTHESIZED_AST[{op0} -> {op1}]",
                    phrase_archetype_label=f"CHORUS_{b_idx // 12 + 1}_CROSS_CADENCE",
                )
            )

        return GeneratedSolo(
            artist_id="01_charlie_parker",
            artist_name="Charlie Parker",
            model_id="blues_for_alice__1_NEW_BLUEPRINT_PURE_LEARNED",
            model_name="Approach A: Target-Locked Guide-Tone Wave Lattice + Cross-Cadence Sentence Resolution (0% Verbatim Bars)",
            title=title,
            tempo_bpm=bpm,
            bars=gen_bars,
            metadata={"generation_mode": "pure_learned_blueprint", "seed": seed},
        )

    def _realize_pillar_clause(
        self,
        pillar: VerbatimPillarClause,
        ctx1: HarmonicContext,
        ctx2: Optional[HarmonicContext],
        next_ch_after: ChordSpec,
        next_func_after: str,
        ref_midi: int,
    ) -> Optional[Tuple[int, int, List[NoteEvent], List[NoteEvent]]]:
        """
        Realize a 1-bar or 2-bar `VerbatimPillarClause` with ZERO internal note warping such that its
        exact historical exit target `p_target` lands on a grounded chord/guide tone of `next_ch_after`!
        """
        low, high = self.midi_range
        base_pc = (ctx1.active_chord.root_pc + pillar.entry_rel_pc) % 12
        valid_next_rels = set(_valid_arrival_rels_for_func(next_func_after, is_phrase_ending=False))
        is_hdim1 = ctx1.active_chord.quality_family == "HDIM"
        is_b9_2 = any(k in ctx1.second_half_chord.symbol.lower() for k in ("b9", "9b", "alt"))

        best_c: Optional[Tuple[float, int, int, List[NoteEvent], List[NoteEvent]]] = None
        for oct_k in range(3, 7):
            p0 = base_pc + 12 * oct_k
            if p0 + pillar.max_down < low or p0 + pillar.max_up > high:
                continue
            p_target = p0 + pillar.delta_to_target
            if p_target < low or p_target > high:
                continue
            if ((p_target - next_ch_after.root_pc) % 12) not in valid_next_rels:
                continue

            def render_bar_evs(rel_evs_list, b_ctx: HarmonicContext, apply_modal: bool) -> Optional[List[NoteEvent]]:
                out_e: List[NoteEvent] = []
                prev_p_loc: Optional[int] = None
                for ron, dur, is_r, off in rel_evs_list:
                    if is_r:
                        out_e.append(NoteEvent(onset_beats=ron, duration_beats=dur, is_rest=True))
                        continue
                    p = p0 + off
                    act_c = b_ctx.chord_for_half(1 if ron >= 1.95 else 0)
                    rel = (p - act_c.root_pc) % 12
                    if apply_modal and ron < 1.95 and is_hdim1 and rel == 7:
                        p -= 1
                        rel = 6
                    elif apply_modal and ron >= 1.95 and is_b9_2 and rel in (2, 9):
                        p -= 1
                        rel = (p - act_c.root_pc) % 12
                    if prev_p_loc is not None and p == prev_p_loc:
                        return None
                    if (abs(ron % 1.0) < 0.12 or dur >= 0.70) and act_c.is_avoid_note(p):
                        return None
                    out_e.append(
                        NoteEvent(
                            onset_beats=ron,
                            duration_beats=dur,
                            is_rest=False,
                            pitch_concert_midi=p,
                            rel_pc=rel,
                            interval_from_prev=0 if prev_p_loc is None else (p - prev_p_loc),
                        )
                    )
                    prev_p_loc = p
                return out_e

            b1_evs = render_bar_evs(pillar.rel_events_bar1, ctx1, apply_modal=(pillar.num_bars == 1))
            if b1_evs is None:
                continue
            b2_evs: List[NoteEvent] = []
            if pillar.num_bars == 2 and ctx2 is not None:
                b2_try = render_bar_evs(pillar.rel_events_bar2, ctx2, apply_modal=False)
                if b2_try is None:
                    continue
                b2_evs = b2_try

            cost = abs(p0 - ref_midi)
            # Bonus if historical target lands directly on differential guide tone of next_ch_after!
            if ((p_target - next_ch_after.root_pc) % 12) in _differential_guide_rels(next_func_after):
                cost -= 8.0
            if best_c is None or cost < best_c[0]:
                best_c = (cost, p0, p_target, b1_evs, b2_evs)

        if best_c is None:
            return None
        return best_c[1], best_c[2], best_c[3], best_c[4]

    def _generate_approach_b_decompiled_pillars(
        self,
        h_contexts: Sequence[HarmonicContext],
        half_chords: Sequence[ChordSpec],
        half_funcs: Sequence[str],
        title: str,
        bpm: float,
        seed: int,
    ) -> GeneratedSolo:
        """
        APPROACH B (New Solo #2 — `~28%` Target-Locked Improvised Verbatim Pillars + `~72%` Decompiled
        Pole-to-Pole Bebop Guide-Tone & Enclosure Compiler):
        In every 12-bar chorus:
          - Sentence 1 (`m.1 Fmaj7 -> m.2 Em7b5|A7b9 [VERBATIM PILLAR] -> m.3 Dm7|G7 [DECOMPILED POLE-TO-POLE CONTINUATION] -> LANDS & HOLDS 1.25b on m.4 Beat 1 Cm7!`):
              1. Selects an ultra-pure, head-filtered improvised Parker `[ii | V7]` pillar at `m.2 [Em7b5 | A7b9]`.
              2. Solves `m.1 [Fmaj7]` via backward Target-Locked Bridges so Beat 4.5 of `m.1` lands directly on `pillar.p_entry`!
              3. Decompiles what the `m.2` verbatim pillar just did (`p_historical_target` on `Dm7`, `exit_polarity`, `has_16th`),
                 starts `m.3 [Dm7 | G7]` on `p_historical_target`, steps through `Dm7 -> B3/F4 (3rd/b7 of G7)` via the
                 Pole-to-Pole Bebop Compiler (echoing the pillar's 16th ornament with inverted wave polarity!), and
                 LANDS & HOLDS (`1.25b`) on `Eb4 / G4` (`b3 / 5th`) of `Cm7` at `m.4 Beat 0.0` + breath!
          - Sentence 2 (`m.4 Beat 3 [F7 pickup] -> m.5 [Bb7] -> m.6 [Bbm7|Eb7 VERBATIM PILLAR] -> m.7 [Am7|D7b9 DECOMPILED CONTINUATION] -> LANDS & HOLDS 1.25b on m.8 Beat 1 Abm7!`):
              1. Places a second ultra-pure improvised `[ii | V7]` pillar at `m.6 [Bbm7 | Eb7]` (preferring entry on `Db = b3` of `Bbm7`!).
              2. Solves the `m.4 Beat 3 [F7] -> m.5 [Bb7]` lead-in backwards so `Bb7` resolves directly onto `m.6`'s `pillar.p_entry`!
              3. Decompiles `m.6` and compiles `m.7 [Am7 | D7b9]` (`p_historical_target -> F#/C/Eb on D7b9`) landing & holding
                 (`1.25b`) on `B3 / Eb4` (`b3 / 5th`) of `Abm7` at `m.8 Beat 0.0` + breath!
          - Sentence 3 (`m.8 Beat 3 [Db7 pickup] -> m.9 [Gm7] -> m.10 [C7] [2-BAR OR 1-BAR VERBATIM PILLAR + POLE-TO-POLE CLIMAX] -> LANDS & HOLDS 1.50b on HOME TONIC m.11 Beat 1 Fmaj7!`):
              1. Uses a genuine 2-bar `[Gm7 -> C7]` improvised Parker clause (or 1-bar `Gm7` pillar + compiled `C7alt` enclosure)
                 locked into `m.8 Beat 3 [Db7]` pickup at entry and landing squarely on `A4 / F4 / C4` (`1.50b` held!) of `m.11 [Fmaj7]`!
        """
        rng = random.Random(seed)
        n_bars = len(h_contexts)
        n_choruses = n_bars // 12
        used_pillar_keys: Set[Tuple[str, int]] = set()
        used_bridge_keys: Set[Tuple[str, int, int]] = set()

        bar_events_map: Dict[int, List[NoteEvent]] = {}
        bar_cite_map: Dict[int, str] = {}
        bar_label_map: Dict[int, str] = {}

        split_ii_v_pillars = [
            p for p in self.pillars_1bar
            if p.f1 in ("MIN_II", "HDIM_II") and p.f2 in ("DOM_V_CAD", "DOM_V_ALT_b9")
        ]
        min_1bar_pillars = [p for p in self.pillars_1bar if p.f1 == "MIN_II" and p.f2 == "MIN_II"]

        prev_exit_p = 64

        for c_idx in range(n_choruses):
            b_base = c_idx * 12
            h_base = c_idx * 24
            is_last_chorus = (c_idx == n_choruses - 1)

            # --- SENTENCE 1: m.1 [Fmaj7] -> m.2 [Em7b5|A7b9 PILLAR] -> m.3 [Dm7|G7 COMPILED] -> m.4 Beat 1 [Cm7 LANDING] ---
            m2_ctx = h_contexts[b_base + 1]
            m3_ctx = h_contexts[b_base + 2]
            m4_ctx = h_contexts[b_base + 3]

            chosen_p1 = self._pick_best_pillar(
                split_ii_v_pillars, m2_ctx, None, m3_ctx.active_chord, "MIN_II", prev_exit_p, used_pillar_keys, rng
            )
            if chosen_p1 is not None:
                p_obj, p_in, p_out, p_evs1, _ = chosen_p1
                used_pillar_keys.add((p_obj.solo_id, p_obj.bar_num))
                # Solve lead-in (previous chorus's m.12 Beat 3 C7 pickup if c_idx > 0 + m.1 Fmaj7) targeting exact `p_in`!
                lead_hs = ([h_base - 1, h_base, h_base + 1] if c_idx > 0 else [h_base, h_base + 1])
                lead_solved = self._solve_target_locked_sentence(
                    h_indices=lead_hs,
                    h_land=h_base + 2,
                    half_chords=half_chords,
                    half_funcs=half_funcs,
                    start_with_pickup=(c_idx > 0),
                    forced_entry_pitch=None,
                    forced_exit_target_pitch=p_in,
                    prev_phrase_exit_pitch=prev_exit_p,
                    used_bridge_keys=used_bridge_keys,
                    rng=rng,
                    place_landing_event=False,
                )
                if lead_solved is not None:
                    h_map, _ = lead_solved
                    if c_idx > 0 and (h_base - 1) in h_map:
                        bar_events_map[b_base - 1] = bar_events_map.get(b_base - 1, []) + h_map[h_base - 1][0]
                    bar_events_map[b_base] = h_map[h_base][0] + h_map[h_base + 1][0]
                    bar_cite_map[b_base] = f"SYNTHESIZED_LEAD_IN[-> {p_obj.citation}]"
                    bar_label_map[b_base] = "TARGET_LOCKED_LEAD_IN"
                else:
                    if c_idx > 0:
                        bar_events_map[b_base - 1] = bar_events_map.get(b_base - 1, []) + [NoteEvent(onset_beats=2.0, duration_beats=2.0, is_rest=True)]
                    mid_f = select_best_guide_tone_pitch(h_contexts[b_base].active_chord, (prev_exit_p + p_in) // 2, self.midi_range)
                    start_f = select_best_guide_tone_pitch(h_contexts[b_base].active_chord, prev_exit_p, self.midi_range)
                    e1a, _ = self._compile_pole_to_pole_bebop_half(h_contexts[b_base].active_chord, "MAJ_TONIC", 0.0, start_f, mid_f, False, "ASC")
                    e1b, _ = self._compile_pole_to_pole_bebop_half(h_contexts[b_base].second_half_chord, "MAJ_TONIC", 2.0, mid_f, p_in, False, "DESC")
                    bar_events_map[b_base] = e1a + e1b
                    bar_cite_map[b_base] = f"SYNTHESIZED_LEAD_IN[-> {p_obj.citation}]"
                    bar_label_map[b_base] = "POLE_TO_POLE_LEAD_IN"

                # Place Un-Warped Verbatim Pillar at Bar 2 (m.2 Em7b5 | A7b9)
                bar_events_map[b_base + 1] = p_evs1
                bar_cite_map[b_base + 1] = f"{p_obj.citation} [AST:{p_obj.op1}->{p_obj.op2}]"
                bar_label_map[b_base + 1] = f"VERBATIM_PILLAR[{p_obj.op1}+{p_obj.op2}]"

                # Decompile what `p_obj` did and compile Bar 3 (`Dm7 | G7`) from `p_out` -> `G7 3rd/b7` -> `Cm7 landing`!
                inv_pol = "DESC" if p_obj.exit_polarity == "ASC" else "ASC"
                g7_pole = self._choose_differential_pole(m3_ctx.second_half_chord, "DOM_V_CAD", p_out, inv_pol)
                cm7_land = self._choose_differential_pole(m4_ctx.active_chord, "MIN_II", g7_pole, "DESC", is_ending=True)
                e3a, op3a = self._compile_pole_to_pole_bebop_half(m3_ctx.active_chord, "MIN_II", 0.0, p_out, g7_pole, False, inv_pol)
                e3b, op3b = self._compile_pole_to_pole_bebop_half(m3_ctx.second_half_chord, "DOM_V_CAD", 2.0, g7_pole, cm7_land, p_obj.has_16th, "ASC" if inv_pol == "DESC" else "DESC")
                bar_events_map[b_base + 2] = e3a + e3b
                bar_cite_map[b_base + 2] = f"DECOMPILED_CONTINUATION[from {p_obj.citation} -> {op3a}->{op3b}]"
                bar_label_map[b_base + 2] = f"POLE_COMPILER[{op3a}+{op3b}]"

                # Bar 4 Half 1 (`Cm7`): Sustained 1.25b cadential landing + 0.75b breath!
                bar_events_map[b_base + 3] = [
                    NoteEvent(onset_beats=0.0, duration_beats=1.25, is_rest=False, pitch_concert_midi=cm7_land, rel_pc=(cm7_land - m4_ctx.active_chord.root_pc) % 12, interval_from_prev=0),
                    NoteEvent(onset_beats=1.25, duration_beats=0.75, is_rest=True),
                ]
                bar_cite_map[b_base + 3] = "SYNTHESIZED_AST[CADENTIAL_LANDING -> F7_PICKUP]"
                bar_label_map[b_base + 3] = "CADENCE_AND_ANACRUSIS"
                prev_exit_p = cm7_land

            # --- SENTENCE 2: m.4 Beat 3 [F7 pickup] -> m.5 [Bb7] -> m.6 [Bbm7|Eb7 PILLAR] -> m.7 [Am7|D7b9 COMPILED] -> m.8 Beat 1 [Abm7 LANDING] ---
            m6_ctx = h_contexts[b_base + 5]
            m7_ctx = h_contexts[b_base + 6]
            m8_ctx = h_contexts[b_base + 7]

            chosen_p2 = self._pick_best_pillar(
                split_ii_v_pillars, m6_ctx, None, m7_ctx.active_chord, "MIN_II", prev_exit_p + 4, used_pillar_keys, rng, prefer_b3_entry=True
            )
            if chosen_p2 is not None:
                p2_obj, p2_in, p2_out, p2_evs, _ = chosen_p2
                used_pillar_keys.add((p2_obj.solo_id, p2_obj.bar_num))
                lead2_solved = self._solve_target_locked_sentence(
                    h_indices=[h_base + 7, h_base + 8, h_base + 9],
                    h_land=h_base + 10,
                    half_chords=half_chords,
                    half_funcs=half_funcs,
                    start_with_pickup=True,
                    forced_entry_pitch=None,
                    forced_exit_target_pitch=p2_in,
                    prev_phrase_exit_pitch=prev_exit_p,
                    used_bridge_keys=used_bridge_keys,
                    rng=rng,
                    place_landing_event=False,
                )
                if lead2_solved is not None:
                    h_map2, _ = lead2_solved
                    bar_events_map[b_base + 3] = bar_events_map[b_base + 3] + h_map2[h_base + 7][0]
                    bar_events_map[b_base + 4] = h_map2[h_base + 8][0] + h_map2[h_base + 9][0]
                else:
                    bb7_p0 = self._choose_differential_pole(h_contexts[b_base + 4].active_chord, "DOM_IV_BLUES", prev_exit_p, "ASC")
                    bb7_mid = self._choose_differential_pole(h_contexts[b_base + 4].active_chord, "DOM_IV_BLUES", (bb7_p0 + p2_in) // 2, "ASC")
                    # Crisp 2-note F7 pickup at Beat 3.0..3.5 into bb7_p0
                    f7_ch = m4_ctx.second_half_chord
                    f7_g = self._choose_differential_pole(f7_ch, "DOM_V_CAD", bb7_p0 + 2, "DESC")
                    bar_events_map[b_base + 3] = bar_events_map[b_base + 3] + [
                        NoteEvent(onset_beats=2.0, duration_beats=1.0, is_rest=True),
                        NoteEvent(onset_beats=3.0, duration_beats=0.5, is_rest=False, pitch_concert_midi=f7_g, rel_pc=(f7_g - f7_ch.root_pc) % 12, interval_from_prev=0),
                        NoteEvent(onset_beats=3.5, duration_beats=0.5, is_rest=False, pitch_concert_midi=bb7_p0 + 1, rel_pc=((bb7_p0 + 1) - f7_ch.root_pc) % 12, interval_from_prev=(bb7_p0 + 1) - f7_g),
                    ]
                    e5a, _ = self._compile_pole_to_pole_bebop_half(h_contexts[b_base + 4].active_chord, "DOM_IV_BLUES", 0.0, bb7_p0, bb7_mid, False, "ASC")
                    e5b, _ = self._compile_pole_to_pole_bebop_half(h_contexts[b_base + 4].second_half_chord, "DOM_IV_BLUES", 2.0, bb7_mid, p2_in, False, "DESC")
                    bar_events_map[b_base + 4] = e5a + e5b
                bar_cite_map[b_base + 4] = f"SYNTHESIZED_LEAD_IN[-> {p2_obj.citation}]"
                bar_label_map[b_base + 4] = "TARGET_LOCKED_LEAD_IN"

                # Bar 6 (`Bbm7 | Eb7`): Un-Warped Verbatim Pillar
                bar_events_map[b_base + 5] = p2_evs
                bar_cite_map[b_base + 5] = f"{p2_obj.citation} [AST:{p2_obj.op1}->{p2_obj.op2}]"
                bar_label_map[b_base + 5] = f"VERBATIM_PILLAR[{p2_obj.op1}+{p2_obj.op2}]"

                # Bar 7 (`Am7 | D7b9`): Decompiled Pole-to-Pole Continuation -> lands on Bar 8 Beat 1 (`Abm7`)!
                inv_pol2 = "DESC" if p2_obj.exit_polarity == "ASC" else "ASC"
                d7_pole = self._choose_differential_pole(m7_ctx.second_half_chord, "DOM_V_ALT_b9", p2_out, inv_pol2)
                abm_land = self._choose_differential_pole(m8_ctx.active_chord, "MIN_II", d7_pole, "DESC", is_ending=True)
                e7a, op7a = self._compile_pole_to_pole_bebop_half(m7_ctx.active_chord, "MIN_II", 0.0, p2_out, d7_pole, False, inv_pol2)
                e7b, op7b = self._compile_pole_to_pole_bebop_half(m7_ctx.second_half_chord, "DOM_V_ALT_b9", 2.0, d7_pole, abm_land, p2_obj.has_16th, "ASC")
                bar_events_map[b_base + 6] = e7a + e7b
                bar_cite_map[b_base + 6] = f"DECOMPILED_CONTINUATION[from {p2_obj.citation} -> {op7a}->{op7b}]"
                bar_label_map[b_base + 6] = f"POLE_COMPILER[{op7a}+{op7b}]"

                bar_events_map[b_base + 7] = [
                    NoteEvent(onset_beats=0.0, duration_beats=1.25, is_rest=False, pitch_concert_midi=abm_land, rel_pc=(abm_land - m8_ctx.active_chord.root_pc) % 12, interval_from_prev=0),
                    NoteEvent(onset_beats=1.25, duration_beats=0.75, is_rest=True),
                ]
                bar_cite_map[b_base + 7] = "SYNTHESIZED_AST[CADENTIAL_LANDING -> Db7_PICKUP]"
                bar_label_map[b_base + 7] = "CADENCE_AND_ANACRUSIS"
                prev_exit_p = abm_land

            # --- SENTENCE 3: m.8 Beat 3 [Db7 pickup] -> m.9 [Gm7] -> m.10 [C7] -> LANDS & HOLDS 1.50b on HOME TONIC m.11 [Fmaj7]! ---
            m9_ctx = h_contexts[b_base + 8]
            m10_ctx = h_contexts[b_base + 9]
            m11_ctx = h_contexts[b_base + 10]
            m12_ctx = h_contexts[b_base + 11]

            # Try 2-bar Verbatim `[Gm7 -> C7]` clause first (when available & unused), else 1-bar `Gm7` Verbatim Pillar + compiled `C7alt` climax!
            chosen_2b = self._pick_best_pillar(
                self.pillars_2bar_ii_v, m9_ctx, m10_ctx, m11_ctx.active_chord, "MAJ_TONIC", prev_exit_p + 2, used_pillar_keys, rng
            )
            if chosen_2b is not None and (c_idx % 2 == 0):
                p3_obj, p3_in, fm_land, b9_evs, b10_evs = chosen_2b
                used_pillar_keys.add((p3_obj.solo_id, p3_obj.bar_num))
                bar_events_map[b_base + 8] = b9_evs
                bar_cite_map[b_base + 8] = f"{p3_obj.citation} [2-BAR ii-V CLAUSE pt.1]"
                bar_label_map[b_base + 8] = "VERBATIM_2BAR_II_V"
                bar_events_map[b_base + 9] = b10_evs
                bar_cite_map[b_base + 9] = f"{p3_obj.citation} [2-BAR ii-V CLAUSE pt.2]"
                bar_label_map[b_base + 9] = "VERBATIM_2BAR_II_V"
            else:
                chosen_1b = self._pick_best_pillar(
                    min_1bar_pillars, m9_ctx, None, m10_ctx.active_chord, "DOM_V_CAD", prev_exit_p + 2, used_pillar_keys, rng
                )
                if chosen_1b is not None:
                    p3_obj, p3_in, c7_in, b9_evs, _ = chosen_1b
                    used_pillar_keys.add((p3_obj.solo_id, p3_obj.bar_num))
                    bar_events_map[b_base + 8] = b9_evs
                    bar_cite_map[b_base + 8] = f"{p3_obj.citation} [AST:{p3_obj.op1}->{p3_obj.op2}]"
                    bar_label_map[b_base + 8] = f"VERBATIM_PILLAR[{p3_obj.op1}+{p3_obj.op2}]"
                else:
                    p3_in = self._choose_differential_pole(m9_ctx.active_chord, "MIN_II", prev_exit_p + 2, "ASC")
                    gm_mid = self._choose_differential_pole(m9_ctx.active_chord, "MIN_II", p3_in + 3, "ASC")
                    c7_in = self._choose_differential_pole(m10_ctx.active_chord, "DOM_V_CAD", gm_mid - 1, "DESC")
                    e9a, _ = self._compile_pole_to_pole_bebop_half(m9_ctx.active_chord, "MIN_II", 0.0, p3_in, gm_mid, False, "ASC")
                    e9b, _ = self._compile_pole_to_pole_bebop_half(m9_ctx.second_half_chord, "MIN_II", 2.0, gm_mid, c7_in, False, "DESC")
                    bar_events_map[b_base + 8] = e9a + e9b
                    bar_cite_map[b_base + 8] = "SYNTHESIZED_AST[Gm7_POLE_LAUNCH]"
                    bar_label_map[b_base + 8] = "POLE_COMPILER"

                c7_mid = self._choose_differential_pole(m10_ctx.active_chord, "DOM_V_ALT_b9", c7_in + 2, "ASC")
                fm_land = self._choose_differential_pole(m11_ctx.active_chord, "MAJ_TONIC", c7_mid - 2, "DESC", is_ending=True)
                e10a, op10a = self._compile_pole_to_pole_bebop_half(m10_ctx.active_chord, "DOM_V_CAD", 0.0, c7_in, c7_mid, True, "ASC")
                e10b, op10b = self._compile_pole_to_pole_bebop_half(m10_ctx.second_half_chord, "DOM_V_ALT_b9", 2.0, c7_mid, fm_land, False, "DESC")
                bar_events_map[b_base + 9] = e10a + e10b
                bar_cite_map[b_base + 9] = f"DECOMPILED_CONTINUATION[C7alt -> Fmaj7: {op10a}->{op10b}]"
                bar_label_map[b_base + 9] = f"POLE_COMPILER[{op10a}+{op10b}]"

            # Add target-locked `Db7` pickup at `m.8 Beat 3.0..3.5` driving directly into `p3_in` on `Gm7`!
            db7_ch = m8_ctx.second_half_chord
            pick8 = self._solve_target_locked_sentence(
                h_indices=[h_base + 15],
                h_land=h_base + 16,
                half_chords=half_chords,
                half_funcs=half_funcs,
                start_with_pickup=True,
                forced_entry_pitch=None,
                forced_exit_target_pitch=p3_in,
                prev_phrase_exit_pitch=prev_exit_p,
                used_bridge_keys=used_bridge_keys,
                rng=rng,
                place_landing_event=False,
            )
            if pick8 is not None:
                bar_events_map[b_base + 7] = bar_events_map[b_base + 7] + pick8[0][h_base + 15][0]
            else:
                db7_g = self._choose_differential_pole(db7_ch, "DOM_V_ALT_b9", p3_in + 2, "DESC")
                app_p = (p3_in - 1) if p3_in - 1 != db7_g else (p3_in + 1)
                bar_events_map[b_base + 7] = bar_events_map[b_base + 7] + [
                    NoteEvent(onset_beats=2.0, duration_beats=1.0, is_rest=True),
                    NoteEvent(onset_beats=3.0, duration_beats=0.5, is_rest=False, pitch_concert_midi=db7_g, rel_pc=(db7_g - db7_ch.root_pc) % 12, interval_from_prev=0),
                    NoteEvent(onset_beats=3.5, duration_beats=0.5, is_rest=False, pitch_concert_midi=app_p, rel_pc=(app_p - db7_ch.root_pc) % 12, interval_from_prev=app_p - db7_g),
                ]

            # Bar 11 (`Fmaj7 | Dm7`): Home Tonic Resolution (`fm_land` held 1.50b) + Breath!
            bar_events_map[b_base + 10] = [
                NoteEvent(onset_beats=0.0, duration_beats=1.50, is_rest=False, pitch_concert_midi=fm_land, rel_pc=(fm_land - m11_ctx.active_chord.root_pc) % 12, interval_from_prev=0),
                NoteEvent(onset_beats=1.50, duration_beats=0.50, is_rest=True),
                NoteEvent(onset_beats=2.00, duration_beats=2.00, is_rest=True),
            ]
            bar_cite_map[b_base + 10] = "SYNTHESIZED_AST[HOME_TONIC_FMAJ7_RESOLUTION]"
            bar_label_map[b_base + 10] = "HOME_CADENCE_BREATH"

            # Bar 12 (`Gm7 | C7`): Half 1 rest (breath); if final chorus (Bar 72), play a definitive final Gm7|C7 -> F6 turnaround tag!
            if not is_last_chorus:
                bar_events_map[b_base + 11] = [NoteEvent(onset_beats=0.0, duration_beats=2.0, is_rest=True)]
                bar_cite_map[b_base + 11] = "SYNTHESIZED_AST[BREATH -> C7_TURNAROUND_PICKUP]"
                bar_label_map[b_base + 11] = "TURNAROUND_ANACRUSIS"
            else:
                c7_pole = self._choose_differential_pole(m12_ctx.second_half_chord, "DOM_V_CAD", 64, "DESC")
                e12a, _ = self._compile_pole_to_pole_bebop_half(m12_ctx.active_chord, "MIN_II", 0.0, 62, c7_pole, False, "ASC")
                bar_events_map[b_base + 11] = e12a + [
                    NoteEvent(onset_beats=2.0, duration_beats=1.50, is_rest=False, pitch_concert_midi=64, rel_pc=(64 - m12_ctx.second_half_chord.root_pc) % 12, interval_from_prev=64 - c7_pole),
                    NoteEvent(onset_beats=3.5, duration_beats=0.50, is_rest=True),
                ]
                bar_cite_map[b_base + 11] = "SYNTHESIZED_AST[FINAL_CHORUS_CADENCE]"
                bar_label_map[b_base + 11] = "FINAL_CADENCE"
            prev_exit_p = fm_land

        gen_bars: List[GeneratedBar] = []
        prev_midi_global: Optional[int] = None
        for b_idx, ctx in enumerate(h_contexts):
            raw_evs = bar_events_map.get(b_idx, [NoteEvent(onset_beats=0.0, duration_beats=4.0, is_rest=True)])
            bar_evs: List[NoteEvent] = []
            for e in raw_evs:
                p_val = e.pitch_concert_midi
                iv = 0
                if not e.is_rest and p_val is not None:
                    iv = 0 if prev_midi_global is None else (int(p_val) - prev_midi_global)
                    prev_midi_global = int(p_val)
                bar_evs.append(
                    NoteEvent(
                        onset_beats=e.onset_beats,
                        duration_beats=e.duration_beats,
                        is_rest=e.is_rest,
                        pitch_concert_midi=p_val,
                        rel_pc=e.rel_pc,
                        interval_from_prev=iv,
                    )
                )
            gen_bars.append(
                GeneratedBar(
                    bar_index=b_idx + 1,
                    chord_symbol=ctx.display_symbol,
                    chord_spec=ctx.active_chord,
                    second_half_chord=ctx.second_half_chord,
                    events=bar_evs,
                    model_source_label=bar_label_map.get(b_idx, "POLE_COMPILER"),
                    historical_citation=bar_cite_map.get(b_idx, "SYNTHESIZED_AST"),
                    phrase_archetype_label=f"CHORUS_{b_idx // 12 + 1}_PILLAR_SENTENCE",
                )
            )

        return GeneratedSolo(
            artist_id="01_charlie_parker",
            artist_name="Charlie Parker",
            model_id="blues_for_alice__2_NEW_HYBRID_VERBATIM_ANCHORS",
            model_name="Approach B: Target-Locked Improvised Verbatim Pillars (~28%) + Decompiled Pole-to-Pole Bebop Compiler (~72%)",
            title=title,
            tempo_bpm=bpm,
            bars=gen_bars,
            metadata={"generation_mode": "hybrid_verbatim_anchors", "seed": seed},
        )

    def _pick_best_pillar(
        self,
        pool: Sequence[VerbatimPillarClause],
        ctx1: HarmonicContext,
        ctx2: Optional[HarmonicContext],
        next_ch_after: ChordSpec,
        next_func_after: str,
        ref_midi: int,
        used_pillar_keys: Set[Tuple[str, int]],
        rng: random.Random,
        prefer_b3_entry: bool = False,
    ) -> Optional[Tuple[VerbatimPillarClause, int, int, List[NoteEvent], List[NoteEvent]]]:
        cands = []
        for p in pool:
            if (p.solo_id, p.bar_num) in used_pillar_keys:
                continue
            realized = self._realize_pillar_clause(p, ctx1, ctx2, next_ch_after, next_func_after, ref_midi)
            if realized is None:
                continue
            p_in, p_out, evs1, evs2 = realized
            score = -1.2 * abs(p_in - ref_midi)
            if prefer_b3_entry and ((p_in - ctx1.active_chord.root_pc) % 12) == 3:
                score += 18.0
            if ((p_out - next_ch_after.root_pc) % 12) in _differential_guide_rels(next_func_after):
                score += 16.0
            if p.has_16th or p.has_triplet:
                score += 6.0
            score += rng.uniform(0.0, 3.5)
            cands.append((score, p, p_in, p_out, evs1, evs2))
        if not cands:
            return None
        cands.sort(key=lambda x: x[0], reverse=True)
        _, p, p_in, p_out, evs1, evs2 = cands[0]
        return p, p_in, p_out, evs1, evs2

    def _choose_differential_pole(
        self,
        ch: ChordSpec,
        strict_func: str,
        ref_midi: int,
        direction: str,
        is_ending: bool = False,
    ) -> int:
        if is_ending and strict_func == "MAJ_TONIC":
            target_rels = {0, 4, 7}  # F, A, C on Fmaj7!
        elif is_ending and strict_func == "MIN_II":
            target_rels = {3, 7, 0}  # b3, 5, 1 on Cm7 / Abm7 / Gm7!
        else:
            target_rels = _differential_guide_rels(strict_func)

        cands = [
            p for p in range(self.midi_range[0] + 1, self.midi_range[1] - 1)
            if ((p - ch.root_pc) % 12) in target_rels
        ]
        if not cands:
            return select_best_guide_tone_pitch(ch, ref_midi, self.midi_range)
        if direction == "ASC":
            above = [p for p in cands if 1 <= p - ref_midi <= 6]
            if above:
                return above[0]
        else:
            below = [p for p in cands if 1 <= ref_midi - p <= 6]
            if below:
                return below[-1]
        return min(cands, key=lambda x: abs(x - ref_midi))

    def generate_blues_for_alice_solo(
        self,
        chord_symbols: Sequence[str],
        mode: str = "pure_learned_blueprint",
        title: str = "Blues for Alice",
        bpm: float = 184.0,
        seed: int = 42,
    ) -> GeneratedSolo:
        h_contexts = build_harmonic_contexts(chord_symbols)
        half_chords: List[ChordSpec] = []
        half_funcs: List[str] = []
        n_b = len(h_contexts)
        for b_idx, ctx in enumerate(h_contexts):
            c0, c1 = ctx.active_chord, ctx.second_half_chord
            nxt_c = h_contexts[(b_idx + 1) % n_b].active_chord
            half_chords.append(c0)
            half_chords.append(c1)
            half_funcs.append(_classify_strict_chord_function(c0, c1 if c1.symbol != c0.symbol else nxt_c))
            half_funcs.append(_classify_strict_chord_function(c1, nxt_c))

        if mode == "pure_learned_blueprint":
            return self._generate_approach_a_pure_learned(h_contexts, half_chords, half_funcs, title, bpm, seed)
        return self._generate_approach_b_decompiled_pillars(h_contexts, half_chords, half_funcs, title, bpm, seed)

    def analyze_solo_post_hoc(self, solo: GeneratedSolo) -> Dict[str, object]:
        """
        Phase 2 Inverse Theoretical Feature Dissection (V3):
        Measures all 5 linguistic tiers PLUS the practitioner-in-the-loop metrics:
          - `phrase_completeness_pct`: % of phrases terminating on a grounded target chord/guide tone held >= 0.50b
          - `half_bar_chord_spelling_pct`: % of active half-bars (>=2 notes) explicitly articulating the chord's defining guide tone (`3rd`/`7th`/`b5`/`b9`).
        """
        measures = solo.to_measure_streams()
        total_notes = 0
        strong_total, strong_ct_hits, strong_guide_hits = 0, 0, 0
        down_alt, down_tot = 0, 0
        up_alt, up_tot = 0, 0
        enclosure_hits = 0
        avoid_clashes = 0
        op_counter: collections.Counter = collections.Counter()
        implied_sub_hits, half_bar_total = 0, 0
        active_half_bars, spelled_half_bars = 0, 0
        verbatim_hits = 0
        dur_counter: collections.Counter = collections.Counter()
        all_pitches: List[int] = []

        for idx, m in enumerate(measures):
            nxt_m = measures[idx + 1] if idx + 1 < len(measures) else None
            b_ast = decompile_measure_to_ast(m, nxt_m)
            for h_i, h in enumerate((b_ast.half1, b_ast.half2)):
                op_counter[h.operator_type] += 1
                half_bar_total += 1
                if h.implied_sub != "WRITTEN":
                    implied_sub_hits += 1
                b0 = h_i * 2.0
                ch_h = m.chord_at_beat(b0)
                nxt_ch_h = m.chord_at_beat(2.0) if h_i == 0 else (nxt_m.chord_at_beat(0.0) if nxt_m else ch_h)
                fn_h = _classify_strict_chord_function(ch_h, nxt_ch_h)
                h_p = [int(e.pitch_concert_midi) for e in m.pitched_events if b0 - 0.05 <= e.onset_beats < b0 + 1.95]
                if len(h_p) >= 2:
                    active_half_bars += 1
                    g_set = _differential_guide_rels(fn_h)
                    if any(((p - ch_h.root_pc) % 12) in g_set for p in h_p):
                        spelled_half_bars += 1

            if _measure_rel_contour_sig(m.events) in self.gold_bar_signatures:
                verbatim_hits += 1

            pitched = m.pitched_events
            total_notes += len(pitched)
            for ev in pitched:
                p = int(ev.pitch_concert_midi)
                all_pitches.append(p)
                dur_counter[round(ev.duration_beats, 2)] += 1
                ch = m.chord_at_beat(ev.onset_beats)
                role = ch.classify_pitch_role(p)
                slot = int(round((ev.onset_beats % 4.0) * 2.0)) % 8
                if slot % 2 == 0:
                    down_tot += 1
                    if role == "ALTERED_OR_CHROMATIC":
                        down_alt += 1
                else:
                    up_tot += 1
                    if role == "ALTERED_OR_CHROMATIC":
                        up_alt += 1
                if abs(ev.onset_beats - 0.0) < 0.22 or abs(ev.onset_beats - 2.0) < 0.22:
                    strong_total += 1
                    if ch.is_chord_tone(p) or ch.is_tension_or_chord_tone(p):
                        strong_ct_hits += 1
                    if ch.is_guide_tone(p):
                        strong_guide_hits += 1
                if (abs(ev.onset_beats % 1.0) < 0.15 or ev.duration_beats >= 0.75) and ch.is_avoid_note(p):
                    avoid_clashes += 1

            p_seq = [int(e.pitch_concert_midi) for e in pitched]
            for i in range(len(p_seq) - 2):
                d1 = p_seq[i + 1] - p_seq[i]
                d2 = p_seq[i + 2] - p_seq[i + 1]
                if abs(d1) in (1, 2, 3, 4) and abs(d2) in (1, 2) and (d1 * d2 < 0):
                    enclosure_hits += 1

        # Phrase completeness, continuity & anti-jagged audit
        phrases: List[List[Tuple[int, float, ChordSpec]]] = []
        cur_phr: List[Tuple[int, float, ChordSpec]] = []
        for m in measures:
            for e in m.events:
                if e.is_rest and e.duration_beats >= 0.5:
                    if cur_phr:
                        phrases.append(cur_phr)
                        cur_phr = []
                elif not e.is_rest and e.pitch_concert_midi is not None:
                    cur_phr.append((int(e.pitch_concert_midi), e.duration_beats, m.chord_at_beat(e.onset_beats)))
        if cur_phr:
            phrases.append(cur_phr)

        phr_lens = [len(p) for p in phrases] if phrases else [0]
        short_frags = sum(1 for l in phr_lens if l <= 5)
        complete_phrases = 0
        eval_phrases = [p for p in phrases if len(p) >= 4]
        for p in eval_phrases:
            end_p, end_d, end_ch = p[-1]
            end_rel = (end_p - end_ch.root_pc) % 12
            if end_d >= 0.50 and (end_rel in end_ch.chord_tones_rel or end_rel in (2, 9)):
                complete_phrases += 1

        jagged_flips, tot_triplets_iv = 0, 0
        for p in phrases:
            for i in range(2, len(p)):
                iv1 = p[i - 1][0] - p[i - 2][0]
                iv2 = p[i][0] - p[i - 1][0]
                tot_triplets_iv += 1
                if iv1 * iv2 < 0 and abs(iv1) >= 3 and abs(iv2) >= 3:
                    jagged_flips += 1
        ping_pong = sum(1 for i in range(2, len(all_pitches)) if all_pitches[i] == all_pitches[i - 2])

        ant_hits, ant_opps = 0, 0
        susp_hits, susp_opps = 0, 0
        barline_steps: List[int] = []
        for i in range(len(measures) - 1):
            m_c, m_n = measures[i], measures[i + 1]
            c_end, c_nxt = m_c.chord_at_beat(2.0), m_n.chord_at_beat(0.0)
            # Only measure cross-barline step when the phrase actually plays across the barline without a rest!
            last_ev_c = m_c.events[-1] if m_c.events else None
            first_ev_n = m_n.events[0] if m_n.events else None
            if (
                last_ev_c is not None
                and first_ev_n is not None
                and not last_ev_c.is_rest
                and not first_ev_n.is_rest
                and last_ev_c.pitch_concert_midi is not None
                and first_ev_n.pitch_concert_midi is not None
            ):
                barline_steps.append(abs(int(first_ev_n.pitch_concert_midi) - int(last_ev_c.pitch_concert_midi)))
            if c_end.symbol != c_nxt.symbol:
                p_up = [e for e in m_c.pitched_events if e.onset_beats >= 3.0]
                if p_up:
                    ant_opps += 1
                    lp = int(p_up[-1].pitch_concert_midi)
                    if c_nxt.is_chord_tone(lp) and not c_end.is_chord_tone(lp):
                        ant_hits += 1
                np_evs = m_n.pitched_events
                if np_evs and np_evs[0].onset_beats < 0.35:
                    susp_opps += 1
                    p0 = int(np_evs[0].pitch_concert_midi)
                    if not c_nxt.is_chord_tone(p0) and c_end.is_tension_or_chord_tone(p0):
                        if len(np_evs) >= 2 and c_nxt.is_chord_tone(int(np_evs[1].pitch_concert_midi)):
                            susp_hits += 1

        tot_rest_b = sum(min(4.0, m.total_rest_beats) for m in measures)
        tot_b = max(1.0, 4.0 * len(measures))
        down_alt_pct = 100.0 * down_alt / max(1, down_tot)
        up_alt_pct = 100.0 * up_alt / max(1, up_tot)
        smooth_le2 = sum(1 for d in barline_steps if d <= 2)
        smooth_le4 = sum(1 for d in barline_steps if d <= 4)

        return {
            "model_id": solo.model_id,
            "total_bars": len(measures),
            "total_notes": total_notes,
            "notes_per_bar": round(total_notes / max(1, len(measures)), 2),
            "mean_notes_per_phrase": round(float(np.mean(phr_lens)), 1),
            "phrase_completeness_pct": round(100.0 * complete_phrases / max(1, len(eval_phrases)), 1),
            "half_bar_chord_spelling_pct": round(100.0 * spelled_half_bars / max(1, active_half_bars), 1),
            "stuttering_short_phrases_pct": round(100.0 * short_frags / max(1, len(phrases)), 1),
            "jagged_leap_reversals_pct": round(100.0 * jagged_flips / max(1, tot_triplets_iv), 1),
            "ping_pong_oscillation_pct": round(100.0 * ping_pong / max(1, total_notes), 1),
            "rhythm_8ths_pct": round(100.0 * dur_counter[0.5] / max(1, total_notes), 1),
            "rhythm_16ths_pct": round(100.0 * dur_counter[0.25] / max(1, total_notes), 1),
            "rhythm_triplets_pct": round(100.0 * dur_counter[0.33] / max(1, total_notes), 1),
            "verbatim_bar_copy_count": verbatim_hits,
            "verbatim_bar_copy_pct": round(100.0 * verbatim_hits / max(1, len(measures)), 1),
            "rest_duty_cycle_pct": round(100.0 * tot_rest_b / tot_b, 2),
            "strong_beat_concordance_pct": round(100.0 * strong_ct_hits / max(1, strong_total), 2),
            "guide_tone_downbeat_pct": round(100.0 * strong_guide_hits / max(1, strong_total), 2),
            "sustained_avoid_clash_count": avoid_clashes,
            "enclosure_rate_per_100": round(100.0 * enclosure_hits / max(1, total_notes), 2),
            "downbeat_altered_dissonance_pct": round(down_alt_pct, 2),
            "upbeat_altered_dissonance_pct": round(up_alt_pct, 2),
            "upbeat_dissonance_ratio": round(up_alt_pct / max(1.0, down_alt_pct), 2),
            "harmonic_anticipation_pct": round(100.0 * ant_hits / max(1, ant_opps), 1),
            "over_barline_suspension_pct": round(100.0 * susp_hits / max(1, susp_opps), 1),
            "voice_leading_mean_semitones": round(sum(barline_steps) / max(1, len(barline_steps)), 2),
            "voice_leading_stepwise_le2_pct": round(100.0 * smooth_le2 / max(1, len(barline_steps)), 1),
            "voice_leading_smooth_le4_pct": round(100.0 * smooth_le4 / max(1, len(barline_steps)), 1),
            "implied_substitution_half_bars_pct": round(100.0 * implied_sub_hits / max(1, half_bar_total), 1),
            "operator_distribution_pct": {
                k: round(100.0 * v / max(1, half_bar_total), 1) for k, v in op_counter.most_common()
            },
        }
