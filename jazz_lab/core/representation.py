"""
Hierarchical Musical Data Structures (`representation.py` — V2 Standard Jazz Notation Grid):
  NoteEvent -> MeasureStream -> CellUnit (2-beat half-bar "word") -> PhraseUnit (1-to-4 bar "sentence").
Supports:
  - 1/12-beat Standard Jazz Notation rhythm grid (clean swung 8ths = 0.5, triplets = 0.333, 16ths = 0.25)
  - Half-bar (Beat 1-2 and Beat 3-4) harmonic resolution (`chord_spec` + `second_half_chord`)
  - Exact source root tracking (`src_root_pc`) for distortion-free functional block transposition
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from jazz_lab.core.harmony import ChordSpec, HarmonicContext

DURATION_BINS = (0.25, 0.333, 0.5, 0.667, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)


def snap_to_jazz_grid(val_beats: float) -> float:
    """
    Snap a beat value to the nearest valid 1/12-beat Standard Jazz Notation grid position
    (multiples of 0.25 for 16ths/8ths/quarters, or 1/3 and 2/3 for triplets).
    """
    v = max(0.0, float(val_beats))
    whole = int(v)
    frac = v - whole
    valid_fracs = (0.0, 0.25, 1.0 / 3.0, 0.5, 2.0 / 3.0, 0.75, 1.0)
    snapped_frac = min(valid_fracs, key=lambda f: abs(f - frac))
    return round(whole + snapped_frac, 4)


def quantize_duration_bin(dur_beats: float) -> float:
    """Snap a duration in beats to the nearest canonical standard jazz duration bin."""
    d = max(0.25, min(4.0, float(dur_beats)))
    return min(DURATION_BINS, key=lambda b: abs(b - d))


def quantize_beat_slot(onset_beats: float) -> int:
    """Map beat position [0.0, 4.0) into 8 eighth-note slots (0..7)."""
    slot = int(round((float(onset_beats) % 4.0) * 2.0))
    return max(0, min(7, slot))


@dataclass
class NoteEvent:
    onset_beats: float
    duration_beats: float
    is_rest: bool
    pitch_concert_midi: Optional[int] = None
    rel_pc: Optional[int] = None
    interval_from_prev: int = 0
    dur_bin: float = 0.5
    beat_slot: int = 0
    onset_sec: Optional[float] = None
    duration_sec: Optional[float] = None
    lyric_tag: Optional[str] = None

    def __post_init__(self) -> None:
        self.onset_beats = snap_to_jazz_grid(self.onset_beats)
        self.dur_bin = quantize_duration_bin(self.duration_beats)
        self.beat_slot = quantize_beat_slot(self.onset_beats)
        if self.is_rest:
            self.pitch_concert_midi = None
            self.rel_pc = None

    @property
    def is_triplet(self) -> bool:
        return abs(self.dur_bin - 0.333) < 0.04 or abs(self.dur_bin - 0.667) < 0.04

    @property
    def token_tuple(self) -> Tuple[str, int, float]:
        """Canonical chord-relative event tuple: ('REST', -1, dur_bin) or ('NOTE', rel_pc, dur_bin)."""
        if self.is_rest or self.rel_pc is None:
            return ("REST", -1, self.dur_bin)
        return ("NOTE", int(self.rel_pc) % 12, self.dur_bin)


@dataclass
class MeasureStream:
    bar_number: int
    chord_symbol: str
    chord_spec: ChordSpec
    harmonic_context: Optional[HarmonicContext]
    events: List[NoteEvent] = field(default_factory=list)
    second_half_chord: Optional[ChordSpec] = None
    certainty: float = 1.0
    is_uncertain_skip: bool = False
    source_tier: int = 1
    tier_weight: float = 1.0
    source_citation: str = ""

    def __post_init__(self) -> None:
        if self.second_half_chord is None:
            if self.harmonic_context is not None:
                self.second_half_chord = self.harmonic_context.second_half_chord
            else:
                self.second_half_chord = self.chord_spec

    def chord_at_beat(self, onset_beats: float) -> ChordSpec:
        if onset_beats >= 1.95 and self.second_half_chord is not None:
            return self.second_half_chord
        return self.chord_spec

    @property
    def pitched_events(self) -> List[NoteEvent]:
        return [e for e in self.events if not e.is_rest and e.pitch_concert_midi is not None]

    @property
    def rest_events(self) -> List[NoteEvent]:
        return [e for e in self.events if e.is_rest]

    @property
    def total_rest_beats(self) -> float:
        return sum(e.duration_beats for e in self.events if e.is_rest)

    @property
    def total_note_beats(self) -> float:
        return sum(e.duration_beats for e in self.events if not e.is_rest)


@dataclass
class CellUnit:
    """
    A 2-beat (half-bar) functional musical unit ("word") aligned to either
    Beat 1-2 (`half_index=0`, `chord_spec`) or Beat 3-4 (`half_index=1`, `second_half_chord`).
    Stores `src_root_pc` so functional block transposition preserves exact internal intervals!
    """
    cell_id: str
    bar_number: int
    half_index: int  # 0 for beats [0,2), 1 for beats [2,4)
    duration_beats: float
    chord_quality: str
    lookahead_tag: str
    root_motion: int
    events: List[NoteEvent]
    cell_signature: Tuple[Tuple[str, int, float], ...]
    entry_rel_pc: Optional[int]
    exit_rel_pc: Optional[int]
    entry_midi: Optional[int]
    exit_midi: Optional[int]
    net_pitch_delta: int
    cell_type: str  # ENCLOSURE, ARPEGGIO, SCALAR_RUN, MOTIVIC_RHYTHM, REST_SPACE, CADENTIAL
    rest_ratio: float
    note_count: int
    source_solo_id: str
    source_citation: str
    src_root_pc: int = 0
    source_tier: int = 1
    tier_weight: float = 1.0


@dataclass
class PhraseUnit:
    """
    A 1-to-4 bar complete musical phrase ("sentence") segmented at natural breath rests,
    cadences (ii-V-I), or 4-bar hypermeter boundaries.
    """
    phrase_id: str
    source_solo_id: str
    start_bar: int
    end_bar: int
    num_bars: int
    harmonic_signature: Tuple[Tuple[str, int], ...]
    contour_class: str  # ARCH, DESCENDING, ASCENDING, TERRACED, SPACIOUS_MOTIF
    density_bin: str    # SPARSE, MEDIUM, DENSE_BEBOP
    rest_ratio_bin: str # LOW_REST, BALANCED_REST, HIGH_SPACE
    entry_degree_class: str  # GUIDE_3_7, ROOT_5, TENSION, PICKUP_REST
    exit_degree_class: str   # GUIDE_3_7, ROOT_5, TENSION, REST_END
    archetype_key: Tuple[object, ...]
    measures: List[MeasureStream]
    cells: List[CellUnit]
    entry_midi: Optional[int]
    exit_midi: Optional[int]
    net_pitch_delta: int
    total_notes: int
    total_rest_beats: float
    source_citation: str
    source_tier: int = 1
    tier_weight: float = 1.0


@dataclass
class SoloDocument:
    solo_id: str
    artist_id: str
    title: str
    source_type: str  # weimar_db, loria_xml, go_book_pdf, omnibook_pdf, web_pdf
    source_tier: int  # 1 = Gold Symbolic, 2 = Verified Vector/Omnibook PDF
    tier_weight: float
    tempo_bpm: float
    swing_bur: float
    downbeat_lag_ms: Optional[float] = None
    upbeat_loudness_boost_db: Optional[float] = None
    measures: List[MeasureStream] = field(default_factory=list)
    cells: List[CellUnit] = field(default_factory=list)
    phrases: List[PhraseUnit] = field(default_factory=list)


@dataclass
class GeneratedBar:
    bar_index: int
    chord_symbol: str
    chord_spec: ChordSpec
    events: List[NoteEvent]
    model_source_label: str
    historical_citation: str = ""
    phrase_archetype_label: str = ""
    second_half_chord: Optional[ChordSpec] = None

    def __post_init__(self) -> None:
        if self.second_half_chord is None:
            if "|" in self.chord_symbol:
                from jazz_lab.core.harmony import parse_bar_chord_pair
                _, c2 = parse_bar_chord_pair(self.chord_symbol, self.chord_spec.symbol)
                self.second_half_chord = c2
            else:
                self.second_half_chord = self.chord_spec


@dataclass
class GeneratedSolo:
    artist_id: str
    artist_name: str
    model_id: str
    model_name: str
    title: str
    tempo_bpm: float
    bars: List[GeneratedBar]
    metadata: Dict[str, object] = field(default_factory=dict)

    def to_measure_streams(self) -> List[MeasureStream]:
        chords = [b.chord_symbol for b in self.bars]
        from jazz_lab.core.harmony import build_harmonic_contexts
        h_ctxs = build_harmonic_contexts(chords)
        streams: List[MeasureStream] = []
        for idx, b in enumerate(self.bars):
            streams.append(
                MeasureStream(
                    bar_number=idx + 1,
                    chord_symbol=h_ctxs[idx].display_symbol,
                    chord_spec=h_ctxs[idx].active_chord,
                    second_half_chord=h_ctxs[idx].second_half_chord,
                    harmonic_context=h_ctxs[idx],
                    events=b.events,
                    certainty=1.0,
                    is_uncertain_skip=False,
                    source_tier=1,
                    tier_weight=1.0,
                    source_citation=b.historical_citation,
                )
            )
        return streams
