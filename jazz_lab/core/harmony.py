"""
Functional Harmony Parser, Half-Bar (2-Beat) Cadence Tracker, and Next-Chord Lookahead Engine.
Supports 1 or 2 chords per 4/4 measure (e.g., `"Em7b5 | A7b9"` or `"Gm7 | C7"`) so fast bebop
half-bar `ii-V` changes in tunes like *Confirmation* and *Blues for Alice* are modeled with 100% precision.
"""

from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Tuple

NOTE_NAMES_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
NOTE_TO_PC: Dict[str, int] = {
    "C": 0, "B#": 0,
    "C#": 1, "DB": 1, "Db": 1,
    "D": 2,
    "D#": 3, "EB": 3, "Eb": 3,
    "E": 4, "FB": 4, "Fb": 4,
    "F": 5, "E#": 5,
    "F#": 6, "GB": 6, "Gb": 6,
    "G": 7,
    "G#": 8, "AB": 8, "Ab": 8,
    "A": 9,
    "A#": 10, "BB": 10, "Bb": 10,
    "B": 11, "CB": 11, "Cb": 11,
}

QUALITY_SPECS: Dict[str, Dict[str, Tuple[int, ...]]] = {
    "MAJ": {
        "chord_tones": (0, 4, 7, 11),
        "guide_tones": (4, 11),
        "tensions": (2, 6, 9),
        "scale": (0, 2, 4, 5, 7, 9, 11),
    },
    "MIN": {
        "chord_tones": (0, 3, 7, 10),
        "guide_tones": (3, 10),
        "tensions": (2, 5, 9),
        "scale": (0, 2, 3, 5, 7, 9, 10),
    },
    "DOM": {
        "chord_tones": (0, 4, 7, 10),
        "guide_tones": (4, 10),
        "tensions": (1, 2, 3, 6, 8, 9),  # b9, 9, #9, #11, b13, 13
        "scale": (0, 2, 4, 5, 7, 9, 10),
    },
    "HDIM": {
        "chord_tones": (0, 3, 6, 10),
        "guide_tones": (3, 10),
        "tensions": (2, 5, 8),
        "scale": (0, 2, 3, 5, 6, 8, 10),
    },
    "DIM": {
        "chord_tones": (0, 3, 6, 9),
        "guide_tones": (3, 9),
        "tensions": (2, 5, 8, 11),
        "scale": (0, 2, 3, 5, 6, 8, 9, 11),
    },
    "SUS": {
        "chord_tones": (0, 5, 7, 10),
        "guide_tones": (5, 10),
        "tensions": (2, 4, 9),
        "scale": (0, 2, 5, 7, 9, 10),
    },
}


@dataclass(frozen=True)
class ChordSpec:
    symbol: str
    root_pc: int
    root_name: str
    quality_family: str  # MAJ, MIN, DOM, HDIM, DIM, SUS
    chord_tones_rel: Tuple[int, ...]
    guide_tones_rel: Tuple[int, ...]
    valid_tensions_rel: Tuple[int, ...]
    scale_rel: Tuple[int, ...]

    @property
    def chord_tones_abs(self) -> Tuple[int, ...]:
        return tuple((self.root_pc + pc) % 12 for pc in self.chord_tones_rel)

    @property
    def guide_tones_abs(self) -> Tuple[int, ...]:
        return tuple((self.root_pc + pc) % 12 for pc in self.guide_tones_rel)

    @property
    def scale_abs(self) -> Tuple[int, ...]:
        return tuple((self.root_pc + pc) % 12 for pc in self.scale_rel)

    def pitch_to_rel_pc(self, midi_pitch: int) -> int:
        return (int(midi_pitch) - self.root_pc) % 12

    def rel_pc_to_pitch_near(self, rel_pc: int, ref_midi: int, low: int = 46, high: int = 84) -> int:
        target_pc = (self.root_pc + int(rel_pc)) % 12
        candidates = []
        for octave in range(2, 8):
            cand = octave * 12 + target_pc
            if low <= cand <= high:
                candidates.append(cand)
        if not candidates:
            base = 60 + target_pc
            return max(low, min(high, base))
        return min(candidates, key=lambda c: abs(c - ref_midi))

    def is_chord_tone(self, midi_pitch: int) -> bool:
        return self.pitch_to_rel_pc(midi_pitch) in self.chord_tones_rel

    def is_guide_tone(self, midi_pitch: int) -> bool:
        return self.pitch_to_rel_pc(midi_pitch) in self.guide_tones_rel

    def is_tension_or_chord_tone(self, midi_pitch: int) -> bool:
        rel = self.pitch_to_rel_pc(midi_pitch)
        return (rel in self.chord_tones_rel) or (rel in self.valid_tensions_rel)

    def is_avoid_note(self, midi_pitch: int) -> bool:
        """Identify harsh sustained avoid notes (e.g., natural 11th on MAJ/DOM, major 7th on DOM, natural 6th on HDIM)."""
        rel = self.pitch_to_rel_pc(midi_pitch)
        if self.quality_family == "MAJ":
            return rel in (5, 1, 8)
        if self.quality_family == "DOM":
            return rel in (5, 11)
        if self.quality_family == "HDIM":
            return rel in (4, 9, 11)
        if self.quality_family == "MIN":
            return rel in (1, 8)
        return False

    def classify_pitch_role(self, midi_pitch: int) -> str:
        """
        Classify a pitch relative to this chord into functional bebop tiers:
          - 'GUIDE_3_7': 3rd or 7th (or 6th on 6/9 chords)
          - 'ROOT_5': Root or 5th
          - 'DIATONIC_TENSION': 9th, 13th (or 11th on MIN/HDIM/SUS, #11 on Lydian MAJ/DOM)
          - 'ALTERED_OR_CHROMATIC': b9, #9, #11, b13, or chromatic approach/passing tone
        """
        rel = self.pitch_to_rel_pc(midi_pitch)
        if rel in self.guide_tones_rel:
            return "GUIDE_3_7"
        if rel in self.chord_tones_rel:
            return "ROOT_5"
        if self.quality_family in ("MIN", "HDIM", "SUS") and rel in (2, 5, 9):
            return "DIATONIC_TENSION"
        if self.quality_family in ("MAJ", "DOM") and rel in (2, 9):
            return "DIATONIC_TENSION"
        return "ALTERED_OR_CHROMATIC"


@dataclass(frozen=True)
class HarmonicContext:
    bar_index: int
    active_chord: ChordSpec          # Beat 1-2 chord (primary bar chord)
    second_half_chord: ChordSpec     # Beat 3-4 chord (equals active_chord if 1 chord in bar)
    next_chord: ChordSpec            # Next bar's Beat 1 chord
    root_motion_semitones: int
    half_bar_root_motion: int
    is_cadence_ii_V: bool
    is_cadence_V_I: bool
    lookahead_tag: str
    half_bar_lookahead_tag: str

    @property
    def has_two_chords(self) -> bool:
        return self.active_chord.symbol != self.second_half_chord.symbol

    @property
    def display_symbol(self) -> str:
        if self.has_two_chords:
            return f"{self.active_chord.symbol} | {self.second_half_chord.symbol}"
        return self.active_chord.symbol

    def chord_for_half(self, half_idx: int) -> ChordSpec:
        return self.active_chord if half_idx == 0 else self.second_half_chord

    def next_chord_for_half(self, half_idx: int) -> ChordSpec:
        return self.second_half_chord if half_idx == 0 else self.next_chord


_CHORD_REGEX = re.compile(r"^\s*([A-Ga-g])([#b+\-]?)([^\s/]*)(?:/([A-Ga-g][#b]?))?\s*$")


def parse_chord_symbol(symbol: Optional[str], fallback_symbol: str = "Cmaj7") -> ChordSpec:
    """
    Parse any standard, Weimar ('F7', 'Cj7', 'D-7', 'F#m7b5', 'Bb07'), or MusicXML chord string
    into a normalized ChordSpec. If `symbol` contains `' | '`, parses the first chord.
    """
    if symbol and "|" in str(symbol):
        symbol = str(symbol).split("|")[0].strip()
    if not symbol or not str(symbol).strip() or str(symbol).strip().upper() in ("NC", "N.C.", "NONE", "NULL"):
        symbol = fallback_symbol
    s = str(symbol).strip()
    s = s.replace("♭", "b").replace("♯", "#").replace("Δ", "maj7").replace("ø", "m7b5").replace("°", "dim7")

    m = _CHORD_REGEX.match(s)
    if not m:
        return parse_chord_symbol(fallback_symbol, "C")

    letter = m.group(1).upper()
    acc = m.group(2)
    rest = m.group(3)

    if acc == "-":
        rest = "-" + rest
        acc = ""
    elif acc == "+":
        rest = "+" + rest
        acc = ""

    root_str = letter + acc
    root_pc = NOTE_TO_PC.get(root_str, 0)
    root_name = NOTE_NAMES_FLAT[root_pc]

    q_low = rest.lower()
    is_min_maj = any(k in q_low for k in ("mmaj", "m(maj", "min(maj", "-maj", "m^", "minmaj"))
    if any(k in q_low for k in ("m7b5", "min7b5", "-7b5", "hdim", "07", "0", "ø")):
        q_fam = "HDIM"
        norm_suffix = "m7b5"
    elif any(k in q_low for k in ("dim", "o7", "o")):
        q_fam = "DIM"
        norm_suffix = "dim7"
    elif "sus" in q_low:
        q_fam = "SUS"
        norm_suffix = "7sus4"
    elif is_min_maj:
        q_fam = "MIN"
        norm_suffix = "m(maj7)"
    elif any(k in q_low for k in ("m", "min", "-")) and not any(k in q_low for k in ("maj", "ma7", "j7")):
        q_fam = "MIN"
        norm_suffix = "m11" if "11" in q_low else ("m9" if "9" in q_low else ("m6" if "6" in q_low else "m7"))
    elif any(k in q_low for k in ("maj", "j7", "ma7", "^", "6/9")) or q_low in ("", "6", "j"):
        q_fam = "MAJ"
        if "6/9" in q_low or q_low == "6":
            norm_suffix = "6/9" if "9" in q_low else "6"
        elif "#11" in q_low:
            norm_suffix = "maj7#11"
        else:
            norm_suffix = "maj7"
    elif any(k in q_low for k in ("7", "9", "11", "13", "alt", "+", "aug", "b9", "#9", "#11", "b13")):
        q_fam = "DOM"
        norm_suffix = "7" if rest == "7" else rest
    else:
        q_fam = "MAJ"
        norm_suffix = "maj7"

    spec = QUALITY_SPECS[q_fam]
    chord_tones = spec["chord_tones"]
    guide_tones = spec["guide_tones"]
    tensions = spec["tensions"]
    scale = spec["scale"]

    if is_min_maj:
        chord_tones = (0, 3, 7, 11)
        guide_tones = (3, 11)
        tensions = (2, 5, 9)
        scale = (0, 2, 3, 5, 7, 9, 11)
    elif q_fam == "MAJ" and norm_suffix in ("6", "6/9"):
        chord_tones = (0, 4, 7, 9)
        guide_tones = (4, 9)
        tensions = (2, 6, 11)

    canonical_sym = f"{root_name}{norm_suffix}"
    return ChordSpec(
        symbol=canonical_sym,
        root_pc=root_pc,
        root_name=root_name,
        quality_family=q_fam,
        chord_tones_rel=chord_tones,
        guide_tones_rel=guide_tones,
        valid_tensions_rel=tensions,
        scale_rel=scale,
    )


def parse_bar_chord_pair(bar_symbol: Optional[str], fallback_symbol: str = "Cmaj7") -> Tuple[ChordSpec, ChordSpec]:
    """
    Parse a measure chord entry that may contain either 1 chord (`"Fmaj7"`)
    or 2 half-bar chords (`"Em7b5 | A7b9"` or `"Gm7 | C7"`).
    """
    if not bar_symbol:
        c = parse_chord_symbol(fallback_symbol)
        return c, c
    raw = str(bar_symbol).strip()
    if "|" in raw:
        parts = [p.strip() for p in raw.split("|") if p.strip()]
        c1 = parse_chord_symbol(parts[0], fallback_symbol)
        c2 = parse_chord_symbol(parts[1] if len(parts) > 1 else parts[0], c1.symbol)
        return c1, c2
    c = parse_chord_symbol(raw, fallback_symbol)
    return c, c


def classify_lookahead(cur_chord: ChordSpec, next_chord: ChordSpec) -> Tuple[int, bool, bool, str]:
    """Compute root motion, cadence flags, and categorical lookahead tag."""
    root_motion = (next_chord.root_pc - cur_chord.root_pc) % 12
    is_ii_V = (cur_chord.quality_family in ("MIN", "HDIM")) and (next_chord.quality_family == "DOM") and (root_motion == 5)
    is_V_I = (cur_chord.quality_family == "DOM") and (next_chord.quality_family in ("MAJ", "MIN")) and (root_motion in (5, 11))

    if root_motion == 0 and cur_chord.quality_family == next_chord.quality_family:
        tag = "STAY"
    elif root_motion == 5:
        tag = "UP_4TH"
    elif root_motion == 11:
        tag = "HALF_STEP_DOWN"
    elif root_motion in (2, 10):
        tag = "WHOLE_STEP"
    elif root_motion in (3, 4, 8, 9):
        tag = "TERTIAN_SHIFT"
    else:
        tag = "OTHER"
    return root_motion, is_ii_V, is_V_I, tag


def build_harmonic_contexts(chord_symbols: Sequence[str]) -> List[HarmonicContext]:
    """Convert a list of measure chord strings (1 or 2 chords per bar) into HarmonicContext objects."""
    pairs = [parse_bar_chord_pair(c) for c in chord_symbols]
    if not pairs:
        c = parse_chord_symbol("Cmaj7")
        pairs = [(c, c)]

    contexts: List[HarmonicContext] = []
    n = len(pairs)
    for i, (c1, c2) in enumerate(pairs):
        nxt_c1, _ = pairs[(i + 1) % n]
        rm_half, ii_v_half, v_i_half, tag_half = classify_lookahead(c1, c2)
        rm_bar, ii_v_bar, v_i_bar, tag_bar = classify_lookahead(c2, nxt_c1)

        contexts.append(
            HarmonicContext(
                bar_index=i,
                active_chord=c1,
                second_half_chord=c2,
                next_chord=nxt_c1,
                root_motion_semitones=rm_bar,
                half_bar_root_motion=rm_half,
                is_cadence_ii_V=(ii_v_half or ii_v_bar),
                is_cadence_V_I=(v_i_half or v_i_bar),
                lookahead_tag=tag_bar,
                half_bar_lookahead_tag=tag_half,
            )
        )
    return contexts


def adapt_rel_pc_to_chord(rel_pc: int, dst_chord: ChordSpec, preserve_chromatic_passing: bool = False) -> int:
    """
    Gently adapt a chord-relative pitch class (0..11) ONLY when a major/minor 3rd clash occurs on a
    sustained chord tone, preserving bebop chromaticism and enclosures by default.
    """
    r = int(rel_pc) % 12
    if preserve_chromatic_passing:
        return r

    q = dst_chord.quality_family
    if q == "MAJ":
        if r == 3:
            return 4  # b3 -> 3
    elif q == "MIN":
        if r == 4:
            return 3  # 3 -> b3
    elif q == "HDIM":
        if r == 4:
            return 3
        if r == 7:
            return 6
    elif q == "DIM":
        if r == 4:
            return 3
        if r == 7:
            return 6
    return r


STANDARD_TEST_CHARTS: Dict[str, Dict[str, object]] = {
    "Confirmation": {
        "title": "Confirmation",
        "composer": "Charlie Parker",
        "key": "F",
        "bpm": 212,
        "style": "Fast Bebop (Swung 8ths)",
        "chords": [
            "Fmaj7", "Em7b5 | A7b9", "Dm7 | G7", "Cm7 | F7",
            "Bb7", "Am7b5 | D7b9", "G7", "Gm7 | C7",
            "Fmaj7", "Em7b5 | A7b9", "Dm7 | G7", "Cm7 | F7",
            "Bb7", "Am7b5 | D7b9", "Gm7 | C7", "Fmaj7",
            "Cm7", "F7", "Bbmaj7", "Bbmaj7",
            "Am7b5", "D7b9", "Gmaj7", "Gm7 | C7",
            "Fmaj7", "Em7b5 | A7b9", "Dm7 | G7", "Cm7 | F7",
            "Bb7", "Am7b5 | D7b9", "Gm7 | C7", "Fmaj7 | C7",
        ],
    },
    "Blues for Alice": {
        "title": "Blues for Alice",
        "composer": "Charlie Parker",
        "key": "F",
        "bpm": 184,
        "style": "Bird Blues (Swung 8ths — 6 Choruses)",
        "chords": [
            "Fmaj7", "Em7b5 | A7b9", "Dm7 | G7", "Cm7 | F7",
            "Bb7", "Bbm7 | Eb7", "Am7 | D7b9", "Abm7 | Db7",
            "Gm7", "C7", "Fmaj7 | Dm7", "Gm7 | C7",
        ] * 6,
    },
    "Ornithology": {
        "title": "Ornithology",
        "composer": "Charlie Parker",
        "key": "G",
        "bpm": 218,
        "style": "Bebop Standard (Swung 8ths)",
        "chords": [
            "Gmaj7", "Gmaj7", "Gm7", "C7",
            "Fmaj7", "Fmaj7", "Fm7", "Bb7",
            "Ebmaj7", "Am7b5 | D7b9", "Gm7", "Am7b5 | D7b9",
            "Bm7 | E7", "Am7 | D7", "Gmaj7", "Am7 | D7",
            "Gmaj7", "Gmaj7", "Gm7", "C7",
            "Fmaj7", "Fmaj7", "Fm7", "Bb7",
            "Ebmaj7", "Am7b5 | D7b9", "Gmaj7 | Em7", "Am7 | D7",
            "Gmaj7", "Am7b5 | D7b9", "Gmaj7", "Am7 | D7",
        ],
    },
    "Cheese Cake": {
        "title": "Cheese Cake",
        "composer": "Dexter Gordon",
        "key": "Cm",
        "bpm": 168,
        "style": "Hard Bop Swing",
        "chords": [
            "Cm7", "Cm7", "Dm7b5", "G7b9", "Cm7", "Cm7", "Gm7", "C7",
            "Fm7", "Fm7", "Dm7b5", "G7b9", "Cm7", "Ab7", "Dm7b5", "G7b9",
            "Cm7", "Cm7", "Dm7b5", "G7b9", "Cm7", "Cm7", "Gm7", "C7",
            "Fm7", "Bb7", "Ebmaj7", "Abmaj7", "Dm7b5", "G7b9", "Cm7", "G7b9",
        ],
    },
    "Blue Bossa": {
        "title": "Blue Bossa",
        "composer": "Kenny Dorham (Dexter Gordon Standard)",
        "key": "Cm",
        "bpm": 154,
        "style": "Hard Bop / Latin",
        "chords": [
            "Cm7", "Cm7", "Fm7", "Fm7", "Dm7b5", "G7b9", "Cm7", "Cm7",
            "Ebm7", "Ab7", "Dbmaj7", "Dbmaj7", "Dm7b5", "G7b9", "Cm7", "G7b9",
        ],
    },
    "St. Thomas": {
        "title": "St. Thomas",
        "composer": "Sonny Rollins",
        "key": "C",
        "bpm": 196,
        "style": "Calypso / Hard Bop",
        "chords": [
            "Cmaj7", "Cmaj7", "Em7b5", "A7b9", "Dm7", "G7", "Cmaj7", "G7",
            "Cmaj7", "Cmaj7", "Em7b5", "A7b9", "Dm7", "G7", "Cmaj7", "Cmaj7",
        ],
    },
    "Airegin": {
        "title": "Airegin",
        "composer": "Sonny Rollins",
        "key": "Fm",
        "bpm": 220,
        "style": "Hard Bop",
        "chords": [
            "Fm7", "Fm7", "C7b9", "C7b9", "Fm7", "Fm7", "F#m7b5", "B7b9",
            "Emaj7", "F#m7 | B7", "G#m7 | C#7b9", "F#m7 | B7", "Emaj7", "Emaj7", "Dm7b5", "G7b9",
            "Fm7", "Fm7", "Dm7b5", "G7b9", "Cmaj7", "Cmaj7", "Cm7", "F7",
            "Bbmaj7", "Bbmaj7", "Bbm7", "Eb7", "Abmaj7", "Dm7b5 | G7b9", "Cm7", "C7b9",
        ],
    },
    "Oleo": {
        "title": "Oleo",
        "composer": "Sonny Rollins",
        "key": "Bb",
        "bpm": 228,
        "style": "Rhythm Changes (Swung 8ths)",
        "chords": [
            "Bbmaj7 | G7", "Cm7 | F7", "Dm7 | G7", "Cm7 | F7",
            "Fm7 | Bb7", "Ebmaj7 | Ab7", "Dm7 | G7", "Cm7 | F7",
            "Bbmaj7 | G7", "Cm7 | F7", "Dm7 | G7", "Cm7 | F7",
            "Fm7 | Bb7", "Ebmaj7 | Ab7", "Cm7 | F7", "Bbmaj7",
            "D7", "D7", "G7", "G7", "C7", "C7", "F7", "F7",
            "Bbmaj7 | G7", "Cm7 | F7", "Dm7 | G7", "Cm7 | F7",
            "Fm7 | Bb7", "Ebmaj7 | Ab7", "Cm7 | F7", "Bbmaj7",
        ],
    },
}


def load_canonical_chart(title_query: str, corpus_root: Path = Path("jazz_corpus")) -> Dict[str, object]:
    """Look up a chart in STANDARD_TEST_CHARTS first, then in canonical_chord_dictionary.json."""
    for k, v in STANDARD_TEST_CHARTS.items():
        if k.lower() == title_query.lower():
            return v
    dict_path = corpus_root / "00_canonical_chords" / "canonical_chord_dictionary.json"
    if dict_path.exists():
        data = json.loads(dict_path.read_text(encoding="utf-8"))
        q = title_query.lower().strip()
        for entry in data.values() if isinstance(data, dict) else data:
            if isinstance(entry, dict) and str(entry.get("title", "")).lower().strip() == q:
                chords = entry.get("measures") or entry.get("chords") or []
                if chords:
                    return {
                        "title": entry.get("title", title_query),
                        "composer": entry.get("composer", "Standard"),
                        "key": entry.get("key", "C"),
                        "bpm": 175,
                        "style": "Jazz Standard (Swung 8ths)",
                        "chords": [str(c) for c in chords[:32]],
                    }
    return STANDARD_TEST_CHARTS["Confirmation"]
