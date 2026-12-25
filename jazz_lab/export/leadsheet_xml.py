"""
Pure-Python MusicXML Standard Jazz Lead-Sheet Exporter (`leadsheet_xml.py` — V2).
Uses `divisions = 12` per quarter note so that:
  - Swung eighth notes are written as standard straight eighth notes (`duration=6`, `type=eighth`)
    with `"Swing 8ths"` implied by the style marking (matching Omnibook / Real Book engraving!).
  - Genuine eighth-note triplets (`0.333` beat) are written with `duration=4` and `<time-modification>` `3:2`.
  - Measures with 2 chords (`Em7b5 | A7b9`) carry two `<harmony>` tags positioned at Beat 1 and Beat 3.
"""

from __future__ import annotations
from pathlib import Path
from typing import Tuple
import xml.etree.ElementTree as ET

from jazz_lab.core.harmony import ChordSpec
from jazz_lab.core.representation import GeneratedSolo

PC_TO_STEP_ALTER: Tuple[Tuple[str, int], ...] = (
    ("C", 0),
    ("D", -1),
    ("D", 0),
    ("E", -1),
    ("E", 0),
    ("F", 0),
    ("G", -1),
    ("G", 0),
    ("A", -1),
    ("A", 0),
    ("B", -1),
    ("B", 0),
)

QUALITY_TO_XML_KIND = {
    "MAJ": ("major-seventh", "maj7"),
    "MIN": ("minor-seventh", "m7"),
    "DOM": ("dominant", "7"),
    "HDIM": ("half-diminished", "m7b5"),
    "DIM": ("diminished-seventh", "dim7"),
    "SUS": ("suspended-fourth", "7sus4"),
}


def _dur_beats_to_xml_divisions12(dur_beats: float) -> Tuple[int, str, bool, bool]:
    """
    Map duration in beats (at `divisions=12` per quarter note) to:
      `(divs_int, xml_type, is_dotted, is_triplet)`
    """
    divs = max(3, min(48, int(round(dur_beats * 12.0))))
    mapping = {
        3: ("16th", False, False),
        4: ("eighth", False, True),      # 1/3 beat triplet eighth
        6: ("eighth", False, False),     # 1/2 beat standard jazz swung eighth
        8: ("quarter", False, True),     # 2/3 beat triplet quarter
        9: ("eighth", True, False),      # dotted eighth
        12: ("quarter", False, False),   # 1 beat quarter
        18: ("quarter", True, False),    # 1.5 beat dotted quarter
        24: ("half", False, False),      # 2 beat half
        36: ("half", True, False),       # 3 beat dotted half
        48: ("whole", False, False),     # 4 beat whole
    }
    nearest = min(mapping.keys(), key=lambda k: abs(k - divs))
    t_str, dotted, is_trip = mapping[nearest]
    return nearest, t_str, dotted, is_trip


def _append_harmony_element(m_el: ET.Element, chord: ChordSpec) -> None:
    harm_el = ET.SubElement(m_el, "harmony")
    root_el = ET.SubElement(harm_el, "root")
    step_str, alt_val = PC_TO_STEP_ALTER[chord.root_pc % 12]
    ET.SubElement(root_el, "root-step").text = step_str
    if alt_val != 0:
        ET.SubElement(root_el, "root-alter").text = str(alt_val)
    kind_val, kind_txt = QUALITY_TO_XML_KIND.get(chord.quality_family, ("major-seventh", "maj7"))
    kind_el = ET.SubElement(harm_el, "kind", text=kind_txt)
    kind_el.text = kind_val


def export_solo_to_musicxml(solo: GeneratedSolo, out_path: Path) -> Path:
    """Export a `GeneratedSolo` to a standard jazz notation `.musicxml` file (`divisions=12`)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    score = ET.Element("score-partwise", version="3.1")
    work = ET.SubElement(score, "work")
    ET.SubElement(work, "work-title").text = f"{solo.title} — {solo.artist_name} (Standard Jazz Notation, Swing 8ths)"

    ident = ET.SubElement(score, "identification")
    creator = ET.SubElement(ident, "creator", type="composer")
    creator.text = f"{solo.artist_name} Style Simulation ({solo.model_name})"

    part_list = ET.SubElement(score, "part-list")
    score_part = ET.SubElement(part_list, "score-part", id="P1")
    ET.SubElement(score_part, "part-name").text = solo.artist_name

    part = ET.SubElement(score, "part", id="P1")

    for idx, bar in enumerate(solo.bars):
        m_el = ET.SubElement(part, "measure", number=str(idx + 1))
        if idx == 0:
            attrs = ET.SubElement(m_el, "attributes")
            ET.SubElement(attrs, "divisions").text = "12"
            key_el = ET.SubElement(attrs, "key")
            ET.SubElement(key_el, "fifths").text = "0"
            time_el = ET.SubElement(attrs, "time")
            ET.SubElement(time_el, "beats").text = "4"
            ET.SubElement(time_el, "beat-type").text = "4"
            clef_el = ET.SubElement(attrs, "clef")
            ET.SubElement(clef_el, "sign").text = "G"
            ET.SubElement(clef_el, "line").text = "2"

            direction = ET.SubElement(m_el, "direction", placement="above")
            dir_type = ET.SubElement(direction, "direction-type")
            words = ET.SubElement(dir_type, "words", default_y="25", font_weight="bold")
            words.text = f"Fast Bebop / Swing (q = {int(solo.tempo_bpm)}, 8th notes swung)"

        _append_harmony_element(m_el, bar.chord_spec)
        inserted_second_chord = False
        has_second = bar.second_half_chord is not None and bar.second_half_chord.symbol != bar.chord_spec.symbol

        for ev_idx, ev in enumerate(bar.events):
            if has_second and not inserted_second_chord and ev.onset_beats >= 1.95 and bar.second_half_chord is not None:
                _append_harmony_element(m_el, bar.second_half_chord)
                inserted_second_chord = True

            n_el = ET.SubElement(m_el, "note")
            divs, xml_type, is_dotted, is_trip = _dur_beats_to_xml_divisions12(ev.duration_beats)
            if ev.is_rest or ev.pitch_concert_midi is None:
                ET.SubElement(n_el, "rest")
            else:
                p_midi = int(ev.pitch_concert_midi)
                octave = (p_midi // 12) - 1
                step_s, alt_v = PC_TO_STEP_ALTER[p_midi % 12]
                pitch_el = ET.SubElement(n_el, "pitch")
                ET.SubElement(pitch_el, "step").text = step_s
                if alt_v != 0:
                    ET.SubElement(pitch_el, "alter").text = str(alt_v)
                ET.SubElement(pitch_el, "octave").text = str(octave)

            ET.SubElement(n_el, "duration").text = str(divs)
            ET.SubElement(n_el, "type").text = xml_type
            if is_dotted:
                ET.SubElement(n_el, "dot")
            if is_trip:
                tm = ET.SubElement(n_el, "time-modification")
                ET.SubElement(tm, "actual-notes").text = "3"
                ET.SubElement(tm, "normal-notes").text = "2"

            if ev_idx == 0 and (bar.model_source_label or bar.historical_citation):
                lyric_el = ET.SubElement(n_el, "lyric", number="1")
                ET.SubElement(lyric_el, "syllabic").text = "single"
                cite_short = bar.historical_citation[:38] if bar.historical_citation else ""
                ET.SubElement(lyric_el, "text").text = f"{bar.model_source_label} [{cite_short}]"

    tree = ET.ElementTree(score)
    ET.indent(tree, space="  ")
    xml_bytes = ET.tostring(score, encoding="utf-8", xml_declaration=True)
    out_path.write_bytes(xml_bytes)
    return out_path
