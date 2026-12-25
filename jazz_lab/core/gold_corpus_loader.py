"""
Gold-Tier & Tier-Weighted Multi-Modal Corpus Loader (`gold_corpus_loader.py` — V2 Standard Jazz Notation & Half-Bar Harmony).
Upgrades:
  1. Half-Bar (2-Beat) Chord Resolution (`"Em7b5 | A7b9"`) in both Weimar DB and LORIA MusicXML.
  2. Clean Standard Jazz Notation Rhythm Grid (`1/12`-beat resolution):
     - Uses Weimar's metrical `(beat, tatum, division)` grid so swung 8th notes are notated as clean
       `0.5`-beat eighth notes (without fake staccato 16th-rests!), `division==3` triplets are preserved
       as exact `0.333`-beat triplets, and genuine breath rests (`>= 0.5` beats) are preserved 100%.
"""

from __future__ import annotations
import json
from pathlib import Path
import sqlite3
from typing import Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

from jazz_lab.core.harmony import (
    NOTE_NAMES_FLAT,
    build_harmonic_contexts,
)
from jazz_lab.core.representation import (
    MeasureStream,
    NoteEvent,
    SoloDocument,
    snap_to_jazz_grid,
)

ARTIST_WEIMAR_NAME = {
    "01_charlie_parker": "Charlie Parker",
    "02_dexter_gordon": "Dexter Gordon",
    "03_sonny_rollins": "Sonny Rollins",
}

STEP_TO_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def _compute_intervals_and_rel_pcs(measures: List[MeasureStream]) -> None:
    """Populate half-bar chord-relative `rel_pc` and `interval_from_prev` across measures."""
    prev_pitch: Optional[int] = None
    for m in measures:
        if m.is_uncertain_skip:
            prev_pitch = None
            continue
        for ev in m.events:
            if ev.is_rest or ev.pitch_concert_midi is None:
                ev.rel_pc = None
                ev.interval_from_prev = 0
            else:
                p = int(ev.pitch_concert_midi)
                active_ch = m.chord_at_beat(ev.onset_beats)
                ev.rel_pc = active_ch.pitch_to_rel_pc(p)
                if prev_pitch is not None:
                    diff = p - prev_pitch
                    ev.interval_from_prev = max(-14, min(14, diff))
                else:
                    ev.interval_from_prev = 0
                prev_pitch = p


def _notate_weimar_bar_in_standard_jazz(
    raw_notes: List[Tuple[float, float, int, Optional[float], Optional[float]]],
    bar_len: float = 4.0,
) -> List[NoteEvent]:
    """
    Convert Weimar metrical `(onset_beats, acoustic_dur_beats, pitch_midi, on_sec, dur_sec)`
    into clean Standard Jazz Notation:
      - In jazz notation, swung eighth notes (`ioi == 0.5`) and triplets (`ioi == 0.333`) are
        written legatissimo to the next note's onset (`notated_dur = ioi`) unless there is a
        genuine breath rest (`gap >= 0.50` beats).
    """
    if not raw_notes:
        return [NoteEvent(onset_beats=0.0, duration_beats=bar_len, is_rest=True)]

    # Deduplicate simultaneous onsets and sort
    dedup: List[Tuple[float, float, int, Optional[float], Optional[float]]] = []
    for item in sorted(raw_notes, key=lambda x: x[0]):
        on_snapped = snap_to_jazz_grid(max(0.0, min(bar_len - 0.25, item[0])))
        if dedup and abs(dedup[-1][0] - on_snapped) < 0.08:
            continue
        dedup.append((on_snapped, item[1], item[2], item[3], item[4]))

    events: List[NoteEvent] = []
    cursor = 0.0

    for idx, (onset, ac_dur, pitch, on_sec, dur_sec) in enumerate(dedup):
        # Insert leading or mid-bar rest if gap >= 0.50 beats (an actual eighth rest or longer)
        gap = snap_to_jazz_grid(onset - cursor)
        if gap >= 0.48:
            events.append(NoteEvent(onset_beats=cursor, duration_beats=gap, is_rest=True))
            cursor = onset
        elif gap > 0.01 and events and not events[-1].is_rest:
            # Extend previous note cleanly across tiny staccato articulation gap
            events[-1].duration_beats = snap_to_jazz_grid(onset - events[-1].onset_beats)
            events[-1].__post_init__()
            cursor = onset
        else:
            onset = cursor

        next_onset = dedup[idx + 1][0] if (idx + 1 < len(dedup)) else bar_len
        ioi = max(0.25, snap_to_jazz_grid(next_onset - onset))

        # Standard Jazz Notation rule: if ioi <= 1.0 beat (8th, triplet, 16th, or quarter),
        # write the note for the full metrical subdivision `ioi` unless acoustic duration is tiny and ioi >= 1.5
        if ioi <= 1.0:
            notated_dur = ioi
        else:
            # Sustained note or note followed by breath rest
            snapped_ac = max(0.5, snap_to_jazz_grid(round(ac_dur * 2.0) / 2.0))
            if ioi - snapped_ac >= 0.5:
                notated_dur = snapped_ac
            else:
                notated_dur = ioi

        notated_dur = max(0.25, min(bar_len - onset, notated_dur))
        events.append(
            NoteEvent(
                onset_beats=onset,
                duration_beats=notated_dur,
                is_rest=False,
                pitch_concert_midi=int(pitch),
                onset_sec=on_sec,
                duration_sec=dur_sec,
            )
        )
        cursor = snap_to_jazz_grid(onset + notated_dur)

    if bar_len - cursor >= 0.48:
        tail_rest = snap_to_jazz_grid(bar_len - cursor)
        events.append(NoteEvent(onset_beats=cursor, duration_beats=tail_rest, is_rest=True))
    elif bar_len - cursor > 0.01 and events:
        events[-1].duration_beats = snap_to_jazz_grid(bar_len - events[-1].onset_beats)
        events[-1].__post_init__()

    return events


def load_weimar_solos(artist_id: str, corpus_root: Path = Path("jazz_corpus"), tier_weight: float = 1.0) -> List[SoloDocument]:
    """Load 100% Gold human-verified Weimar Jazz Database solos with half-bar chords & standard jazz rhythm."""
    db_path = corpus_root / "_downloads_cache" / "wjazzd.db"
    performer = ARTIST_WEIMAR_NAME.get(artist_id)
    if not db_path.exists() or not performer:
        return []

    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute(
        "SELECT melid, title, avgtempo FROM solo_info WHERE performer = ? ORDER BY melid",
        (performer,),
    )
    solo_rows = cur.fetchall()
    solos: List[SoloDocument] = []

    for melid, title, avgtempo in solo_rows:
        bpm = float(avgtempo) if avgtempo and float(avgtempo) > 30 else 160.0
        sec_per_beat = 60.0 / bpm

        # Fetch beat-level chords & beat onset times (tracking Beat 1-2 and Beat 3-4 chords per measure!)
        cur.execute(
            "SELECT bar, beat, chord, onset FROM beats WHERE melid = ? AND bar >= 1 ORDER BY bar, beat",
            (melid,),
        )
        bar_half_chords: Dict[int, List[str]] = {}
        beat_onset_map: Dict[Tuple[int, int], float] = {}
        active_chord = "Cmaj7"
        max_bar = 1
        for bar_num, beat_num, ch_str, b_onset in cur.fetchall():
            b_idx = int(bar_num)
            b_num = int(beat_num)
            max_bar = max(max_bar, b_idx)
            if b_onset is not None:
                beat_onset_map[(b_idx, b_num)] = float(b_onset)
            if ch_str and str(ch_str).strip() and str(ch_str).strip().upper() != "NC":
                active_chord = str(ch_str).strip()
            pair = bar_half_chords.setdefault(b_idx, [active_chord, active_chord])
            if b_num in (1, 2):
                if b_num == 1 or pair[0] == "Cmaj7":
                    pair[0] = active_chord
                    pair[1] = active_chord
                elif ch_str and str(ch_str).strip():
                    pair[0] = active_chord
            elif b_num in (3, 4):
                if b_num == 3 or pair[1] == pair[0]:
                    pair[1] = active_chord

        cur.execute(
            "SELECT bar, beat, tatum, division, pitch, onset, duration, beatdur, loud_med FROM melody WHERE melid = ? AND bar >= 1 ORDER BY onset",
            (melid,),
        )
        mel_rows = cur.fetchall()
        if not mel_rows:
            continue

        notes_by_bar: Dict[int, List[Tuple[float, float, int, Optional[float], Optional[float]]]] = {}
        bur_ratios: List[float] = []
        lag_ms_list: List[float] = []
        loud_down: List[float] = []
        loud_up: List[float] = []
        prev_downbeat_onset: Optional[Tuple[int, int, float, float]] = None

        for bar_num, beat_num, tatum, div, pitch, onset, dur, beatdur, loud_med in mel_rows:
            b_idx = int(bar_num)
            b_num = int(beat_num)
            max_bar = max(max_bar, b_idx)
            beat_f = float(b_num - 1) + (float(tatum - 1) / max(1.0, float(div)))
            b_dur_sec = float(beatdur) if (beatdur and float(beatdur) > 0.05) else sec_per_beat
            beat_dur = float(dur) / b_dur_sec if dur else 0.5
            notes_by_bar.setdefault(b_idx, []).append(
                (beat_f, beat_dur, int(round(float(pitch))), float(onset), float(dur))
            )
            if int(tatum) == 1 and (b_idx, b_num) in beat_onset_map and onset is not None:
                lag_ms = (float(onset) - beat_onset_map[(b_idx, b_num)]) * 1000.0
                if -60.0 <= lag_ms <= 120.0:
                    lag_ms_list.append(lag_ms)
            if int(div) == 2 and int(tatum) == 1:
                if loud_med is not None:
                    loud_down.append(float(loud_med))
                prev_downbeat_onset = (b_idx, b_num, float(onset), b_dur_sec)
            elif int(div) == 2 and int(tatum) == 2:
                if loud_med is not None:
                    loud_up.append(float(loud_med))
                if prev_downbeat_onset is not None:
                    pb, pbeat, pon, pbdur = prev_downbeat_onset
                    if pb == b_idx and pbeat == b_num:
                        down_ioi = float(onset) - pon
                        up_ioi = pbdur - down_ioi
                        if 0.03 < down_ioi < pbdur and up_ioi > 0.03:
                            ratio = down_ioi / up_ioi
                            if 0.8 <= ratio <= 2.8:
                                bur_ratios.append(ratio)

        empirical_bur = float(sum(bur_ratios) / len(bur_ratios)) if bur_ratios else 1.22
        empirical_lag_ms = float(sum(lag_ms_list) / len(lag_ms_list)) if lag_ms_list else 18.0
        empirical_up_boost = (
            float(sum(loud_up) / len(loud_up) - sum(loud_down) / len(loud_down))
            if (loud_up and loud_down)
            else 0.0
        )

        min_bar = min(notes_by_bar.keys())
        chord_list: List[str] = []
        last_pair = ["Cmaj7", "Cmaj7"]
        for b_idx in range(min_bar, max_bar + 1):
            last_pair = bar_half_chords.get(b_idx, [last_pair[1], last_pair[1]])
            if last_pair[0] != last_pair[1]:
                chord_list.append(f"{last_pair[0]} | {last_pair[1]}")
            else:
                chord_list.append(last_pair[0])

        h_contexts = build_harmonic_contexts(chord_list)
        measures: List[MeasureStream] = []
        for idx, b_idx in enumerate(range(min_bar, max_bar + 1)):
            h_ctx = h_contexts[idx]
            raw_bar_notes = notes_by_bar.get(b_idx, [])
            evs = _notate_weimar_bar_in_standard_jazz(raw_bar_notes, bar_len=4.0)
            measures.append(
                MeasureStream(
                    bar_number=idx + 1,
                    chord_symbol=h_ctx.display_symbol,
                    chord_spec=h_ctx.active_chord,
                    second_half_chord=h_ctx.second_half_chord,
                    harmonic_context=h_ctx,
                    events=evs,
                    certainty=1.0,
                    is_uncertain_skip=False,
                    source_tier=1,
                    tier_weight=tier_weight,
                    source_citation=f"{title} [Weimar #{melid}, m.{idx + 1}]",
                )
            )

        _compute_intervals_and_rel_pcs(measures)
        solos.append(
            SoloDocument(
                solo_id=f"weimar_{melid}_{title.lower().replace(' ', '_')}",
                artist_id=artist_id,
                title=str(title),
                source_type="weimar_db",
                source_tier=1,
                tier_weight=tier_weight,
                tempo_bpm=bpm,
                swing_bur=round(empirical_bur, 3),
                downbeat_lag_ms=round(empirical_lag_ms, 2),
                upbeat_loudness_boost_db=round(empirical_up_boost, 3),
                measures=measures,
            )
        )

    conn.close()
    return solos


def _parse_musicxml_harmony_tag(harmony_el: ET.Element, fallback_chord: str = "Cmaj7") -> str:
    """Extract an exact chord symbol from a MusicXML <harmony> element."""
    root_step = harmony_el.findtext("root/root-step")
    if not root_step:
        return fallback_chord
    root_alter = int(float(harmony_el.findtext("root/root-alter") or "0"))
    pc = (STEP_TO_PC.get(root_step.strip().upper(), 0) + root_alter) % 12
    root_name = NOTE_NAMES_FLAT[pc]

    kind_el = harmony_el.find("kind")
    kind_val = (kind_el.text or "").strip().lower() if kind_el is not None else ""
    kind_text_attr = (kind_el.attrib.get("text") or "").strip() if kind_el is not None else ""
    use_syms = (kind_el.attrib.get("use-symbols") or "").strip().lower() if kind_el is not None else ""

    if kind_text_attr:
        suffix = kind_text_attr
    elif kind_val in ("minor", "minor-seventh", "minor-sixth", "minor-ninth"):
        suffix = "m7"
    elif kind_val in ("dominant", "dominant-ninth", "dominant-11th", "dominant-13th", "dominant-seventh"):
        suffix = "7"
    elif kind_val in ("half-diminished",):
        suffix = "m7b5"
    elif kind_val in ("diminished", "diminished-seventh"):
        suffix = "dim7"
    elif kind_val in ("suspended-fourth", "suspended-second"):
        suffix = "7sus4"
    elif kind_val in ("major", "major-seventh", "major-sixth", "major-ninth"):
        suffix = "maj7" if use_syms != "yes" else "maj7"
    else:
        suffix = "maj7"

    for deg in harmony_el.findall("degree"):
        d_val = deg.findtext("degree-value") or ""
        d_alt = int(float(deg.findtext("degree-alter") or "0"))
        if d_val == "5" and d_alt == -1 and "b5" not in suffix:
            if suffix.startswith("m"):
                suffix = "m7b5"
        elif d_val == "9" and d_alt == -1 and "b9" not in suffix and "7" in suffix:
            suffix = "7b9"

    return f"{root_name}{suffix}"


def load_loria_musicxml_solos(artist_id: str, corpus_root: Path = Path("jazz_corpus"), tier_weight: float = 1.0) -> List[SoloDocument]:
    """Load Tier-1B native LORIA Omnibook MusicXML files with half-bar chords & exact triplets."""
    xml_dir = corpus_root / artist_id / "normalized_musicxml"
    if not xml_dir.exists():
        return []

    xml_files = sorted(xml_dir.glob("loria_omnibook__*.xml"))
    solos: List[SoloDocument] = []

    for xml_path in xml_files:
        try:
            root = ET.parse(xml_path).getroot()
        except Exception:
            continue

        raw_title = xml_path.stem.replace("loria_omnibook__", "").replace("_", " ")
        chrom_shift = 0
        tr_el = root.find(".//transpose/chromatic")
        if tr_el is not None and tr_el.text:
            try:
                chrom_shift = int(float(tr_el.text))
            except ValueError:
                chrom_shift = 0

        divisions = 12
        active_chord = "Cmaj7"
        raw_measures_data: List[Tuple[str, List[NoteEvent]]] = []

        for m_el in root.findall(".//measure"):
            div_el = m_el.find("attributes/divisions")
            if div_el is not None and div_el.text:
                try:
                    divisions = max(1, int(float(div_el.text)))
                except ValueError:
                    pass

            m_harmonies: List[str] = []
            for h_el in m_el.findall("harmony"):
                active_chord = _parse_musicxml_harmony_tag(h_el, active_chord)
                m_harmonies.append(active_chord)

            if len(m_harmonies) >= 2 and m_harmonies[0] != m_harmonies[1]:
                bar_chord_str = f"{m_harmonies[0]} | {m_harmonies[1]}"
            elif m_harmonies:
                bar_chord_str = m_harmonies[0]
            else:
                bar_chord_str = active_chord

            cursor_beats = 0.0
            bar_events: List[NoteEvent] = []
            for n_el in m_el.findall("note"):
                if n_el.find("grace") is not None or n_el.find("chord") is not None:
                    continue
                dur_divs = float(n_el.findtext("duration") or "0")
                dur_beats = snap_to_jazz_grid(dur_divs / float(divisions))
                if dur_beats <= 0.05:
                    continue

                is_rest = n_el.find("rest") is not None
                if is_rest:
                    if bar_events and bar_events[-1].is_rest:
                        bar_events[-1].duration_beats = snap_to_jazz_grid(min(4.0, bar_events[-1].duration_beats + dur_beats))
                        bar_events[-1].__post_init__()
                    else:
                        bar_events.append(
                            NoteEvent(
                                onset_beats=min(3.75, cursor_beats),
                                duration_beats=min(4.0 - min(3.75, cursor_beats), dur_beats),
                                is_rest=True,
                            )
                        )
                else:
                    step = (n_el.findtext("pitch/step") or "C").strip().upper()
                    octave = int(float(n_el.findtext("pitch/octave") or "4"))
                    alter = int(float(n_el.findtext("pitch/alter") or "0"))
                    midi_val = (octave + 1) * 12 + STEP_TO_PC.get(step, 0) + alter + chrom_shift
                    bar_events.append(
                        NoteEvent(
                            onset_beats=min(3.75, cursor_beats),
                            duration_beats=min(4.0 - min(3.75, cursor_beats), dur_beats),
                            is_rest=False,
                            pitch_concert_midi=midi_val,
                        )
                    )
                cursor_beats = snap_to_jazz_grid(cursor_beats + dur_beats)

            if not bar_events:
                bar_events.append(NoteEvent(onset_beats=0.0, duration_beats=4.0, is_rest=True))
            raw_measures_data.append((bar_chord_str, bar_events))

        if not raw_measures_data:
            continue

        chords_seq = [c for c, _ in raw_measures_data]
        h_ctxs = build_harmonic_contexts(chords_seq)
        measures: List[MeasureStream] = []
        for idx, (_, evs) in enumerate(raw_measures_data):
            h_ctx = h_ctxs[idx]
            measures.append(
                MeasureStream(
                    bar_number=idx + 1,
                    chord_symbol=h_ctx.display_symbol,
                    chord_spec=h_ctx.active_chord,
                    second_half_chord=h_ctx.second_half_chord,
                    harmonic_context=h_ctx,
                    events=evs,
                    certainty=1.0,
                    is_uncertain_skip=False,
                    source_tier=1,
                    tier_weight=tier_weight,
                    source_citation=f"{raw_title} [Omnibook XML, m.{idx + 1}]",
                )
            )

        _compute_intervals_and_rel_pcs(measures)
        solos.append(
            SoloDocument(
                solo_id=xml_path.stem,
                artist_id=artist_id,
                title=raw_title,
                source_type="loria_xml",
                source_tier=1,
                tier_weight=tier_weight,
                tempo_bpm=195.0,
                swing_bur=1.48,
                measures=measures,
            )
        )

    return solos


def load_tier2_verified_pdfs(
    artist_id: str,
    corpus_root: Path = Path("jazz_corpus"),
    tier_weight: float = 0.30,
    min_certainty: float = 0.90,
) -> List[SoloDocument]:
    """Load Tier-2 Verified PDF/Omnibook/GO-Book JSON streams."""
    parquet_dir = corpus_root / artist_id / "aligned_phrases_parquet"
    if not parquet_dir.exists():
        return []

    solos: List[SoloDocument] = []
    for json_path in sorted(parquet_dir.glob("*_verified.json")):
        fname = json_path.name
        if fname.startswith("weimar_") or fname.startswith("loria_"):
            continue
        try:
            rec = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        raw_measures = rec.get("measures") or []
        if not raw_measures:
            continue

        title = str(rec.get("tune_title") or json_path.stem)
        solo_id = str(rec.get("solo_id") or json_path.stem)
        if fname.startswith("go_book_dexter_"):
            src_type = "go_book_pdf"
            default_bur = 1.72
        elif fname.startswith("omnibook_rollins_"):
            src_type = "omnibook_pdf"
            default_bur = 1.58
        else:
            src_type = "web_pdf"
            default_bur = 1.55

        chord_seq: List[str] = []
        last_chord = "Cmaj7"
        for m_dict in raw_measures:
            ch_list = [str(c).strip() for c in (m_dict.get("chords") or []) if str(c).strip()]
            if len(ch_list) >= 2 and ch_list[0] != ch_list[1]:
                last_chord = f"{ch_list[0]} | {ch_list[1]}"
            elif ch_list:
                last_chord = ch_list[0]
            chord_seq.append(last_chord)

        h_ctxs = build_harmonic_contexts(chord_seq)
        measures: List[MeasureStream] = []

        for idx, m_dict in enumerate(raw_measures):
            status = str(m_dict.get("status") or "")
            cert = float(m_dict.get("certainty") or 0.0)
            is_skip = (not status.startswith("VERIFIED")) or (cert < min_certainty)
            h_ctx = h_ctxs[idx]
            evs: List[NoteEvent] = []

            if not is_skip:
                for e_dict in m_dict.get("events") or []:
                    is_r = bool(e_dict.get("is_rest", False))
                    p_midi = e_dict.get("pitch_concert_midi")
                    onset_b = float(e_dict.get("beat_onset") or 0.0)
                    dur_b = float(e_dict.get("dur_beats") or 0.5)
                    if is_r or p_midi is None:
                        evs.append(NoteEvent(onset_beats=onset_b, duration_beats=dur_b, is_rest=True))
                    else:
                        evs.append(
                            NoteEvent(
                                onset_beats=onset_b,
                                duration_beats=dur_b,
                                is_rest=False,
                                pitch_concert_midi=int(p_midi),
                            )
                        )
            if not evs:
                evs.append(NoteEvent(onset_beats=0.0, duration_beats=4.0, is_rest=True))

            measures.append(
                MeasureStream(
                    bar_number=idx + 1,
                    chord_symbol=h_ctx.display_symbol,
                    chord_spec=h_ctx.active_chord,
                    second_half_chord=h_ctx.second_half_chord,
                    harmonic_context=h_ctx,
                    events=evs,
                    certainty=cert,
                    is_uncertain_skip=is_skip,
                    source_tier=2,
                    tier_weight=tier_weight,
                    source_citation=f"{title} [{src_type}, m.{idx + 1}]",
                )
            )

        _compute_intervals_and_rel_pcs(measures)
        solos.append(
            SoloDocument(
                solo_id=solo_id,
                artist_id=artist_id,
                title=title,
                source_type=src_type,
                source_tier=2,
                tier_weight=tier_weight,
                tempo_bpm=175.0,
                swing_bur=default_bur,
                measures=measures,
            )
        )

    return solos


def load_artist_corpus(
    artist_id: str,
    corpus_root: Path = Path("jazz_corpus"),
    include_tier2: bool = True,
    tier2_weight: float = 0.30,
) -> List[SoloDocument]:
    """Load the complete single-artist corpus (strictly isolated to `artist_id`)."""
    solos: List[SoloDocument] = []
    solos.extend(load_weimar_solos(artist_id, corpus_root=corpus_root, tier_weight=1.0))
    solos.extend(load_loria_musicxml_solos(artist_id, corpus_root=corpus_root, tier_weight=1.0))
    if include_tier2:
        solos.extend(load_tier2_verified_pdfs(artist_id, corpus_root=corpus_root, tier_weight=tier2_weight))
    return solos
