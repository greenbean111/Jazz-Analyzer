"""
Pure-Python Swing-Humanized Standard MIDI File (`.mid`) Exporter (`swing_midi.py` — V2).
Upgrades in V2:
  - Comping piano track plays BOTH half-bar chords (`chord_spec` on Beat 1 and `second_half_chord` on Beat 3)
    so fast bebop half-bar `ii-V` changes are clearly audible.
  - Preserves exact 1/3-beat triplets evenly while applying the artist's Beat-Upbeat Swing Ratio (`BUR`)
    to swung eighth notes (`0.5`-beat subdivisions).
"""

from __future__ import annotations
from pathlib import Path
import struct
from typing import Dict, List, Tuple

from jazz_lab.core.representation import GeneratedSolo

TICKS_PER_BEAT = 480


def _encode_vlq(val: int) -> bytes:
    v = max(0, int(val))
    buf = [v & 0x7F]
    v >>= 7
    while v > 0:
        buf.append((v & 0x7F) | 0x80)
        v >>= 7
    buf.reverse()
    return bytes(buf)


def _build_track_chunk(abs_events: List[Tuple[int, bytes]]) -> bytes:
    abs_events_sorted = sorted(abs_events, key=lambda x: (x[0], x[1][0] if x[1] else 0))
    body = bytearray()
    last_tick = 0
    for tick, msg in abs_events_sorted:
        delta = max(0, tick - last_tick)
        body.extend(_encode_vlq(delta))
        body.extend(msg)
        last_tick = tick
    body.extend(_encode_vlq(0))
    body.extend(b"\xFF\x2F\x00")
    return b"MTrk" + struct.pack(">I", len(body)) + bytes(body)


def _apply_swing_beat_offset(onset_beats: float, bur: float, is_triplet: bool = False) -> float:
    """
    Warp eighth-note offbeats (`frac ~ 0.50`) to the artist's empirical Beat-Upbeat Swing Ratio `bur`,
    while leaving genuine triplets (`frac ~ 0.333` or `0.667`) at their exact triplet positions.
    """
    if is_triplet:
        return onset_beats
    whole_beat = int(onset_beats)
    frac = onset_beats - whole_beat
    if 0.44 <= frac <= 0.56:
        swung_frac = bur / (1.0 + bur)
        return whole_beat + swung_frac
    return onset_beats


def export_solo_to_swing_midi(
    solo: GeneratedSolo,
    artist_config: Dict[str, object],
    out_path: Path,
) -> Path:
    """Write a 2-track Format-1 `.mid` file with artist-authentic swing humanization and half-bar comping."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpm = max(60.0, min(320.0, float(solo.tempo_bpm)))
    us_per_beat = int(round(60_000_000.0 / bpm))

    swing_cfg = artist_config.get("swing_profile") or {}
    if bpm >= 198.0 and "fast_bebop_bur" in swing_cfg:
        bur = float(swing_cfg.get("fast_bebop_bur", 1.222))
    else:
        bur = float(swing_cfg.get("target_bur", 1.283))
    lag_ms = float(swing_cfg.get("beat_lag_ms", 18.15))
    upbeat_boost = int(swing_cfg.get("upbeat_velocity_boost", 8))
    staccato = float(swing_cfg.get("staccato_factor", 0.92))

    ms_per_beat = 60_000.0 / bpm
    lag_ticks = int(round((lag_ms / ms_per_beat) * TICKS_PER_BEAT))

    t0_events: List[Tuple[int, bytes]] = [
        (0, b"\xFF\x58\x04\x04\x02\x18\x08"),
        (0, b"\xFF\x51\x03" + us_per_beat.to_bytes(3, "big")),
    ]

    inst_name = str(artist_config.get("instrument", "Alto")).lower()
    gm_prog = 65 if "alto" in inst_name else 66
    t1_events: List[Tuple[int, bytes]] = [
        (0, bytes([0xC0, gm_prog])),
    ]

    t2_events: List[Tuple[int, bytes]] = [
        (0, bytes([0xC1, 0])),
    ]

    for bar_idx, bar in enumerate(solo.bars):
        bar_start_beats = float(bar_idx * 4.0)

        # Half-bar aware comping shell voicings (Beat 1 = chord_spec, Beat 3 = second_half_chord)
        ch1 = bar.chord_spec
        ch2 = bar.second_half_chord or bar.chord_spec
        for comp_b, comp_dur, ch_active in ((0.0, 1.75, ch1), (2.0, 1.75, ch2)):
            root_midi = 48 + ch_active.root_pc
            shell_pitches = [root_midi] + [52 + ((ch_active.root_pc + g) % 12) for g in ch_active.guide_tones_rel]
            on_tick = int(round((bar_start_beats + comp_b) * TICKS_PER_BEAT))
            off_tick = on_tick + int(round(comp_dur * TICKS_PER_BEAT))
            for sp in shell_pitches:
                t2_events.append((on_tick, bytes([0x91, sp, 44])))
                t2_events.append((off_tick, bytes([0x81, sp, 0])))

        for ev in bar.events:
            if ev.is_rest or ev.pitch_concert_midi is None:
                continue
            p_midi = max(36, min(96, int(ev.pitch_concert_midi)))
            is_trip = ev.is_triplet
            swung_onset = _apply_swing_beat_offset(ev.onset_beats, bur, is_triplet=is_trip)
            swung_end = _apply_swing_beat_offset(ev.onset_beats + ev.duration_beats, bur, is_triplet=is_trip)
            swung_dur = max(0.16, swung_end - swung_onset)

            on_tick = max(0, int(round((bar_start_beats + swung_onset) * TICKS_PER_BEAT)) + lag_ticks)
            # Legato connection for eighth/triplet runs, slight staccato breath on isolated notes
            art_factor = 0.96 if ev.duration_beats <= 0.55 else staccato
            dur_ticks = max(45, int(round(swung_dur * art_factor * TICKS_PER_BEAT)))
            off_tick = on_tick + dur_ticks

            is_offbeat = 0.42 <= (ev.onset_beats % 1.0) <= 0.58
            vel = min(118, 86 + (upbeat_boost if is_offbeat else 0))

            t1_events.append((on_tick, bytes([0x90, p_midi, vel])))
            t1_events.append((off_tick, bytes([0x80, p_midi, 0])))

    header = b"MThd" + struct.pack(">IHHH", 6, 1, 3, TICKS_PER_BEAT)
    midi_bytes = (
        header
        + _build_track_chunk(t0_events)
        + _build_track_chunk(t1_events)
        + _build_track_chunk(t2_events)
    )
    try:
        out_path.write_bytes(midi_bytes)
    except PermissionError:
        alt_path = out_path.with_name(out_path.stem + "_updated" + out_path.suffix)
        alt_path.write_bytes(midi_bytes)
        return alt_path
    return out_path
