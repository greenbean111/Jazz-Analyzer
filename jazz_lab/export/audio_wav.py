"""
Pure-Python Expressive Jazz Quartet Audio (`.wav`) Synthesizer (`audio_wav.py`).
Renders a 44.1 kHz, 16-bit Stereo `.wav` recording directly from a `GeneratedSolo` using:
  1. Phrase-Aware Legato Eb Alto Saxophone Physical-Spectral Synthesis:
     - Continuous airstream across slurred bebop lines (soft-tongued offbeat articulation without chopping air)
     - Physical alto saxophone conical-bore vocal-tract formant weighting (`640 Hz`, `1420 Hz`, `2650 Hz`) + warm reed `tanh` saturation
     - Expressive pitch scoop (`-18 cents` over `32 ms`) on phrase openings/held targets + `7 ms` fingered legato portamento + delayed `5.5 Hz` terminal vibrato
     - Warm studio early-reflection stereo room ambience (`23 ms` L / `39 ms` R)
  2. Swinging 184 BPM Bebop Rhythm Section:
     - 4/4 Walking Acoustic Upright Bass (`Root -> Guide/5th -> Half-Bar Root -> Chromatic Approach to Next Bar Root`)
     - Syncopated Charleston / Offbeat Jazz Piano Shell-Voicing Comping (`[3rd, 7th, 9th/13th]`)
     - Subtle Swung Ride Cymbal (`1, 2-&, 3, 4-&` at Parker's Weimar `BUR = 1.283`) + Hi-Hat Chick on Beats `2` & `4`.
"""

from __future__ import annotations
import math
from pathlib import Path
from typing import Dict, List, Tuple
import wave
import numpy as np

from jazz_lab.core.representation import GeneratedSolo
from jazz_lab.export.swing_midi import _apply_swing_beat_offset

SAMPLE_RATE = 44100


def _midi_to_hz(midi_pitch: float) -> float:
    return 440.0 * (2.0 ** ((float(midi_pitch) - 69.0) / 12.0))


def _alto_sax_formant_gain(freq_hz: float) -> float:
    """
    Acoustic formant transfer function of a warm Eb Alto Saxophone body & bell:
    Primary warm body resonance around 640 Hz, presence peak around 1420 Hz,
    soft air peak around 2650 Hz, and smooth high-frequency rolloff above 3100 Hz.
    """
    g1 = 1.00 * math.exp(-0.5 * ((freq_hz - 640.0) / 340.0) ** 2)
    g2 = 0.68 * math.exp(-0.5 * ((freq_hz - 1420.0) / 480.0) ** 2)
    g3 = 0.30 * math.exp(-0.5 * ((freq_hz - 2650.0) / 650.0) ** 2)
    low_body = 0.55 if freq_hz < 640.0 else 0.15
    rolloff = 1.0 / (1.0 + (freq_hz / 3100.0) ** 3.2)
    return (low_body + g1 + g2 + g3) * rolloff


def _render_sax_note_expressive(
    left: np.ndarray,
    right: np.ndarray,
    start_sec: float,
    dur_sec: float,
    midi_pitch: int,
    prev_midi: int | None,
    is_slurred_from_prev: bool,
    is_slurred_to_next: bool,
    is_offbeat: bool,
    amp: float,
) -> None:
    n_total = len(left)
    # Overlap slurred notes by 10ms for seamless fingered legato connection
    overlap_tail = 0.010 if is_slurred_to_next else 0.0
    i0 = max(0, int(round(start_sec * SAMPLE_RATE)))
    n_samp = max(1, int(round((dur_sec + overlap_tail) * SAMPLE_RATE)))
    i1 = min(n_total, i0 + n_samp)
    if i1 <= i0:
        return

    t = np.arange(i1 - i0, dtype=np.float32) / float(SAMPLE_RATE)
    f0 = _midi_to_hz(midi_pitch)

    # 1. Expressive pitch contour:
    #    - If slurred from previous note: 7ms fingered portamento from prev_f0
    #    - If phrase-initial or long target note (>= 0.22s): subtle -16 cent jazz scoop over 28ms
    if is_slurred_from_prev and prev_midi is not None and prev_midi != midi_pitch:
        prev_f0 = _midi_to_hz(prev_midi)
        # Clamp portamento span to +-3 semitones so large leaps don't glissando excessively
        clamped_prev = _midi_to_hz(midi_pitch + max(-3, min(3, prev_midi - midi_pitch)))
        glide = np.exp(-t / 0.0065)
        base_f = f0 + (clamped_prev - f0) * glide
    elif dur_sec >= 0.20 or not is_slurred_from_prev:
        scoop = -0.0095 * np.exp(-t / 0.024)  # ~ -16 cents scoop into pitch center
        base_f = f0 * (1.0 + scoop)
    else:
        base_f = np.full_like(t, f0)

    # 2. Warm terminal vibrato (5.4 Hz, +-6 cents) kicking in smoothly after 0.15s on sustained notes
    if dur_sec >= 0.24:
        vib_env = np.clip((t - 0.13) / 0.14, 0.0, 1.0)
        inst_freq = base_f * (1.0 + 0.0038 * vib_env * np.sin(2.0 * math.pi * 5.4 * t))
    else:
        inst_freq = base_f

    phase = (2.0 * math.pi * np.cumsum(inst_freq) / float(SAMPLE_RATE)).astype(np.float32)

    # 3. Formant-weighted conical reed harmonic synthesis (8 harmonics)
    sig = np.zeros_like(t)
    weight_sum = 0.0
    for h_num in range(1, 9):
        h_freq = f0 * h_num
        if h_freq > 10500.0:
            break
        base_h_amp = 1.0 / (float(h_num) ** 1.18)
        formant_w = _alto_sax_formant_gain(h_freq)
        w_h = base_h_amp * formant_w
        sig += w_h * np.sin(h_num * phase + 0.23 * h_num)
        weight_sum += w_h

    if weight_sum > 0.0:
        sig /= weight_sum

    # Gentle warm reed saturation (`tanh`) for woodwind body warmth
    sig = np.tanh(sig * 1.45) * 0.78

    # 4. Phrase-aware breath & articulation envelope:
    #    - Slurred entry: fast 6ms soft-tongue transition (starts at 0.35 so airstream never drops out!)
    #    - Tongued phrase launch: crisp 15ms reed attack with slight breath swell
    #    - Slurred exit: holds at 0.90 right into the 10ms crossfade tail
    total_len = dur_sec + overlap_tail
    if is_slurred_from_prev:
        att_dip = 0.38 if is_offbeat else 0.52
        att = att_dip + (1.0 - att_dip) * np.clip(t / 0.008, 0.0, 1.0)
    else:
        att = np.clip(t / 0.015, 0.0, 1.0)

    if is_slurred_to_next:
        rel = np.clip((total_len - t) / 0.012, 0.0, 1.0)
        sustain_contour = 0.92 + 0.08 * np.exp(-t * 3.5)
    else:
        rel = np.clip((total_len - t) / 0.042, 0.0, 1.0)
        sustain_contour = (0.82 + 0.18 * np.exp(-t * 3.2)) * np.exp(-np.maximum(0.0, t - dur_sec * 0.65) * 2.2)

    env = att * rel * sustain_contour
    wave_out = (sig * env * amp).astype(np.float32)

    left[i0:i1] += wave_out * 0.53
    right[i0:i1] += wave_out * 0.47


def _add_piano_shell_voicing(
    left: np.ndarray,
    right: np.ndarray,
    start_sec: float,
    dur_sec: float,
    pitches: List[int],
    amp: float,
) -> None:
    """Warm felt-hammer acoustic jazz piano shell voicing in the stereo right-center field."""
    n_total = len(left)
    i0 = max(0, int(round(start_sec * SAMPLE_RATE)))
    n_samp = max(1, int(round(dur_sec * SAMPLE_RATE)))
    i1 = min(n_total, i0 + n_samp)
    if i1 <= i0 or not pitches:
        return

    t = np.arange(i1 - i0, dtype=np.float32) / float(SAMPLE_RATE)
    att = np.clip(t / 0.010, 0.0, 1.0)
    rel = np.clip((dur_sec - t) / 0.075, 0.0, 1.0)
    env = att * rel * np.exp(-t * 3.4)

    chord_sig = np.zeros_like(t)
    for idx, p in enumerate(pitches):
        # Slight 4ms human roll across chord fingers
        t_shift = np.maximum(0.0, t - idx * 0.004)
        f = _midi_to_hz(p)
        w = 2.0 * math.pi * f * t_shift
        chord_sig += np.sin(w) + 0.22 * np.sin(2.0 * w) * np.exp(-t * 5.0) + 0.05 * np.sin(3.0 * w) * np.exp(-t * 8.0)

    chord_sig *= (amp / max(1, len(pitches))) * env
    left[i0:i1] += chord_sig * 0.36
    right[i0:i1] += chord_sig * 0.64


def _add_walking_bass_note(
    left: np.ndarray,
    right: np.ndarray,
    start_sec: float,
    dur_sec: float,
    midi_pitch: int,
    amp: float,
) -> None:
    """Warm plucked upright acoustic bass note in the stereo left-center pocket."""
    n_total = len(left)
    i0 = max(0, int(round(start_sec * SAMPLE_RATE)))
    n_samp = max(1, int(round(dur_sec * SAMPLE_RATE)))
    i1 = min(n_total, i0 + n_samp)
    if i1 <= i0:
        return

    t = np.arange(i1 - i0, dtype=np.float32) / float(SAMPLE_RATE)
    f = _midi_to_hz(midi_pitch)
    w = 2.0 * math.pi * f * t
    att = np.clip(t / 0.009, 0.0, 1.0)
    rel = np.clip((dur_sec - t) / 0.050, 0.0, 1.0)
    env = att * rel * (0.45 * np.exp(-t * 6.5) + 0.55 * np.exp(-t * 2.1))
    # Fundamental + woody 2nd harmonic + finger pluck transient on 3rd harmonic
    sig = (
        1.00 * np.sin(w)
        + 0.48 * np.sin(2.0 * w) * np.exp(-t * 3.5)
        + 0.14 * np.sin(3.0 * w) * np.exp(-t * 9.0)
    ) * (amp / 1.55) * env
    left[i0:i1] += sig * 0.60
    right[i0:i1] += sig * 0.40


def _add_ride_cymbal_hit(
    left: np.ndarray,
    right: np.ndarray,
    start_sec: float,
    dur_sec: float,
    amp: float,
    is_hihat_chick: bool = False,
    rng_seed: int = 1,
) -> None:
    """Subtle metallic ride cymbal ping / brushed shimmer + hi-hat chick on Beats 2 and 4."""
    n_total = len(left)
    i0 = max(0, int(round(start_sec * SAMPLE_RATE)))
    n_samp = max(1, int(round(dur_sec * SAMPLE_RATE)))
    i1 = min(n_total, i0 + n_samp)
    if i1 <= i0:
        return

    t = np.arange(i1 - i0, dtype=np.float32) / float(SAMPLE_RATE)
    # Inharmonic metallic modal frequencies of a jazz ride cymbal (or crisp hi-hat chick)
    freqs = (3120.0, 4480.0, 5890.0, 7340.0, 8910.0) if not is_hihat_chick else (4200.0, 5650.0, 7120.0, 8850.0, 10200.0)
    decay_rate = 11.5 if not is_hihat_chick else 28.0
    cym = np.zeros_like(t)
    for k, mf in enumerate(freqs):
        cym += (0.55 ** k) * np.sin(2.0 * math.pi * mf * t + k * 1.3)
    att = np.clip(t / 0.003, 0.0, 1.0)
    env = att * np.exp(-t * decay_rate)
    out = (cym * env * amp * 0.45).astype(np.float32)
    left[i0:i1] += out * 0.42
    right[i0:i1] += out * 0.58


def export_solo_to_wav(
    solo: GeneratedSolo,
    artist_config: Dict[str, object],
    out_path: Path,
) -> Path:
    """Render a warm stereo `.wav` quartet recording of `solo` with Weimar swing timing and legato sax phrasing."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpm = max(60.0, min(320.0, float(solo.tempo_bpm)))
    sec_per_beat = 60.0 / bpm

    swing_cfg = artist_config.get("swing_profile") or {}
    if bpm >= 198.0 and "fast_bebop_bur" in swing_cfg:
        bur = float(swing_cfg.get("fast_bebop_bur", 1.222))
    else:
        bur = float(swing_cfg.get("target_bur", 1.283))
    lag_sec = float(swing_cfg.get("beat_lag_ms", 18.15)) / 1000.0

    total_beats = len(solo.bars) * 4.0 + 3.0
    total_sec = total_beats * sec_per_beat
    n_samples = int(round(total_sec * SAMPLE_RATE))

    sax_left = np.zeros(n_samples, dtype=np.float32)
    sax_right = np.zeros(n_samples, dtype=np.float32)
    rhythm_left = np.zeros(n_samples, dtype=np.float32)
    rhythm_right = np.zeros(n_samples, dtype=np.float32)

    n_bars = len(solo.bars)

    # 1. Render Swinging Rhythm Section (4/4 Walking Bass + Charleston Piano Comping + Ride Cymbal)
    for bar_idx, bar in enumerate(solo.bars):
        bar_start_b = float(bar_idx * 4.0)
        ch1 = bar.chord_spec
        ch2 = bar.second_half_chord or bar.chord_spec
        nxt_ch = solo.bars[(bar_idx + 1) % n_bars].chord_spec

        # 4/4 Walking Bass Line:
        # Beat 1: Root of ch1
        # Beat 2: 3rd or 5th (or b5 on HDIM) of ch1
        # Beat 3: Root of ch2 (or 5th/b5 if ch2 == ch1)
        # Beat 4: Chromatic approach (nxt_root - 1 or nxt_root + 1) into next bar's Beat 1!
        r1 = 36 + ch1.root_pc
        if r1 < 40:
            r1 += 12
        fifth_1 = 6 if ch1.quality_family == "HDIM" else 7
        g_rel = ch1.guide_tones_rel[0] if ch1.guide_tones_rel else 4
        b2 = 36 + ((ch1.root_pc + (fifth_1 if bar_idx % 2 == 0 else g_rel)) % 12)
        if b2 < 40:
            b2 += 12
        if ch2.symbol != ch1.symbol:
            r3 = 36 + ch2.root_pc
        else:
            r3 = 36 + ((ch1.root_pc + fifth_1) % 12)
        if r3 < 40:
            r3 += 12
        nxt_r = 36 + nxt_ch.root_pc
        if nxt_r < 40:
            nxt_r += 12
        b4 = nxt_r - 1 if abs((nxt_r - 1) - r3) <= abs((nxt_r + 1) - r3) else nxt_r + 1

        for beat_i, bass_p in enumerate((r1, b2, r3, b4)):
            b_start_s = (bar_start_b + float(beat_i)) * sec_per_beat
            _add_walking_bass_note(rhythm_left, rhythm_right, b_start_s, 0.92 * sec_per_beat, bass_p, amp=0.20)

        # Smoothly Voice-Led Bud Powell / Al Haig Bebop Piano Shell+Color Comping (kept cleanly in F3..G4):
        for half_i, ch_act in ((0, ch1), (1, ch2)):
            is_b9_ch = any(k in ch_act.symbol.lower() for k in ("b9", "9b", "alt"))
            if ch_act.quality_family == "HDIM":
                # [b3, b5, b7]
                rel_degs = (3, 6, 10)
            elif ch_act.quality_family == "DOM" and is_b9_ch:
                # [3rd, b7, b9] — never play natural 9 against V7b9!
                rel_degs = (4, 10, 1)
            else:
                # [3rd, 7th/b7, 9th]
                g0 = ch_act.guide_tones_rel[0] if len(ch_act.guide_tones_rel) >= 1 else 4
                g1 = ch_act.guide_tones_rel[1] if len(ch_act.guide_tones_rel) >= 2 else 10
                rel_degs = (g0, g1, 2)

            voicing: List[int] = []
            centers = (55, 60, 64)
            for deg, ctr in zip(rel_degs, centers):
                pc_abs = (ch_act.root_pc + deg) % 12
                best_p = min((pc_abs + 12 * k for k in range(3, 7)), key=lambda x: abs(x - ctr))
                if voicing and best_p <= voicing[-1]:
                    best_p += 12
                if best_p > 68:
                    best_p -= 12
                voicing.append(best_p)
            voicing = sorted(set(voicing))

            if half_i == 0:
                comp_on = 0.0 if (ch2.symbol != ch1.symbol or bar_idx % 2 == 0) else _apply_swing_beat_offset(0.5, bur)
                comp_dur = 1.25 if (ch2.symbol != ch1.symbol or bar_idx % 2 == 0) else 0.95
            else:
                comp_on = 2.0 if (ch2.symbol != ch1.symbol) else _apply_swing_beat_offset(2.5, bur)
                comp_dur = 1.20 if (ch2.symbol != ch1.symbol) else 0.90
            p_start_s = (bar_start_b + comp_on) * sec_per_beat
            _add_piano_shell_voicing(rhythm_left, rhythm_right, p_start_s, comp_dur * sec_per_beat, voicing, amp=0.115)

        # Jazz Ride Cymbal Pattern: 1, 2, 2-&, 3, 4, 4-& + Hi-Hat Chick on 2 & 4
        for beat_k in (0.0, 1.0, 2.0, 3.0):
            s_beat = (bar_start_b + beat_k) * sec_per_beat
            _add_ride_cymbal_hit(rhythm_left, rhythm_right, s_beat, 0.28 * sec_per_beat, amp=0.028)
            if beat_k in (1.0, 3.0):
                _add_ride_cymbal_hit(rhythm_left, rhythm_right, s_beat, 0.12 * sec_per_beat, amp=0.036, is_hihat_chick=True)
                sw_up = _apply_swing_beat_offset(beat_k + 0.5, bur)
                s_up = (bar_start_b + sw_up) * sec_per_beat
                _add_ride_cymbal_hit(rhythm_left, rhythm_right, s_up, 0.22 * sec_per_beat, amp=0.022)

    # 2. Flatten all saxophone events into a continuous timeline so we know exact legato slurs vs breaths!
    timeline_notes: List[Tuple[float, float, int, bool, float]] = []
    for bar_idx, bar in enumerate(solo.bars):
        bar_start_b = float(bar_idx * 4.0)
        for ev in bar.events:
            if ev.is_rest or ev.pitch_concert_midi is None:
                continue
            p_midi = max(48, min(88, int(ev.pitch_concert_midi)))
            is_trip = ev.is_triplet
            sw_on = _apply_swing_beat_offset(ev.onset_beats, bur, is_triplet=is_trip)
            sw_end = _apply_swing_beat_offset(ev.onset_beats + ev.duration_beats, bur, is_triplet=is_trip)
            sw_dur = max(0.14, sw_end - sw_on)
            start_s = max(0.0, (bar_start_b + sw_on) * sec_per_beat + lag_sec)
            dur_s = max(0.055, sw_dur * sec_per_beat)
            is_offbeat = 0.38 <= (ev.onset_beats % 1.0) <= 0.68
            timeline_notes.append((start_s, dur_s, p_midi, is_offbeat, ev.duration_beats))

    for idx, (start_s, dur_s, p_midi, is_offbeat, dur_beats) in enumerate(timeline_notes):
        prev_midi = timeline_notes[idx - 1][2] if idx > 0 else None
        prev_end_s = (timeline_notes[idx - 1][0] + timeline_notes[idx - 1][1]) if idx > 0 else -10.0
        next_start_s = timeline_notes[idx + 1][0] if idx + 1 < len(timeline_notes) else 1e9

        is_slurred_from_prev = abs(start_s - prev_end_s) <= 0.045
        is_slurred_to_next = abs(next_start_s - (start_s + dur_s)) <= 0.045

        # Slight breath-articulation separation on non-slurred terminal notes
        actual_dur_s = dur_s * (0.98 if is_slurred_to_next else 0.90)
        # Weimar empirical upbeat accent (+1.1 dB boost on swung offbeats) + register warmth
        amp = 0.46 if is_offbeat else 0.41
        if dur_beats >= 0.70:
            amp = 0.44

        _render_sax_note_expressive(
            sax_left,
            sax_right,
            start_s,
            actual_dur_s,
            p_midi,
            prev_midi,
            is_slurred_from_prev,
            is_slurred_to_next,
            is_offbeat,
            amp=amp,
        )

    # 3. Add subtle warm studio room early reflections (23ms L / 39ms R) to the alto saxophone
    d_l = int(round(0.023 * SAMPLE_RATE))
    d_r = int(round(0.039 * SAMPLE_RATE))
    room_l = np.zeros_like(sax_left)
    room_r = np.zeros_like(sax_right)
    room_l[d_l:] += sax_right[:-d_l] * 0.16
    room_r[d_r:] += sax_left[:-d_r] * 0.16

    mix_l = sax_left + room_l + rhythm_left
    mix_r = sax_right + room_r + rhythm_right

    peak = max(1e-5, float(max(np.max(np.abs(mix_l)), np.max(np.abs(mix_r)))))
    scale = 0.89 / peak
    stereo = np.empty((n_samples, 2), dtype=np.int16)
    stereo[:, 0] = np.clip(mix_l * scale * 32767.0, -32767, 32767).astype(np.int16)
    stereo[:, 1] = np.clip(mix_r * scale * 32767.0, -32767, 32767).astype(np.int16)

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(stereo.tobytes())
    return out_path
