"""
Cross-Artist Mathematical Stylometry Engine (`artist_stylometry.py`).
Quantifies each player's musical DNA across 14 rigorous mathematical metrics:
  1. Beat-Upbeat Swing Ratio (BUR) from Weimar sub-millisecond timestamps
  2. Micro-Timing Beat Lag (ms)
  3. Melodic Density (Notes per 4/4 Bar)
  4. Explicit Rest Duty Cycle (% of solo beats spent in <REST>)
  5. Mean Phrase Length (bars)
  6. Chromatic Enclosure Rate (enclosures per 100 notes)
  7. Strong-Beat Chord-Tone Concordance (%)
  8. Downbeat Guide-Tone (3rd/7th) Targeting Rate (%)
  9. Dominant 7th Altered/Upper-Extension Tension Rate (b9, #9, #11, b13, 13 %)
  10. Stepwise Motion Ratio (|delta_p| <= 2 semitones %)
  11. Cross-Solo Formulaicity Index (FMI_4gram %)
  12. Intra-Solo Motivic Development Index (MDI %) — quantifies thematic development!
  13. Pitch-Class Shannon Entropy (bits)
  14. Melodic Interval Shannon Entropy (bits)
"""

from __future__ import annotations
import collections
import math
from typing import Dict, List, Sequence, Tuple
import numpy as np

from jazz_lab.core.representation import MeasureStream, SoloDocument


def _shannon_entropy(counts: Dict[object, float]) -> float:
    tot = sum(counts.values())
    if tot <= 0:
        return 0.0
    ent = 0.0
    for c in counts.values():
        if c > 0:
            p = c / tot
            ent -= p * math.log2(p)
    return round(ent, 3)


def compute_empirical_distributions(measures: Sequence[MeasureStream]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return normalized probability vectors for:
      - `iv_prob`: 29-bin signed interval distribution [-14 .. +14]
      - `rhy_prob`: (2 * len(DURATION_BINS))-bin (is_rest [0,1] x duration bins) rhythm+rest distribution
    """
    from jazz_lab.core.representation import DURATION_BINS

    n_bins = len(DURATION_BINS)
    iv_counts = np.ones(29, dtype=np.float64) * 0.25  # Laplace smoothing
    rhy_counts = np.ones(2 * n_bins, dtype=np.float64) * 0.25
    dur_to_idx = {b: i for i, b in enumerate(DURATION_BINS)}

    for m in measures:
        if m.is_uncertain_skip:
            continue
        w = float(m.tier_weight)
        for ev in m.events:
            d_idx = dur_to_idx.get(ev.dur_bin, 2)
            if ev.is_rest or ev.pitch_concert_midi is None:
                rhy_counts[n_bins + d_idx] += w
            else:
                rhy_counts[d_idx] += w
                iv_clamped = max(-14, min(14, int(ev.interval_from_prev)))
                iv_counts[iv_clamped + 14] += w

    iv_prob = iv_counts / np.sum(iv_counts)
    rhy_prob = rhy_counts / np.sum(rhy_counts)
    return iv_prob, rhy_prob


def compute_artist_stylometry_profile(
    artist_config: Dict[str, object],
    solos: Sequence[SoloDocument],
) -> Dict[str, object]:
    """Compute the full 14-metric stylometric fingerprint of a single jazz artist."""
    tier1_solos = [s for s in solos if s.source_tier == 1]
    weimar_solos = [s for s in solos if s.source_type == "weimar_db"]
    primary_solos = tier1_solos if tier1_solos else list(solos)

    # 1. Empirical Swing BUR & Beat Lag (100% unblended Weimar data)
    swing_cfg = artist_config.get("swing_profile") or {}
    if weimar_solos:
        measured_burs = [s.swing_bur for s in weimar_solos if 0.85 <= s.swing_bur <= 2.6]
        empirical_bur = round(sum(measured_burs) / len(measured_burs), 3) if measured_burs else float(swing_cfg.get("target_bur", 1.25))
        measured_lags = [float(s.downbeat_lag_ms) for s in weimar_solos if s.downbeat_lag_ms is not None]
        beat_lag_ms = round(sum(measured_lags) / len(measured_lags), 2) if measured_lags else float(swing_cfg.get("beat_lag_ms", 15.0))
    else:
        empirical_bur = float(swing_cfg.get("target_bur", 1.25))
        beat_lag_ms = float(swing_cfg.get("beat_lag_ms", 15.0))

    # Collect Gold measures for pitch/interval/harmony metrics & all verified measures for phrasing/rest metrics
    gold_measures = [m for s in primary_solos for m in s.measures if not m.is_uncertain_skip]
    all_verified_measures = [m for s in solos for m in s.measures if not m.is_uncertain_skip]

    total_notes = 0
    total_bars_gold = max(1, len(gold_measures))
    strong_beat_total = 0
    strong_chord_hits = 0
    downbeat_guide_hits = 0
    dom_notes_total = 0
    dom_tension_hits = 0
    stepwise_hits = 0
    interval_total = 0
    enclosure_hits = 0

    pc_counts: Dict[int, float] = collections.defaultdict(float)
    iv_counts: Dict[int, float] = collections.defaultdict(float)
    fourgram_counter: Dict[Tuple[Tuple[int, float], ...], int] = collections.Counter()

    for m in gold_measures:
        pitched = m.pitched_events
        total_notes += len(pitched)

        for idx, ev in enumerate(pitched):
            p = int(ev.pitch_concert_midi)
            active_ch = m.chord_at_beat(ev.onset_beats)
            rel = active_ch.pitch_to_rel_pc(p)
            pc_counts[rel] += 1.0
            iv = max(-14, min(14, int(ev.interval_from_prev)))
            iv_counts[iv] += 1.0
            if idx > 0:
                interval_total += 1
                if abs(iv) <= 2:
                    stepwise_hits += 1

            is_strong = abs(ev.onset_beats - 0.0) < 0.22 or abs(ev.onset_beats - 2.0) < 0.22
            if is_strong:
                strong_beat_total += 1
                if active_ch.is_chord_tone(p) or active_ch.is_tension_or_chord_tone(p):
                    strong_chord_hits += 1
                if active_ch.is_guide_tone(p):
                    downbeat_guide_hits += 1

            if active_ch.quality_family == "DOM":
                dom_notes_total += 1
                if rel in (1, 2, 3, 6, 8, 9):  # b9, 9, #9, #11, b13, 13
                    dom_tension_hits += 1

        # Count chromatic/diatonic enclosures inside the measure
        p_seq = [int(e.pitch_concert_midi) for e in pitched]
        for i in range(len(p_seq) - 2):
            d1 = p_seq[i + 1] - p_seq[i]
            d2 = p_seq[i + 2] - p_seq[i + 1]
            net = p_seq[i + 2] - p_seq[i]
            if abs(d1) in (1, 2, 3) and abs(d2) in (1, 2) and (d1 * d2 < 0) and abs(net) in (1, 2):
                enclosure_hits += 1

        # 4-gram formulaicity over (interval, dur_bin)
        if len(pitched) >= 4:
            for i in range(len(pitched) - 3):
                fg = tuple(
                    (max(-7, min(7, int(pitched[j].interval_from_prev))), pitched[j].dur_bin)
                    for j in range(i, i + 4)
                )
                fourgram_counter[fg] += 1

    # Rest duty cycle & phrase length (measured directly on Tier-1 Gold measures to avoid PDF rest-omission bias)
    gold_rest_beats = sum(min(4.0, m.total_rest_beats) for m in gold_measures)
    gold_total_beats = max(1.0, 4.0 * len(gold_measures))
    rest_duty_pct = round(100.0 * (gold_rest_beats / gold_total_beats), 2)

    all_phrases = [p for s in primary_solos for p in s.phrases]
    mean_phrase_bars = round(
        sum(p.num_bars for p in all_phrases) / max(1, len(all_phrases)), 2
    )

    # Formulaicity Index (FMI_4gram): % of 4-grams occurring >= 3 times across corpus
    tot_4grams = max(1, sum(fourgram_counter.values()))
    repeated_4grams = sum(c for c in fourgram_counter.values() if c >= 3)
    fmi_pct = round(100.0 * repeated_4grams / tot_4grams, 2)

    # Intra-Solo Motivic Development Index (MDI): % of cells whose rhythm/contour motif is echoed within 4 bars
    motivic_echo_hits = 0
    motivic_total_cells = 0
    for s in primary_solos:
        cells = [c for c in s.cells if c.note_count >= 2]
        for idx, c in enumerate(cells):
            motivic_total_cells += 1
            rhy_pat = tuple(e.dur_bin for e in c.events if not e.is_rest)
            echo_found = False
            for nxt in cells[idx + 1 : idx + 7]:
                nxt_rhy = tuple(e.dur_bin for e in nxt.events if not e.is_rest)
                if rhy_pat == nxt_rhy or (
                    len(rhy_pat) == len(nxt_rhy) and abs(c.net_pitch_delta - nxt.net_pitch_delta) <= 2
                ):
                    echo_found = True
                    break
            if echo_found:
                motivic_echo_hits += 1

    mdi_pct = round(100.0 * motivic_echo_hits / max(1, motivic_total_cells), 2)

    # Phase 2 Inverse Metrics: Upbeat Dissonance Ratio, Harmonic Anticipation, Suspension & Parsimony
    downbeat_alt_hits, downbeat_notes = 0, 0
    upbeat_alt_hits, upbeat_notes = 0, 0
    for m in gold_measures:
        for ev in m.pitched_events:
            slot = int(round((ev.onset_beats % 4.0) * 2.0)) % 8
            ch = m.chord_at_beat(ev.onset_beats)
            role = ch.classify_pitch_role(int(ev.pitch_concert_midi))
            if slot % 2 == 0:
                downbeat_notes += 1
                if role == "ALTERED_OR_CHROMATIC":
                    downbeat_alt_hits += 1
            else:
                upbeat_notes += 1
                if role == "ALTERED_OR_CHROMATIC":
                    upbeat_alt_hits += 1
    down_alt_pct = 100.0 * downbeat_alt_hits / max(1, downbeat_notes)
    up_alt_pct = 100.0 * upbeat_alt_hits / max(1, upbeat_notes)
    upbeat_dissonance_ratio = round(up_alt_pct / max(1.0, down_alt_pct), 3)

    ant_hits, ant_opps = 0, 0
    susp_hits, susp_opps = 0, 0
    parsimony_dists: List[int] = []
    for s in primary_solos:
        ms = [m for m in s.measures if not m.is_uncertain_skip]
        for i in range(len(ms) - 1):
            m_c, m_n = ms[i], ms[i + 1]
            c_end, c_nxt = m_c.chord_at_beat(2.0), m_n.chord_at_beat(0.0)
            if m_c.pitched_events and m_n.pitched_events:
                parsimony_dists.append(abs(int(m_n.pitched_events[0].pitch_concert_midi) - int(m_c.pitched_events[-1].pitch_concert_midi)))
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
                        if len(np_evs) >= 2 and c_nxt.is_chord_tone(int(np_evs[1].pitch_concert_midi)) and abs(int(np_evs[1].pitch_concert_midi) - p0) <= 2:
                            susp_hits += 1

    # Dominant 7th tension distribution by degree
    dom_deg_counts: Dict[str, int] = {"b9": 0, "9": 0, "#9": 0, "#11": 0, "b13": 0, "13": 0}
    deg_map = {1: "b9", 2: "9", 3: "#9", 6: "#11", 8: "b13", 9: "13"}
    for m in gold_measures:
        for ev in m.pitched_events:
            active_c = m.chord_at_beat(ev.onset_beats)
            if active_c.quality_family == "DOM":
                rel = active_c.pitch_to_rel_pc(int(ev.pitch_concert_midi))
                if rel in deg_map:
                    dom_deg_counts[deg_map[rel]] += 1
    tot_dom_t = max(1, sum(dom_deg_counts.values()))
    dom_tension_breakdown = {k: round(100.0 * v / tot_dom_t, 1) for k, v in dom_deg_counts.items()}

    return {
        "artist_id": artist_config.get("artist_id"),
        "artist_name": artist_config.get("artist_name"),
        "instrument": artist_config.get("instrument"),
        "tier1_gold_solos": len(tier1_solos),
        "total_verified_solos": len(solos),
        "total_gold_notes": total_notes,
        "swing_bur": empirical_bur,
        "beat_lag_ms": beat_lag_ms,
        "notes_per_bar": round(total_notes / float(total_bars_gold), 2),
        "rest_duty_cycle_pct": rest_duty_pct,
        "mean_phrase_bars": mean_phrase_bars,
        "enclosure_rate_per_100": round(100.0 * enclosure_hits / max(1, total_notes), 2),
        "chord_tone_strong_pct": round(100.0 * strong_chord_hits / max(1, strong_beat_total), 2),
        "guide_tone_downbeat_pct": round(100.0 * downbeat_guide_hits / max(1, strong_beat_total), 2),
        "dom_tension_pct": round(100.0 * dom_tension_hits / max(1, dom_notes_total), 2),
        "dom_tension_breakdown": dom_tension_breakdown,
        "stepwise_motion_pct": round(100.0 * stepwise_hits / max(1, interval_total), 2),
        "formulaicity_fmi_4gram_pct": fmi_pct,
        "motivic_development_mdi_pct": mdi_pct,
        "pitch_class_entropy_bits": _shannon_entropy(pc_counts),
        "interval_entropy_bits": _shannon_entropy(iv_counts),
        "upbeat_altered_dissonance_pct": round(up_alt_pct, 2),
        "downbeat_altered_dissonance_pct": round(down_alt_pct, 2),
        "upbeat_dissonance_ratio": upbeat_dissonance_ratio,
        "harmonic_anticipation_pct": round(100.0 * ant_hits / max(1, ant_opps), 2),
        "over_barline_suspension_pct": round(100.0 * susp_hits / max(1, susp_opps), 2),
        "voice_leading_parsimony_mean_st": round(sum(parsimony_dists) / max(1, len(parsimony_dists)), 2),
    }
