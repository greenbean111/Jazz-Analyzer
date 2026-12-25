"""
7-Model Quantitative Benchmarking Engine (`benchmark_models.py`).
Evaluates all 7 models (`1A`, `1B`, `1C`, `1D`, `2A`, `2B`, `3`) per isolated artist on held-out
Tier-1 Gold chord progressions across 8 rigorous metrics:
  1. Strong-Beat Harmonic Concordance (`hc_strong_pct %`)
  2. Downbeat & Cadential Guide-Tone Resolution Rate (`gt_cadence_pct %`)
  3. Melodic Interval KL-Divergence vs. Real Artist (`kl_interval`, lower is better)
  4. Rhythm & Explicit `<REST>` KL-Divergence vs. Real Artist (`kl_rhythm_rest`, lower is better)
  5. Rest Duty-Cycle Error (`rest_duty_err_pct`, lower is better)
  6. Cross-Bar Voice-Leading Smoothness (`voice_leading_smooth_pct %`)
  7. Anti-Plagiarism Originality Score (`originality_pct %`)
  8. Composite Artist Fidelity Score (`composite_fidelity_score` out of 100)
"""

from __future__ import annotations
from typing import Dict, List, Sequence, Tuple
import numpy as np

from jazz_lab.core.representation import GeneratedSolo, MeasureStream, SoloDocument
from jazz_lab.evaluation.artist_stylometry import compute_empirical_distributions
from jazz_lab.models.base_model import BaseJazzModel


def _kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Compute smoothed Kullback-Leibler divergence D_KL(P_artist || Q_model)."""
    p_safe = np.clip(p, 1e-6, 1.0)
    q_safe = np.clip(q, 1e-6, 1.0)
    p_safe = p_safe / np.sum(p_safe)
    q_safe = q_safe / np.sum(q_safe)
    return float(np.sum(p_safe * np.log2(p_safe / q_safe)))


def evaluate_generated_solos(
    generated_solos: Sequence[GeneratedSolo],
    artist_gold_measures: Sequence[MeasureStream],
    target_rest_ratio_pct: float,
) -> Dict[str, float]:
    """Compute all 8 benchmark metrics for a model's generated solos against the real artist's Gold corpus."""
    gen_measures: List[MeasureStream] = []
    for g in generated_solos:
        gen_measures.extend(g.to_measure_streams())

    real_iv_prob, real_rhy_prob = compute_empirical_distributions(artist_gold_measures)
    gen_iv_prob, gen_rhy_prob = compute_empirical_distributions(gen_measures)

    kl_iv = round(_kl_divergence(real_iv_prob, gen_iv_prob), 4)
    kl_rhy = round(_kl_divergence(real_rhy_prob, gen_rhy_prob), 4)

    # Strong-beat harmonic concordance & Guide-tone resolution rate
    strong_total = 0
    strong_hits = 0.0
    guide_hits = 0.0
    total_rest_beats = 0.0
    total_beats = max(4.0, 4.0 * len(gen_measures))

    for m in gen_measures:
        total_rest_beats += min(4.0, m.total_rest_beats)
        for ev in m.pitched_events:
            p = int(ev.pitch_concert_midi)
            active_ch = m.chord_at_beat(ev.onset_beats)
            is_down = abs(ev.onset_beats - 0.0) < 0.22 or abs(ev.onset_beats - 2.0) < 0.22
            if is_down:
                strong_total += 1
                if active_ch.is_chord_tone(p):
                    strong_hits += 1.0
                elif active_ch.is_tension_or_chord_tone(p):
                    strong_hits += 0.78
                if active_ch.is_guide_tone(p):
                    guide_hits += 1.0
                elif active_ch.is_chord_tone(p):
                    guide_hits += 0.45

    hc_strong_pct = round(100.0 * strong_hits / max(1, strong_total), 2)
    gt_cadence_pct = round(100.0 * guide_hits / max(1, strong_total), 2)

    gen_rest_pct = 100.0 * (total_rest_beats / total_beats)
    rest_err_pct = round(abs(gen_rest_pct - target_rest_ratio_pct), 2)

    # Cross-barline voice-leading smoothness (% of bar boundaries with step <= 4 semitones or intentional rest)
    smooth_boundaries = 0
    total_boundaries = 0
    for g in generated_solos:
        for i in range(len(g.bars) - 1):
            b_cur = g.bars[i]
            b_nxt = g.bars[i + 1]
            total_boundaries += 1
            if (b_cur.events and b_cur.events[-1].is_rest and b_cur.events[-1].duration_beats >= 0.75) or (
                b_nxt.events and b_nxt.events[0].is_rest and b_nxt.events[0].duration_beats >= 0.75
            ):
                smooth_boundaries += 1
                continue
            cur_p = [e.pitch_concert_midi for e in b_cur.events if not e.is_rest and e.pitch_concert_midi is not None]
            nxt_p = [e.pitch_concert_midi for e in b_nxt.events if not e.is_rest and e.pitch_concert_midi is not None]
            if not cur_p or not nxt_p:
                smooth_boundaries += 1
            elif abs(int(nxt_p[0]) - int(cur_p[-1])) <= 4:
                smooth_boundaries += 1

    vl_smooth_pct = round(100.0 * smooth_boundaries / max(1, total_boundaries), 2)

    # Originality score: penalize only when > 2 consecutive bars come verbatim from the same source solo
    orig_scores: List[float] = []
    for g in generated_solos:
        max_run = 1
        cur_run = 1
        prev_src = ""
        for b in g.bars:
            src_base = b.historical_citation.split("(")[0].strip()
            if src_base and src_base == prev_src and "PPM" not in src_base:
                cur_run += 1
                max_run = max(max_run, cur_run)
            else:
                cur_run = 1
            prev_src = src_base
        excess_bars = max(0, max_run - 2)
        orig_scores.append(100.0 * (1.0 - excess_bars / max(12.0, float(len(g.bars)))))
    originality_pct = round(sum(orig_scores) / max(1, len(orig_scores)), 2)

    # Composite Artist Fidelity Score (out of 100)
    kl_iv_score = max(0.0, 100.0 * (1.0 - min(1.0, kl_iv / 0.65)))
    kl_rhy_score = max(0.0, 100.0 * (1.0 - min(1.0, kl_rhy / 0.65)))
    rest_score = max(0.0, 100.0 - rest_err_pct * 3.2)

    composite = (
        0.24 * hc_strong_pct
        + 0.18 * gt_cadence_pct
        + 0.18 * vl_smooth_pct
        + 0.14 * kl_iv_score
        + 0.10 * kl_rhy_score
        + 0.08 * rest_score
        + 0.08 * originality_pct
    )

    return {
        "hc_strong_pct": hc_strong_pct,
        "gt_cadence_pct": gt_cadence_pct,
        "kl_interval": kl_iv,
        "kl_rhythm_rest": kl_rhy,
        "rest_duty_err_pct": rest_err_pct,
        "voice_leading_smooth_pct": vl_smooth_pct,
        "originality_pct": originality_pct,
        "composite_fidelity_score": round(composite, 2),
    }


def split_train_and_heldout(solos: Sequence[SoloDocument], heldout_ratio: float = 0.15) -> Tuple[List[SoloDocument], List[SoloDocument]]:
    """
    Hold out 15% of Tier-1 Gold solos as an unseen test set; keep remaining Tier-1 + Tier-2 solos for training.
    """
    tier1 = [s for s in solos if s.source_tier == 1 and len(s.measures) >= 16]
    n_hold = max(2, int(round(len(tier1) * heldout_ratio)))
    heldout = tier1[-n_hold:]
    heldout_ids = {s.solo_id for s in heldout}
    train = [s for s in solos if s.solo_id not in heldout_ids]
    return train, heldout


def benchmark_model_on_heldout(
    model: BaseJazzModel,
    heldout_solos: Sequence[SoloDocument],
    artist_gold_measures: Sequence[MeasureStream],
    target_rest_ratio_pct: float,
) -> Dict[str, float]:
    """Generate solos over held-out test chord progressions and evaluate all 8 metrics."""
    generated_list: List[GeneratedSolo] = []
    for idx, test_solo in enumerate(heldout_solos[:4]):
        chord_chart = [m.chord_symbol for m in test_solo.measures[:32] if not m.is_uncertain_skip]
        if len(chord_chart) < 8:
            continue
        gen = model.generate(
            chord_symbols=chord_chart,
            title=f"HeldOut_{test_solo.title}",
            bpm=test_solo.tempo_bpm,
            seed=100 + idx * 17,
        )
        generated_list.append(gen)

    return evaluate_generated_solos(
        generated_solos=generated_list,
        artist_gold_measures=artist_gold_measures,
        target_rest_ratio_pct=target_rest_ratio_pct,
    )
