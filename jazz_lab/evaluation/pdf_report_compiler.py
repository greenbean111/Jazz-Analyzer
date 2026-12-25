"""
Publication-Grade PDF Report Compiler (`pdf_report_compiler.py`).
Uses `matplotlib.backends.backend_pdf.PdfPages` to render all project reports and artist
catalogs into clean, multi-page vector `.pdf` documents with formatted tables and embedded figures:
  1. `jazz_lab/reports/FINAL_RESEARCH_REPORT.pdf`
  2. `jazz_corpus/CORPUS_AUDIT_REPORT.pdf`
  3. `jazz_lab/outputs/01_charlie_parker/phrase_catalog.pdf`
  4. `jazz_lab/outputs/02_dexter_gordon/phrase_catalog.pdf`
  5. `jazz_lab/outputs/03_sonny_rollins/phrase_catalog.pdf`
"""

from __future__ import annotations
import json
import os
from pathlib import Path
import textwrap
from typing import Dict, List, Sequence

_mpl_cache = Path("jazz_lab/.mplcache").resolve()
_mpl_cache.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(_mpl_cache)

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg
import matplotlib.pyplot as plt

from jazz_lab.evaluation.report_generator import MODEL_SHORT_LABELS


def _add_styled_table(
    ax: plt.Axes,
    col_labels: Sequence[str],
    cell_rows: Sequence[Sequence[str]],
    col_widths: Sequence[float],
    header_color: str = "#1B365D",
    row_colors: Sequence[str] = ("#F7F9FC", "#FFFFFF"),
    font_size: float = 8.2,
    row_height: float = 0.068,
) -> None:
    ax.axis("off")
    tbl = ax.table(
        cellText=list(cell_rows),
        colLabels=list(col_labels),
        colWidths=list(col_widths),
        loc="upper center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(font_size)

    for (r_idx, c_idx), cell in tbl.get_celld().items():
        cell.set_height(row_height)
        cell.set_edgecolor("#CBD5E1")
        cell.set_linewidth(0.6)
        if r_idx == 0:
            cell.set_facecolor(header_color)
            cell.set_text_props(color="white", weight="bold", fontsize=font_size + 0.3)
        else:
            bg = row_colors[(r_idx - 1) % len(row_colors)]
            cell.set_facecolor(bg)
            if c_idx == 0:
                cell.set_text_props(weight="bold", ha="left")


def compile_final_research_report_pdf(
    reports_dir: Path = Path("jazz_lab/reports"),
) -> Path:
    """Compile the multi-page `FINAL_RESEARCH_REPORT.pdf` with tables and embedded figures."""
    bench_path = reports_dir / "benchmark_results.json"
    stylo_path = reports_dir / "stylometry_results.json"
    out_pdf = reports_dir / "FINAL_RESEARCH_REPORT.pdf"

    benchmark_by_artist: Dict[str, Dict[str, Dict[str, float]]] = json.loads(
        bench_path.read_text(encoding="utf-8")
    )
    stylometry_by_artist: Dict[str, Dict[str, object]] = json.loads(
        stylo_path.read_text(encoding="utf-8")
    )

    with PdfPages(out_pdf) as pdf:
        # ================= PAGE 1: Cover, Executive Summary & Parker/Gordon/Rollins Stylometry Table =================
        fig = plt.figure(figsize=(8.5, 11.0), dpi=200)
        fig.patch.set_facecolor("white")

        # Header banner
        ax_top = fig.add_axes([0.06, 0.87, 0.88, 0.09])
        ax_top.set_facecolor("#0F172A")
        ax_top.set_xticks([])
        ax_top.set_yticks([])
        for sp in ax_top.spines.values():
            sp.set_visible(False)
        ax_top.text(
            0.03,
            0.64,
            "COMPUTATIONAL JAZZ IMPROVISATION & ARTIST STYLOMETRY",
            color="white",
            fontsize=13.5,
            fontweight="bold",
            transform=ax_top.transAxes,
        )
        ax_top.text(
            0.03,
            0.22,
            "Section 2 Master Research Report: 7-Model Experimental Matrix Across Charlie Parker, Dexter Gordon & Sonny Rollins",
            color="#94A3B8",
            fontsize=8.8,
            transform=ax_top.transAxes,
        )

        # Executive Summary Text
        ax_txt = fig.add_axes([0.06, 0.63, 0.88, 0.22])
        ax_txt.axis("off")
        summary_bullets = [
            "1. Strict Single-Artist Isolation: Every model (1A through 3) is trained, checkpointed, and evaluated in strict isolation on Pilot #1: Charlie Parker (01_charlie_parker), Pilot #2: Dexter Gordon (02_dexter_gordon), and Pilot #3: Sonny Rollins (03_sonny_rollins) with zero multi-artist blending.",
            "2. Tier-Weighted Gold vs. PDF Modality Separation: Tier-1 Gold symbolic transcriptions (Weimar Jazz Database wjazzd.db + LORIA MusicXML Omnibook, weight=1.0) drive 100% of pitch/interval/chord-degree learning and held-out evaluations, while Tier-2 Verified PDFs (weight=0.30, filtered by <SKIP_UNCERTAIN_SPAN>) inform macro-phrase length and rest-duty-cycle priors.",
            "3. Explicit <REST> Preservation: Pickup eighth-rests, breath pauses, and thematic silence are modeled as first-class musical tokens across all Markov chains and Causal Transformers.",
            "4. Multi-Scale Hierarchy (Note -> 2-Beat Cell -> 1-to-4 Bar Phrase): Benchmarks 4 Markov architectures (1A Note PPM, 1B Cell Markov, 1C Whole-Phrase Markov, 1D Coupled Hierarchical Markov) against 2 'Jazz-as-a-Language' Causal Transformers (2A mBPE Cell LLM, 2B Whole-Phrase LLM) and 1 Neuro-Symbolic Hybrid Ensemble (Model 3, Beam B=8).",
        ]
        y_cursor = 0.96
        ax_txt.text(0.0, y_cursor, "1. Executive Summary & Architectural Pillars", fontsize=11, fontweight="bold", color="#0F172A")
        y_cursor -= 0.11
        for b_str in summary_bullets:
            wrapped = textwrap.fill(b_str, width=108)
            ax_txt.text(0.01, y_cursor, wrapped, fontsize=8.3, color="#1E293B", va="top", linespacing=1.3)
            y_cursor -= 0.22

        # Cross-Artist Stylometry Table
        ax_tbl_title = fig.add_axes([0.06, 0.58, 0.88, 0.04])
        ax_tbl_title.axis("off")
        ax_tbl_title.text(
            0.0,
            0.3,
            "2. Cross-Artist Mathematical Stylometry Fingerprint (Charlie Parker vs. Dexter Gordon vs. Sonny Rollins)",
            fontsize=11,
            fontweight="bold",
            color="#0F172A",
        )

        p_sty = stylometry_by_artist["01_charlie_parker"]
        d_sty = stylometry_by_artist["02_dexter_gordon"]
        r_sty = stylometry_by_artist["03_sonny_rollins"]

        stylo_rows = [
            ["Tier-1 Gold / Total Verified Solos", f"{p_sty['tier1_gold_solos']} / {p_sty['total_verified_solos']}", f"{d_sty['tier1_gold_solos']} / {d_sty['total_verified_solos']}", f"{r_sty['tier1_gold_solos']} / {r_sty['total_verified_solos']}"],
            ["Beat-Upbeat Swing Ratio (BUR)", f"{p_sty['swing_bur']:.3f} (Fast Bebop)", f"{d_sty['swing_bur']:.3f} (Wide Triplet)", f"{r_sty['swing_bur']:.3f} (Bouncy Swing)"],
            ["Micro-Timing Beat Lag (ms)", f"+{p_sty['beat_lag_ms']:.1f} ms", f"+{d_sty['beat_lag_ms']:.1f} ms (Laid-Back)", f"+{r_sty['beat_lag_ms']:.1f} ms"],
            ["Melodic Density (Notes / 4/4 Bar)", f"{p_sty['notes_per_bar']:.2f}", f"{d_sty['notes_per_bar']:.2f}", f"{r_sty['notes_per_bar']:.2f}"],
            ["Explicit <REST> Duty Cycle (%)", f"{p_sty['rest_duty_cycle_pct']:.1f}%", f"{d_sty['rest_duty_cycle_pct']:.1f}%", f"{r_sty['rest_duty_cycle_pct']:.1f}% (High Space)"],
            ["Mean Phrase Length (Bars)", f"{p_sty['mean_phrase_bars']:.2f} bars", f"{d_sty['mean_phrase_bars']:.2f} bars", f"{r_sty['mean_phrase_bars']:.2f} bars"],
            ["Chromatic Enclosure Rate (/100 Notes)", f"{p_sty['enclosure_rate_per_100']:.2f}", f"{d_sty['enclosure_rate_per_100']:.2f}", f"{r_sty['enclosure_rate_per_100']:.2f}"],
            ["Strong-Beat Chord/Tension Concordance", f"{p_sty['chord_tone_strong_pct']:.1f}%", f"{d_sty['chord_tone_strong_pct']:.1f}%", f"{r_sty['chord_tone_strong_pct']:.1f}%"],
            ["Downbeat Guide-Tone (3rd/7th) Rate", f"{p_sty['guide_tone_downbeat_pct']:.1f}%", f"{d_sty['guide_tone_downbeat_pct']:.1f}%", f"{r_sty['guide_tone_downbeat_pct']:.1f}%"],
            ["Dom7 Altered/Upper Extension Rate", f"{p_sty['dom_tension_pct']:.1f}%", f"{d_sty['dom_tension_pct']:.1f}%", f"{r_sty['dom_tension_pct']:.1f}%"],
            ["Stepwise Motion Ratio (|dp| <= 2)", f"{p_sty['stepwise_motion_pct']:.1f}%", f"{d_sty['stepwise_motion_pct']:.1f}%", f"{r_sty['stepwise_motion_pct']:.1f}%"],
            ["Cross-Solo Formulaicity (FMI 4-gram)", f"{p_sty['formulaicity_fmi_4gram_pct']:.1f}%", f"{d_sty['formulaicity_fmi_4gram_pct']:.1f}%", f"{r_sty['formulaicity_fmi_4gram_pct']:.1f}%"],
            ["Intra-Solo Motivic Development (MDI)", f"{p_sty['motivic_development_mdi_pct']:.1f}%", f"{d_sty['motivic_development_mdi_pct']:.1f}%", f"{r_sty['motivic_development_mdi_pct']:.1f}%"],
            ["Pitch-Class / Interval Entropy (bits)", f"{p_sty['pitch_class_entropy_bits']:.2f} / {p_sty['interval_entropy_bits']:.2f}", f"{d_sty['pitch_class_entropy_bits']:.2f} / {d_sty['interval_entropy_bits']:.2f}", f"{r_sty['pitch_class_entropy_bits']:.2f} / {r_sty['interval_entropy_bits']:.2f}"],
        ]

        ax_stylo_tbl = fig.add_axes([0.06, 0.06, 0.88, 0.51])
        _add_styled_table(
            ax_stylo_tbl,
            col_labels=["Stylometry Metric", "Charlie Parker (Eb Alto)", "Dexter Gordon (Bb Tenor)", "Sonny Rollins (Bb Tenor)"],
            cell_rows=stylo_rows,
            col_widths=[0.37, 0.21, 0.21, 0.21],
            font_size=8.0,
            row_height=0.063,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # ================= PAGE 2: 7-Model Benchmark Tables for All 3 Isolated Artists =================
        fig = plt.figure(figsize=(8.5, 11.0), dpi=200)
        fig.patch.set_facecolor("white")

        ax_h2 = fig.add_axes([0.06, 0.91, 0.88, 0.05])
        ax_h2.axis("off")
        ax_h2.text(
            0.0,
            0.4,
            "3. Held-Out 7-Model Quantitative Benchmark Results (Strictly Isolated Per Artist)",
            fontsize=12,
            fontweight="bold",
            color="#0F172A",
        )
        ax_h2.text(
            0.0,
            0.0,
            "Evaluated on unseen Tier-1 Gold test progressions across Harmonic Concordance (HC), Guide-Tone Resolution (GT), KL-Divergence, Voice-Leading (VL), and Fidelity.",
            fontsize=8.2,
            color="#475569",
        )

        y_positions = [0.62, 0.34, 0.06]
        artist_Order = ["01_charlie_parker", "02_dexter_gordon", "03_sonny_rollins"]
        header_colors = ["#9A3412", "#115E59", "#3730A3"]

        for idx, a_id in enumerate(artist_Order):
            a_name = str(stylometry_by_artist[a_id]["artist_name"])
            m_dict = benchmark_by_artist[a_id]

            ax_sub = fig.add_axes([0.06, y_positions[idx] + 0.235, 0.88, 0.03])
            ax_sub.axis("off")
            ax_sub.text(0.0, 0.2, f"Pilot #{idx + 1}: {a_name} ({a_id}) — 7-Model Benchmark", fontsize=10, fontweight="bold", color=header_colors[idx])

            rows = []
            for m_id, metrics in m_dict.items():
                rows.append([
                    MODEL_SHORT_LABELS.get(m_id, m_id),
                    f"{metrics['hc_strong_pct']:.1f}%",
                    f"{metrics['gt_cadence_pct']:.1f}%",
                    f"{metrics['kl_interval']:.3f}",
                    f"{metrics['kl_rhythm_rest']:.3f}",
                    f"{metrics['rest_duty_err_pct']:.2f}%",
                    f"{metrics['voice_leading_smooth_pct']:.1f}%",
                    f"{metrics['originality_pct']:.1f}%",
                    f"{metrics['composite_fidelity_score']:.2f}",
                ])
            ax_t = fig.add_axes([0.06, y_positions[idx], 0.88, 0.23])
            _add_styled_table(
                ax_t,
                col_labels=["Model Architecture", "HC_strong", "GT_cad", "KL_iv (v)", "KL_rhy (v)", "Rest_Err", "VL_Smooth", "Orig %", "Fidelity"],
                cell_rows=rows,
                col_widths=[0.22, 0.10, 0.09, 0.10, 0.10, 0.10, 0.10, 0.09, 0.10],
                header_color=header_colors[idx],
                font_size=7.6,
                row_height=0.115,
            )

        pdf.savefig(fig)
        plt.close(fig)

        # ================= PAGE 3: Embedded Figures 1 & 2 =================
        fig = plt.figure(figsize=(8.5, 11.0), dpi=200)
        fig.patch.set_facecolor("white")
        fig1_p = reports_dir / "figures" / "fig1_7model_benchmark_comparison.png"
        fig2_p = reports_dir / "figures" / "fig2_artist_stylometry_profiles.png"

        if fig1_p.exists():
            ax_f1 = fig.add_axes([0.05, 0.54, 0.90, 0.42])
            ax_f1.axis("off")
            ax_f1.imshow(mpimg.imread(str(fig1_p)))
        if fig2_p.exists():
            ax_f2 = fig.add_axes([0.05, 0.04, 0.90, 0.48])
            ax_f2.axis("off")
            ax_f2.imshow(mpimg.imread(str(fig2_p)))
        pdf.savefig(fig)
        plt.close(fig)

        # ================= PAGE 4: Embedded Figures 3 & 4 =================
        fig = plt.figure(figsize=(8.5, 11.0), dpi=200)
        fig.patch.set_facecolor("white")
        fig3_p = reports_dir / "figures" / "fig3_harmonic_tension_fingerprints.png"
        fig4_p = reports_dir / "figures" / "fig4_phrase_markov_vs_llm_trajectories.png"

        if fig3_p.exists():
            ax_f3 = fig.add_axes([0.06, 0.54, 0.88, 0.41])
            ax_f3.axis("off")
            ax_f3.imshow(mpimg.imread(str(fig3_p)))
        if fig4_p.exists():
            ax_f4 = fig.add_axes([0.05, 0.04, 0.90, 0.47])
            ax_f4.axis("off")
            ax_f4.imshow(mpimg.imread(str(fig4_p)))
        pdf.savefig(fig)
        plt.close(fig)

    return out_pdf


def compile_markdown_file_to_pdf(md_path: Path, pdf_path: Path, title_banner: str) -> Path:
    """Render any Markdown report/catalog into a clean, paginated vector PDF document."""
    lines = md_path.read_text(encoding="utf-8").splitlines()
    wrapped_lines: List[str] = []
    for ln in lines:
        if ln.startswith("|"):
            wrapped_lines.append(ln)
        elif len(ln) > 102:
            wrapped_lines.extend(textwrap.wrap(ln, width=102))
        else:
            wrapped_lines.append(ln)

    lines_per_page = 48
    pages = [
        wrapped_lines[i : i + lines_per_page]
        for i in range(0, max(1, len(wrapped_lines)), lines_per_page)
    ]

    with PdfPages(pdf_path) as pdf:
        for p_idx, page_lines in enumerate(pages):
            fig = plt.figure(figsize=(8.5, 11.0), dpi=200)
            fig.patch.set_facecolor("white")

            ax_hdr = fig.add_axes([0.06, 0.92, 0.88, 0.05])
            ax_hdr.set_facecolor("#1E293B")
            ax_hdr.set_xticks([])
            ax_hdr.set_yticks([])
            for sp in ax_hdr.spines.values():
                sp.set_visible(False)
            ax_hdr.text(
                0.02,
                0.35,
                f"{title_banner}  (Page {p_idx + 1} of {len(pages)})",
                color="white",
                fontsize=10.5,
                fontweight="bold",
                transform=ax_hdr.transAxes,
            )

            ax_body = fig.add_axes([0.06, 0.05, 0.88, 0.85])
            ax_body.axis("off")
            y = 0.98
            for raw_ln in page_lines:
                clean_ln = raw_ln.replace("$\\downarrow$", "(down)").replace("$\\to$", "->")
                if clean_ln.startswith("# "):
                    ax_body.text(0.0, y, clean_ln[2:], fontsize=11.5, fontweight="bold", color="#0F172A", family="sans-serif")
                    y -= 0.024
                elif clean_ln.startswith("## "):
                    ax_body.text(0.0, y, clean_ln[3:], fontsize=10.0, fontweight="bold", color="#1E3A8A", family="sans-serif")
                    y -= 0.022
                elif clean_ln.startswith("### "):
                    ax_body.text(0.0, y, clean_ln[4:], fontsize=9.2, fontweight="bold", color="#334155", family="sans-serif")
                    y -= 0.020
                elif clean_ln.startswith("|"):
                    ax_body.text(0.0, y, clean_ln[:112], fontsize=6.8, color="#0F172A", family="monospace")
                    y -= 0.018
                else:
                    ax_body.text(0.0, y, clean_ln, fontsize=8.0, color="#1E293B", family="sans-serif")
                    y -= 0.019
            pdf.savefig(fig)
            plt.close(fig)

    return pdf_path


def compile_all_project_pdfs() -> List[Path]:
    """Generate PDF versions of all reports and artist phrase catalogs."""
    generated: List[Path] = []
    main_pdf = compile_final_research_report_pdf(Path("jazz_lab/reports"))
    generated.append(main_pdf)

    corpus_md = Path("jazz_corpus/CORPUS_AUDIT_REPORT.md")
    if corpus_md.exists():
        c_pdf = compile_markdown_file_to_pdf(
            corpus_md,
            Path("jazz_corpus/CORPUS_AUDIT_REPORT.pdf"),
            "SECTION 1 CORPUS AUDIT REPORT — JAZZ IMPROVISATION RESEARCH",
        )
        generated.append(c_pdf)

    for a_id, a_title in (
        ("01_charlie_parker", "CHARLIE PARKER — EXTRACTED LICK & PHRASE CODEBOOK CATALOG"),
        ("02_dexter_gordon", "DEXTER GORDON — EXTRACTED LICK & PHRASE CODEBOOK CATALOG"),
        ("03_sonny_rollins", "SONNY ROLLINS — EXTRACTED LICK & PHRASE CODEBOOK CATALOG"),
    ):
        cat_md = Path("jazz_lab/outputs") / a_id / "phrase_catalog.md"
        if cat_md.exists():
            cat_pdf = compile_markdown_file_to_pdf(
                cat_md,
                Path("jazz_lab/outputs") / a_id / "phrase_catalog.pdf",
                a_title,
            )
            generated.append(cat_pdf)

    return generated


if __name__ == "__main__":
    paths = compile_all_project_pdfs()
    for p in paths:
        print(f"Compiled PDF: {p.as_posix()} ({p.stat().st_size:,} bytes)")
