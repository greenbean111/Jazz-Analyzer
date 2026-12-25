"""
Standard Jazz Sheet Music PDF Engraver (`sheet_music_pdf.py`).
Renders any `GeneratedSolo` into a publication-grade 5-line staff lead-sheet `.pdf`
following Standard Jazz Notation conventions (Omnibook / Real Book style):
  - Swung eighth notes are engraved as clean, beamed eighth notes (`0.5` beat) grouped by half-bar
    (`Beats 1-2` and `Beats 3-4`), with the swing feel specified in the tempo/style header.
  - Genuine eighth-note triplets (`0.333` beat) are beamed with a `'3'` tuplet numeral.
  - Sixteenth-note double-time runs (`0.25` beat) are engraved with double beams.
  - Both Beat-1 and Beat-3 chord symbols (`Em7b5` and `A7b9`) are engraved above each measure.
  - Explicit `<REST>` events are engraved as standard Whole, Half, Quarter, and Eighth rests.
"""

from __future__ import annotations
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_mpl_cache = Path("jazz_lab/.mplcache").resolve()
_mpl_cache.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(_mpl_cache)

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Ellipse, Polygon, Rectangle
import matplotlib.pyplot as plt
import numpy as np

from jazz_lab.core.representation import GeneratedBar, GeneratedSolo, NoteEvent

# Pitch class (0..11) -> (diatonic_step_in_octave 0..6 [C..B], accidental_str '' | 'b' | '#')
# In jazz lead sheets, flat spelling is standard except F# on G/D/A/E contexts
PC_SPELLINGS_FLAT: Tuple[Tuple[int, str], ...] = (
    (0, ""),   # C
    (1, "b"),  # Db
    (1, ""),   # D
    (2, "b"),  # Eb
    (2, ""),   # E
    (3, ""),   # F
    (3, "#"),  # F#
    (4, ""),   # G
    (5, "b"),  # Ab
    (5, ""),   # A
    (6, "b"),  # Bb
    (6, ""),   # B
)

# Reference diatonic step for E4 (bottom line of treble staff):
# Octave 4: C4=28, D4=29, E4=30, F4=31, G4=32, A4=33, B4=34, C5=35, D5=36, E5=37, F5=38
E4_ABS_STEP = 4 * 7 + 2  # 30


def _midi_to_staff_step_and_acc(midi_pitch: int, chord_root_pc: int) -> Tuple[float, str, int]:
    """
    Convert a MIDI pitch to:
      - `staff_y_units`: vertical position where `0.0` = bottom line `E4`, `1.0` = 2nd line `G4`, ..., `4.0` = top line `F5`
        (so each diatonic step is `0.5` staff spaces).
      - `acc_str`: `""`, `"b"`, or `"#"`
      - `abs_diatonic_step`: integer diatonic step (for intra-bar accidental state tracking)
    """
    p = max(36, min(96, int(midi_pitch)))
    octave = (p // 12) - 1
    pc = p % 12

    # Use C# on A7 / Dmaj contexts if pc == 1 and chord root is A (9) or E (4) or B (11)
    if pc == 1 and chord_root_pc in (4, 9, 11):
        diatonic_in_oct, acc = (0, "#")
    elif pc == 8 and chord_root_pc in (4, 9, 11):
        diatonic_in_oct, acc = (4, "#")
    else:
        diatonic_in_oct, acc = PC_SPELLINGS_FLAT[pc]

    abs_step = octave * 7 + diatonic_in_oct
    staff_y = (abs_step - E4_ABS_STEP) * 0.5
    return staff_y, acc, abs_step


def _draw_treble_clef(ax: plt.Axes, x: float, y_base: float, staff_h: float) -> None:
    """Draw a clean stylized Treble G-Clef symbol at the start of a staff system."""
    # Draw vertical spine + S-curve loop using smooth parametric curve
    t = np.linspace(0, 1, 60)
    # Spine from below bottom line to above top line
    ax.plot(
        [x, x + 0.002],
        [y_base - 0.25 * staff_h, y_base + 1.18 * staff_h],
        color="#0F172A",
        linewidth=1.5,
        zorder=4,
    )
    # G-loop around line 2 (G4 = y_base + 0.25 * staff_h)
    theta = np.linspace(-0.4 * np.pi, 1.45 * np.pi, 45)
    rx = 0.009
    ry = 0.22 * staff_h
    cx = x + 0.001
    cy = y_base + 0.28 * staff_h
    ax.plot(cx + rx * np.cos(theta), cy + ry * np.sin(theta), color="#0F172A", linewidth=1.4, zorder=4)
    # Upper loop above line 4
    theta2 = np.linspace(0.2 * np.pi, 1.3 * np.pi, 30)
    ax.plot(
        x + 0.006 * np.cos(theta2),
        y_base + 0.85 * staff_h + 0.22 * staff_h * np.sin(theta2),
        color="#0F172A",
        linewidth=1.2,
        zorder=4,
    )
    # Bottom terminal dot
    dot = Ellipse((x - 0.004, y_base - 0.25 * staff_h), width=0.006, height=0.10 * staff_h, color="#0F172A", zorder=4)
    ax.add_patch(dot)


def _draw_rest_glyph(ax: plt.Axes, x: float, y_base: float, line_sp: float, dur_beats: float) -> None:
    """Draw standard engraved Whole, Half, Quarter, or Eighth rest glyphs on the 5-line staff."""
    y_mid = y_base + 2.0 * line_sp  # Middle line B4
    if dur_beats >= 3.5:
        # Whole rest hangs below line 4 (D5 = y_base + 3.0 * line_sp)
        rect = Rectangle((x - 0.008, y_base + 2.55 * line_sp), 0.016, 0.45 * line_sp, facecolor="#0F172A", edgecolor="none", zorder=4)
        ax.add_patch(rect)
    elif dur_beats >= 1.75:
        # Half rest sits on middle line 3 (B4 = y_base + 2.0 * line_sp)
        rect = Rectangle((x - 0.008, y_mid), 0.016, 0.45 * line_sp, facecolor="#0F172A", edgecolor="none", zorder=4)
        ax.add_patch(rect)
    elif dur_beats >= 0.85:
        # Quarter rest: classic engraved zig-zag squiggle centered around B4
        xs = [x - 0.003, x + 0.004, x - 0.004, x + 0.003, x - 0.002]
        ys = [
            y_base + 3.1 * line_sp,
            y_base + 2.4 * line_sp,
            y_base + 1.9 * line_sp,
            y_base + 1.3 * line_sp,
            y_base + 0.85 * line_sp,
        ]
        ax.plot(xs, ys, color="#0F172A", linewidth=1.6, solid_capstyle="round", zorder=4)
        if abs(dur_beats - 1.5) < 0.15:
            dot = Ellipse((x + 0.009, y_base + 2.5 * line_sp), width=0.004, height=0.22 * line_sp, color="#0F172A", zorder=4)
            ax.add_patch(dot)
    else:
        # Eighth / Sixteenth rest: diagonal stem + hooked top dot
        ax.plot([x - 0.003, x + 0.003], [y_base + 1.15 * line_sp, y_base + 2.55 * line_sp], color="#0F172A", linewidth=1.3, zorder=4)
        hook = Ellipse((x - 0.002, y_base + 2.45 * line_sp), width=0.006, height=0.32 * line_sp, color="#0F172A", zorder=4)
        ax.add_patch(hook)
        if dur_beats <= 0.30:
            hook2 = Ellipse((x - 0.004, y_base + 1.95 * line_sp), width=0.006, height=0.32 * line_sp, color="#0F172A", zorder=4)
            ax.add_patch(hook2)


def _render_single_measure(
    ax: plt.Axes,
    bar: GeneratedBar,
    x_left: float,
    x_right: float,
    y_base: float,
    line_sp: float,
) -> None:
    """Engrave one 4/4 measure (chord symbols, notes, ledger lines, accidentals, stems, beams, rests)."""
    usable_left = x_left + 0.018
    usable_width = (x_right - x_left) - 0.032

    def beat_to_x(b: float) -> float:
        return usable_left + (max(0.0, min(3.95, float(b))) / 4.0) * usable_width

    # 1. Chord Symbol(s) above the staff
    y_chord = y_base + 6.05 * line_sp
    ax.text(
        beat_to_x(0.0) - 0.005,
        y_chord,
        bar.chord_spec.symbol,
        fontsize=9.0,
        fontweight="bold",
        color="#0F172A",
        family="sans-serif",
    )
    if bar.second_half_chord is not None and bar.second_half_chord.symbol != bar.chord_spec.symbol:
        ax.text(
            beat_to_x(2.0) - 0.005,
            y_chord,
            bar.second_half_chord.symbol,
            fontsize=9.0,
            fontweight="bold",
            color="#0F172A",
            family="sans-serif",
        )

    # 2. First pass: compute coordinates and draw noteheads, ledger lines, accidentals, and rests
    acc_memory: Dict[int, str] = {}
    note_render_info: List[Dict[str, object]] = []

    for ev in bar.events:
        x_pos = beat_to_x(ev.onset_beats)
        if ev.is_rest or ev.pitch_concert_midi is None:
            _draw_rest_glyph(ax, x_pos, y_base, line_sp, ev.duration_beats)
            note_render_info.append({"is_rest": True, "ev": ev, "x": x_pos})
            continue

        active_ch = (
            bar.second_half_chord
            if (ev.onset_beats >= 1.95 and bar.second_half_chord is not None)
            else bar.chord_spec
        )
        staff_y_units, acc_str, abs_step = _midi_to_staff_step_and_acc(int(ev.pitch_concert_midi), active_ch.root_pc)
        y_pos = y_base + staff_y_units * line_sp

        # Draw ledger lines below E4 (staff_y_units <= -1.0) or above F5 (staff_y_units >= 5.0)
        if staff_y_units <= -1.0:
            lvl = -1.0
            while lvl >= staff_y_units - 0.05:
                ly = y_base + lvl * line_sp
                ax.plot([x_pos - 0.009, x_pos + 0.009], [ly, ly], color="#0F172A", linewidth=0.85, zorder=3)
                lvl -= 1.0
        elif staff_y_units >= 5.0:
            lvl = 5.0
            while lvl <= staff_y_units + 0.05:
                ly = y_base + lvl * line_sp
                ax.plot([x_pos - 0.009, x_pos + 0.009], [ly, ly], color="#0F172A", linewidth=0.85, zorder=3)
                lvl += 1.0

        # Draw accidental if changed within this measure at this diatonic step
        prev_acc = acc_memory.get(abs_step, "")
        if acc_str != prev_acc:
            acc_memory[abs_step] = acc_str
            disp_acc = "b" if acc_str == "b" else ("#" if acc_str == "#" else "n")
            if disp_acc == "b":
                ax.text(x_pos - 0.012, y_pos - 0.25 * line_sp, "♭", fontsize=8.5, fontweight="bold", color="#0F172A", zorder=5)
            elif disp_acc == "#":
                ax.text(x_pos - 0.012, y_pos - 0.30 * line_sp, "♯", fontsize=8.0, fontweight="bold", color="#0F172A", zorder=5)
            elif disp_acc == "n" and prev_acc != "":
                ax.text(x_pos - 0.012, y_pos - 0.28 * line_sp, "♮", fontsize=8.0, color="#0F172A", zorder=5)

        # Draw Notehead (open for >= 2.0 beats, filled black for < 2.0 beats)
        is_open = ev.duration_beats >= 1.85
        nh = Ellipse(
            (x_pos, y_pos),
            width=0.0105,
            height=0.72 * line_sp,
            angle=18.0,
            facecolor="white" if is_open else "#0F172A",
            edgecolor="#0F172A",
            linewidth=1.2 if is_open else 0.5,
            zorder=5,
        )
        ax.add_patch(nh)

        # Draw augmentation dot for dotted durations (0.75, 1.5, 3.0 beats)
        if any(abs(ev.duration_beats - d_val) < 0.08 for d_val in (0.75, 1.5, 3.0)):
            dot_y = y_pos + (0.25 * line_sp if abs(staff_y_units % 1.0) < 0.1 else 0.0)
            dot = Ellipse((x_pos + 0.0085, dot_y), width=0.0035, height=0.22 * line_sp, color="#0F172A", zorder=5)
            ax.add_patch(dot)

        note_render_info.append({
            "is_rest": False,
            "ev": ev,
            "x": x_pos,
            "y": y_pos,
            "staff_y_units": staff_y_units,
        })

    # 3. Group sub-beat notes (< 0.90 beats) into clean beam groups:
    #    - Split at half-bar boundary: Beats [0, 2.0) vs Beats [2.0, 4.0)
    #    - Split whenever switching between triplets (0.333) and duple eighths/sixteenths (0.50/0.25)
    #    - Cap each triplet beam group at 3 notes (1 beat)
    groups: List[List[Dict[str, object]]] = []
    cur_group: List[Dict[str, object]] = []
    cur_half = -1
    cur_trip = False

    for info in note_render_info:
        if info["is_rest"]:
            if cur_group:
                groups.append(cur_group)
                cur_group = []
            continue
        ev_obj: NoteEvent = info["ev"]  # type: ignore
        half_idx = 0 if ev_obj.onset_beats < 1.95 else 1
        is_trip = bool(ev_obj.is_triplet)
        if ev_obj.duration_beats < 0.90:
            if cur_group and (
                half_idx != cur_half
                or is_trip != cur_trip
                or (cur_trip and len(cur_group) >= 3)
            ):
                groups.append(cur_group)
                cur_group = []
            cur_group.append(info)
            cur_half = half_idx
            cur_trip = is_trip
        else:
            if cur_group:
                groups.append(cur_group)
                cur_group = []
            groups.append([info])
    if cur_group:
        groups.append(cur_group)

    # 4. Draw stems, beams, flags, and triplet numerals
    stem_len = 2.35 * line_sp
    nh_half_w = 0.0046

    for grp in groups:
        if len(grp) == 1:
            info = grp[0]
            ev_obj = info["ev"]  # type: ignore
            if ev_obj.duration_beats >= 3.5:
                continue  # Whole note has no stem
            x_n = float(info["x"])
            y_n = float(info["y"])
            sy = float(info["staff_y_units"])
            stem_up = sy < 2.0
            sx = x_n + nh_half_w if stem_up else x_n - nh_half_w
            sy_end = y_n + stem_len if stem_up else y_n - stem_len
            ax.plot([sx, sx], [y_n, sy_end], color="#0F172A", linewidth=1.0, zorder=4)

            # If standalone eighth or sixteenth note, draw flag
            if ev_obj.duration_beats < 0.90:
                fy_dir = -0.75 * line_sp if stem_up else +0.75 * line_sp
                ax.plot([sx, sx + 0.007], [sy_end, sy_end + fy_dir], color="#0F172A", linewidth=1.4, zorder=4)
                if ev_obj.duration_beats <= 0.30:
                    ax.plot(
                        [sx, sx + 0.007],
                        [sy_end + 0.45 * fy_dir, sy_end + 1.45 * fy_dir],
                        color="#0F172A",
                        linewidth=1.4,
                        zorder=4,
                    )
        else:
            # Multi-note beamed group (Standard Jazz Beamed Eighths / Triplets / Sixteenths)
            avg_sy = sum(float(inf["staff_y_units"]) for inf in grp) / len(grp)
            stem_up = avg_sy < 2.1
            s_xs: List[float] = []
            y_notes: List[float] = []
            for inf in grp:
                xn = float(inf["x"])
                yn = float(inf["y"])
                s_xs.append(xn + nh_half_w if stem_up else xn - nh_half_w)
                y_notes.append(yn)

            # Compute beam line endpoints with gentle slope clamp
            if stem_up:
                y0_raw = max(y_notes[0] + stem_len, max(y_notes) + 1.85 * line_sp)
                y1_raw = max(y_notes[-1] + stem_len, max(y_notes) + 1.85 * line_sp)
            else:
                y0_raw = min(y_notes[0] - stem_len, min(y_notes) - 1.85 * line_sp)
                y1_raw = min(y_notes[-1] - stem_len, min(y_notes) - 1.85 * line_sp)

            slope_diff = max(-0.65 * line_sp, min(0.65 * line_sp, y1_raw - y0_raw))
            y_beam_start = y0_raw
            y_beam_end = y0_raw + slope_diff
            dx_total = max(1e-5, s_xs[-1] - s_xs[0])

            beam_ys: List[float] = []
            for sx, yn in zip(s_xs, y_notes):
                by = y_beam_start + ((sx - s_xs[0]) / dx_total) * (y_beam_end - y_beam_start)
                beam_ys.append(by)
                ax.plot([sx, sx], [yn, by], color="#0F172A", linewidth=1.0, zorder=4)

            # Primary eighth-note beam
            ax.plot([s_xs[0], s_xs[-1]], [y_beam_start, y_beam_end], color="#0F172A", linewidth=2.6, zorder=5)

            # Secondary beam for 16th notes
            beam2_offset = -0.42 * line_sp if stem_up else +0.42 * line_sp
            for i_n in range(len(grp) - 1):
                ev_cur: NoteEvent = grp[i_n]["ev"]  # type: ignore
                ev_nxt: NoteEvent = grp[i_n + 1]["ev"]  # type: ignore
                if ev_cur.duration_beats <= 0.28 and ev_nxt.duration_beats <= 0.28:
                    ax.plot(
                        [s_xs[i_n], s_xs[i_n + 1]],
                        [beam_ys[i_n] + beam2_offset, beam_ys[i_n + 1] + beam2_offset],
                        color="#0F172A",
                        linewidth=2.2,
                        zorder=5,
                    )

            # Triplet '3' numeral if group contains triplet durations (0.333 beat)
            if any(inf["ev"].is_triplet for inf in grp):  # type: ignore
                mid_x = 0.5 * (s_xs[0] + s_xs[-1])
                mid_y = 0.5 * (y_beam_start + y_beam_end) + (0.45 * line_sp if stem_up else -0.85 * line_sp)
                ax.text(
                    mid_x,
                    mid_y,
                    "3",
                    fontsize=7.5,
                    fontweight="bold",
                    fontstyle="italic",
                    ha="center",
                    color="#0F172A",
                    zorder=6,
                )

    # 5. Subtle source/provenance label below measure
    if bar.historical_citation:
        short_cite = bar.historical_citation.split("|")[0].strip()[:34]
        ax.text(
            x_left + 0.006,
            y_base - 3.15 * line_sp,
            short_cite,
            fontsize=5.6,
            color="#64748B",
            fontstyle="italic",
        )


def export_solo_to_standard_notation_pdf(
    solo: GeneratedSolo,
    out_pdf_path: Path,
    bars_per_system: int = 4,
    systems_per_page: int = 8,
) -> Path:
    """
    Render a `GeneratedSolo` into a publication-grade Standard Jazz Notation `.pdf` lead sheet
    (where swung eighth notes are engraved as clean beamed eighth notes and the swing style is
    specified in the header, matching the Charlie Parker Omnibook & Real Book convention).
    """
    out_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    total_bars = len(solo.bars)
    bars_per_page = bars_per_system * systems_per_page
    num_pages = max(1, (total_bars + bars_per_page - 1) // bars_per_page)

    with PdfPages(out_pdf_path) as pdf:
        for page_idx in range(num_pages):
            fig = plt.figure(figsize=(8.5, 11.0), dpi=200)
            fig.patch.set_facecolor("white")

            ax = fig.add_axes([0.04, 0.03, 0.92, 0.94])
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.0)
            ax.axis("off")

            # Lead-Sheet Header on Page 1
            if page_idx == 0:
                ax.text(
                    0.50,
                    0.968,
                    f"{solo.title.upper()} — {solo.artist_name.upper()} STYLE SOLO",
                    fontsize=13.5,
                    fontweight="bold",
                    ha="center",
                    color="#0F172A",
                    family="sans-serif",
                )
                ax.text(
                    0.50,
                    0.944,
                    f"{solo.model_name}  |  Standard Jazz Lead Sheet (Concert Pitch)",
                    fontsize=7.8,
                    ha="center",
                    color="#334155",
                    family="sans-serif",
                )
                # Jazz Swing Style & Tempo Markings (left side above System 1)
                ax.text(
                    0.02,
                    0.916,
                    f"Medium / Fast Swing (Quarter = {int(solo.tempo_bpm)} BPM) — Eighth Notes Swung (Standard Jazz Notation: 8th Notes = Swung)",
                    fontsize=8.2,
                    fontweight="bold",
                    fontstyle="italic",
                    color="#0F172A",
                )
                top_system_y = 0.835
                system_step_y = 0.104
            else:
                ax.text(
                    0.50,
                    0.965,
                    f"{solo.title.upper()} — {solo.artist_name} ({solo.model_id}) — Page {page_idx + 1}",
                    fontsize=11.0,
                    fontweight="bold",
                    ha="center",
                    color="#0F172A",
                )
                top_system_y = 0.865
                system_step_y = 0.108

            line_sp = 0.0066  # Vertical spacing between adjacent staff lines
            staff_h = 4.0 * line_sp

            page_bars = solo.bars[page_idx * bars_per_page : (page_idx + 1) * bars_per_page]
            num_systems = (len(page_bars) + bars_per_system - 1) // bars_per_system

            for sys_idx in range(num_systems):
                y_base = top_system_y - sys_idx * system_step_y
                sys_bars = page_bars[sys_idx * bars_per_system : (sys_idx + 1) * bars_per_system]
                if not sys_bars:
                    continue

                x_sys_left = 0.02
                x_sys_right = 0.98

                # Draw the 5 horizontal staff lines
                for l_i in range(5):
                    ly = y_base + l_i * line_sp
                    ax.plot([x_sys_left, x_sys_right], [ly, ly], color="#334155", linewidth=0.75, zorder=2)

                # Left system barline + Treble Clef
                ax.plot([x_sys_left, x_sys_left], [y_base, y_base + staff_h], color="#0F172A", linewidth=1.2, zorder=3)
                _draw_treble_clef(ax, x_sys_left + 0.016, y_base, staff_h)

                # Measure number above left edge of system (+ Chorus Marker every 12 bars on Blues!)
                first_bar_num = sys_bars[0].bar_index
                ax.text(
                    x_sys_left,
                    y_base + staff_h + 0.008,
                    f"{first_bar_num}",
                    fontsize=7.2,
                    fontweight="bold",
                    fontstyle="italic",
                    color="#475569",
                )
                if (first_bar_num - 1) % 12 == 0 and total_bars % 12 == 0:
                    chorus_num = ((first_bar_num - 1) // 12) + 1
                    ax.text(
                        x_sys_left,
                        y_base + 7.45 * line_sp,
                        f"[CHORUS {chorus_num}]",
                        fontsize=7.6,
                        fontweight="bold",
                        color="#1E3A8A",
                    )

                # Time Signature 4/4 on System 1 of Page 1
                if page_idx == 0 and sys_idx == 0:
                    ax.text(x_sys_left + 0.036, y_base + 2.15 * line_sp, "4", fontsize=10.5, fontweight="bold", ha="center", color="#0F172A")
                    ax.text(x_sys_left + 0.036, y_base + 0.15 * line_sp, "4", fontsize=10.5, fontweight="bold", ha="center", color="#0F172A")
                    bars_start_x = x_sys_left + 0.052
                else:
                    bars_start_x = x_sys_left + 0.034

                bar_w = (x_sys_right - bars_start_x) / float(bars_per_system)

                for b_local_idx, bar_obj in enumerate(sys_bars):
                    bx0 = bars_start_x + b_local_idx * bar_w
                    bx1 = bx0 + bar_w
                    _render_single_measure(ax, bar_obj, bx0, bx1, y_base, line_sp)

                    # Right barline of measure
                    is_final_bar = (page_idx == num_pages - 1) and (sys_idx == num_systems - 1) and (b_local_idx == len(sys_bars) - 1)
                    if is_final_bar:
                        # Double final barline
                        ax.plot([bx1 - 0.004, bx1 - 0.004], [y_base, y_base + staff_h], color="#0F172A", linewidth=0.9, zorder=3)
                        ax.plot([bx1, bx1], [y_base, y_base + staff_h], color="#0F172A", linewidth=2.2, zorder=3)
                    else:
                        ax.plot([bx1, bx1], [y_base, y_base + staff_h], color="#0F172A", linewidth=1.0, zorder=3)

            pdf.savefig(fig)
            plt.close(fig)

    return out_pdf_path
