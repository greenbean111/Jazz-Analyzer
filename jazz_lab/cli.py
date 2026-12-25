"""
Master CLI & Experiment Orchestrator (`cli.py`) for `jazz_lab`.
Trains, checkpoints, benchmarks, and exports all 7 models (`1A` through `3`) in strict single-artist
isolation for:
  - Pilot #1: Charlie Parker (`01_charlie_parker`)
  - Pilot #2: Dexter Gordon (`02_dexter_gordon`)
  - Pilot #3: Sonny Rollins (`03_sonny_rollins`)
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
from typing import Dict, List, Tuple

from jazz_lab.core.gold_corpus_loader import load_artist_corpus
from jazz_lab.core.harmony import STANDARD_TEST_CHARTS, load_canonical_chart
from jazz_lab.core.phrase_segmenter import segment_corpus
from jazz_lab.core.representation import GeneratedSolo
from jazz_lab.dictionary.catalog_exporter import export_artist_phrase_catalog
from jazz_lab.dictionary.mbpe_tokenizer import MusicalBPETokenizer
from jazz_lab.dictionary.phrase_codebook import ArtistPhraseCodebook
from jazz_lab.evaluation.artist_stylometry import compute_artist_stylometry_profile
from jazz_lab.evaluation.benchmark_models import (
    benchmark_model_on_heldout,
    split_train_and_heldout,
)
from jazz_lab.evaluation.pdf_report_compiler import (
    compile_all_project_pdfs,
    compile_markdown_file_to_pdf,
)
from jazz_lab.evaluation.report_generator import (
    generate_all_figures,
    generate_final_research_report,
)
from jazz_lab.export.leadsheet_xml import export_solo_to_musicxml
from jazz_lab.export.sheet_music_pdf import export_solo_to_standard_notation_pdf
from jazz_lab.export.swing_midi import export_solo_to_swing_midi
from jazz_lab.models.base_model import BaseJazzModel
from jazz_lab.models.ensemble_hybrid import NeuroSymbolicHybridModel
from jazz_lab.models.llm_cell_tokens import CellTokenTransformerModel
from jazz_lab.models.llm_phrase_tokens import PhraseTokenTransformerModel
from jazz_lab.models.markov_cell import SubBarCellMarkovModel
from jazz_lab.models.markov_hierarchical import CoupledHierarchicalMarkovModel
from jazz_lab.models.markov_note import BiDirectionalNoteMarkovModel
from jazz_lab.models.markov_phrase import WholePhraseMarkovModel

ARTIST_CONFIG_FILES = {
    "01_charlie_parker": Path("jazz_lab/config/charlie_parker.json"),
    "02_dexter_gordon": Path("jazz_lab/config/dexter_gordon.json"),
    "03_sonny_rollins": Path("jazz_lab/config/sonny_rollins.json"),
}


def run_artist_pipeline(
    artist_id: str,
    corpus_root: Path = Path("jazz_corpus"),
    lab_root: Path = Path("jazz_lab"),
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, object], List[str], Dict[str, GeneratedSolo]]:
    """Execute full single-artist training, 7-model benchmarking, stylometry, and solo exports."""
    t0 = time.time()
    cfg_path = ARTIST_CONFIG_FILES[artist_id]
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    artist_name = str(cfg["artist_name"])
    print(f"\n==================================================================")
    print(f"  TRAINING & BENCHMARKING ISOLATED ARTIST: {artist_name} ({artist_id})")
    print(f"==================================================================")

    tier2_w = float((cfg.get("tier_weights") or {}).get("tier2_verified_pdf", 0.30))
    solos = load_artist_corpus(artist_id, corpus_root=corpus_root, include_tier2=True, tier2_weight=tier2_w)
    segment_corpus(solos)

    t1_count = sum(1 for s in solos if s.source_tier == 1)
    t2_count = sum(1 for s in solos if s.source_tier == 2)
    tot_cells = sum(len(s.cells) for s in solos)
    tot_phrases = sum(len(s.phrases) for s in solos)
    print(f"  Loaded {len(solos)} solos ({t1_count} Tier-1 Gold, {t2_count} Tier-2 Verified PDF)")
    print(f"  Segmented into {tot_cells} 2-beat CellUnits and {tot_phrases} multi-bar PhraseUnits.")

    # Compute 14-metric mathematical stylometry profile
    stylometry = compute_artist_stylometry_profile(cfg, solos)
    target_rest_pct = float(stylometry["rest_duty_cycle_pct"])

    # Fit shared single-artist mBPE Tokenizer & Phrase Codebook
    out_artist_dir = lab_root / "outputs" / artist_id
    ckpt_artist_dir = lab_root / "checkpoints" / artist_id
    out_artist_dir.mkdir(parents=True, exist_ok=True)
    ckpt_artist_dir.mkdir(parents=True, exist_ok=True)

    train_solos, heldout_solos = split_train_and_heldout(solos, heldout_ratio=0.15)
    gold_measures = [m for s in solos if s.source_tier == 1 for m in s.measures if not m.is_uncertain_skip]

    tokenizer = MusicalBPETokenizer(vocab_size=384, num_bpe_merges=96).fit(train_solos)
    codebook = ArtistPhraseCodebook(max_archetypes=96).fit(train_solos)

    catalog_path = export_artist_phrase_catalog(
        artist_id=artist_id,
        artist_name=artist_name,
        solos=solos,
        tokenizer=tokenizer,
        codebook=codebook,
        output_dir=out_artist_dir,
    )
    catalog_pdf_path = compile_markdown_file_to_pdf(
        catalog_path,
        out_artist_dir / "phrase_catalog.pdf",
        f"{artist_name.upper()} — EXTRACTED LICK & PHRASE CODEBOOK CATALOG",
    )
    exported_files: List[str] = [catalog_pdf_path.as_posix(), catalog_path.as_posix()]

    # Train all 7 models strictly on `train_solos` for held-out evaluation
    m1a = BiDirectionalNoteMarkovModel(cfg, max_order=3, num_rollouts=16).fit(train_solos)
    m1b = SubBarCellMarkovModel(cfg, tokenizer=tokenizer).fit(train_solos)
    m1c = WholePhraseMarkovModel(cfg, codebook=codebook).fit(train_solos)
    m1d = CoupledHierarchicalMarkovModel(cfg, codebook=codebook).fit(train_solos)
    m2a = CellTokenTransformerModel(cfg, tokenizer=tokenizer, d_model=64, n_heads=4, epochs=12).fit(train_solos)
    m2b = PhraseTokenTransformerModel(cfg, codebook=codebook, d_model=64, n_heads=4, epochs=14).fit(train_solos)
    m3 = NeuroSymbolicHybridModel(cfg, model_1d=m1d, model_2a=m2a, model_2b=m2b, beam_width=8).fit(train_solos)

    models_list: List[BaseJazzModel] = [m1a, m1b, m1c, m1d, m2a, m2b, m3]
    benchmark_results: Dict[str, Dict[str, float]] = {}

    for model in models_list:
        ckpt_file = ckpt_artist_dir / f"{model.model_id}.pkl"
        model.save(ckpt_file)
        metrics = benchmark_model_on_heldout(
            model=model,
            heldout_solos=heldout_solos,
            artist_gold_measures=gold_measures,
            target_rest_ratio_pct=target_rest_pct,
        )
        benchmark_results[model.model_id] = metrics
        print(
            f"  [{model.model_id:24s}] HC={metrics['hc_strong_pct']:5.1f}% | "
            f"GT={metrics['gt_cadence_pct']:5.1f}% | KL_iv={metrics['kl_interval']:.3f} | "
            f"VL={metrics['voice_leading_smooth_pct']:5.1f}% | Fidelity={metrics['composite_fidelity_score']:5.2f}"
        )

    # Export concrete solos across signature progressions (with Standard Jazz Notation PDF + Swing MIDI + MusicXML)
    if artist_id == "01_charlie_parker":
        sig_titles = ["Confirmation", "Blues for Alice", "Ornithology"]
    else:
        sig_titles = list(cfg.get("signature_progressions") or ["Confirmation"])[:2]
        if "Confirmation" not in sig_titles:
            sig_titles.append("Confirmation")

    sample_solos_by_model: Dict[str, GeneratedSolo] = {}
    for tune_idx, tune_title in enumerate(sig_titles):
        chart_info = load_canonical_chart(tune_title, corpus_root=corpus_root)
        chords = list(chart_info["chords"])
        bpm = float(chart_info.get("bpm", 180.0))
        safe_tune = tune_title.lower().replace(" ", "_").replace(".", "")

        # For Charlie Parker, export all 7 upgraded V2 models on Confirmation & Blues for Alice!
        export_models = models_list if (artist_id == "01_charlie_parker" or tune_idx == 0) else [m1d, m2a, m2b, m3]
        for model in export_models:
            gen_solo = model.generate(chords, title=tune_title, bpm=bpm, seed=42 + tune_idx * 10)
            if tune_idx == 0:
                sample_solos_by_model[model.model_id] = gen_solo
            pdf_path = export_solo_to_standard_notation_pdf(
                gen_solo, out_artist_dir / f"{safe_tune}__{model.model_id}.pdf"
            )
            mid_path = export_solo_to_swing_midi(
                gen_solo, cfg, out_artist_dir / f"{safe_tune}__{model.model_id}.mid"
            )
            xml_path = export_solo_to_musicxml(
                gen_solo, out_artist_dir / f"{safe_tune}__{model.model_id}.musicxml"
            )
            exported_files.append(pdf_path.as_posix())
            exported_files.append(mid_path.as_posix())
            exported_files.append(xml_path.as_posix())

    elapsed = time.time() - t0
    print(f"  Completed {artist_name} in {elapsed:.1f}s ({len(exported_files)} files exported).")
    return benchmark_results, stylometry, exported_files, sample_solos_by_model


def run_all_pipeline(corpus_root: Path = Path("jazz_corpus"), lab_root: Path = Path("jazz_lab")) -> None:
    benchmark_by_artist: Dict[str, Dict[str, Dict[str, float]]] = {}
    stylometry_by_artist: Dict[str, Dict[str, object]] = {}
    exported_by_artist: Dict[str, List[str]] = {}
    parker_sample_solos: Dict[str, GeneratedSolo] = {}

    for artist_id in ("01_charlie_parker", "02_dexter_gordon", "03_sonny_rollins"):
        b_res, s_res, exp_files, samp_solos = run_artist_pipeline(
            artist_id, corpus_root=corpus_root, lab_root=lab_root
        )
        benchmark_by_artist[artist_id] = b_res
        stylometry_by_artist[artist_id] = s_res
        exported_by_artist[artist_id] = exp_files
        if artist_id == "01_charlie_parker":
            parker_sample_solos = samp_solos

    reports_dir = lab_root / "reports"
    figures_dir = reports_dir / "figures"
    fig_paths = generate_all_figures(
        benchmark_by_artist=benchmark_by_artist,
        stylometry_by_artist=stylometry_by_artist,
        sample_solos_by_model=parker_sample_solos,
        figures_dir=figures_dir,
    )
    report_path = generate_final_research_report(
        benchmark_by_artist=benchmark_by_artist,
        stylometry_by_artist=stylometry_by_artist,
        exported_files_by_artist=exported_by_artist,
        figures_paths=fig_paths,
        reports_dir=reports_dir,
    )
    pdf_reports = compile_all_project_pdfs()
    print(f"\n==================================================================")
    print(f"  ALL 3 ARTISTS & 7 MODELS COMPLETE!")
    print(f"  Final PDF Report: {(reports_dir / 'FINAL_RESEARCH_REPORT.pdf').as_posix()}")
    print(f"==================================================================")


def reexport_all_pdfs(corpus_root: Path = Path("jazz_corpus"), lab_root: Path = Path("jazz_lab")) -> None:
    """Re-engrave all Standard Jazz Notation PDF lead sheets directly from saved model checkpoints."""
    import pickle

    for artist_id, cfg_path in ARTIST_CONFIG_FILES.items():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        out_artist_dir = lab_root / "outputs" / artist_id
        ckpt_artist_dir = lab_root / "checkpoints" / artist_id
        models_list: List[BaseJazzModel] = []
        for mid in (
            "1A_markov_note",
            "1B_markov_cell",
            "1C_markov_phrase",
            "1D_markov_hierarchical",
            "2A_llm_cell",
            "2B_llm_phrase",
            "3_neuro_symbolic_hybrid",
        ):
            ckpt_file = ckpt_artist_dir / f"{mid}.pkl"
            if ckpt_file.exists():
                with ckpt_file.open("rb") as fh:
                    models_list.append(pickle.load(fh))

        if artist_id == "01_charlie_parker":
            sig_titles = ["Confirmation", "Blues for Alice", "Ornithology"]
        else:
            sig_titles = list(cfg.get("signature_progressions") or ["Confirmation"])[:2]
            if "Confirmation" not in sig_titles:
                sig_titles.append("Confirmation")

        for tune_idx, tune_title in enumerate(sig_titles):
            chart_info = load_canonical_chart(tune_title, corpus_root=corpus_root)
            chords = list(chart_info["chords"])
            bpm = float(chart_info.get("bpm", 180.0))
            safe_tune = tune_title.lower().replace(" ", "_").replace(".", "")
            export_models = models_list if (artist_id == "01_charlie_parker" or tune_idx == 0) else [m for m in models_list if m.model_id in ("1D_markov_hierarchical", "2A_llm_cell", "2B_llm_phrase", "3_neuro_symbolic_hybrid")]
            for model in export_models:
                gen_solo = model.generate(chords, title=tune_title, bpm=bpm, seed=42 + tune_idx * 10)
                export_solo_to_standard_notation_pdf(
                    gen_solo, out_artist_dir / f"{safe_tune}__{model.model_id}.pdf"
                )
                export_solo_to_swing_midi(
                    gen_solo, cfg, out_artist_dir / f"{safe_tune}__{model.model_id}.mid"
                )
                export_solo_to_musicxml(
                    gen_solo, out_artist_dir / f"{safe_tune}__{model.model_id}.musicxml"
                )
        print(f"  Re-exported Standard Jazz Notation PDFs + Swung MIDIs for {artist_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="jazz_lab: Multi-Paradigm Jazz Improvisation CLI")
    parser.add_argument("command", choices=["run-all", "train-artist", "reexport-pdfs"], default="run-all", nargs="?")
    parser.add_argument("--artist", default="01_charlie_parker")
    args = parser.parse_args()

    if args.command == "train-artist":
        run_artist_pipeline(args.artist)
    elif args.command == "reexport-pdfs":
        reexport_all_pdfs()
    else:
        run_all_pipeline()


if __name__ == "__main__":
    main()
