"""
Automated Unit Test Suite (`test_suite.py`) for `jazz_lab`.
Verifies:
  1. Functional Harmony Parser & Chord-Relative Degree Adaptation (`3 <-> b3`, `7 <-> b7`, `5 <-> b5`)
  2. Explicit `<REST>` Preservation in `NoteEvent`, `CellUnit`, and `PhraseUnit`
  3. Chromatic Enclosure & Boundary Voice-Leading Stitching
  4. Musical Byte-Pair Encoding (`MusicalBPETokenizer`) & `ArtistPhraseCodebook`
  5. End-to-end training & generation across all 7 Models (`1A`, `1B`, `1C`, `1D`, `2A`, `2B`, `3`)
  6. MusicXML & Swing Binary MIDI (`.mid`) Export Integrity
"""

from __future__ import annotations
import json
from pathlib import Path
import tempfile
import unittest

from jazz_lab.core.harmony import (
    adapt_rel_pc_to_chord,
    build_harmonic_contexts,
    parse_chord_symbol,
)
from jazz_lab.core.phrase_segmenter import segment_corpus
from jazz_lab.core.representation import (
    MeasureStream,
    NoteEvent,
    SoloDocument,
)
from jazz_lab.core.voice_leading import build_chromatic_enclosure, stitch_phrase_boundary
from jazz_lab.dictionary.mbpe_tokenizer import MusicalBPETokenizer
from jazz_lab.dictionary.phrase_codebook import ArtistPhraseCodebook
from jazz_lab.export.leadsheet_xml import export_solo_to_musicxml
from jazz_lab.export.sheet_music_pdf import export_solo_to_standard_notation_pdf
from jazz_lab.export.swing_midi import export_solo_to_swing_midi
from jazz_lab.models.ensemble_hybrid import NeuroSymbolicHybridModel
from jazz_lab.models.llm_cell_tokens import CellTokenTransformerModel
from jazz_lab.models.llm_phrase_tokens import PhraseTokenTransformerModel
from jazz_lab.models.markov_cell import SubBarCellMarkovModel
from jazz_lab.models.markov_hierarchical import CoupledHierarchicalMarkovModel
from jazz_lab.models.markov_note import BiDirectionalNoteMarkovModel
from jazz_lab.models.markov_phrase import WholePhraseMarkovModel


def _make_synthetic_solo(solo_id: str = "synth_1") -> SoloDocument:
    chords = ["Dm7", "G7", "Cmaj7", "A7b9", "Dm7", "G7", "Cmaj7", "Cmaj7"] * 2
    h_ctxs = build_harmonic_contexts(chords)
    measures = []
    for idx, h_ctx in enumerate(h_ctxs):
        ch = h_ctx.active_chord
        if idx % 2 == 0:
            # Bar with leading eighth rest + bebop line
            evs = [
                NoteEvent(0.0, 0.5, is_rest=True),
                NoteEvent(0.5, 0.5, is_rest=False, pitch_concert_midi=62, rel_pc=ch.pitch_to_rel_pc(62), interval_from_prev=2),
                NoteEvent(1.0, 0.5, is_rest=False, pitch_concert_midi=64, rel_pc=ch.pitch_to_rel_pc(64), interval_from_prev=2),
                NoteEvent(1.5, 0.5, is_rest=False, pitch_concert_midi=65, rel_pc=ch.pitch_to_rel_pc(65), interval_from_prev=1),
                NoteEvent(2.0, 1.0, is_rest=False, pitch_concert_midi=67, rel_pc=ch.pitch_to_rel_pc(67), interval_from_prev=2),
                NoteEvent(3.0, 1.0, is_rest=True),
            ]
        else:
            evs = [
                NoteEvent(0.0, 1.0, is_rest=False, pitch_concert_midi=65, rel_pc=ch.pitch_to_rel_pc(65), interval_from_prev=-2),
                NoteEvent(1.0, 1.0, is_rest=False, pitch_concert_midi=64, rel_pc=ch.pitch_to_rel_pc(64), interval_from_prev=-1),
                NoteEvent(2.0, 1.0, is_rest=False, pitch_concert_midi=60, rel_pc=ch.pitch_to_rel_pc(60), interval_from_prev=-4),
                NoteEvent(3.0, 1.0, is_rest=True),
            ]
        measures.append(
            MeasureStream(
                bar_number=idx + 1,
                chord_symbol=ch.symbol,
                chord_spec=ch,
                harmonic_context=h_ctx,
                events=evs,
                certainty=1.0,
                is_uncertain_skip=False,
                source_tier=1,
                tier_weight=1.0,
                source_citation=f"Synth ({idx+1})",
            )
        )
    solo = SoloDocument(
        solo_id=solo_id,
        artist_id="01_charlie_parker",
        title="Synth Confirmation",
        source_type="weimar_db",
        source_tier=1,
        tier_weight=1.0,
        tempo_bpm=180.0,
        swing_bur=1.48,
        measures=measures,
    )
    segment_corpus([solo])
    return solo


class JazzLabTestSuite(unittest.TestCase):
    def test_harmony_parsing_and_adaptation(self) -> None:
        dm7 = parse_chord_symbol("Dm7")
        self.assertEqual(dm7.root_pc, 2)
        self.assertEqual(dm7.quality_family, "MIN")
        self.assertEqual(dm7.guide_tones_rel, (3, 10))

        fsharp_hdim = parse_chord_symbol("F#m7b5")
        self.assertEqual(fsharp_hdim.root_pc, 6)
        self.assertEqual(fsharp_hdim.quality_family, "HDIM")

        # Adapting major 3rd (4) onto MIN chord -> minor 3rd (3)
        self.assertEqual(adapt_rel_pc_to_chord(4, dm7), 3)
        # Adapting perfect 5th (7) onto HDIM chord -> flat 5th (6)
        self.assertEqual(adapt_rel_pc_to_chord(7, fsharp_hdim), 6)

    def test_explicit_rest_preservation_and_segmentation(self) -> None:
        solo = _make_synthetic_solo()
        self.assertGreater(len(solo.cells), 8)
        self.assertGreater(len(solo.phrases), 2)
        total_rests = sum(len(m.rest_events) for m in solo.measures)
        self.assertGreater(total_rests, 8)

    def test_enclosure_and_boundary_stitching(self) -> None:
        g7 = parse_chord_symbol("G7")
        encl = build_chromatic_enclosure(target_midi=64, active_chord=g7, start_beat=3.0, duration_beats=1.0)
        self.assertEqual(len(encl), 2)
        self.assertEqual(encl[-1].pitch_concert_midi, 63)  # half step below 64

        prev_evs = [
            NoteEvent(0.0, 3.5, is_rest=False, pitch_concert_midi=55, rel_pc=0),
            NoteEvent(3.5, 0.5, is_rest=False, pitch_concert_midi=55, rel_pc=0),
        ]
        stitched = stitch_phrase_boundary(prev_evs, g7, next_first_midi=64)
        self.assertEqual(len(stitched), 2)
        self.assertEqual(stitched[-1].pitch_concert_midi, 63)

    def test_all_7_models_and_exporters(self) -> None:
        cfg = json.loads(Path("jazz_lab/config/charlie_parker.json").read_text(encoding="utf-8"))
        solos = [_make_synthetic_solo("s1"), _make_synthetic_solo("s2")]
        tokenizer = MusicalBPETokenizer(vocab_size=64, num_bpe_merges=16).fit(solos)
        codebook = ArtistPhraseCodebook(max_archetypes=32).fit(solos)

        chart = ["Dm7", "G7", "Cmaj7", "A7b9"]
        m1a = BiDirectionalNoteMarkovModel(cfg, num_rollouts=4).fit(solos)
        m1b = SubBarCellMarkovModel(cfg, tokenizer=tokenizer).fit(solos)
        m1c = WholePhraseMarkovModel(cfg, codebook=codebook).fit(solos)
        m1d = CoupledHierarchicalMarkovModel(cfg, codebook=codebook).fit(solos)
        m2a = CellTokenTransformerModel(cfg, tokenizer=tokenizer, d_model=32, n_heads=2, n_layers=2, epochs=2).fit(solos)
        m2b = PhraseTokenTransformerModel(cfg, codebook=codebook, d_model=32, n_heads=2, n_layers=2, epochs=2).fit(solos)
        m3 = NeuroSymbolicHybridModel(cfg, model_1d=m1d, model_2a=m2a, model_2b=m2b).fit(solos)

        for model in (m1a, m1b, m1c, m1d, m2a, m2b, m3):
            gen = model.generate(chart, title="UnitTest", bpm=180.0, seed=7)
            self.assertEqual(len(gen.bars), 4)
            for b in gen.bars:
                self.assertGreater(len(b.events), 0)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            for model in (m1a, m1b, m1c, m1d, m2a, m2b, m3):
                ckpt = tmp / f"{model.model_id}.pkl"
                model.save(ckpt)
                self.assertTrue(ckpt.exists())
            gen3 = m3.generate(chart, title="ExportTest", bpm=180.0, seed=11)
            xml_p = export_solo_to_musicxml(gen3, tmp / "test.musicxml")
            mid_p = export_solo_to_swing_midi(gen3, cfg, tmp / "test.mid")
            pdf_p = export_solo_to_standard_notation_pdf(gen3, tmp / "test.pdf")
            self.assertTrue(xml_p.exists() and xml_p.stat().st_size > 200)
            self.assertTrue(mid_p.exists() and mid_p.read_bytes()[:4] == b"MThd")
            self.assertTrue(pdf_p.exists() and pdf_p.read_bytes()[:4] == b"%PDF")


if __name__ == "__main__":
    unittest.main()
