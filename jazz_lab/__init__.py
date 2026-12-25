"""
jazz_lab: Multi-Paradigm Computational Jazz Improvisation & Artist Stylometry Engine.
Trains strictly isolated single-artist models (Charlie Parker, Dexter Gordon, Sonny Rollins)
across 7 architectures:
  - 1A: Bi-Directional Variable-Order Note/Rest Markov (PPM + Guide-Tone Bridge)
  - 1B: Sub-Bar Functional Cell/Lick Markov
  - 1C: Higher-Degree Whole-Phrase Markov (Macro-Archetype + Micro-Realization)
  - 1D: Coupled Hierarchical Markov (Whole-Phrase Markov + Chromatic Enclosure Bridge)
  - 2A: "Jazz as a Language" Causal Transformer over mBPE Cell Tokens
  - 2B: "Jazz as a Language" Causal Transformer over Whole-Phrase Tokens + Boundary Adapter
  - 3:  Neuro-Symbolic Hybrid Ensemble (Beam Search B=8 + Voice-Leading/Stylometry Verifier)
"""

__version__ = "2.0.0"
