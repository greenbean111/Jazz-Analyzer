"""
Unified Abstract Base Interface (`base_model.py`) for all 7 Jazz Improvisation Models (`1A` through `3`).
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from pathlib import Path
import pickle
from typing import Dict, Sequence, Tuple

from jazz_lab.core.representation import GeneratedSolo, SoloDocument


class BaseJazzModel(ABC):
    model_id: str = "base"
    model_name: str = "Base Jazz Model"

    def __init__(self, artist_config: Dict[str, object]) -> None:
        self.artist_config = artist_config
        self.artist_id = str(artist_config.get("artist_id", "01_charlie_parker"))
        self.artist_name = str(artist_config.get("artist_name", "Charlie Parker"))
        r = artist_config.get("sweet_spot_midi_range", [50, 80])
        self.midi_range: Tuple[int, int] = (int(r[0]), int(r[1]))
        phr_priors = artist_config.get("phrasing_priors") or {}
        self.target_rest_ratio = float(phr_priors.get("target_rest_ratio", 0.18))

    @abstractmethod
    def fit(self, solos: Sequence[SoloDocument]) -> "BaseJazzModel":
        """Train the model strictly on a single artist's SoloDocuments."""

    @abstractmethod
    def generate(
        self,
        chord_symbols: Sequence[str],
        title: str = "Generated Solo",
        bpm: float = 180.0,
        seed: int = 42,
    ) -> GeneratedSolo:
        """Generate a complete solo over `chord_symbols`."""

    def save(self, checkpoint_path: Path) -> None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        with open(checkpoint_path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, checkpoint_path: Path) -> "BaseJazzModel":
        with open(checkpoint_path, "rb") as f:
            return pickle.load(f)
