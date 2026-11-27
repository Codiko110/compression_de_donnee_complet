"""Objet résultat partagé entre les moteurs de codecs, la recherche et le GUI."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from . import config as C


@dataclass
class CodecResult:
    """Un candidat abouti, prêt à être comparé ou mis en conteneur."""

    name: str
    codec_id: str
    params: dict[str, Any]
    payload: bytes
    file_type: str
    psnr: float | None = None
    ssim: float | None = None
    elapsed: float = 0.0
    note: str = ""
    lossless: bool = False
    rescaled: bool = False
    original_size: int = 0
    preview_path: str | None = None
    started: float = field(default_factory=time.monotonic, init=False, repr=False)

    @property
    def size(self) -> int:
        return len(self.payload)

    @property
    def ratio(self) -> float:
        return self.size / self.original_size if self.original_size else 1.0

    @property
    def passes(self) -> bool:
        """Vrai si le candidat respecte les contraintes de qualité."""
        if self.lossless:
            return True
        if self.psnr is None or self.ssim is None:
            return False
        return self.psnr >= C.MIN_PSNR and self.ssim >= C.MIN_SSIM

    @property
    def objective_met(self) -> bool:
        return self.passes and self.ratio <= C.TARGET_RATIO

    def summary(self) -> dict[str, Any]:
        return {
            "codec": self.name,
            "codec_id": self.codec_id,
            "params": self.params,
            "size": self.size,
            "ratio": round(self.ratio, 5),
            "psnr": None if self.psnr is None else round(self.psnr, 3),
            "ssim": None if self.ssim is None else round(self.ssim, 5),
            "elapsed": round(self.elapsed, 3),
            "passes_quality": self.passes,
            "objective_met": self.objective_met,
            "note": self.note,
        }


@dataclass
class CompressionOutcome:
    """Résultat global d'une compression (tous codecs confondus)."""

    path: str
    file_type: str
    original_size: int
    results: list[CodecResult] = field(default_factory=list)
    best: CodecResult | None = None
    elapsed: float = 0.0
    reason: str = ""

    @property
    def objective_met(self) -> bool:
        return bool(self.best and self.best.objective_met)

    def report(self) -> dict[str, Any]:
        return {
            "source": self.path,
            "type": self.file_type,
            "original_size": self.original_size,
            "target_ratio": C.TARGET_RATIO,
            "min_psnr": C.MIN_PSNR,
            "min_ssim": C.MIN_SSIM,
            "elapsed": round(self.elapsed, 3),
            "objective_met": self.objective_met,
            "reason": self.reason,
            "best": self.best.summary() if self.best else None,
            "candidates": [r.summary() for r in self.results],
        }
