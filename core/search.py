"""Orchestration : détection, évaluation parallèle, choix du meilleur candidat.

Les modules de codecs utilisent le contexte :class:`Context` pour publier leurs
résultats au fur et à mesure ; ``best_size()`` permet l'arrêt anticipé des
autres candidats dès qu'un meilleur résultat conforme est disponible.
"""

from __future__ import annotations

import os
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from . import config as C
from .detect import Detection, detect
from .result import CodecResult, CompressionOutcome
from .utils import CancelledError, ProgressReporter, file_size, tool


@dataclass
class Context:
    mode: str
    reporter: ProgressReporter
    workdir: str
    detect: Detection
    notes: list[str] = field(default_factory=list)
    results: list[CodecResult] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def submit(self, result: CodecResult) -> None:
        with self._lock:
            self.results.append(result)

    def best_size(self) -> int:
        """Taille du plus petit candidat conforme à la qualité (0 si aucun)."""
        with self._lock:
            candidates = [r.size for r in self.results if r.passes and r.size > 0]
            return min(candidates) if candidates else 0


# ---------------------------------------------------------------------------
# Validation de l'environnement
# ---------------------------------------------------------------------------
def check_environment() -> list[str]:
    """Renvoie la liste des outils absents (messages prêts à afficher)."""
    missing = []
    for exe in ("ffmpeg", "ffprobe"):
        if not tool(exe):
            missing.append(
                f"{exe} est introuvable. Installez FFmpeg (voir README) puis "
                f"redémarrez l'application : il est indispensable pour l'audio, "
                f"la vidéo, JPEG XL et AVIF.")
    return missing


# ---------------------------------------------------------------------------
# Compression
# ---------------------------------------------------------------------------
_ENGINES: dict[str, Callable[[str, Context], list[CodecResult]]] = {}


def _engines() -> dict[str, Callable[[str, Context], list[CodecResult]]]:
    if not _ENGINES:
        from . import text_codecs, image_codecs, audio_codecs, video_codecs
        _ENGINES.update({
            C.TEXT: text_codecs.evaluate,
            C.IMAGE: image_codecs.evaluate,
            C.AUDIO: audio_codecs.evaluate,
            C.VIDEO: video_codecs.evaluate,
        })
    return _ENGINES


def _choose_best(results: list[CodecResult], detection: Detection) -> tuple[CodecResult | None, str]:
    if not results:
        return None, "Aucun codec n'a produit de résultat (outils manquants ou fichier illisible)."
    valid = [r for r in results if r.size > 0]
    if not valid:
        return None, "Tous les codecs ont échoué : vérifiez que le fichier est valide."
    passing = [r for r in valid if r.passes]
    if passing:
        best = min(passing, key=lambda r: (r.ratio, -(r.ssim or 0)))
        if best.objective_met:
            return best, ""
        return best, (
            f"Les contraintes de qualité sont respectées, mais le meilleur ratio "
            f"est {best.ratio * 100:.1f} % (> {C.TARGET_RATIO * 100:.0f} %). "
            f"Le contenu est probablement déjà compressé ou très riche en détails."
        )
    # Aucun candidat ne respecte les seuils : on renvoie le meilleur compromis.
    def quality_score(r: CodecResult) -> float:
        p = min(1.0, (r.psnr or 0.0) / C.MIN_PSNR)
        s = min(1.0, (r.ssim or 0.0) / C.MIN_SSIM)
        return p + s

    best = max(valid, key=quality_score)
    why = "Aucun codec n'atteint simultanément PSNR ≥ 35 dB et SSIM ≥ 0,95. "
    if detection.already_compressed:
        why += "Le fichier d'origine semble déjà compressé ( signatures/extension )."
    else:
        why += "Le contenu est très bruité ou mal adapté aux codeurs disponibles."
    return best, why


def compress_file(path: str, mode: str = "fast",
                  reporter: ProgressReporter | None = None) -> CompressionOutcome:
    """Compresse un fichier et renvoie le bilan complet."""
    reporter = reporter or ProgressReporter()
    t0 = time.monotonic()
    reporter.check_cancel()
    missing = check_environment()
    if missing:
        raise RuntimeError("\n".join(missing))
    detection = detect(path)
    original_size = file_size(path)
    reporter.stage(f"Fichier détecté : {C.TYPE_LABELS[detection.file_type]} "
                   f"({detection.detail}) — {mode}", 0.05)

    with tempfile.TemporaryDirectory(prefix="mcm_") as workdir:
        ctx = Context(
            mode="max" if mode == "max" else "fast",
            reporter=reporter, workdir=workdir,
            detect=detection,
        )
        engine = _engines()[detection.file_type]
        reporter.stage("Évaluation des codecs candidats", 0.10)
        results = engine(path, ctx)
        reporter.check_cancel()
        results = sorted(ctx.results or results, key=lambda r: r.size)
        best, reason = _choose_best(results, detection)
        if ctx.notes:
            reason = (reason + " | " if reason else "") + "; ".join(dict.fromkeys(ctx.notes))
        reporter.stage("Compression terminée", 0.95)
        return CompressionOutcome(
            path=path, file_type=detection.file_type, original_size=original_size,
            results=results, best=best, elapsed=time.monotonic() - t0, reason=reason,
        )


def decompress_file(bin_path: str, out_path: str | None = None,
                    reporter: ProgressReporter | None = None):
    """Décompresse un .bin (wrapper autour du conteneur)."""
    from .container import unpack_container
    reporter = reporter or ProgressReporter()
    reporter.stage("Lecture de l'en-tête .bin", 0.05)
    return unpack_container(bin_path, out_path, reporter)
