"""Utilitaires partagés : sous-processus annulables, blocs, hash, progression.

Les appels ffmpeg / 7z passent tous par :func:`run_command`.  Un événement
``threading.Event`` est scruté toutes les 100 ms : l'annulation de l'interface
termine réellement le processus externe au lieu d'attendre sa fin naturelle.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import threading
import time
import zlib
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator

from .config import CHUNK_SIZE


class CancelledError(RuntimeError):
    """Levée lorsqu l'utilisateur a demandé l'annulation."""


# ---------------------------------------------------------------------------
# Reporter de progression (partagé entre le worker et l'interface)
# ---------------------------------------------------------------------------
@dataclass
class ProgressReporter:
    """Collecte les événements de progression dans une file thread-safe.

    ``emit`` est normalement ``queue.Queue.put`` ; l'interface vidange la file
    avec ``after()`` sans jamais bloquer le thread graphique.
    """

    emit: Callable[[tuple], None] | None = None
    cancel: threading.Event = field(default_factory=threading.Event)
    _start: float = field(default_factory=time.monotonic, init=False)
    _last_stage: str = field(default="", init=False)

    def stage(self, text: str, fraction: float | None = None) -> None:
        self._last_stage = text
        self._send("stage", text, fraction, self.elapsed())

    def progress(self, fraction: float) -> None:
        self._send("progress", max(0.0, min(1.0, fraction)))

    def note(self, text: str) -> None:
        self._send("note", text)

    def canceled(self) -> bool:
        return self.cancel.is_set()

    def check_cancel(self) -> None:
        if self.cancel.is_set():
            raise CancelledError("Annulé par l'utilisateur")

    def elapsed(self) -> float:
        return time.monotonic() - self._start

    def _send(self, *payload) -> None:
        if self.emit is not None:
            self.emit(payload)


# ---------------------------------------------------------------------------
# Sous-processus
# ---------------------------------------------------------------------------
def run_command(
    cmd: list[str] | str,
    reporter: ProgressReporter | None = None,
    timeout: float | None = None,
    capture: bool = True,
    raw: bool = False,
) -> tuple[int, str | bytes, str]:
    """Exécute une commande, avec annulation coopérative et timeout.

    Returns: ``(code, stdout, stderr)``.  Les sorties sont décodées en UTF-8
    tolérant (ffmpeg écrit parfois des octets non UTF-8 dans ses messages).
    """
    shell = isinstance(cmd, str)
    start = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        shell=shell,
        stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
        stderr=subprocess.PIPE if capture else subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        text=False,
    )
    while True:
        if reporter is not None and reporter.canceled():
            _terminate(proc)
            raise CancelledError("Commande annulée")
        try:
            out_b, err_b = proc.communicate(timeout=0.1)
            break
        except subprocess.TimeoutExpired:
            if timeout is not None and time.monotonic() - start > timeout:
                _terminate(proc)
                raise TimeoutError(f"Timeout après {timeout:.0f} s : {cmd}")
    out: str | bytes = out_b if raw else (out_b.decode("utf-8", "replace") if out_b else "")
    err = err_b.decode("utf-8", "replace") if err_b else ""
    return proc.returncode, out, err


def _terminate(proc: subprocess.Popen) -> None:
    try:
        proc.terminate()
        proc.wait(timeout=2)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def tool(name: str) -> str | None:
    """Renvoie le chemin d'un exécutable ou ``None`` s'il est absent."""
    return shutil.which(name)


# ---------------------------------------------------------------------------
# Fichiers / blocs
# ---------------------------------------------------------------------------
def iter_chunks(path: str | os.PathLike, size: int = CHUNK_SIZE) -> Iterator[bytes]:
    """Lit un fichier par blocs (jamais tout en RAM)."""
    with open(path, "rb") as fh:
        while True:
            block = fh.read(size)
            if not block:
                break
            yield block


def iter_chunks_fobj(fobj, size: int = CHUNK_SIZE) -> Iterator[bytes]:
    """Itère par blocs sur un objet fichier déjà ouvert, sans le refermer."""
    while True:
        block = fobj.read(size)
        if not block:
            break
        yield block


def file_size(path: str | os.PathLike) -> int:
    return os.path.getsize(path)


def sha256_file(path: str | os.PathLike) -> bytes:
    h = hashlib.sha256()
    for block in iter_chunks(path):
        h.update(block)
    return h.digest()


def sha256_bytes(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def crc32_bytes(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def short_error(exc: BaseException, limit: int = 160) -> str:
    """Résumé lisible d'une exception (ffmpeg peut écrire des pages de logs)."""
    text = " ".join(str(exc).split())
    return (text[:limit] + "…") if len(text) > limit else text


def human_size(n: float) -> str:
    for unit in ("o", "Ko", "Mo", "Go", "To"):
        if abs(n) < 1024 or unit == "To":
            return f"{n:.0f} {unit}" if unit == "o" else f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} To"  # pragma: no cover


def read_text_sample(path: str | os.PathLike, limit: int = 65536) -> str:
    with open(path, "rb") as fh:
        raw = fh.read(limit)
    for enc in ("utf-8", "utf-16", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "replace")


def write_atomic(path: str, data: bytes) -> None:
    """Écrit ``data`` dans ``path`` via un fichier temporaire du même dossier."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)
