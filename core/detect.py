"""Détection du type de média par extension ET par signature (magic bytes).

La signature est prioritaire : un fichier MP3 renommé en ``.txt`` reste détecté
comme audio.  En dernier recours on analyse la proportion de caractères
imprimables pour considérer qu'il s'agit de texte.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from . import config as C


@dataclass
class Detection:
    file_type: str
    source: str          # "signature", "extension", "contenu"
    detail: str          # signature lue ou extension
    already_compressed: bool
    confidence: float    # 0..1


_EXTENSIONS: dict[str, tuple[str, ...]] = {
    C.TEXT: (".txt", ".csv", ".log", ".json", ".xml", ".md", ".rst", ".ini",
             ".cfg", ".py", ".c", ".cpp", ".h", ".java", ".js", ".ts", ".html",
             ".css", ".sql", ".yaml", ".yml", ".toml", ".tex", ".bat", ".sh"),
    C.IMAGE: (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff", ".webp",
              ".avif", ".jxl", ".ppm", ".pgm", ".ico", ".djvu"),
    C.AUDIO: (".wav", ".mp3", ".flac", ".ogg", ".oga", ".opus", ".aac", ".m4a",
              ".ac3", ".dts", ".wma", ".amr", ".aiff", ".aif", ".wv"),
    C.VIDEO: (".mp4", ".m4v", ".mkv", ".webm", ".avi", ".mov", ".wmv", ".flv",
              ".ts", ".m2ts", ".mpg", ".mpeg", ".ogv", ".3gp"),
}

# Les formats déjà compressés : inutile de tester un codec texte dessus.
_COMPRESSED_EXTS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".avif", ".jxl", ".djvu",
    ".mp3", ".flac", ".ogg", ".opus", ".aac", ".m4a", ".ac3", ".dts",
    ".wma", ".amr", ".mp4", ".m4v", ".mkv", ".webm", ".avi", ".mov",
    ".wmv", ".flv", ".ts", ".mpg", ".mpeg", ".zip", ".7z", ".gz", ".xz",
    ".bz2", ".br", ".lz4", ".rar", ".zst",
}


def _magic(path: str) -> tuple[str | None, str, bool]:
    """Renvoie ``(type, description, déjà_compressé)`` d'après les octets."""
    with open(path, "rb") as fh:
        head = fh.read(64)
    if not head:
        return None, "fichier vide", False

    sig = [
        (b"\x89PNG\r\n\x1a\n", C.IMAGE, "PNG", True),
        (b"\xff\xd8\xff", C.IMAGE, "JPEG", True),
        (b"GIF87a", C.IMAGE, "GIF", True),
        (b"GIF89a", C.IMAGE, "GIF", True),
        (b"BM", C.IMAGE, "BMP", False),
        (b"II*\x00", C.IMAGE, "TIFF", False),
        (b"MM\x00*", C.IMAGE, "TIFF", False),
        (b"RIFF", None, "RIFF", False),   # affiné ci-dessous
        (b"ID3", C.AUDIO, "MP3 (ID3)", True),
        (b"\xff\xfb", C.AUDIO, "MP3", True),
        (b"\xff\xf3", C.AUDIO, "MP3", True),
        (b"fLaC", C.AUDIO, "FLAC", True),
        (b"OggS", C.AUDIO, "Ogg (Opus/Vorbis)", True),
        (b"\x1a\x45\xdf\xa3", C.VIDEO, "Matroska (MKV/WebM)", True),
        (b"ftyp", C.VIDEO, "ISO BMFF (MP4/M4V)", True),
        (b"PK\x03\x04", None, "ZIP", True),
        (b"7z\xbc\xaf\x27\x1c", None, "7-Zip", True),
        (b"\xfd7zXZ\x00", None, "xz", True),
        (b"BZh", None, "bzip2", True),
        (b"\x04\x22\x4d\x18", None, "LZ4", True),
        (b"AT&TFORM", C.IMAGE, "DjVu", True),
    ]
    for prefix, ftype, label, compressed in sig:
        if head.startswith(prefix):
            if label == "RIFF":
                fmt = head[8:12]
                if fmt == b"WAVE":
                    return C.AUDIO, "WAVE PCM", False
                if fmt == b"AVI ":
                    return C.VIDEO, "AVI", True
                if fmt == b"WEBP":
                    return C.IMAGE, "WebP", True
                return None, "RIFF inconnu", False
            if label == "ISO BMFF" and head[4:8] != b"ftyp":
                # ftyp est à l'offset 4 pour un MP4
                return None, "ISO BMFF", True
            return ftype, label, compressed

    # AVIF / JPEG XL : boîtes ISO BMFF (ftyp à l'offset 4)
    if len(head) >= 12 and head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand in (b"avif", b"avis"):
            return C.IMAGE, "AVIF", True
        if brand in (b"jxl ", b"jxli"):
            return C.IMAGE, "JPEG XL", True
        return C.VIDEO, "MP4/M4V", True

    return None, "signature inconnue", False


def _looks_like_text(path: str) -> bool:
    nb = 0
    good = 0
    with open(path, "rb") as fh:
        while True:
            block = fh.read(8192)
            if not block:
                break
            nb += len(block)
            # contrôles, tabulations, sauts de ligne et caractères imprimables
            good += sum(1 for b in block if b in (9, 10, 13) or 32 <= b < 127 or b >= 160)
    if nb == 0:
        return True
    return good / nb >= 0.92


def detect(path: str) -> Detection:
    """Détecte le type d'un fichier."""
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    ext = os.path.splitext(path)[1].lower()
    ftype, detail, compressed = _magic(path)

    if ftype is not None:
        return Detection(ftype, "signature", detail, compressed, 1.0)

    ext_type = next((t for t, exts in _EXTENSIONS.items() if ext in exts), None)
    if ext_type is not None:
        if _looks_like_text(path) and ext_type in (C.IMAGE, C.AUDIO, C.VIDEO):
            # Le fichier est probablement du texte mal nommé
            return Detection(C.TEXT, "contenu", f"texte détecté malgré {ext}",
                             ext in _COMPRESSED_EXTS, 0.75)
        return Detection(ext_type, "extension", ext, ext in _COMPRESSED_EXTS, 0.85)

    if _looks_like_text(path):
        return Detection(C.TEXT, "contenu", "caractères imprimables", False, 0.7)

    # Binaire inconnu : on tente quand même une classification générique
    return Detection(C.TEXT, "contenu", "binaire inconnu (tentative texte)",
                     True, 0.2)
