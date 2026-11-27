"""Compresseurs SANS PERTE pour le texte.

Candidats : xz (LZMA2 preset 9e), bzip2 (9), Brotli (11 / fenêtre 24),
7-Zip PPMd et LZMA2 (CLI ``7z``), LZ4 HC (si la librairie est installée) et
une chaîne BWT + MTF + BZip2 expérimentale pour les petits fichiers.

La restitution est TOUJOURS vérifiée octet par octet (SHA-256) avant
acceptation d'un candidat.
"""

from __future__ import annotations

import bz2
import lzma
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from . import config as C
from .result import CodecResult
from .utils import (ProgressReporter, file_size, run_command, sha256_file, tool)

try:
    import brotli
except ImportError:  # pragma: no cover
    brotli = None
try:
    import lz4.frame as lz4f
except ImportError:  # pragma: no cover
    lz4f = None


# ---------------------------------------------------------------------------
# Noyaux de compression / décompression (réutilisés par container.py)
# ---------------------------------------------------------------------------
def compress_file(src: str, dst: str, codec: str) -> None:
    """Comprime ``src`` dans ``dst`` par blocs (jamais tout le fichier en RAM)."""
    if codec == "xz":
        with open(src, "rb") as fin, lzma.open(dst, "wb", format=lzma.FORMAT_XZ,
                                                preset=9 | lzma.PRESET_EXTREME) as fout:
            for block in iter_chunks_fobj(fin):
                fout.write(block)
    elif codec == "bzip2":
        with open(src, "rb") as fin, bz2.open(dst, "wb", compresslevel=9) as fout:
            for block in iter_chunks_fobj(fin):
                fout.write(block)
    elif codec == "brotli":
        if brotli is None:
            raise RuntimeError("brotli non installé")
        comp = brotli.Compressor(mode=brotli.MODE_TEXT, quality=11, lgwin=24)
        with open(src, "rb") as fin, open(dst, "wb") as fout:
            for block in iter_chunks_fobj(fin):
                fout.write(comp.process(block))
            fout.write(comp.finish())
    elif codec in ("7z_ppm", "7z_lzma2"):
        if not tool("7z"):
            raise RuntimeError("exécutable 7z introuvable")
        method = "PPMd:mem=64M:o=32" if codec == "7z_ppm" else "LZMA2:d=64m:fb=273"
        code, _, err = run_command([
            "7z", "a", "-t7z", "-mx=9", f"-m0={method}", "-bso0", "-bsp0",
            dst, src,
        ])
        if code != 0:
            raise RuntimeError(f"7z : {err[-300:]}")
    elif codec == "lz4hc":
        if lz4f is None:
            raise RuntimeError("librairie lz4 non installée")
        with open(src, "rb") as fin, open(dst, "wb") as fout:
            comp = lz4f.LZ4HCompressor()
            for block in iter_chunks_fobj(fin):
                fout.write(comp.compress(block))
            fout.write(comp.flush())
    else:
        raise ValueError(f"codec texte inconnu : {codec}")


def decompress_file(src: str, dst: str, codec: str) -> None:
    """Décompresse un fichier produit par :func:`compress_file`."""
    if codec == "xz":
        with lzma.open(src, "rb") as fin, open(dst, "wb") as fout:
            for block in iter_chunks_fobj(fin):
                fout.write(block)
    elif codec == "bzip2":
        with bz2.open(src, "rb") as fin, open(dst, "wb") as fout:
            for block in iter_chunks_fobj(fin):
                fout.write(block)
    elif codec == "brotli":
        if brotli is None:
            raise RuntimeError("brotli non installé")
        dec = brotli.Decompressor()
        with open(src, "rb") as fin, open(dst, "wb") as fout:
            for block in iter_chunks_fobj(fin):
                fout.write(dec.process(block))
    elif codec in ("7z_ppm", "7z_lzma2"):
        if not tool("7z"):
            raise RuntimeError("exécutable 7z introuvable")
        code, out, err = run_command(["7z", "x", "-so", "-bso0", "-bsp0", src], raw=True)
        if code != 0:
            raise RuntimeError(f"7z extraction : {err[-300:]}")
        with open(dst, "wb") as fout:
            fout.write(out)
    elif codec == "lz4hc":
        if lz4f is None:
            raise RuntimeError("librairie lz4 non installée")
        with open(src, "rb") as fin, open(dst, "wb") as fout:
            dec = lz4f.LZ4Decompressor()
            for block in iter_chunks_fobj(fin):
                fout.write(dec.decompress(block))
            fout.write(dec.flush())
    else:
        raise ValueError(f"codec texte inconnu : {codec}")


def iter_chunks_fobj(fobj, size: int = C.CHUNK_SIZE):
    """Itère sur un objet fichier déjà ouvert, par blocs."""
    while True:
        block = fobj.read(size)
        if not block:
            break
        yield block


# ---------------------------------------------------------------------------
# BWT + MTF + BZip2 (expérimental, petits fichiers uniquement)
# ---------------------------------------------------------------------------
def _bwt_encode(data: bytes) -> tuple[bytes, int]:
    n = len(data)
    # Rotation naïve : acceptable pour <= 64 KiB, d'où la limite plus bas.
    rotations = sorted(range(n), key=lambda i: data[i:] + data[:i])
    last = bytes(data[(i - 1) % n] for i in rotations)
    return last, rotations.index(0)


def _bwt_decode(last: bytes, primary: int) -> bytes:
    n = len(last)
    counts = [0] * 256
    for b in last:
        counts[b] += 1
    total = 0
    ranks = [0] * 256
    for i in range(256):
        ranks[i] = total
        total += counts[i]
    next_idx = [0] * n
    for i, b in enumerate(last):
        next_idx[ranks[b]] = i
        ranks[b] += 1
    out = bytearray(n)
    idx = primary
    for j in range(n):
        idx = next_idx[idx]
        out[j] = last[idx]
    return bytes(out)


def _mtf_encode(data: bytes) -> bytes:
    alphabet = list(range(256))
    out = bytearray()
    for b in data:
        idx = alphabet.index(b)
        out.append(idx)
        alphabet.pop(idx)
        alphabet.insert(0, b)
    return bytes(out)


def _mtf_decode(data: bytes) -> bytes:
    alphabet = list(range(256))
    out = bytearray()
    for idx in data:
        b = alphabet.pop(idx)
        alphabet.insert(0, b)
        out.append(b)
    return bytes(out)


def bwt_mtf_compress(src: str, dst: str) -> None:
    with open(src, "rb") as fh:
        raw = fh.read(C.BWT_MAX_BYTES)
    last, primary = _bwt_encode(raw)
    body = _mtf_encode(last)
    with open(dst, "wb") as fh:
        fh.write(struct.pack("<QI", len(raw), primary))
        fh.write(bz2.compress(body, 9))


def bwt_mtf_decompress(src: str, dst: str) -> None:
    with open(src, "rb") as fh:
        blob = fh.read()
    n, primary = struct.unpack("<QI", blob[:12])
    last = _mtf_decode(bz2.decompress(blob[12:]))
    raw = _bwt_decode(last, primary)
    with open(dst, "wb") as fh:
        fh.write(raw[:n])


# ---------------------------------------------------------------------------
# Évaluation
# ---------------------------------------------------------------------------
def evaluate(path: str, ctx) -> list[CodecResult]:
    """Teste tous les codecs texte disponibles et garde les restitutions exactes."""
    reporter: ProgressReporter = ctx.reporter
    results: list[CodecResult] = []
    original_size = file_size(path)
    original_hash = sha256_file(path)

    if ctx.detect.already_compressed and original_size > 4096:
        ctx.notes.append("Données déjà compressées : la compression texte est ignorée "
                         "(aucun gain attendu).")
        return results

    codecs = ["xz", "bzip2", "brotli"]
    if tool("7z"):
        codecs += ["7z_ppm", "7z_lzma2"]
    else:
        ctx.notes.append("7-Zip absent : PPMd et LZMA2 ignorés.")
    if lz4f is not None:
        codecs.append("lz4hc")
    else:
        ctx.notes.append("librairie lz4 absente : LZ4 HC ignoré.")
    if ctx.mode == "max" and original_size <= C.BWT_MAX_BYTES:
        codecs.append("bwt_mtf_bz2")

    def trial(codec: str) -> CodecResult | None:
        reporter.check_cancel()
        t0 = time.monotonic()
        packed = os.path.join(ctx.workdir, f"text_{codec}.bin")
        restored = os.path.join(ctx.workdir, f"text_{codec}.out")
        try:
            reporter.stage(f"Test {C.CODEC_LABELS.get(codec, codec)} (sans perte)")
            if codec == "bwt_mtf_bz2":
                bwt_mtf_compress(path, packed)
            else:
                compress_file(path, packed, codec)
            if codec == "bwt_mtf_bz2":
                bwt_mtf_decompress(packed, restored)
            else:
                decompress_file(packed, restored, codec)
            if sha256_file(restored) != original_hash:
                return CodecResult(
                    name=C.CODEC_LABELS.get(codec, codec), codec_id=codec,
                    params={}, payload=b"", file_type=C.TEXT,
                    elapsed=time.monotonic() - t0,
                    note="RESTITUTION INCORRECTE — candidat rejeté",
                    original_size=original_size)
            with open(packed, "rb") as fh:
                payload = fh.read()
            return CodecResult(
                name=C.CODEC_LABELS.get(codec, codec), codec_id=codec,
                params={}, payload=payload, file_type=C.TEXT, lossless=True,
                note="vérifié octet pour octet (SHA-256)",
                elapsed=time.monotonic() - t0,
                original_size=original_size)
        except Exception as exc:
            return CodecResult(
                name=C.CODEC_LABELS.get(codec, codec), codec_id=codec,
                params={}, payload=b"", file_type=C.TEXT,
                elapsed=time.monotonic() - t0,
                note=f"échec : {type(exc).__name__} — {exc}", original_size=original_size)
        finally:
            for p in (packed, restored):
                try:
                    os.remove(p)
                except OSError:
                    pass

    with ThreadPoolExecutor(max_workers=min(3, len(codecs))) as pool:
        futures = {pool.submit(trial, c): c for c in codecs}
        for fut in as_completed(futures):
            res = fut.result()
            if res is not None and res.payload:
                ctx.submit(res)
                results.append(res)
    reporter.stage("Compression texte terminée")
    return results


def decode_payload(payload: bytes, out_path: str, params: dict[str, Any]) -> None:
    """Décompresse un payload texte contenu dans un .bin."""
    codec = params.get("codec")
    tmp_in = out_path + ".payload"
    with open(tmp_in, "wb") as fh:
        fh.write(payload)
    try:
        if codec == "bwt_mtf_bz2":
            bwt_mtf_decompress(tmp_in, out_path)
        else:
            decompress_file(tmp_in, out_path, codec)
    finally:
        try:
            os.remove(tmp_in)
        except OSError:
            pass
