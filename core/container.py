"""Conteneur binaire auto-descriptif ``.bin``.

Format (tout est little-endian) ::

    magic      4s   b"MCM1"
    version    B    1
    file_type  B    1=texte 2=image 3=audio 4=vidéo
    checksum_algo B 1=SHA-256
    flags      B    bit0=sans perte, bit1=redimensionné
    codec_len  B
    ext_len    B
    name_len   H
    params_len H
    orig_size  Q
    checksum   32s  SHA-256 du fichier ORIGINAL
    [codec][ext][nom][params JSON]
    header_crc I    CRC32 de tout ce qui précède
    payload_len Q
    payload    ...

La décompression lit l'en-tête, choisit le décodeur et vérifie le checksum
pour les flux sans perte.
"""

from __future__ import annotations

import json
import os
import struct
import tempfile
import zlib
from dataclasses import dataclass
from typing import Any

from . import config as C
from .result import CodecResult
from .utils import (ProgressReporter, crc32_bytes, iter_chunks_fobj, sha256_file)

_FIXED = struct.Struct("<4sBBBBBBHHQ32s")
_FTYPE_CODE = {C.TEXT: 1, C.IMAGE: 2, C.AUDIO: 3, C.VIDEO: 4}
_CODE_FTYPE = {v: k for k, v in _FTYPE_CODE.items()}


class ContainerError(ValueError):
    """Conteneur corrompu ou non pris en charge."""


def pack_container(path: str, result: CodecResult) -> bytes:
    """Construit le conteneur complet en mémoire (payload déjà en RAM)."""
    codec = result.codec_id.encode("utf-8")
    ext = os.path.splitext(path)[1].lower().lstrip(".").encode("utf-8")
    name = os.path.basename(path).encode("utf-8")
    params = dict(result.params)
    params["target_ext"] = params.get("target_ext") or os.path.splitext(path)[1].lower()
    params_json = json.dumps(params, ensure_ascii=False, sort_keys=True).encode("utf-8")
    if max(len(codec), len(ext), len(params_json)) > 65535 or len(name) > 65535:
        raise ContainerError("En-tête trop volumineux")

    flags = 0
    if result.lossless:
        flags |= C.FLAG_LOSSLESS
    if result.rescaled:
        flags |= C.FLAG_RESCALED

    fixed = _FIXED.pack(
        C.BIN_MAGIC, C.BIN_VERSION, _FTYPE_CODE[result.file_type],
        C.CHECKSUM_SHA256, flags, len(codec), len(ext), len(name),
        len(params_json), file_size_for(path), sha256_file(path),
    )
    body = fixed + codec + ext + name + params_json
    return body + struct.pack("<I", crc32_bytes(body)) + \
        struct.pack("<Q", len(result.payload)) + result.payload


def file_size_for(path: str) -> int:
    return os.path.getsize(path)


@dataclass
class ContainerInfo:
    file_type: str
    codec: str
    original_name: str
    original_ext: str
    original_size: int
    params: dict[str, Any]
    checksum_ok: bool | None
    restored_path: str
    payload_size: int


def _read_exact(fh, n: int) -> bytes:
    chunks: list[bytes] = []
    remaining = n
    while remaining:
        block = fh.read(remaining)
        if not block:
            raise ContainerError(f"Conteneur tronqué : {remaining} octets manquants")
        chunks.append(block)
        remaining -= len(block)
    return b"".join(chunks)


def read_header(bin_path: str) -> dict[str, Any]:
    """Lit et valide uniquement l'en-tête (utile pour l'aperçu / GUI)."""
    with open(bin_path, "rb") as fh:
        fixed = _read_exact(fh, _FIXED.size)
        magic, version, ftype_code, calgo, flags, cl, el, nl, pl, orig_size, checksum = \
            _FIXED.unpack(fixed)
        if magic != C.BIN_MAGIC:
            raise ContainerError("Magic number invalide : n'est pas un .bin MCM")
        if version != C.BIN_VERSION:
            raise ContainerError(f"Version {version} non prise en charge")
        var = _read_exact(fh, cl + el + nl + pl)
        body = fixed + var
        # Ordre des champs variables dans le conteneur
        codec = var[0:cl].decode("utf-8")
        ext = var[cl:cl + el].decode("utf-8")
        name = var[cl + el:cl + el + nl].decode("utf-8")
        params_raw = var[cl + el + nl:]
        crc = struct.unpack("<I", _read_exact(fh, 4))[0]
        if crc32_bytes(body) != crc:
            raise ContainerError("CRC32 d'en-tête invalide (corruption)")
        payload_len = struct.unpack("<Q", _read_exact(fh, 8))[0]
    return {
        "file_type": _CODE_FTYPE.get(ftype_code, C.TEXT),
        "version": version, "flags": flags, "codec": codec,
        "ext": ext, "name": name, "original_size": orig_size,
        "checksum": checksum, "checksum_algo": calgo,
        "params": json.loads(params_raw.decode("utf-8")),
        "payload_offset": len(body) + 4 + 8,
        "payload_len": payload_len,
    }


def unpack_container(bin_path: str, out_path: str | None = None,
                     reporter: ProgressReporter | None = None) -> ContainerInfo:
    """Décode un .bin et restaure le fichier d'origine."""
    header = read_header(bin_path)
    params = dict(header["params"])
    params["codec"] = params.get("codec", header["codec"])
    params.setdefault("ext", header["ext"] or None)
    params.setdefault("target_ext", "." + header["ext"] if header["ext"] else "")

    name = header["name"] or ("restored." + header["ext"])
    if out_path is None:
        out_path = os.path.join(os.getcwd(), name)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="mcm_unpack_") as workdir:
        raw_payload = os.path.join(workdir, "payload.bin")
        with open(bin_path, "rb") as src, open(raw_payload, "wb") as dst:
            src.seek(header["payload_offset"])
            remaining = header["payload_len"]
            while remaining:
                block = src.read(min(C.CHUNK_SIZE, remaining))
                if not block:
                    raise ContainerError("Payload tronqué")
                dst.write(block)
                remaining -= len(block)
            if reporter:
                reporter.stage("Payload extrait", 0.25)

        if reporter:
            reporter.stage(f"Décodage {C.CODEC_LABELS.get(header['codec'], header['codec'])}", 0.5)
        with open(raw_payload, "rb") as fh:
            payload = fh.read()
        target = os.path.join(workdir, name)
        ftype = header["file_type"]
        try:
            if ftype == C.TEXT:
                from . import text_codecs
                text_codecs.decode_payload(payload, target, params)
            elif ftype == C.IMAGE:
                from . import image_codecs
                image_codecs.decode_payload(payload, target, params, reporter)
            elif ftype == C.AUDIO:
                from . import audio_codecs
                result_path = audio_codecs.decode_payload(
                    payload, target, params, reporter)
                target = result_path
            elif ftype == C.VIDEO:
                from . import video_codecs
                target = video_codecs.decode_payload(payload, target, params, reporter)
            else:
                raise ContainerError(f"Type inconnu : {ftype}")
        except Exception as exc:
            raise ContainerError(f"Échec du décodage {header['codec']} : {exc}") from exc

        checksum_ok: bool | None = None
        if header["flags"] & C.FLAG_LOSSLESS:
            checksum_ok = sha256_file(target) == header["checksum"]
            if not checksum_ok:
                raise ContainerError("Checksum SHA-256 incorrect : restitution non identique")

        with open(target, "rb") as src, open(out_path, "wb") as dst:
            for block in iter_chunks_fobj(src):
                dst.write(block)

    if reporter:
        reporter.stage("Restauration terminée", 1.0)
    return ContainerInfo(
        file_type=ftype, codec=header["codec"], original_name=name,
        original_ext=header["ext"], original_size=header["original_size"],
        params=params, checksum_ok=checksum_ok, restored_path=out_path,
        payload_size=header["payload_len"],
    )
