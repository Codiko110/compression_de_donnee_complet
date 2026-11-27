"""Compresseurs audio : Opus, AC-3, DTS, WMA, AMR-NB/WB (via ffmpeg).

La qualité est mesurée comme demandé :
  * SNR (appelé PSNR dans l'interface) sur la forme d'onde après alignement ;
  * SSIM sur le spectrogramme (log-magnitude, traité comme une image).

Recherche dichotomique sur le bitrate, évaluation sur 8 s, un seul encodage
complet du meilleur paramètre.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

from . import config as C
from .metrics import audio_metrics, decode_audio_raw
from .result import CodecResult
from .utils import ProgressReporter, file_size, run_command, short_error

# bitrates (kbps) : plus grand = meilleure qualité = fichier plus gros
_CODECS: dict[str, dict[str, Any]] = {
    "opus": {"encoder": "libopus", "ext": "ogg", "min": 16, "max": 192},
    "ac3": {"encoder": "ac3", "ext": "ac3", "min": 64, "max": 640},
    "dts": {"encoder": "dca", "ext": "dts", "min": 64, "max": 1500},
    "wma": {"encoder": "wmav2", "ext": "wma", "min": 32, "max": 384},
    "amrnb": {"encoder": "libopencore_amrnb", "ext": "amr", "min": 0, "max": 10,
              "sr": 8000, "ch": 1,
              "rates": [4.75, 5.15, 5.9, 6.7, 7.4, 7.95, 8.85, 9.3, 10.2, 11.25, 12.2]},
    "amrwb": {"encoder": "libvo_amrwbenc", "ext": "amr", "min": 0, "max": 8,
              "sr": 16000, "ch": 1,
              "rates": [6.6, 8.85, 12.65, 14.25, 15.85, 18.25, 19.85, 23.05, 23.85]},
}


@dataclass
class Trial:
    q: int
    bitrate: float
    params: dict[str, Any]
    projected_size: int
    psnr: float
    ssim: float
    quality_ok: bool


def _encoders_cache() -> str:
    code, out, _ = run_command(["ffmpeg", "-hide_banner", "-encoders"])
    return out if code == 0 else ""


def _bitrate(codec_id: str, q: int) -> float:
    cfg = _CODECS[codec_id]
    if "rates" in cfg:
        return cfg["rates"][int(q)]
    return float(q)


def _ext_for_output(ext: str) -> tuple[str | None, int | None, int | None]:
    """Codec/sr/canvas cibles pour reconstruire le fichier d'origine."""
    codec = {
        ".wav": "pcm_s16le", ".flac": "flac", ".mp3": "libmp3lame",
        ".ogg": "libvorbis", ".oga": "libvorbis", ".opus": "libopus",
        ".aac": "aac", ".m4a": "aac", ".wma": "wmav2", ".ac3": "ac3",
        ".dts": "dca", ".aiff": "pcm_s16le", ".aif": "pcm_s16le",
    }.get(ext.lower())
    if codec == "pcm_s16le" and ext.lower() not in (".wav", ".aiff", ".aif"):
        codec = None
    return codec, None, None


def probe_audio_duration(path: str, reporter: ProgressReporter | None = None) -> float:
    code, out, _ = run_command([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "json", path,
    ], reporter=reporter)
    if code != 0:
        return 0.0
    try:
        return float(json.loads(out).get("format", {}).get("duration", 0.0))
    except Exception:
        return 0.0


def encode_audio_sample(src: str, out_path: str, codec_id: str, q: int,
                        reporter: ProgressReporter | None = None) -> dict[str, Any]:
    cfg = _CODECS[codec_id]
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", src,
           "-map", "0:a:0"]
    sr = cfg.get("sr")
    ch = cfg.get("ch")
    if sr:
        cmd += ["-ar", str(sr)]
    if ch:
        cmd += ["-ac", str(ch)]
    cmd += ["-c:a", cfg["encoder"], "-b:a", f"{_bitrate(codec_id, q):.2f}k", out_path]
    code, _, err = run_command(cmd, reporter=reporter, timeout=C.FFMPEG_TIMEOUT)
    if code != 0:
        raise RuntimeError(f"ffmpeg {codec_id} : {err[-300:]}")
    return {"codec": codec_id, "bitrate": _bitrate(codec_id, q), "q": q,
            "encoder": cfg["encoder"], "ext": cfg["ext"],
            "sr": sr, "ch": ch}


def decode_payload(payload: bytes, out_path: str, params: dict[str, Any],
                   reporter: ProgressReporter | None = None) -> None:
    """Décode un payload audio .bin vers le format d'origine (ou WAV)."""
    ext = "." + params.get("ext", "ogg")
    tmp = out_path + ".encoded" + ext
    with open(tmp, "wb") as fh:
        fh.write(payload)
    try:
        target_codec, sr, ch = _ext_for_output(params.get("target_ext", ""))
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", tmp,
               "-map", "0:a:0"]
        if sr:
            cmd += ["-ar", str(sr)]
        if ch:
            cmd += ["-ac", str(ch)]
        if target_codec:
            cmd += ["-c:a", target_codec]
        else:
            cmd += ["-c:a", "pcm_s16le"]
            if not out_path.lower().endswith((".wav", ".aiff", ".aif")):
                out_path += ".wav"
        cmd.append(out_path)
        code, _, err = run_command(cmd, reporter=reporter, timeout=C.FFMPEG_TIMEOUT)
        if code != 0:
            raise RuntimeError(f"ffmpeg (décodage audio) : {err[-300:]}")
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    return out_path


# ---------------------------------------------------------------------------
# Évaluation
# ---------------------------------------------------------------------------
def evaluate(path: str, ctx) -> list[CodecResult]:
    reporter: ProgressReporter = ctx.reporter
    original_size = file_size(path)
    duration = probe_audio_duration(path, reporter)
    if duration <= 0:
        ctx.notes.append("Durée audio inconnue : projection de taille approximative.")
        duration = 1.0
    sample_dur = min(duration, C.SAMPLE_SECONDS)
    ratio_full = duration / sample_dur

    sample_wav = os.path.join(ctx.workdir, "audio_sample.wav")
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", path,
           "-map", "0:a:0", "-t", str(sample_dur), "-ac", "2", "-ar", "48000",
           "-c:a", "pcm_s16le", sample_wav]
    code, _, err = run_command(cmd, reporter=reporter, timeout=C.FFMPEG_TIMEOUT)
    if code != 0:
        ctx.notes.append(f"Impossible de lire l'audio : {err[-200:]}")
        return []
    reference = decode_audio_raw(sample_wav, reporter=reporter)
    encoders = _encoders_cache()
    available = [cid for cid, cfg in _CODECS.items()
                 if cfg["encoder"] in encoders]
    for cid in _CODECS:
        if cid not in available:
            ctx.notes.append(f"Encodeur {_CODECS[cid]['encoder']} absent : {cid} ignoré.")

    def run_codec(codec_id: str) -> list[CodecResult]:
        results: list[CodecResult] = []
        cfg = _CODECS[codec_id]
        t0 = time.monotonic()
        ext = cfg["ext"]

        def trial(q: int) -> Trial:
            reporter.check_cancel()
            enc = os.path.join(ctx.workdir, f"a_{codec_id}_{q}.{ext}")
            try:
                params = encode_audio_sample(sample_wav, enc, codec_id, q, reporter)
                reco = decode_audio_raw(enc, reporter=reporter)
                p, s = audio_metrics(reference, reco, sr=48000)
                return Trial(q, _bitrate(codec_id, q), params,
                             int(file_size(enc) * ratio_full), p, s,
                             p >= C.MIN_PSNR and s >= C.MIN_SSIM)
            finally:
                try:
                    os.remove(enc)
                except OSError:
                    pass

        try:
            reporter.stage(f"Test {C.CODEC_LABELS[codec_id]} "
                           f"bitrate={_bitrate(codec_id, cfg['max']):g}k")
            b_q = cfg["max"]
            hi = trial(b_q)
            if not hi.quality_ok:
                ctx.notes.append(
                    f"{codec_id} : qualité insuffisante à {hi.bitrate:g} kb/s "
                    f"(SNR {hi.psnr:.1f} dB, SSIM spectra {hi.ssim:.3f}).")
                return results
            a_q = cfg["min"]
            lo = trial(a_q)
            best = lo if (lo.quality_ok and lo.projected_size <= hi.projected_size) else hi
            if not lo.quality_ok:
                iters = C.MAX_ITERATIONS if ctx.mode == "max" else C.FAST_ITERATIONS
                a, b = a_q, b_q
                for _ in range(iters):
                    if b - a <= 1:
                        break
                    mid = (a + b) // 2
                    limit = ctx.best_size()
                    if limit and mid > best.q and best.projected_size >= limit:
                        break
                    t = trial(mid)
                    if t.quality_ok:
                        b = mid
                        if t.projected_size < best.projected_size:
                            best = t
                    else:
                        a = mid

            reporter.stage(f"Encodage final {C.CODEC_LABELS[codec_id]} "
                           f"@{best.bitrate:g} kb/s")
            enc_full = os.path.join(ctx.workdir, f"full_{codec_id}.{ext}")
            params = encode_audio_sample(path, enc_full, codec_id, best.q, reporter)
            params["target_ext"] = os.path.splitext(path)[1].lower()
            params["duration"] = duration
            # Mesure finale sur le fichier entier
            p, s = audio_metrics(decode_audio_raw(path, reporter=reporter),
                                 decode_audio_raw(enc_full, reporter=reporter),
                                 sr=48000)
            tries = 0
            while (p < C.MIN_PSNR or s < C.MIN_SSIM) and best.q < cfg["max"] and tries < 2:
                tries += 1
                best.q = min(cfg["max"], best.q + max(1, (cfg["max"] - cfg["min"]) // 8))
                params = encode_audio_sample(path, enc_full, codec_id, best.q, reporter)
                params["target_ext"] = os.path.splitext(path)[1].lower()
                params["duration"] = duration
                p, s = audio_metrics(decode_audio_raw(path, reporter=reporter),
                                     decode_audio_raw(enc_full, reporter=reporter),
                                     sr=48000)
            with open(enc_full, "rb") as fh:
                payload = fh.read()
            res = CodecResult(
                name=f"{C.CODEC_LABELS[codec_id]} @{params['bitrate']:g}k",
                codec_id=codec_id, params=params, payload=payload,
                file_type=C.AUDIO, psnr=p, ssim=s,
                elapsed=time.monotonic() - t0,
                note=f"échantillon {sample_dur:g}s ; SNR sur waveform alignée ; "
                     f"SSIM spectrogramme ; {tries} ajustement(s) final(aux)",
                original_size=original_size)
            ctx.submit(res)
            results.append(res)
        except Exception as exc:
            msg = f"{codec_id} : {type(exc).__name__} — {short_error(exc)}"
            ctx.notes.append(msg)
            reporter.note(msg)
        finally:
            try:
                os.remove(enc_full)
            except (OSError, UnboundLocalError):
                pass
        return results

    results_global: list[CodecResult] = []
    with ThreadPoolExecutor(max_workers=C.MAX_WORKERS) as pool:
        futures = [pool.submit(run_codec, c) for c in available]
        for fut in as_completed(futures):
            for res in fut.result():
                results_global.append(res)
    return results_global
