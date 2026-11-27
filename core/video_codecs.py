"""Compresseurs vidéo : H.265 (libx265), VP9 (libvpx-vp9), VP8 (libvpx).

Recherche dichotomique sur le CRF avec évaluation sur 8 s, encodage complet
unique, mesures PSNR/SSIM via les filtres ffmpeg ``psnr`` et ``ssim``.
Mode « Max » : comparaison supplémentaire avec un redimensionnement 0.75.

Quand la source possède une piste audio, elle est conservée : elle est
réencodée en Opus (Vorbis en repli) et muxée dans le même payload que la
vidéo.  Son bitrate est choisi d'après le budget restant pour rester sous la
limite de 30 % de la taille originale.  Les seuils PSNR/SSIM du cahier des
charges continuent de porter sur l'image.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

from . import config as C
from .metrics import probe_video, video_metrics_files
from .result import CodecResult
from .utils import ProgressReporter, file_size, run_command, short_error

# q = 51 - CRF : plus q est grand, meilleure est la qualité (et plus le fichier
# est gros).  Cela uniformise la dichotomie avec l'image et l'audio.
_CODECS: dict[str, dict[str, Any]] = {
    "hevc": {"encoder": "libx265", "ext": "mkv", "qmin": 3, "qmax": 39},
    "vp9": {"encoder": "libvpx-vp9", "ext": "webm", "qmin": 3, "qmax": 39},
    "vp8": {"encoder": "libvpx", "ext": "webm", "qmin": 3, "qmax": 39},
}

# Audio muxé dans le payload : Opus de préférence (accepté par WebM et MKV),
# Vorbis en repli.  Borne de bitrate pour préserver le budget global de 30 %.
_AUDIO_ENCODERS = (("libopus", "opus"), ("libvorbis", "vorbis"))
_AUDIO_MIN_KBPS = 16
_AUDIO_MAX_KBPS = 96
# Marge pour les en-têtes de conteneur et l'arrondi du débit réel.
_AUDIO_SAFETY = 0.96


@dataclass
class Trial:
    q: int
    crf: int
    params: dict[str, Any]
    projected_size: int
    psnr: float
    ssim: float
    quality_ok: bool


def _encoders_cache() -> str:
    code, out, _ = run_command(["ffmpeg", "-hide_banner", "-encoders"])
    return out if code == 0 else ""


def _probe_has_audio(path: str, reporter: ProgressReporter | None = None) -> bool:
    """Vrai si le fichier source contient au moins une piste audio."""
    code, out, _ = run_command([
        "ffprobe", "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=index", "-of", "csv=p=0", path,
    ], reporter=reporter)
    return code == 0 and bool(out.strip())


def _pick_audio_encoder(encoders: str) -> tuple[str, str] | None:
    """Premier encodeur audio compatible MKV/WebM disponible."""
    for encoder, name in _AUDIO_ENCODERS:
        if encoder in encoders:
            return encoder, name
    return None


def _audio_bitrate_kbps(original_size: int, duration: float,
                        video_size: int) -> int:
    """Bitrate audio (kb/s) tenant dans le budget de 30 % après la vidéo."""
    budget = max(0, int(C.TARGET_RATIO * original_size) - int(video_size))
    kbps = budget * _AUDIO_SAFETY * 8.0 / (1000.0 * max(duration, 0.5))
    return int(max(_AUDIO_MIN_KBPS, min(_AUDIO_MAX_KBPS, kbps)))


def _audio_estimate_size(bitrate_kbps: int, duration: float) -> int:
    """Taille approximative (octets) de la piste audio réencodée."""
    return int(bitrate_kbps * 1000.0 / 8.0 * max(duration, 0.0))


def encode_video(src: str, out_path: str, codec_id: str, q: int,
                 scale: float = 1.0, fast: bool = True,
                 reporter: ProgressReporter | None = None) -> dict[str, Any]:
    cfg = _CODECS[codec_id]
    crf = 51 - int(q)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", src]
    if scale != 1.0:
        cmd += ["-vf", f"scale=trunc(iw*{scale}/2)*2:trunc(ih*{scale}/2)*2"]
    cmd += ["-map", "0:v:0", "-an", "-c:v", cfg["encoder"], "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-threads", "4"]
    if codec_id == "hevc":
        cmd += ["-preset", "veryfast" if fast else "medium",
                "-x265-params", "log-level=none"]
    elif codec_id == "vp9":
        cmd += ["-b:v", "0", "-deadline", "realtime" if fast else "good",
                "-cpu-used", "5" if fast else "2"]
    elif codec_id == "vp8":
        cmd += ["-b:v", "0", "-deadline", "realtime" if fast else "good",
                "-cpu-used", "8" if fast else "2"]
    cmd.append(out_path)
    code, _, err = run_command(cmd, reporter=reporter, timeout=C.FFMPEG_TIMEOUT)
    if code != 0:
        raise RuntimeError(f"ffmpeg {codec_id} (CRF {crf}) : {err[-400:]}")
    return {"codec": codec_id, "crf": crf, "q": int(q), "encoder": cfg["encoder"],
            "ext": cfg["ext"], "scale": scale}


def mux_audio(src: str, video_path: str, out_path: str, bitrate_kbps: int,
              audio_encoder: str,
              reporter: ProgressReporter | None = None) -> None:
    """Ajoute la piste audio de ``src`` à la vidéo déjà encodée (copie de flux).

    La vidéo n'est pas réencodée : seul le flux audio est compressé, ce qui
    garde les mesures PSNR/SSIM de l'image inchangées.
    """
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
           "-i", video_path, "-i", src,
           "-map", "0:v:0", "-map", "1:a:0",
           "-c:v", "copy", "-c:a", audio_encoder, "-b:a", f"{bitrate_kbps}k"]
    if audio_encoder == "libopus":
        # Trames de 60 ms : moins d'en-têtes par seconde, donc un débit réel
        # proche du débit demandé (essentiel quand le budget est serré).
        cmd += ["-ac", "2", "-frame_duration", "60"]
    cmd.append(out_path)
    code, _, err = run_command(cmd, reporter=reporter, timeout=C.FFMPEG_TIMEOUT)
    if code != 0:
        raise RuntimeError(f"ffmpeg (muxage audio) : {err[-400:]}")


def decode_payload(payload: bytes, out_path: str, params: dict[str, Any],
                   reporter: ProgressReporter | None = None) -> str:
    """Reconstruit la vidéo **et sa piste audio** (copie de flux possible)."""
    codec = params.get("codec", "hevc")
    ext = "." + params.get("ext", "mkv")
    tmp = out_path + ".encoded" + ext
    with open(tmp, "wb") as fh:
        fh.write(payload)
    out = out_path
    try:
        target_ext = os.path.splitext(params.get("target_ext", ""))[1].lower()
        if not target_ext:
            target_ext = os.path.splitext(out_path)[1].lower()
        if not out.lower().endswith((".mkv", ".mp4", ".m4v", ".webm")):
            out += ".mkv"
            target_ext = ".mkv"

        has_audio = bool(params.get("has_audio"))
        audio_codec = params.get("audio_codec", "opus")

        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", tmp,
               "-map", "0:v:0"]
        if has_audio:
            cmd += ["-map", "0:a:0?"]

        video_copy = (
            (target_ext in (".mkv", ".mp4", ".m4v") and codec == "hevc") or
            (target_ext in (".mkv", ".webm") and codec in ("vp8", "vp9"))
        )
        # L'audio n'est copiable que si le conteneur cible accepte son codec.
        audio_copy = has_audio and (
            target_ext == ".mkv" or
            (target_ext == ".webm" and audio_codec in ("opus", "vorbis")) or
            (target_ext in (".mp4", ".m4v") and audio_codec == "aac")
        )

        if video_copy:
            cmd += ["-c:v", "copy"]
        elif target_ext == ".webm":
            cmd += ["-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "28"]
        else:
            cmd += ["-c:v", "libx264", "-preset", "fast", "-crf", "23"]

        if has_audio:
            if audio_copy:
                cmd += ["-c:a", "copy"]
            elif target_ext == ".webm":
                cmd += ["-c:a", "libopus", "-b:a", "96k"]
            else:
                cmd += ["-c:a", "aac", "-b:a", "96k"]
        cmd.append(out)
        code, _, err = run_command(cmd, reporter=reporter, timeout=C.FFMPEG_TIMEOUT)
        if code != 0:
            raise RuntimeError(f"ffmpeg (décodage vidéo) : {err[-400:]}")
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    return out


# ---------------------------------------------------------------------------
# Évaluation
# ---------------------------------------------------------------------------
def evaluate(path: str, ctx) -> list[CodecResult]:
    reporter: ProgressReporter = ctx.reporter
    original_size = file_size(path)
    info = probe_video(path, reporter)
    duration = info["duration"]
    if duration <= 0:
        ctx.notes.append("Durée vidéo inconnue : projection de taille approximative.")
        duration = 1.0
    sample_dur = min(duration, C.SAMPLE_SECONDS)
    ratio_full = duration / sample_dur

    sample = os.path.join(ctx.workdir, "video_sample.mkv")
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", path,
           "-map", "0:v:0", "-t", str(sample_dur), "-an",
           "-c:v", "ffv1", "-level", "3", sample]
    code, _, err = run_command(cmd, reporter=reporter, timeout=C.FFMPEG_TIMEOUT)
    if code != 0:
        ctx.notes.append(f"Impossible de décoder la vidéo : {err[-200:]}")
        return []
    encoders = _encoders_cache()
    available = [c for c, cfg in _CODECS.items() if cfg["encoder"] in encoders]
    for c in _CODECS:
        if c not in available:
            ctx.notes.append(f"Encodeur {_CODECS[c]['encoder']} absent : {c} ignoré.")

    source_has_audio = _probe_has_audio(path, reporter)
    audio = _pick_audio_encoder(encoders) if source_has_audio else None
    if source_has_audio and audio is None:
        ctx.notes.append("Piste audio détectée mais aucun encodeur Opus/Vorbis "
                         "disponible : audio non conservé.")

    def projected_with_audio(video_size: int) -> int:
        """Ajoute la taille estimée de l'audio à la projection vidéo."""
        if not audio:
            return video_size
        kbps = _audio_bitrate_kbps(original_size, duration, video_size)
        return video_size + _audio_estimate_size(kbps, duration)

    variants = [1.0]
    if ctx.mode == "max":
        variants.append(0.75)

    def run_task(codec_id: str, scale: float) -> list[CodecResult]:
        results: list[CodecResult] = []
        cfg = _CODECS[codec_id]
        t0 = time.monotonic()
        ext = cfg["ext"]
        enc_video = None
        enc_full = None

        def trial(q: int) -> Trial:
            reporter.check_cancel()
            enc = os.path.join(ctx.workdir, f"v_{codec_id}_{scale}_{q}.{ext}")
            try:
                params = encode_video(sample, enc, codec_id, q, scale,
                                      fast=True, reporter=reporter)
                p, s = video_metrics_files(sample, enc, reporter)
                projected = projected_with_audio(int(file_size(enc) * ratio_full))
                return Trial(q, params["crf"], params, projected, p, s,
                             p >= C.MIN_PSNR and s >= C.MIN_SSIM)
            finally:
                try:
                    os.remove(enc)
                except OSError:
                    pass

        try:
            reporter.stage(f"Test {C.CODEC_LABELS[codec_id]} "
                           f"CRF {51 - cfg['qmax']} (échantillon {sample_dur:g}s)")
            hi = trial(cfg["qmax"])
            if not hi.quality_ok:
                ctx.notes.append(
                    f"{codec_id} (échelle {scale}) : qualité insuffisante à CRF "
                    f"{hi.crf} (PSNR {hi.psnr:.1f}, SSIM {hi.ssim:.3f}).")
                return results
            lo = trial(cfg["qmin"])
            best = lo if (lo.quality_ok and lo.projected_size <= hi.projected_size) else hi
            if not lo.quality_ok:
                iters = C.MAX_ITERATIONS if ctx.mode == "max" else C.FAST_ITERATIONS
                a, b = cfg["qmin"], cfg["qmax"]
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
                           f"CRF {best.crf} (échelle {scale:g})")
            enc_video = os.path.join(ctx.workdir,
                                     f"full_{codec_id}_{scale}.video.{ext}")
            enc_full = os.path.join(ctx.workdir, f"full_{codec_id}_{scale}.{ext}")
            params = encode_video(path, enc_video, codec_id, best.q, scale,
                                  fast=False, reporter=reporter)
            params["target_ext"] = os.path.splitext(path)[1].lower()
            p, s = video_metrics_files(path, enc_video, reporter)
            tries = 0
            while (p < C.MIN_PSNR or s < C.MIN_SSIM) and best.q < cfg["qmax"] and tries < 2:
                tries += 1
                best.q = min(cfg["qmax"], best.q + max(2, (cfg["qmax"] - cfg["qmin"]) // 8))
                params = encode_video(path, enc_video, codec_id, best.q, scale,
                                      fast=False, reporter=reporter)
                params["target_ext"] = os.path.splitext(path)[1].lower()
                p, s = video_metrics_files(path, enc_video, reporter)

            target_size = int(C.TARGET_RATIO * original_size)
            if audio:
                audio_kbps = _audio_bitrate_kbps(original_size, duration,
                                                 file_size(enc_video))
                mux_audio(path, enc_video, enc_full, audio_kbps, audio[0], reporter)
                params.update({
                    "has_audio": True,
                    "audio_codec": audio[1],
                    "audio_encoder": audio[0],
                    "audio_bitrate": audio_kbps,
                })
                # Le réglage a utilisé le preset rapide : le preset final
                # « medium » garde souvent une marge de PSNR.  On la dépense
                # en augmentant le CRF pour faire tenir vidéo + audio sous
                # la limite de 30 %, sans jamais franchir les seuils qualité.
                fit_full = os.path.join(ctx.workdir,
                                        f"fit_{codec_id}_{scale}.{ext}")
                fits = 0
                while (file_size(enc_full) > target_size
                       and best.q > cfg["qmin"] and fits < 4):
                    fits += 1
                    reporter.check_cancel()
                    q_fit = best.q - 1
                    fit_video = os.path.join(ctx.workdir,
                                             f"fit_{codec_id}_{scale}.video.{ext}")
                    try:
                        fit_params = encode_video(path, fit_video, codec_id, q_fit,
                                                  scale, fast=False, reporter=reporter)
                        fp, fs = video_metrics_files(path, fit_video, reporter)
                        if fp < C.MIN_PSNR or fs < C.MIN_SSIM:
                            break
                        fb = _audio_bitrate_kbps(original_size, duration,
                                                 file_size(fit_video))
                        mux_audio(path, fit_video, fit_full, fb, audio[0], reporter)
                        if file_size(fit_full) < file_size(enc_full):
                            os.replace(fit_full, enc_full)
                            os.replace(fit_video, enc_video)
                            best.q = q_fit
                            p, s = fp, fs
                            audio_kbps = fb
                            params.update({"crf": fit_params["crf"],
                                           "q": fit_params["q"],
                                           "audio_bitrate": fb})
                    finally:
                        for tmp_path in (fit_video, fit_full):
                            try:
                                os.remove(tmp_path)
                            except OSError:
                                pass
            else:
                os.replace(enc_video, enc_full)
                params["has_audio"] = False

            with open(enc_full, "rb") as fh:
                payload = fh.read()
            note = (f"échantillon {sample_dur:g}s ; preset final medium/good ; "
                    f"{tries} ajustement(s)")
            if audio:
                note += f" ; audio {audio[1]} @{audio_kbps} kb/s conservé"
                if len(payload) > target_size:
                    note += " ; budget 30 % non atteint (audio conservé)"
            res = CodecResult(
                name=f"{C.CODEC_LABELS[codec_id]} CRF {params['crf']}"
                     f"{' + resize 0.75' if scale != 1.0 else ''}",
                codec_id=codec_id, params=params, payload=payload,
                file_type=C.VIDEO, psnr=p, ssim=s,
                elapsed=time.monotonic() - t0,
                note=note,
                rescaled=scale != 1.0, original_size=original_size)
            ctx.submit(res)
            results.append(res)
        except Exception as exc:
            msg = f"{codec_id}/{scale} : {type(exc).__name__} — {short_error(exc)}"
            ctx.notes.append(msg)
            reporter.note(msg)
        finally:
            for tmp_path in (enc_video, enc_full):
                if tmp_path:
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass
        return results

    results: list[CodecResult] = []
    with ThreadPoolExecutor(max_workers=C.MAX_WORKERS) as pool:
        futures = [pool.submit(run_task, c, s) for c in available for s in variants]
        for fut in as_completed(futures):
            for res in fut.result():
                results.append(res)
    return results
