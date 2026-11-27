"""Compresseurs d'image : AVIF, JPEG XL, PNG-8, DjVu (si disponible).

Stratégie :
  1. miniature <= 512 px (ou crop) pour régler la qualité ;
  2. recherche dichotomique du plus petit paramètre qui passe PSNR/SSIM ;
  3. un seul encodage complet avec ce paramètre ;
  4. éventuel pré-traitement (léger redimensionnement / débruitage) comparé
     comme une « combinaison » distincte.

Le SSIM et le PSNR sont calculés avec scikit-image sur la miniature, puis
revérifiés sur l'image complète pour le résultat retenu.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image as PILImage

from . import config as C
from .metrics import image_metrics, load_image_rgb
from .result import CodecResult
from .utils import ProgressReporter, file_size, run_command, short_error, tool

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


@dataclass
class Trial:
    q: int
    params: dict[str, Any]
    projected_size: int
    psnr: float
    ssim: float
    quality_ok: bool
    note: str = ""


# ---------------------------------------------------------------------------
# Encodage / décodage d'une image
# ---------------------------------------------------------------------------
def _jxl_distance(q: int) -> float:
    """q (10..100, grand = meilleure qualité) -> distance libjxl."""
    return round(max(0.5, 20.0 - q * 0.2), 2)


def encode_image(img_rgb: np.ndarray, codec_id: str, q: int,
                 out_path: str, effort: int = 3) -> dict[str, Any]:
    """Écrit ``img_rgb`` avec le codec demandé. Renvoie les paramètres de décodage."""
    if cv2 is None:
        raise RuntimeError("opencv-python requis pour l'encodage d'images")
    if codec_id == "avif":
        bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        ok = cv2.imwrite(out_path, bgr, [cv2.IMWRITE_AVIF_QUALITY, int(q)])
        if not ok:
            raise RuntimeError("cv2 n'a pas pu écrire l'AVIF")
        return {"codec": "avif", "q": int(q)}
    if codec_id == "avif_ffmpeg":
        png = out_path + ".png"
        PILImage.fromarray(img_rgb).save(png)
        try:
            crf = int(round(63 - q * 0.55))  # q élevé -> CRF faible
            code, _, err = run_command([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", png,
                "-c:v", "libaom-av1", "-still-picture", "1", "-crf", str(crf),
                "-cpu-used", "6", "-pix_fmt", "yuv420p", out_path,
            ])
            if code != 0:
                raise RuntimeError(f"ffmpeg AVIF : {err[-300:]}")
        finally:
            try:
                os.remove(png)
            except OSError:
                pass
        return {"codec": "avif", "q": int(q), "variant_encoder": "ffmpeg"}
    if codec_id == "jxl":
        png = out_path + ".png"
        PILImage.fromarray(img_rgb).save(png)
        try:
            code, _, err = run_command([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", png,
                "-c:v", "libjxl", "-distance", str(_jxl_distance(q)),
                "-effort", str(effort), out_path,
            ])
            if code != 0:
                raise RuntimeError(f"ffmpeg JXL : {err[-300:]}")
        finally:
            try:
                os.remove(png)
            except OSError:
                pass
        return {"codec": "jxl", "q": int(q), "distance": _jxl_distance(q)}
    if codec_id == "png8":
        colors = int(np.clip(q, 8, 256))
        im = PILImage.fromarray(img_rgb)
        pal = im.quantize(colors=colors, method=PILImage.Quantize.MEDIANCUT,
                          dither=PILImage.Dither.NONE)
        pal.save(out_path, format="PNG", optimize=True, compress_level=9)
        return {"codec": "png8", "q": colors}
    if codec_id == "djvu":
        if not tool("cjb2"):
            raise RuntimeError("cjb2 (DjVuLibre) absent")
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        _, bilevel = cv2.threshold(gray, int(q), 255, cv2.THRESH_BINARY)
        tmp_pbm = out_path + ".pbm"
        PILImage.fromarray(bilevel).save(tmp_pbm)
        try:
            code, _, err = run_command(["cjb2", "-clean", tmp_pbm, out_path])
            if code != 0:
                raise RuntimeError(f"cjb2 : {err[-300:]}")
        finally:
            try:
                os.remove(tmp_pbm)
            except OSError:
                pass
        return {"codec": "djvu", "q": int(q)}
    raise ValueError(f"codec image inconnu : {codec_id}")


def decode_image_to_png(src: str, out_png: str, params: dict[str, Any],
                        reporter: ProgressReporter | None = None) -> str:
    """Décode n'importe quelle image produite par :func:`encode_image`."""
    codec = params.get("codec")
    if codec == "png8":
        with PILImage.open(src) as im:
            im.convert("RGB").save(out_png)
        return out_png
    if codec == "djvu":
        if not tool("ddjvu"):
            raise RuntimeError("ddjvu (DjVuLibre) absent : impossible de lire le DjVu")
        code, _, err = run_command(["ddjvu", "-format=ppm", src, out_png],
                                   reporter=reporter)
        if code != 0:
            raise RuntimeError(f"ddjvu : {err[-300:]}")
        return out_png
    # AVIF / JPEG XL : d'abord Pillow/cv2, puis ffmpeg en repli.
    try:
        load_image_rgb(src)
        with PILImage.open(src) as im:
            im.convert("RGB").save(out_png)
        return out_png
    except Exception:
        pass
    code, _, err = run_command([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", src,
        "-frames:v", "1", out_png,
    ], reporter=reporter)
    if code != 0:
        raise RuntimeError(f"ffmpeg (décodage image {codec}) : {err[-300:]}")
    return out_png


# ---------------------------------------------------------------------------
# Pré-traitements (« combinaisons »)
# ---------------------------------------------------------------------------
def _variant_image(img: np.ndarray, variant: str) -> np.ndarray:
    if variant == "none":
        return img
    if variant == "scale90":
        h, w = img.shape[:2]
        return cv2.resize(img, (max(1, int(w * 0.9)), max(1, int(h * 0.9))),
                          interpolation=cv2.INTER_AREA)
    if variant == "denoise":
        return cv2.fastNlMeansDenoisingColored(img, None, 3, 3, 7, 15)
    raise ValueError(variant)


# ---------------------------------------------------------------------------
# Évaluation
# ---------------------------------------------------------------------------
def evaluate(path: str, ctx) -> list[CodecResult]:
    original_size = file_size(path)
    full_img = load_image_rgb(path)
    h, w = full_img.shape[:2]
    scale = min(1.0, C.SAMPLE_MAX_SIDE / max(h, w))
    sample_img = _variant_image(full_img, "none")
    if scale < 1.0:
        sample_img = cv2.resize(sample_img, (max(1, int(w * scale)), max(1, int(h * scale))),
                                interpolation=cv2.INTER_AREA)
    px_ratio = (h * w) / max(1, sample_img.shape[0] * sample_img.shape[1])

    variants = ["none"]
    if ctx.mode == "max":
        variants += ["scale90", "denoise"]
    codecs = ["avif", "jxl", "png8"]
    if tool("cjb2") and tool("ddjvu"):
        codecs.append("djvu")
    else:
        ctx.notes.append("DjVuLibre absent (cjb2/ddjvu) : DjVu ignoré.")
    if not run_command_available("libaom-av1"):
        ctx.notes.append("ffmpeg libaom-av1 absent : variante AVIF/ffmpeg ignorée.")
    else:
        codecs.append("avif_ffmpeg")

    tasks = [(v, c) for v in variants for c in codecs]

    def run_task(variant: str, codec_id: str) -> list[CodecResult]:
        reporter: ProgressReporter = ctx.reporter
        results: list[CodecResult] = []
        try:
            ref = _variant_image(sample_img, variant)
            ref.tobytes()  # matérialise la miniature
            q_min, q_max = _quality_range(codec_id)
            ext = _extension(codec_id)

            def trial(q: int) -> Trial:
                reporter.check_cancel()
                enc = os.path.join(ctx.workdir, f"s_{codec_id}_{variant}_{q}.{ext}")
                dec = enc + ".png"
                try:
                    params = encode_image(ref, codec_id, q, enc, effort=3)
                    decoded = load_image_rgb(decode_image_to_png(enc, dec, params, reporter))
                    psnr, ssim = image_metrics(ref, decoded)
                    projected = int(file_size(enc) * px_ratio)
                    return Trial(q, params, projected, psnr, ssim,
                                 psnr >= C.MIN_PSNR and ssim >= C.MIN_SSIM,
                                 f"q={q}")
                finally:
                    for p in (enc, dec, enc + ".png"):
                        try:
                            os.remove(p)
                        except OSError:
                            pass

            reporter.stage(f"Test {C.CODEC_LABELS.get(codec_id, codec_id)} "
                           f"q={q_max} ({variant})")
            hi = trial(q_max)
            if not hi.quality_ok:
                low_size = hi.projected_size
                ctx.notes.append(
                    f"{codec_id}/{variant} : qualité insuffisante même à q={q_max} "
                    f"(PSNR {hi.psnr:.1f}, SSIM {hi.ssim:.3f}, ~{low_size} o).")
                return results
            lo = trial(q_min)
            best = hi
            if not lo.quality_ok:
                # Dichotomie : q croissant => qualité et taille croissantes.
                a, b = q_min, q_max
                iters = C.MAX_ITERATIONS if ctx.mode == "max" else C.FAST_ITERATIONS
                for _ in range(iters):
                    if b - a <= 1:
                        break
                    mid = (a + b) // 2
                    # Arrêt anticipé : si la taille projetée dépasse déjà le
                    # meilleur candidat global, inutile d'augmenter la qualité.
                    limit = ctx.best_size()
                    if limit and mid > best.q and best.projected_size >= limit:
                        break
                    t = trial(mid)
                    if t.quality_ok:
                        b = mid
                        if t.projected_size < best.projected_size or (
                                t.projected_size == best.projected_size and t.q < best.q):
                            best = t
                    else:
                        a = mid
            else:
                best = lo if lo.projected_size <= hi.projected_size else hi

            # Encodage complet UNE fois avec le paramètre retenu.
            reporter.stage(f"Encodage final {C.CODEC_LABELS.get(codec_id, codec_id)} "
                           f"({variant}, q={best.q})")
            full_ref = _variant_image(full_img, variant)
            enc_full = os.path.join(ctx.workdir, f"full_{codec_id}_{variant}.{ext}")
            dec_full = enc_full + ".png"
            try:
                params = encode_image(full_ref, codec_id, best.q, enc_full,
                                      effort=7 if ctx.mode == "max" else 5)
                # Vérification sur l'image entière ; on remonte la qualité au
                # besoin (2 essais maximum) si le sample était optimiste.
                tries = 0
                while tries < 3:
                    p, s = image_metrics(full_ref,
                                         load_image_rgb(decode_image_to_png(
                                             enc_full, dec_full, params, reporter)))
                    if p >= C.MIN_PSNR and s >= C.MIN_SSIM:
                        break
                    tries += 1
                    if best.q >= q_max:
                        break
                    best.q = min(q_max, best.q + max(3, (q_max - q_min) // 8))
                    params = encode_image(full_ref, codec_id, best.q, enc_full,
                                          effort=7 if ctx.mode == "max" else 5)
                with open(enc_full, "rb") as fh:
                    payload = fh.read()
                info = {
                    "codec": params["codec"], "q": best.q, "variant": variant,
                    "width": full_ref.shape[1], "height": full_ref.shape[0],
                    "distance": params.get("distance"),
                    "encoder": params.get("variant_encoder"),
                }
                res = CodecResult(
                    name=f"{C.CODEC_LABELS.get(codec_id, codec_id)}"
                         f"{' + ' + variant if variant != 'none' else ''}",
                    codec_id=params["codec"], params=info, payload=payload,
                    file_type=C.IMAGE, psnr=p, ssim=s,
                    elapsed=time.monotonic() - t_start,
                    note=f"échantillon 512 px ; q={best.q}; effort final "
                         f"{7 if ctx.mode == 'max' else 5}",
                    rescaled=variant == "scale90", original_size=original_size)
                ctx.submit(res)
                results.append(res)
            finally:
                for pth in (enc_full, dec_full, enc_full + ".png"):
                    try:
                        os.remove(pth)
                    except OSError:
                        pass
        except Exception as exc:
            msg = f"{codec_id}/{variant} : {type(exc).__name__} — {short_error(exc)}"
            ctx.notes.append(msg)
            reporter.note(msg)
        return results

    t_start = time.monotonic()
    results: list[CodecResult] = []
    with ThreadPoolExecutor(max_workers=C.MAX_WORKERS) as pool:
        futures = [pool.submit(run_task, v, c) for v, c in tasks]
        for fut in as_completed(futures):
            for res in fut.result():
                results.append(res)
    return results


def run_command_available(encoder: str) -> bool:
    """Vérifie qu'un encodeur ffmpeg est compilé (ex. libaom-av1)."""
    code, out, _ = run_command(["ffmpeg", "-hide_banner", "-encoders"])
    return code == 0 and encoder in out


def _quality_range(codec_id: str) -> tuple[int, int]:
    if codec_id == "png8":
        return 16, 256
    if codec_id == "djvu":
        return 96, 224
    if codec_id == "avif_ffmpeg":
        return 20, 95
    return 20, 95


def _extension(codec_id: str) -> str:
    return {
        "avif": "avif", "avif_ffmpeg": "avif", "jxl": "jxl",
        "png8": "png", "djvu": "djvu",
    }[codec_id]


def decode_payload(payload: bytes, out_path: str, params: dict[str, Any],
                   reporter: ProgressReporter | None = None) -> None:
    """Reconstruit l'image à partir du payload d'un .bin."""
    codec = params.get("codec", "png8")
    ext = "png" if codec == "png8" else _extension(codec)
    tmp = out_path + ".encoded." + ext
    with open(tmp, "wb") as fh:
        fh.write(payload)
    try:
        decode_image_to_png(tmp, out_path, params, reporter)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
