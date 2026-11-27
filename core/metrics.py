"""Mesures de qualité objectives.

* Image : PSNR et SSIM (scikit-image, canal RGB).
* Audio : SNR sur la forme d'onde alignée + SSIM sur le spectrogramme
  (traité comme une image, comme demandé dans le cahier des charges).
* Vidéo : PSNR et SSIM calculés par les filtres ffmpeg sur la vidéo complète.

Toutes les fonctions tolérantes aux erreurs renvoient ``(None, None)`` et
laissent l'appelant décider : un codec qui ne produit pas de mesures n'est pas
considéré comme « réussi ».
"""

from __future__ import annotations

import math
import re
from typing import Optional

import numpy as np
from PIL import Image as PILImage

from .config import FFMPEG_TIMEOUT, SAMPLE_MAX_SIDE
from .utils import ProgressReporter, run_command

try:
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    _HAS_SKIMAGE = True
except ImportError:  # pragma: no cover - dépendance obligatoire mais garde-fou
    _HAS_SKIMAGE = False


# ---------------------------------------------------------------------------
# Image
# ---------------------------------------------------------------------------
def load_image_rgb(path: str) -> np.ndarray:
    """Charge une image en RGB, y compris AVIF/JXL (cv2 en repli)."""
    try:
        with PILImage.open(path) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
    except Exception:
        import cv2
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Image illisible : {path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _shrink(img: np.ndarray, max_side: int = SAMPLE_MAX_SIDE) -> np.ndarray:
    h, w = img.shape[:2]
    if max(h, w) <= max_side:
        return img
    scale = max_side / max(h, w)
    import cv2
    return cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))),
                      interpolation=cv2.INTER_AREA)


def image_metrics(orig: np.ndarray, reco: np.ndarray) -> tuple[float, float]:
    """PSNR (dB) et SSIM entre deux images RGB uint8."""
    if orig.shape != reco.shape:
        import cv2
        reco = cv2.resize(reco, (orig.shape[1], orig.shape[0]),
                          interpolation=cv2.INTER_AREA)
    a = _shrink(orig)
    b = _shrink(reco)
    if not _HAS_SKIMAGE:  # pragma: no cover
        mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
        return (10 * math.log10(255 * 255 / mse) if mse else 100.0), 0.0
    psnr = float(peak_signal_noise_ratio(a, b, data_range=255))
    ssim = float(structural_similarity(a, b, channel_axis=2, data_range=255))
    return psnr, ssim


def image_metrics_files(orig_path: str, reco_path: str) -> tuple[float, float]:
    return image_metrics(load_image_rgb(orig_path), load_image_rgb(reco_path))


# ---------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------
def decode_audio_raw(path: str, sr: int = 48000, ch: int = 2,
                     reporter: ProgressReporter | None = None) -> np.ndarray:
    """Décode un flux audio en ``float32`` (échantillons, canaux) via ffmpeg."""
    code, out, err = run_command([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", path,
        "-map", "0:a:0", "-ac", str(ch), "-ar", str(sr),
        "-f", "f32le", "-c:a", "pcm_f32le", "pipe:1",
    ], reporter=reporter, timeout=FFMPEG_TIMEOUT, raw=True)
    if code != 0:
        raise RuntimeError(f"ffmpeg (décodage audio) : {err[-400:]}")
    arr = np.frombuffer(out, dtype="<f4").copy()
    return arr.reshape(-1, ch)


def decode_audio_to_file(path: str, out_path: str, sr: int = 48000, ch: int = 2,
                         out_codec: str | None = None,
                         reporter: ProgressReporter | None = None) -> None:
    """Décode un audio vers un fichier (WAV PCM par défaut)."""
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", path,
           "-map", "0:a:0", "-ac", str(ch), "-ar", str(sr)]
    if out_codec:
        cmd += ["-c:a", out_codec]
    else:
        cmd += ["-c:a", "pcm_s16le"]
    cmd.append(out_path)
    code, _, err = run_command(cmd, reporter=reporter, timeout=FFMPEG_TIMEOUT)
    if code != 0:
        raise RuntimeError(f"ffmpeg (écriture audio) : {err[-400:]}")


def _align(x: np.ndarray, y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Compense le délai du codeur (corrélation croisée FFT) et recadre.

    Les codeurs AC-3 / WMA insèrent parfois des échantillons de padding en
    tête : les deux signaux n'ont donc pas forcément la même longueur.  On
    cherche le décalage sur les tableaux complets, puis on ne conserve que la
    zone commune (sans zéro artificiel qui fausserait le SNR).
    """
    nx, ny = len(x), len(y)
    n = 1 << int(math.ceil(math.log2(nx + ny + 1)))
    corr = np.fft.irfft(np.fft.rfft(x, n) * np.conj(np.fft.rfft(y, n)), n)
    lags = np.where(np.arange(n) <= n // 2, np.arange(n), np.arange(n) - n)
    max_lag = min(sr, max(1, min(nx, ny) // 4))
    mask = np.abs(lags) <= max_lag
    lag = int(lags[mask][np.argmax(corr[mask])])
    # Convention FFT : un pic à +lag signifie que y est en AVANCE de « lag »
    # échantillons sur x (vérifié expérimentalement avec WMA/AC-3).
    sx, sy = (lag, 0) if lag > 0 else (0, -lag)
    m = min(nx - sx, ny - sy)
    if m <= 0:
        return x[:0], y[:0]
    return x[sx:sx + m], y[sy:sy + m]


def _spectrogram_ssim(x: np.ndarray, y: np.ndarray, sr: int) -> float:
    """SSIM entre spectrogrammes log-magnitude (image 256x256)."""
    from scipy import signal
    nperseg = min(1024, max(256, len(x) // 4))
    nperseg = 2 ** int(math.floor(math.log2(nperseg)))
    _, _, sx = signal.stft(x, fs=sr, nperseg=nperseg,
                           noverlap=nperseg * 3 // 4, boundary="zeros")
    _, _, sy = signal.stft(y, fs=sr, nperseg=nperseg,
                           noverlap=nperseg * 3 // 4, boundary="zeros")
    ax = np.log1p(np.abs(sx) * 20)
    ay = np.log1p(np.abs(sy) * 20)
    both = np.concatenate((ax.ravel(), ay.ravel()))
    lo, hi = np.percentile(both, [1, 99])
    if hi <= lo:
        return 1.0

    def to_img(a):
        q = np.clip((a - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
        import cv2
        return cv2.resize(q, (256, 256), interpolation=cv2.INTER_AREA)

    if not _HAS_SKIMAGE:  # pragma: no cover
        return 0.0
    return float(structural_similarity(to_img(ax), to_img(ay), data_range=255))


def audio_metrics(orig: np.ndarray, reco: np.ndarray, sr: int = 48000) -> tuple[float, float]:
    """SNR (dB) et SSIM du spectrogramme après alignement temporel."""
    x = np.asarray(orig, dtype=np.float64)
    y = np.asarray(reco, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if min(len(x), len(y)) < sr // 10:
        return 0.0, 0.0
    x, y = _align(x, y, sr)
    m = len(x)
    if m < sr // 10:
        return 0.0, 0.0
    # On ignore 50 ms de chaque côté (transitoires de début/fin du codeur)
    cut = min(sr // 20, m // 10)
    x, y = x[cut:m - cut], y[cut:m - cut]
    noise = x - y
    energy = float(np.dot(x, x))
    err = float(np.dot(noise, noise))
    snr = 10 * math.log10(energy / err) if err > 0 and energy > 0 else (100.0 if err == 0 else 0.0)
    ssim = _spectrogram_ssim(x, y, sr)
    return float(snr), float(ssim)


def audio_metrics_files(orig_path: str, reco_path: str, sr: int = 48000,
                        reporter: ProgressReporter | None = None) -> tuple[float, float]:
    x = decode_audio_raw(orig_path, sr=sr, reporter=reporter)
    y = decode_audio_raw(reco_path, sr=sr, reporter=reporter)
    return audio_metrics(x, y, sr=sr)


# ---------------------------------------------------------------------------
# Vidéo
# ---------------------------------------------------------------------------
def probe_video(path: str, reporter: ProgressReporter | None = None) -> dict:
    """Largeur, hauteur, durée et fps d'une vidéo (ffprobe)."""
    code, out, err = run_command([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,duration,r_frame_rate,nb_frames", "-of", "json", path,
    ], reporter=reporter, timeout=FFMPEG_TIMEOUT)
    if code != 0:
        raise RuntimeError(f"ffprobe : {err[-300:]}")
    import json
    data = json.loads(out).get("streams", [{}])[0]
    fps = 25.0
    try:
        num, den = data.get("r_frame_rate", "25/1").split("/")
        fps = float(num) / float(den)
    except Exception:
        pass
    return {
        "width": int(data.get("width", 0)),
        "height": int(data.get("height", 0)),
        "duration": float(data.get("duration", 0.0)),
        "fps": fps,
    }


def video_metrics_files(orig_path: str, reco_path: str,
                        reporter: ProgressReporter | None = None) -> tuple[float, float]:
    """PSNR/SSIM ffmpeg : ``[référence][encodé]`` avec setpts normalisé."""
    try:
        ref = probe_video(orig_path, reporter)
        enc = probe_video(reco_path, reporter)
    except Exception:
        return 0.0, 0.0
    # Les dimensions doivent correspondre (pré-traitement éventuel inclus).
    scale = ""
    if ref["width"] and enc["width"] and (ref["width"], ref["height"]) != (enc["width"], enc["height"]):
        scale = f"scale={enc['width']}:{enc['height']},"

    # Les conteneurs ont des timebases différentes (MP4 1/15360, MKV 1/1000) :
    # setpts=PTS-STARTPTS alone décale les frames. On réindexe les PTS par
    # numéro de frame pour garantir une comparaison frame à frame.
    fps = ref["fps"] or 25.0
    setpts = f"settb=AVTB,setpts=N/{fps:.6f}/TB"

    def run(filter_name: str, pattern: str) -> Optional[float]:
        graph = (f"[1:v]{setpts},{scale}format=yuv420p[ref];"
                 f"[0:v]{setpts},format=yuv420p[dis];"
                 f"[ref][dis]{filter_name}[out]")
        cmd = ["ffmpeg", "-hide_banner", "-nostats", "-loglevel", "info",
               "-i", reco_path, "-i", orig_path,
               "-filter_complex", graph, "-map", "[out]", "-an", "-f", "null", "-"]
        code, _, err = run_command(cmd, reporter=reporter, timeout=FFMPEG_TIMEOUT)
        if code != 0 and not err:
            return None
        matches = re.findall(pattern, err)
        if not matches:
            return None
        val = matches[-1]
        if val.startswith("inf"):
            return 100.0
        try:
            return float(val)
        except ValueError:
            return None

    psnr = run("psnr", r"average:([0-9.]+|inf)")
    ssim = run("ssim", r"All:([0-9.]+)")
    return (psnr if psnr is not None else 0.0, ssim if ssim is not None else 0.0)


def extract_video_frame(path: str, out_png: str, seconds: float = 1.0,
                        reporter: ProgressReporter | None = None) -> None:
    code, _, err = run_command([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", str(seconds),
        "-i", path, "-frames:v", "1", out_png,
    ], reporter=reporter, timeout=FFMPEG_TIMEOUT)
    if code != 0:
        raise RuntimeError(f"Extraction de frame : {err[-300:]}")
