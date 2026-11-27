"""Constantes globales et métadonnées des codecs.

Toutes les valeurs seuils demandées par le cahier des charges sont regroupées ici
pour être facilement modifiables.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Objectifs / contraintes de qualité
# ---------------------------------------------------------------------------
TARGET_RATIO = 0.30          # taille finale <= 30 % de la taille originale
MIN_PSNR = 35.0              # dB
MIN_SSIM = 0.95

# ---------------------------------------------------------------------------
# Stratégie d'échantillonnage et de recherche
# ---------------------------------------------------------------------------
SAMPLE_SECONDS = 8           # extrait audio / vidéo utilisé pour le réglage
SAMPLE_MAX_SIDE = 512        # plus grand côté d'une miniature d'image
FAST_ITERATIONS = 4          # itérations de dichotomie en mode « Rapide »
MAX_ITERATIONS = 6           # itérations de dichotomie en mode « Max compression »
MAX_WORKERS = 4              # candidats évalués en parallèle
CHUNK_SIZE = 1 << 20         # lecture / écriture par blocs de 1 MiB
BWT_MAX_BYTES = 65536        # au-delà, la BWT naïve devient trop coûteuse
FFMPEG_TIMEOUT = 900         # garde-fou (s) pour un appel ffmpeg

# ---------------------------------------------------------------------------
# Types de fichiers
# ---------------------------------------------------------------------------
TEXT = "text"
IMAGE = "image"
AUDIO = "audio"
VIDEO = "video"
FILE_TYPES = (TEXT, IMAGE, AUDIO, VIDEO)
TYPE_LABELS = {TEXT: "Texte", IMAGE: "Image", AUDIO: "Audio", VIDEO: "Vidéo"}

# ---------------------------------------------------------------------------
# Conteneur binaire .bin
# ---------------------------------------------------------------------------
BIN_MAGIC = b"MCM1"          # Media Compression Manager, v1
BIN_VERSION = 1
CHECKSUM_SHA256 = 1
FLAG_LOSSLESS = 1 << 0       # le payload doit se décompresser octet pour octet
FLAG_RESCALED = 1 << 1       # les dimensions (image/vidéo) ont été réduites

# ---------------------------------------------------------------------------
# Catégories de codecs (clés utilisées dans l'en-tête .bin)
# ---------------------------------------------------------------------------
TEXT_CODECS = ("xz", "bzip2", "brotli", "7z_ppm", "7z_lzma2", "lz4hc", "bwt_mtf_bz2")
IMAGE_CODECS = ("avif", "jxl", "png8", "djvu")
AUDIO_CODECS = ("opus", "ac3", "dts", "wma", "amrnb", "amrwb")
VIDEO_CODECS = ("hevc", "vp9", "vp8")

CODEC_LABELS = {
    "xz": "xz (LZMA2, preset 9e)",
    "bzip2": "Bzip2 (niveau 9)",
    "brotli": "Brotli (q11, fenêtre 24)",
    "7z_ppm": "7-Zip PPMd",
    "7z_lzma2": "7-Zip LZMA2",
    "lz4hc": "LZ4 HC",
    "bwt_mtf_bz2": "BWT + MTF + BZip2",
    "avif": "AVIF",
    "avif_ffmpeg": "AVIF (ffmpeg/aom)",
    "jxl": "JPEG XL",
    "png8": "PNG-8 (palette)",
    "djvu": "DjVu",
    "opus": "Opus",
    "ac3": "AC-3",
    "dts": "DTS",
    "wma": "WMA v2",
    "amrnb": "AMR-NB",
    "amrwb": "AMR-WB",
    "hevc": "H.265 / HEVC (libx265)",
    "vp9": "VP9 (libvpx-vp9)",
    "vp8": "VP8 (libvpx)",
}
