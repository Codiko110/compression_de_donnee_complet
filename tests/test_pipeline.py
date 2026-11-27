"""Tests d'intégration : compression -> .bin -> décompression pour les 4 types.

Exécution : ``python3 -m unittest discover -s tests -v``
Les fichiers de test sont générés à la volée (aucun média externe requis).
"""

from __future__ import annotations

import os
import tempfile
import unittest
import wave

import numpy as np

from core import config as C, container, metrics, search
from core.utils import ProgressReporter, run_command, sha256_file


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        missing = search.check_environment()
        if missing:
            raise unittest.SkipTest("FFmpeg absent : " + " ; ".join(missing))

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.reporter = ProgressReporter()

    def path(self, name: str) -> str:
        return os.path.join(self.tmp.name, name)

    def roundtrip(self, src: str, expected_type: str) -> tuple:
        outcome = search.compress_file(src, "fast", self.reporter)
        self.assertEqual(outcome.file_type, expected_type)
        self.assertIsNotNone(outcome.best, msg=f"Aucun candidat : {outcome.reason}")
        blob = container.pack_container(src, outcome.best)
        bin_path = self.path("result.bin")
        with open(bin_path, "wb") as fh:
            fh.write(blob)
        header = container.read_header(bin_path)
        self.assertEqual(header["file_type"], expected_type)
        restored = self.path("restored_" + os.path.basename(src))
        info = container.unpack_container(bin_path, restored)
        self.assertEqual(info.original_size, os.path.getsize(src))
        return outcome, info, restored

    # ------------------------------------------------------------------
    def test_text_lossless(self):
        src = self.path("texte.txt")
        text = ("Le test de compression doit être sans perte.\n"
                "Compression, décompression, vérification SHA-256.\n") * 4000
        with open(src, "w", encoding="utf-8") as fh:
            fh.write(text)
        outcome, info, restored = self.roundtrip(src, C.TEXT)
        self.assertTrue(outcome.best.lossless)
        self.assertTrue(info.checksum_ok)
        with open(src, "rb") as a, open(restored, "rb") as b:
            self.assertEqual(a.read(), b.read())
        self.assertTrue(outcome.objective_met, outcome.reason)

    def test_image(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("opencv absent")
        src = self.path("image.png")
        y, x = np.mgrid[0:256, 0:256].astype(np.float32)
        img = np.zeros((256, 256, 3), np.uint8)
        img[:, :, 0] = np.clip(60 + 50 * np.sin(x / 18) + 20 * np.cos(y / 27), 0, 255)
        img[:, :, 1] = np.clip(100 + 40 * np.cos(x / 22), 0, 255)
        img[:, :, 2] = np.clip(140 + 30 * np.sin(y / 30), 0, 255)
        cv2.imwrite(src, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        outcome, info, restored = self.roundtrip(src, C.IMAGE)
        self.assertGreaterEqual(outcome.best.psnr, C.MIN_PSNR)
        self.assertGreaterEqual(outcome.best.ssim, C.MIN_SSIM)
        self.assertTrue(os.path.getsize(restored) > 0)

    def test_audio(self):
        src = self.path("audio.wav")
        sr, duration = 44100, 8
        t = np.arange(sr * duration) / sr
        x = (0.30 * np.sin(2 * np.pi * 440 * t) +
             0.25 * np.sin(2 * np.pi * 660 * t) +
             0.15 * np.sin(2 * np.pi * 880 * t))
        stereo = np.stack([x, 0.8 * x], axis=1)
        pcm = (np.clip(stereo, -1, 1) * 32767).astype("<i2")
        with wave.open(src, "wb") as wav:
            wav.setnchannels(2)
            wav.setsampwidth(2)
            wav.setframerate(sr)
            wav.writeframes(pcm.tobytes())
        outcome, info, restored = self.roundtrip(src, C.AUDIO)
        self.assertGreaterEqual(outcome.best.psnr, C.MIN_PSNR, outcome.reason)
        self.assertGreaterEqual(outcome.best.ssim, C.MIN_SSIM, outcome.reason)
        self.assertTrue(os.path.getsize(restored) > 1000)

    def test_video(self):
        src = self.path("video.mp4")
        code, _, err = run_command([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=15:duration=6",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p", src,
        ])
        self.assertEqual(code, 0, err)
        outcome, info, restored = self.roundtrip(src, C.VIDEO)
        self.assertGreaterEqual(outcome.best.psnr, C.MIN_PSNR, outcome.reason)
        self.assertGreaterEqual(outcome.best.ssim, C.MIN_SSIM, outcome.reason)
        self.assertTrue(os.path.getsize(restored) > 1000)

    def test_video_with_audio(self):
        """La piste audio doit survivre à la compression vidéo (et rester audible)."""
        src = self.path("video_audio.mp4")
        code, _, err = run_command([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=15:duration=6",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=6:sample_rate=44100",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
            "-shortest", src,
        ])
        self.assertEqual(code, 0, err)
        outcome, info, restored = self.roundtrip(src, C.VIDEO)
        self.assertGreaterEqual(outcome.best.psnr, C.MIN_PSNR, outcome.reason)
        self.assertGreaterEqual(outcome.best.ssim, C.MIN_SSIM, outcome.reason)
        self.assertTrue(outcome.best.params.get("has_audio"), outcome.reason)
        code, out, err = run_command([
            "ffprobe", "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=codec_name", "-of", "csv=p=0", restored,
        ])
        self.assertEqual(code, 0, err)
        self.assertTrue(out.strip(), "La vidéo restaurée n'a plus de piste audio")
        audio = metrics.decode_audio_raw(restored)
        self.assertGreater(float(np.max(np.abs(audio))), 0.01)

    def test_corrupt_header_detected(self):
        from core import text_codecs
        src = self.path("court.txt")
        with open(src, "wb") as fh:
            fh.write(b"abc abc abc\n" * 100)
        outcome = search.compress_file(src, "fast", self.reporter)
        blob = bytearray(container.pack_container(src, outcome.best))
        blob[3] ^= 0xFF  # corrupt the magic number
        bin_path = self.path("corrompu.bin")
        with open(bin_path, "wb") as fh:
            fh.write(blob)
        with self.assertRaises(container.ContainerError):
            container.read_header(bin_path)


if __name__ == "__main__":
    unittest.main()
