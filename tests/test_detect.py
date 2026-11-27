"""Tests unitaires de la détection de type."""

import os
import struct
import tempfile
import unittest

from core.detect import detect
from core import config as C


class DetectTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _write(self, name, data):
        p = os.path.join(self.tmp.name, name)
        with open(p, "wb") as fh:
            fh.write(data)
        return p

    def test_text_by_content(self):
        p = self._write("notes.dat", b"bonjour le monde\n" * 50)
        d = detect(p)
        self.assertEqual(d.file_type, C.TEXT)
        self.assertFalse(d.already_compressed)

    def test_png_signature_wins_over_extension(self):
        p = self._write("fake.txt", b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)
        d = detect(p)
        self.assertEqual(d.file_type, C.IMAGE)
        self.assertEqual(d.source, "signature")
        self.assertTrue(d.already_compressed)

    def test_wave_and_mp4(self):
        wav = self._write("a.mp3", b"RIFF" + struct.pack("<I", 40) + b"WAVE" + b"\x00" * 40)
        self.assertEqual(detect(wav).file_type, C.AUDIO)
        mp4 = self._write("b.avi", b"\x00\x00\x00\x18ftypisom" + b"\x00" * 40)
        self.assertEqual(detect(mp4).file_type, C.VIDEO)

    def test_extension_fallback(self):
        p = self._write("script.py", b"print('hello')\n" * 20)
        self.assertEqual(detect(p).file_type, C.TEXT)


if __name__ == "__main__":
    unittest.main()
