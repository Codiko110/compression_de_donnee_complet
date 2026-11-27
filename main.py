#!/usr/bin/env python3
"""Point d'entrée du compresseur multimodal.

Usage : python3 main.py
"""

from __future__ import annotations

import sys

from gui import main


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
