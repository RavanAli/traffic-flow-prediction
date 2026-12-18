#!/usr/bin/env python
"""Download the UCI Metro Interstate Traffic Volume CSV into data/raw/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, data_loader

if __name__ == "__main__":
    data_loader.download_dataset(force="--force" in sys.argv)
    print(config.RAW_CSV, data_loader.sha256(config.RAW_CSV))
