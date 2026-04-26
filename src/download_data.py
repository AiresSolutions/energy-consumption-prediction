"""
Downloads the UCI Individual Household Electric Power Consumption dataset.
This is the same data hosted on Kaggle (uciml/electric-power-consumption-data-set),
fetched directly from UCI so no Kaggle API credentials are required.
"""
import os
import ssl
import sys
import zipfile
import urllib.request
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ZIP_PATH = DATA_DIR / "raw.zip"
TXT_PATH = DATA_DIR / "household_power_consumption.txt"


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if TXT_PATH.exists():
        print(f"[skip] dataset already extracted at {TXT_PATH}")
        return

    if not ZIP_PATH.exists():
        print(f"[download] {URL}")
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx))
        urllib.request.install_opener(opener)
        urllib.request.urlretrieve(URL, ZIP_PATH)
        print(f"[download] saved {ZIP_PATH.stat().st_size/1e6:.1f} MB")

    print("[extract] unzipping...")
    with zipfile.ZipFile(ZIP_PATH) as z:
        z.extractall(DATA_DIR)
    print(f"[extract] done -> {TXT_PATH}")


if __name__ == "__main__":
    sys.exit(main())
