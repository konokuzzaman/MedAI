"""Download the open MedAI datasets, or print how to get them.

    python scripts/download_open_data.py --all
    python scripts/download_open_data.py --ptbxl --brfss

Credentialed datasets (MIMIC, Symile-MIMIC, VinDr-CXR, BRAX) and registration
datasets (CheXpert, PadChest) are never downloaded by this script.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import zipfile
from pathlib import Path

import requests

DATA = Path("data")

PTBXL_URL = (
    "https://physionet.org/static/published-projects/ptb-xl/"
    "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip"
)
BRFSS_URL = "https://www.cdc.gov/brfss/annual_data/{year}/files/LLCP{year}XPT.zip"


def download(url: str, dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            done = 0
            with open(dest, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    if total:
                        print(f"\r  {dest.name}: {done / total:6.1%}", end="")
        print()
        return True
    except requests.RequestException as e:
        print(f"  download failed: {e}")
        return False


def unzip(path: Path, to: Path) -> None:
    with zipfile.ZipFile(path) as z:
        z.extractall(to)
    path.unlink()


def get_ptbxl() -> None:
    print("PTB-XL (open, ~1.7 GB)")
    dest = DATA / "ptbxl" / "ptbxl.zip"
    if download(PTBXL_URL, dest):
        unzip(dest, DATA / "ptbxl")
    else:
        print("  Get it manually: https://physionet.org/content/ptb-xl/")


def get_brfss(year: int) -> None:
    print(f"BRFSS {year} (open)")
    dest = DATA / "brfss" / f"LLCP{year}XPT.zip"
    if download(BRFSS_URL.format(year=year), dest):
        unzip(dest, DATA / "brfss")
        for f in (DATA / "brfss").glob("*XPT*"):
            if f.name != f.name.strip():
                f.rename(f.with_name(f.name.strip()))
    else:
        print("  Get it manually: https://www.cdc.gov/brfss/annual_data/annual_data.htm")


def get_nih() -> None:
    print("NIH ChestX-ray14 (open, ~45 GB)")
    if shutil.which("kaggle"):
        cmd = ["kaggle", "datasets", "download", "-d", "nih-chest-xrays/data", "-p", str(DATA / "nih_cxr"), "--unzip"]
        print("  running:", " ".join(cmd))
        subprocess.run(cmd, check=False)
    else:
        print("  Install the Kaggle CLI (pip install kaggle) or download from https://nihcc.app.box.com/v/ChestXray-NIHCC")


def get_ddxplus() -> None:
    print("DDXPlus (open, CC-BY)")
    print("  Download the English release from the links at https://github.com/mila-iqia/ddxplus")
    print(f"  and unzip the release_* files into {DATA / 'ddxplus'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--ptbxl", action="store_true")
    ap.add_argument("--brfss", action="store_true")
    ap.add_argument("--brfss-year", type=int, default=2023)
    ap.add_argument("--nih", action="store_true")
    ap.add_argument("--ddxplus", action="store_true")
    a = ap.parse_args()
    if not any([a.all, a.ptbxl, a.brfss, a.nih, a.ddxplus]):
        ap.print_help()
        return
    if a.all or a.ddxplus:
        get_ddxplus()
    if a.all or a.brfss:
        get_brfss(a.brfss_year)
    if a.all or a.ptbxl:
        get_ptbxl()
    if a.all or a.nih:
        get_nih()


if __name__ == "__main__":
    main()
