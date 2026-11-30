"""Download and selectively extract ApacheJIT CSV partitions from Zenodo."""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

# Record 5907847 is the resolved version of concept DOI 10.5281/zenodo.5907001
ZENODO_ZIP_URL = (
    "https://zenodo.org/records/5907847/files/"
    "apachejit_dataset_replication.zip?download=1"
)
DATA_DIR = Path(__file__).resolve().parent
ZIP_PATH = DATA_DIR / "apachejit_dataset_replication.zip"

REQUIRED_CSVS = (
    "apachejit_train.csv",
    "apachejit_test_large.csv",
    "apachejit_total.csv",
    "apachejit_test_small.csv",
)
ARCHIVE_DATASET_PREFIX = "apachejit/dataset/"


def all_csvs_present(data_dir: Path) -> bool:
    """Return True only if every required CSV exists and is non-empty."""
    return all(
        (data_dir / name).is_file() and (data_dir / name).stat().st_size > 0
        for name in REQUIRED_CSVS
    )


def download_zip(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> None:
    """Stream-download the Zenodo archive to a temporary file then rename atomically."""
    tmp_dest = dest.with_suffix(".zip.part")
    print(f"Downloading ApacheJIT archive from:\n  {url}")
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, open(tmp_dest, "wb") as out:
            total_bytes = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            while chunk := resp.read(chunk_size):
                out.write(chunk)
                downloaded += len(chunk)
                if total_bytes > 0:
                    pct = downloaded / total_bytes * 100
                    print(
                        f"\r  Downloaded {downloaded / (1024 * 1024):.1f} / "
                        f"{total_bytes / (1024 * 1024):.1f} MB ({pct:.1f}%)",
                        end="",
                        flush=True,
                    )
        print()
        tmp_dest.replace(dest)
    except Exception:
        tmp_dest.unlink(missing_ok=True)
        raise


def extract_dataset_csvs(zip_path: Path, target_dir: Path) -> list[Path]:
    """Extract only CSV files under apachejit/dataset/ directly into target_dir."""
    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            if not (
                info.filename.startswith(ARCHIVE_DATASET_PREFIX)
                and info.filename.endswith(".csv")
            ):
                continue

            # Use Path.name to flatten into target_dir and prevent zip-slip traversal.
            filename = Path(info.filename).name
            if not filename:
                continue
            out_path = target_dir / filename
            with zf.open(info, "r") as src, open(out_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted.append(out_path)
            print(f"  Extracted {out_path.name} ({out_path.stat().st_size / (1024 * 1024):.2f} MB)")
    return extracted


def main() -> int:
    parser = argparse.ArgumentParser(description="Download ApacheJIT CSVs from Zenodo.")
    parser.add_argument("--force", action="store_true", help="Re-download and overwrite CSVs.")
    parser.add_argument("--keep-zip", action="store_true", help="Keep the 82MB zip after extraction.")
    args = parser.parse_args()

    if not args.force and all_csvs_present(DATA_DIR):
        print(f"All required ApacheJIT CSVs already exist in {DATA_DIR}. Use --force to re-download.")
        return 0

    if args.force or not ZIP_PATH.exists():
        download_zip(ZENODO_ZIP_URL, ZIP_PATH)
    else:
        print(f"Using cached archive at {ZIP_PATH}")

    print(f"Extracting dataset CSVs into {DATA_DIR} (skipping non-dataset files)...")
    extract_dataset_csvs(ZIP_PATH, DATA_DIR)

    if not all_csvs_present(DATA_DIR):
        print("Error: one or more required CSV files are missing after extraction.", file=sys.stderr)
        return 1

    if not args.keep_zip:
        ZIP_PATH.unlink(missing_ok=True)
        print("Cleaned up temporary zip archive.")

    print("ApacheJIT dataset ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
