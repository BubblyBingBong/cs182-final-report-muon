"""Fetch the published final MNIST weights from the project's GitHub release."""
import argparse
import csv
import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

RELEASE = "https://github.com/BubblyBingBong/cs182-final-report-muon/releases/download"
URL = f"{RELEASE}/mnist-checkpoints-v1/mnist-final-checkpoints.zip"
MANIFEST = Path("results/checkpoint_manifest.csv")


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def install_archive(url, needed):
    print(f"Downloading {url}", flush=True)
    with TemporaryDirectory(dir=MANIFEST.parent) as directory:
        archive = Path(directory) / "weights.zip"
        with urlopen(url, timeout=120) as response, archive.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        with ZipFile(archive) as bundle:
            for path, expected_hash in needed:
                staged = Path(directory) / "current.pt"
                with bundle.open(path.as_posix()) as src, staged.open("wb") as dest:
                    shutil.copyfileobj(src, dest)
                if digest(staged) != expected_hash:
                    raise ValueError(f"Checksum mismatch for {path}")
                path.parent.mkdir(parents=True, exist_ok=True)
                staged.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-sweep", action="store_true",
                        help="Download the final weights for all seed-0 main-sweep configurations.")
    args = parser.parse_args()
    manifest = MANIFEST.with_name("main_sweep_checkpoint_manifest.csv") if args.full_sweep else MANIFEST
    archives = {}
    with manifest.open(newline="") as source:
        entries = list(csv.DictReader(source))
    for row in entries:
        path = Path(row["path"])
        if path.exists():
            if digest(path) != row["sha256"]:
                raise SystemExit(f"{path} differs from the release. Move it aside to fetch the published copy.")
            continue
        url = (f"{RELEASE}/mnist-main-sweep-v1/mnist-main-sweep-{row['method']}.zip"
               if args.full_sweep else URL)
        archives.setdefault(url, []).append((path, row["sha256"]))
    for url, needed in archives.items():
        install_archive(url, needed)
    print(f"Verified all {len(entries)} checkpoint files in results/checkpoints/.")


if __name__ == "__main__":
    main()
