"""Fetch the published final MNIST weights from the project's GitHub release."""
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


def main():
    with MANIFEST.open(newline="") as source:
        entries = list(csv.DictReader(source))
    needed = []
    for row in entries:
        path = Path(row["path"])
        if not path.exists():
            needed.append((path, row["sha256"]))
        elif digest(path) != row["sha256"]:
            raise SystemExit(f"{path} differs from the release. Move it aside to fetch the published copy.")
    if not needed:
        print(f"Verified all {len(entries)} checkpoint files.")
        return

    print(f"Downloading {URL}", flush=True)
    with TemporaryDirectory(dir=MANIFEST.parent) as directory:
        archive = Path(directory) / "weights.zip"
        with urlopen(URL, timeout=120) as response, archive.open("wb") as stream:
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
    print(f"Installed {len(needed)} checkpoint files in results/checkpoints/.")


if __name__ == "__main__":
    main()
