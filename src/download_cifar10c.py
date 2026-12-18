#!/usr/bin/env python3
"""Download CIFAR-10-C into /CIFAR-10-C without saving the tar archive."""

import os
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from urllib.error import URLError
from urllib.request import Request, urlopen


ROOT_DIR = Path("/")
DATASET_NAME = "CIFAR-10-C"
DATASET_DIR = ROOT_DIR / DATASET_NAME
DOWNLOAD_URL = (
    "https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1"
)


def extract_dataset(response, destination):
    with tarfile.open(fileobj=response, mode="r|*") as archive:
        for member in archive:
            member_path = PurePosixPath(member.name)
            parts = tuple(part for part in member_path.parts if part not in ("", "."))
            if (member_path.is_absolute() or ".." in parts or not parts
                    or parts[0] != DATASET_NAME):
                raise tarfile.TarError(
                    f"Unexpected path in CIFAR-10-C archive: {member.name}")

            target = destination.joinpath(*parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(member)
                if source is None:
                    raise tarfile.TarError(
                        f"Could not read archive member: {member.name}")
                with source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
            else:
                raise tarfile.TarError(
                    f"Unsupported archive entry: {member.name}")


def main():
    if DATASET_DIR.exists():
        raise SystemExit(
            f"Refusing to overwrite existing dataset directory: {DATASET_DIR}")

    print(f"Downloading and extracting CIFAR-10-C into {DATASET_DIR} "
          "(about 2.9 GB)...", flush=True)
    try:
        with tempfile.TemporaryDirectory(
                prefix=".cifar10c-download-", dir=ROOT_DIR) as temporary_dir:
            staging_dir = Path(temporary_dir) / DATASET_NAME
            request = Request(
                DOWNLOAD_URL,
                headers={"User-Agent": "ECE1553-Project CIFAR-10-C downloader"},
            )
            with urlopen(request, timeout=60) as response:
                extract_dataset(response, Path(temporary_dir))

            if not (staging_dir / "labels.npy").is_file():
                raise tarfile.TarError(
                    "Archive did not contain CIFAR-10-C/labels.npy")
            if DATASET_DIR.exists():
                raise FileExistsError(
                    f"Dataset directory appeared during download: {DATASET_DIR}")
            os.rename(staging_dir, DATASET_DIR)
    except PermissionError as error:
        raise SystemExit(
            f"Cannot write to the filesystem root. Run this script with "
            f"appropriate privileges, for example: sudo python3 "
            f"{Path(__file__).resolve()}") from error
    except (OSError, tarfile.TarError, URLError) as error:
        raise SystemExit(f"CIFAR-10-C download failed: {error}") from error

    print(f"CIFAR-10-C is ready in {DATASET_DIR}")


if __name__ == "__main__":
    main()
