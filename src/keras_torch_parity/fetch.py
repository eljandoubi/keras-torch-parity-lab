"""Download a file once and check its size and sha256 before keeping it."""

import hashlib
import os
import urllib.request
from pathlib import Path

from .results import temporary_name

CHUNK = 1 << 20


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def fetch(url: str, destination: Path, sha256: str, size: int | None = None) -> Path:
    """Fetch url to destination unless a file with the right hash is already there."""
    if destination.exists() and sha256_of(destination) == sha256:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = temporary_name(destination)
    try:
        with (
            urllib.request.urlopen(url, timeout=120) as response,
            open(partial, "wb") as out,
        ):
            while block := response.read(CHUNK):
                out.write(block)
        found = partial.stat().st_size
        if size is not None and found != size:
            raise ValueError(f"{url}: expected {size} bytes, got {found}")
        found_hash = sha256_of(partial)
        if found_hash != sha256:
            raise ValueError(f"{url}: sha256 {found_hash} differs from {sha256}")
        os.replace(partial, destination)
    finally:
        partial.unlink(missing_ok=True)
    return destination
