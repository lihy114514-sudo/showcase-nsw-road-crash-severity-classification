from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import requests

from .config import RAW_DIR, SOURCES


class DownloadError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_sources(raw_dir: Path = RAW_DIR, timeout: int = 90) -> list[dict[str, str]]:
    """Download the two official CRASH workbooks and write a provenance manifest."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, str]] = []

    for source in SOURCES:
        destination = raw_dir / source["filename"]
        if not destination.exists():
            try:
                with requests.get(source["url"], stream=True, timeout=timeout) as response:
                    response.raise_for_status()
                    with destination.open("wb") as stream:
                        for chunk in response.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                stream.write(chunk)
            except requests.RequestException as exc:
                destination.unlink(missing_ok=True)
                instructions = (
                    f"Could not download {source['filename']}. Download it from the TfNSW portal "
                    f"and place it in {raw_dir}. Source URL: {source['url']}"
                )
                raise DownloadError(instructions) from exc

        manifest.append(
            {
                "release": source["name"],
                "filename": source["filename"],
                "url": source["url"],
                "sha256": sha256(destination),
                "accessed_at_utc": datetime.now(timezone.utc).isoformat(),
                "licence": "Creative Commons Attribution",
                "licence_source": "https://data.nsw.gov.au/data/en/dataset/2-nsw-crash-data",
            }
        )

    (raw_dir / "source_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    for item in download_sources():
        print(f"Downloaded {item['filename']} ({item['sha256'][:12]}...)")
