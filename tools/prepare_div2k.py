"""Extract the academic-use DIV2K training images and record provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath


SOURCE = "https://data.vision.ee.ethz.ch/cvl/DIV2K/"
ARCHIVE_URL = "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=Path("data/DIV2K_train_HR.zip"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/train"))
    parser.add_argument("--manifest", type=Path, default=Path("test_evidence/stage_m6/div2k_manifest.json"))
    args = parser.parse_args()
    archive = args.archive.resolve()
    output = args.out_dir.resolve()
    manifest = args.manifest.resolve()
    if not archive.is_file():
        raise FileNotFoundError(f"DIV2K archive not found: {archive}")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite training directory: {output}")
    if manifest.exists():
        raise FileExistsError(f"Refusing to overwrite dataset manifest: {manifest}")

    expected = re.compile(r"\d{4}\.png", re.IGNORECASE)
    with zipfile.ZipFile(archive) as zf:
        members = [item for item in zf.infolist()
                   if not item.is_dir() and expected.fullmatch(PurePosixPath(item.filename).name)]
        if len(members) != 800:
            raise ValueError(f"Expected 800 DIV2K HR images, found {len(members)}")
        output.parent.mkdir(parents=True, exist_ok=True)
        manifest.parent.mkdir(parents=True, exist_ok=True)
        records = []
        with tempfile.TemporaryDirectory(prefix=".div2k-extract-", dir=output.parent) as temporary:
            staging = Path(temporary)
            for member in members:
                name = PurePosixPath(member.filename).name
                target = staging / name
                digest = hashlib.sha256()
                with zf.open(member) as source, target.open("wb") as dest:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        dest.write(chunk)
                        digest.update(chunk)
                records.append({"file": name, "bytes": target.stat().st_size,
                                "sha256": digest.hexdigest()})
            staging.rename(output)

    manifest_data = {
        "dataset": "DIV2K train HR",
        "source": SOURCE,
        "archive_url": ARCHIVE_URL,
        "archive_file": archive.name,
        "archive_bytes": archive.stat().st_size,
        "archive_sha256": sha256_file(archive),
        "images_extracted": len(records),
        "license_note": (
            "For academic research use only under the DIV2K provider terms. "
            "Original image copyrights remain with their respective owners. "
            "Do not redistribute the source images."
        ),
        "extracted_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": sorted(records, key=lambda item: item["file"]),
    }
    manifest.write_text(json.dumps(manifest_data, indent=2) + "\n", encoding="utf-8")
    print(f"Extracted {len(records)} images to {output}")
    print(f"Manifest: {manifest}")
    print(f"Archive SHA-256: {manifest_data['archive_sha256']}")


if __name__ == "__main__":
    main()
