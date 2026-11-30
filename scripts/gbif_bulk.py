"""Request/parse a bulk GBIF DwC-A archive into an image-candidate parquet.

Examples::

    # Full request (GBIF_USER / GBIF_PASSWORD / GBIF_EMAIL from the env)
    python scripts/gbif_bulk.py --out data/candidates.parquet

    # Reuse an existing download key
    python scripts/gbif_bulk.py --key 0001234-241121153112345 --out data/candidates.parquet

    # Parse an archive already on disk
    python scripts/gbif_bulk.py --zip data/gbif/insecta.zip --out data/candidates.parquet
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_pipeline.gbif_bulk import (  # noqa: E402
    GBIFDownloadConfig,
    build_predicate,
    download_archive,
    parse_dwca_candidates,
    request_download,
    wait_for_download,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/candidates.parquet")
    parser.add_argument("--download-dir", default="data/gbif")
    parser.add_argument("--key", help="existing GBIF download key")
    parser.add_argument("--zip", help="existing DwC-A archive to parse")
    parser.add_argument("--class-key", type=int, default=216)
    parser.add_argument("--basis-of-record", nargs="*", default=None)
    parser.add_argument("--no-coordinate", action="store_true")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--poll", type=float, default=30.0)
    args = parser.parse_args()

    zip_path = Path(args.zip) if args.zip else None
    if zip_path is None:
        config = GBIFDownloadConfig.from_env()
        key = args.key
        if key is None:
            predicate = build_predicate(
                args.class_key,
                has_coordinate=not args.no_coordinate,
                basis_of_record=tuple(args.basis_of_record or ()) or None,
            )
            key = request_download(config, predicate)
            print(f"requested GBIF download {key}")
        link = wait_for_download(key, poll_interval=args.poll)
        zip_path = Path(args.download_dir) / f"{key}.zip"
        print(f"downloading {link} -> {zip_path}")
        download_archive(link, zip_path)

    out = parse_dwca_candidates(zip_path, args.out, max_rows=args.max_rows)
    print(f"candidates -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
