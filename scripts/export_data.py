"""Read-only, chunked export of Project 1 USGS and EMSC tables.

Run from the TremorLens-ML repository root:
    python scripts/export_data.py

DATABASE_URL must be configured in the local .env file.
The connection is configured read-only at the PostgreSQL session level.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL, make_url

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CHUNK_SIZE = 20_000

USGS_QUERY = """
SELECT
    event_id, event_time, latitude, longitude, depth_km, magnitude,
    mag_type, place, felt, cdi, mmi, alert, status, tsunami, sig,
    net, code, nst, dmin, rms, gap, ingested_at
FROM usgs_events
ORDER BY event_time, event_id
"""

EMSC_QUERY = """
SELECT
    event_id, event_time, latitude, longitude, depth_km, magnitude,
    mag_type, place, felt, cdi, mmi, sig, auth, source_catalog,
    last_update, ingested_at
FROM emsc_events
ORDER BY event_time, event_id
"""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def export_table(connection, query: str, output_path: Path) -> int:
    if output_path.exists():
        output_path.unlink()

    row_count = 0
    first_chunk = True
    for chunk in pd.read_sql_query(text(query), connection, chunksize=CHUNK_SIZE):
        chunk.to_csv(
            output_path,
            index=False,
            mode="w" if first_chunk else "a",
            header=first_chunk,
        )
        row_count += len(chunk)
        first_chunk = False

    # Ensure an empty table still produces a CSV with column headers.
    if first_chunk:
        empty = pd.read_sql_query(text(query + " LIMIT 0"), connection)
        empty.to_csv(output_path, index=False)

    return row_count


def main() -> None:
    load_dotenv(ROOT / ".env")
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise SystemExit(
            "DATABASE_URL is missing. Copy .env.example to .env and configure it locally."
        )

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    url = make_url(database_url)

    # Enforce a read-only PostgreSQL session. This script only runs SELECT queries.
    engine = create_engine(
        url,
        pool_pre_ping=True,
        connect_args={"options": "-c default_transaction_read_only=on"},
    )

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "Project 1 Neon PostgreSQL (read-only)",
        "chunk_size": CHUNK_SIZE,
        "exports": {},
    }

    try:
        with engine.connect() as connection:
            # Explicitly verify the session is read-only before exporting.
            read_only = connection.execute(
                text("SHOW default_transaction_read_only")
            ).scalar()
            if str(read_only).lower() not in {"on", "true", "1"}:
                raise RuntimeError("Database session is not read-only; export aborted.")

            for table_name, query in (
                ("usgs_events", USGS_QUERY),
                ("emsc_events", EMSC_QUERY),
            ):
                output_path = RAW_DIR / f"{table_name}.csv"
                print(f"Exporting {table_name} ...")
                rows = export_table(connection, query, output_path)
                manifest["exports"][table_name] = {
                    "file": str(output_path.relative_to(ROOT)),
                    "rows": rows,
                    "sha256": sha256_file(output_path),
                }
                print(f"  Exported {rows:,} rows -> {output_path}")

        manifest_path = RAW_DIR / "export_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"\nExport complete. Manifest: {manifest_path}")
        print("No database records were modified.")
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
