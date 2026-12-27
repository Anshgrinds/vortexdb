"""Example 01: High-frequency sensor telemetry ingestion, range scans, and rollups."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile

from vortexdb import FillPolicy, RollupOptions, ScanOptions, VortexDB


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="vortex_ex01_") as tmpdir:
        db_path = Path(tmpdir) / "telemetry_db"

        with VortexDB.open_disk(db_path) as db:
            # Simulate 60 seconds of 10 Hz IMU/temperature telemetry (600 samples)
            series_temp = 1001
            points = [
                (t_ms, 22.0 + 3.5 * math.sin(t_ms / 5000.0))
                for t_ms in range(0, 60_000, 100)
            ]
            commit_seq = db.ingest_points(series_temp, points)
            print(f"Ingested {len(points)} samples at sequence #{commit_seq}")

            # Stream a sliced range scan without loading the entire series into RAM
            with db.scan_series(series_temp, 0, 10_000, ScanOptions(limit=5)) as cursor:
                print("First 5 samples:")
                for entry in cursor:
                    print(f"  ts={entry.timestamp} ms -> {entry.as_float64():.3f} C")

            # Compute 10-second tumbling window rollups
            buckets = db.rollup_series(
                series_temp,
                0,
                60_000,
                RollupOptions(window_size=10_000, fill_policy=FillPolicy.SKIP),
            )
            print("\n10-second tumbling rollups:")
            for b in buckets:
                print(
                    f"  [{b.window_start:5d}, {b.window_end:5d}) "
                    f"n={b.count:3d} avg={b.avg:.2f} min={b.min:.2f} max={b.max:.2f}"
                )

            db.checkpoint()
            print(f"\nStats: {db.stats()}")


if __name__ == "__main__":
    main()
