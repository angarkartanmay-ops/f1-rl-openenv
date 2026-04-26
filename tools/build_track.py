"""Build a Track NPZ from either captured F1 2020 telemetry or a synthetic preset.

Usage:
    python -m tools.build_track --synthetic silverstone
    python -m tools.build_track --synthetic monza
    python -m tools.build_track --from-capture data/captured/silverstone.jsonl --name silverstone
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from sim.track import Track, build_synthetic_silverstone, build_synthetic_monza, save_track


def _from_capture(path: Path, name: str, width: float = 14.0) -> Track:
    """Extract centerline from F1 2020 motion telemetry.

    We average the (x, z) positions at each lap_distance bin across multiple laps
    (z is the F1 2020 'forward axis on flat ground'; we use x,z as 2D plane).
    """
    rows = []
    laps = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("type") == "lap":
                laps.append(r)
            elif "world_pos_x" in r and "world_pos_z" in r:
                rows.append(r)
    if len(rows) < 100:
        raise SystemExit(f"Not enough motion records in {path} ({len(rows)})")

    # We don't have lap_distance in the motion record itself; align by t.
    rows.sort(key=lambda r: r["t"])
    laps.sort(key=lambda r: r["t"])
    xy = np.array([[r["world_pos_x"], r["world_pos_z"]] for r in rows], dtype=np.float64)

    # Subsample evenly along the recording, take 600 points
    if len(xy) > 600:
        idx = np.linspace(0, len(xy) - 1, 600, dtype=int)
        xy = xy[idx]

    # Center the track around (0,0)
    xy = xy - xy.mean(axis=0)

    track = Track(name=name, centerline=xy, width=width)
    return track


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", choices=["silverstone", "monza"], help="Build a built-in synthetic track")
    ap.add_argument("--from-capture", type=Path, help="JSONL produced by tools.capture_f1_2020")
    ap.add_argument("--name", default="silverstone", help="Track name (used in output filename)")
    ap.add_argument("--width", type=float, default=14.0)
    ap.add_argument("--out-dir", type=Path, default=Path("data/tracks"))
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        track = build_synthetic_silverstone() if args.synthetic == "silverstone" else build_synthetic_monza()
    elif args.from_capture:
        track = _from_capture(args.from_capture, args.name, width=args.width)
    else:
        ap.error("must give either --synthetic or --from-capture")

    out = args.out_dir / f"{track.name.replace('-', '_')}.npz"
    save_track(track, str(out))
    print(f"[build_track] saved {track.name} ({len(track.centerline)} pts, {track.total_length:.1f} m) to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
