"""Capture F1 2020 UDP telemetry into a JSONL file.

Setup in-game (Codemasters F1 2020):
    Settings -> Telemetry Settings:
        UDP Telemetry: On
        UDP IP Address: 127.0.0.1   (or this machine's LAN IP if running across machines)
        UDP Port: 20777             (default)
        UDP Send Rate: 60 Hz
        UDP Format: 2020

Then run this script while you drive a few laps:
    python -m tools.capture_f1_2020 --out data/captured/silverstone.jsonl --duration 600

Each line is a JSON record with the most useful fields extracted from
PacketCarTelemetryData and PacketLapData. The schema is:
    {
        "t": float,                # local-clock seconds since start of capture
        "session_uid": int,
        "frame_id": int,
        "speed_kmh": int,
        "throttle": float, "brake": float, "steer": float,
        "gear": int, "rpm": int, "drs": int,
        "ers_deploy_mode": int, "ers_store_j": int, "ers_deployed_lap_j": int,
        "lap_distance": float, "current_lap_time": float,
        "world_pos_x": float, "world_pos_y": float, "world_pos_z": float,
        "yaw": float,
    }

Requires `pip install ".[capture]"` (installs `f1-2020-telemetry`).
"""

from __future__ import annotations

import argparse
import json
import socket
import struct
import sys
import time
from pathlib import Path
from typing import Any

# We deliberately do NOT depend on the f1-2020-telemetry library at module
# import time so this file can be linted/tested in environments without it.
# The capture loop tries to use the library if available; otherwise it falls
# back to a minimal hand-rolled parser of the two packet types we care about.


F1_2020_PACKET_HEADER_FMT = "<HBBBBBQfIBB"  # 24 bytes
HEADER_SIZE = struct.calcsize(F1_2020_PACKET_HEADER_FMT)
PKT_LAP = 2
PKT_TELEMETRY = 6
PKT_MOTION = 0


def _try_library_capture(out_path: Path, port: int, duration_s: float, player_idx_default: int) -> bool:
    """Use f1-2020-telemetry if installed. Returns True if it ran."""
    try:
        from f1_2020_telemetry.packets import unpack_udp_packet  # type: ignore
    except Exception:
        return False

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("", port))
    sock.settimeout(1.0)

    t0 = time.time()
    last_motion: dict[str, float] = {}
    written = 0
    with out_path.open("w", encoding="utf-8") as fp:
        print(f"[capture] listening on udp://*:{port}; library mode; out={out_path}")
        while time.time() - t0 < duration_s:
            try:
                data, _ = sock.recvfrom(2048)
            except socket.timeout:
                continue
            try:
                pkt = unpack_udp_packet(data)
            except Exception:
                continue
            header = pkt.header
            pid = header.playerCarIndex if header.playerCarIndex < 22 else player_idx_default
            if header.packetId == PKT_MOTION:
                m = pkt.carMotionData[pid]
                last_motion = {
                    "world_pos_x": float(m.worldPositionX),
                    "world_pos_y": float(m.worldPositionY),
                    "world_pos_z": float(m.worldPositionZ),
                    "yaw": float(getattr(m, "yaw", 0.0)),
                }
            elif header.packetId == PKT_TELEMETRY:
                ct = pkt.carTelemetryData[pid]
                row = {
                    "t": time.time() - t0,
                    "session_uid": int(header.sessionUID),
                    "frame_id": int(header.frameIdentifier),
                    "speed_kmh": int(ct.speed),
                    "throttle": float(ct.throttle),
                    "brake": float(ct.brake),
                    "steer": float(ct.steer),
                    "gear": int(ct.gear),
                    "rpm": int(ct.engineRPM),
                    "drs": int(ct.drs),
                    **last_motion,
                }
                fp.write(json.dumps(row) + "\n")
                written += 1
            elif header.packetId == PKT_LAP:
                lap = pkt.lapData[pid]
                row = {
                    "t": time.time() - t0,
                    "type": "lap",
                    "frame_id": int(header.frameIdentifier),
                    "lap_distance": float(lap.lapDistance),
                    "current_lap_time": float(lap.currentLapTime),
                    "last_lap_time": float(getattr(lap, "lastLapTime", 0.0)),
                    "current_lap_num": int(getattr(lap, "currentLapNum", 0)),
                }
                fp.write(json.dumps(row) + "\n")
                written += 1
    sock.close()
    print(f"[capture] wrote {written} records to {out_path}")
    return True


def _fallback_capture(out_path: Path, port: int, duration_s: float) -> None:
    """Minimal capture: just dumps raw packet bytes (hex) so the user has *something*
    on disk if the library isn't available. Track-builder won't work from this format,
    but the recording is preserved for later parsing.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("", port))
    sock.settimeout(1.0)
    t0 = time.time()
    written = 0
    with out_path.open("w", encoding="utf-8") as fp:
        print(f"[capture] listening on udp://*:{port}; fallback mode (raw hex); out={out_path}")
        print("[capture] tip: pip install '.[capture]' to get parsed telemetry.")
        while time.time() - t0 < duration_s:
            try:
                data, _ = sock.recvfrom(2048)
            except socket.timeout:
                continue
            fp.write(json.dumps({"t": time.time() - t0, "hex": data.hex()}) + "\n")
            written += 1
    print(f"[capture] wrote {written} raw records to {out_path}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out", required=True, type=Path, help="Output JSONL path")
    p.add_argument("--port", type=int, default=20777)
    p.add_argument("--duration", type=float, default=600.0, help="Seconds to record")
    p.add_argument("--player-idx", type=int, default=0)
    args = p.parse_args(argv)

    args.out.parent.mkdir(parents=True, exist_ok=True)

    if _try_library_capture(args.out, args.port, args.duration, args.player_idx):
        return 0
    _fallback_capture(args.out, args.port, args.duration)
    return 0


if __name__ == "__main__":
    sys.exit(main())
