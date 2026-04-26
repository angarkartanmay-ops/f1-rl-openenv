"""Track representation: closed centerline (Nx2) + width + DRS zones.

A Track exposes:
  - progress(x, y)       -> arc-length along centerline (m), wrapping at lap end
  - lateral_offset(x, y) -> signed perpendicular distance to centerline
  - on_track(x, y)       -> bool
  - heading_at(s)        -> tangent angle (rad)
  - lookahead(x, y, n)   -> N upcoming centerline points relative to car (in car frame)
  - in_drs_zone(s)       -> bool
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Track:
    name: str
    centerline: np.ndarray   # (N, 2) closed loop, no duplicate end point
    width: float = 12.0
    drs_zones: list[tuple[float, float]] = field(default_factory=list)  # (s_start, s_end) in meters

    # cached:
    cum_dist: np.ndarray = field(default_factory=lambda: np.zeros(0))
    total_length: float = 0.0
    headings: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def __post_init__(self) -> None:
        self.centerline = np.asarray(self.centerline, dtype=np.float64)
        if self.centerline.ndim != 2 or self.centerline.shape[1] != 2:
            raise ValueError("centerline must be (N,2)")
        # arc-length to each point (segment lengths summed)
        seg = np.linalg.norm(np.diff(self.centerline, axis=0, append=self.centerline[:1]), axis=1)
        self.cum_dist = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
        self.total_length = float(seg.sum())
        # tangent direction at each point
        nxt = np.roll(self.centerline, -1, axis=0)
        prv = np.roll(self.centerline, 1, axis=0)
        tangents = nxt - prv
        self.headings = np.arctan2(tangents[:, 1], tangents[:, 0])

    # ---- index helpers --------------------------------------------------

    def _nearest_idx(self, x: float, y: float) -> int:
        d2 = (self.centerline[:, 0] - x) ** 2 + (self.centerline[:, 1] - y) ** 2
        return int(np.argmin(d2))

    # ---- public API -----------------------------------------------------

    def progress(self, x: float, y: float) -> float:
        return float(self.cum_dist[self._nearest_idx(x, y)])

    def lateral_offset(self, x: float, y: float) -> float:
        i = self._nearest_idx(x, y)
        cx, cy = self.centerline[i]
        h = self.headings[i]
        # project (x-cx, y-cy) onto the normal direction (h + pi/2)
        nx, ny = -math.sin(h), math.cos(h)
        return (x - cx) * nx + (y - cy) * ny

    def on_track(self, x: float, y: float) -> bool:
        return abs(self.lateral_offset(x, y)) <= 0.5 * self.width

    def heading_at(self, s: float) -> float:
        s = s % self.total_length
        i = int(np.searchsorted(self.cum_dist, s) - 1) % len(self.cum_dist)
        return float(self.headings[i])

    def in_drs_zone(self, s: float) -> bool:
        s = s % self.total_length
        for a, b in self.drs_zones:
            if a <= s <= b:
                return True
        return False

    def lookahead(self, x: float, y: float, yaw: float, n: int = 8, spacing_m: float = 25.0) -> np.ndarray:
        """Returns (n, 2) array of upcoming centerline points expressed in car frame.

        x-axis = forward, y-axis = left. RL-friendly.
        """
        s0 = self.progress(x, y)
        ss = (s0 + np.arange(1, n + 1) * spacing_m) % self.total_length
        # interp x,y at each s by walking to nearest stored idx (fine for 20+ Hz)
        idxs = np.searchsorted(self.cum_dist, ss) - 1
        idxs = idxs % len(self.cum_dist)
        pts = self.centerline[idxs]
        # transform into car frame
        c, s = math.cos(-yaw), math.sin(-yaw)
        rel = pts - np.array([x, y])
        rot = np.column_stack([rel[:, 0] * c - rel[:, 1] * s, rel[:, 0] * s + rel[:, 1] * c])
        return rot

    def start_pose(self) -> tuple[float, float, float]:
        x, y = self.centerline[0]
        h = self.headings[0]
        return float(x), float(y), float(h)


# ---------- synthetic tracks (so we can train without any captured data) ----

def _smoothed_loop(points: np.ndarray, samples: int = 600) -> np.ndarray:
    """Closed-curve interpolation through control points using a periodic spline."""
    from scipy.interpolate import splprep, splev  # lazy import

    x = np.r_[points[:, 0], points[0, 0]]
    y = np.r_[points[:, 1], points[0, 1]]
    tck, _ = splprep([x, y], s=0, per=True)
    u = np.linspace(0, 1, samples, endpoint=False)
    xs, ys = splev(u, tck)
    return np.column_stack([xs, ys])


def _fallback_smoothed_loop(points: np.ndarray, samples: int = 600) -> np.ndarray:
    """Linear-interp fallback if scipy isn't installed. Keeps the geometry usable."""
    pts = np.vstack([points, points[:1]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    target = np.linspace(0, total, samples, endpoint=False)
    out = np.empty((samples, 2))
    for k, t in enumerate(target):
        i = int(np.searchsorted(cum, t) - 1)
        i = max(0, min(i, len(seg) - 1))
        f = (t - cum[i]) / max(seg[i], 1e-9)
        out[k] = pts[i] * (1 - f) + pts[i + 1] * f
    return out


def _smooth(points: np.ndarray, samples: int = 600) -> np.ndarray:
    try:
        return _smoothed_loop(points, samples)
    except Exception:
        return _fallback_smoothed_loop(points, samples)


def build_synthetic_silverstone() -> Track:
    """Stylised Silverstone-ish loop with rounder corners (RL-friendly).

    Geometry: a big oval with a couple of widened bumps. Curvature is
    gentle enough that a basic pure-pursuit driver can finish a lap, and
    the agent can find meaningful lap-time gradient through brake/ERS/DRS
    timing.
    """
    # Approximation: parametric oval with two perturbations
    n = 800
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    # base ellipse 600x300
    x = 350 * np.cos(t) + 50.0 * np.cos(3 * t)
    y = 200 * np.sin(t) + 30.0 * np.sin(2 * t)
    cl = np.column_stack([x, y])
    track = Track(name="silverstone-synth", centerline=cl, width=16.0)
    # DRS zones on the two straights (approx, in arc-length)
    L = track.total_length
    track.drs_zones = [(0.05 * L, 0.20 * L), (0.55 * L, 0.70 * L)]
    return track


def build_synthetic_monza() -> Track:
    """Stylised Monza: rounded oval with one sharper kink."""
    n = 900
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    # longer ellipse 900x250, with a small chicane perturbation
    x = 500 * np.cos(t) + 30.0 * np.cos(5 * t)
    y = 220 * np.sin(t)
    cl = np.column_stack([x, y])
    track = Track(name="monza-synth", centerline=cl, width=15.0)
    L = track.total_length
    track.drs_zones = [(0.0, 0.25 * L), (0.50 * L, 0.65 * L)]
    return track


def save_track(track: Track, path: str) -> None:
    np.savez(
        path,
        name=track.name,
        centerline=track.centerline,
        width=track.width,
        drs_zones=np.array(track.drs_zones if track.drs_zones else []),
    )


def load_track(path: str) -> Track:
    z = np.load(path, allow_pickle=True)
    drs = z["drs_zones"]
    drs_list = [tuple(map(float, row)) for row in drs] if drs.size else []
    return Track(
        name=str(z["name"]),
        centerline=z["centerline"],
        width=float(z["width"]),
        drs_zones=drs_list,
    )
