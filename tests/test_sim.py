"""Pure-physics sanity tests."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sim import BicycleCar, build_synthetic_silverstone, build_synthetic_monza
from sim.physics import CarParams


def test_car_accelerates_under_throttle():
    car = BicycleCar()
    s = car.reset()
    s.ers_mode = 0
    for _ in range(100):
        s = car.step(s, steer=0.0, throttle=1.0, brake=0.0, on_track=True, in_drs_zone=False)
    assert s.v > 30, f"car barely moved: v={s.v}"


def test_top_speed_in_realistic_range():
    """Top speed without ERS should be ~280-330 km/h on a flat full-throttle straight."""
    car = BicycleCar()
    s = car.reset()
    s.ers_mode = 0
    s.drs_active = False
    for _ in range(2000):
        s = car.step(s, 0.0, 1.0, 0.0, True, False)
    kmh = s.v * 3.6
    assert 270 <= kmh <= 350, f"unrealistic top speed without ERS+DRS: {kmh:.1f} km/h"


def test_ers_drs_increase_top_speed():
    car = BicycleCar()
    # Without ERS+DRS
    s = car.reset(); s.ers_mode = 0; s.drs_active = False
    for _ in range(800):
        s = car.step(s, 0.0, 1.0, 0.0, True, False)
    base = s.v
    # With ERS+DRS, before depletion (peak only)
    car2 = BicycleCar()
    s2 = car2.reset(); s2.ers_mode = 2; s2.drs_active = True
    peak = 0.0
    for _ in range(800):
        s2 = car2.step(s2, 0.0, 1.0, 0.0, True, True)
        peak = max(peak, s2.v)
    assert peak > base + 5, f"ERS+DRS peak ({peak:.1f}) not meaningfully above base ({base:.1f})"


def test_track_progress_monotonic_around_lap():
    track = build_synthetic_silverstone()
    cl = track.centerline
    progresses = [track.progress(p[0], p[1]) for p in cl[:: max(1, len(cl)//50)]]
    # progress should be non-decreasing over consecutive centerline points (modulo wrap)
    diffs = np.diff(progresses)
    # at most one large negative jump (the wrap)
    assert (diffs < -track.total_length * 0.1).sum() <= 1


def test_track_lateral_offset_zero_on_centerline():
    track = build_synthetic_silverstone()
    for p in track.centerline[::50]:
        assert abs(track.lateral_offset(p[0], p[1])) < 0.5


def test_drs_zones_nonempty():
    for builder in (build_synthetic_silverstone, build_synthetic_monza):
        track = builder()
        assert track.drs_zones, f"{track.name}: no DRS zones"
        for a, b in track.drs_zones:
            assert 0 <= a < b <= track.total_length
