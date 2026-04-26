"""Bicycle-model F1 car with simplified ERS / DRS / brake-bias / fuel-mix.

Not a Codemasters replacement. Calibrated so that:
  - top speed roughly tracks F1 2020 (~330 km/h on a long straight, more with DRS+ERS)
  - cornering grip roughly matches a circuit lap time on synthetic tracks
  - the lap-time gradient w.r.t. ERS/DRS timing is realistic enough for RL to exploit

All quantities SI: meters, seconds, m/s, radians.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class CarParams:
    """Tuned so:
    - top speed without ERS+DRS ≈ 310 km/h
    - top speed with ERS hotlap + DRS ≈ 380 km/h
    - 0-100 km/h ≈ 2.0 s
    - sustained cornering ≈ 3.5 g
    - 4 MJ ERS budget covers ~25 s of full deployment
    """
    mass: float = 800.0                  # kg
    wheelbase: float = 3.6               # m
    max_steer: float = math.radians(22)  # rad
    drive_force_max: float = 11_000.0    # N at the wheel, throttle=1
    brake_force_max: float = 35_000.0    # N
    drag_coeff: float = 1.45             # F_drag = drag_coeff * v^2  (incl. downforce-induced)
    drs_drag_factor: float = 0.78        # multiplier on drag when DRS active
    rolling_res: float = 90.0            # N constant
    lateral_grip: float = 35.0           # m/s^2 max lateral acceleration (~3.5 g)
    ers_boost_force: float = 1_500.0     # N additional drive force at full deploy
    ers_capacity_mj: float = 4.0         # MJ available per lap
    ers_recharge_per_step: float = 0.0010  # MJ per tick under braking / lift-off
    fuel_burn_rate: float = 0.04         # kg/s at full throttle (mix=1)
    dt: float = 0.05                     # 20 Hz physics


@dataclass
class CarState:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0          # heading, rad
    v: float = 0.0            # forward speed, m/s
    ers_energy: float = 4.0   # MJ remaining
    fuel_kg: float = 105.0
    drs_active: bool = False
    ers_mode: int = 1         # 0=off, 1=medium, 2=hotlap, 3=overtake
    brake_bias: float = 0.55  # 0..1, fraction of brake force on the front
    fuel_mix: int = 1         # 0=lean, 1=standard, 2=rich
    on_track: bool = True
    lap_time: float = 0.0     # seconds elapsed in current lap
    history: list[tuple[float, float]] = field(default_factory=list)


class BicycleCar:
    """One car on a track; pure dynamics, no rendering."""

    def __init__(self, params: CarParams | None = None):
        self.p = params or CarParams()

    def reset(self, x: float = 0.0, y: float = 0.0, yaw: float = 0.0) -> CarState:
        s = CarState(x=x, y=y, yaw=yaw, ers_energy=self.p.ers_capacity_mj, history=[(x, y)])
        return s

    def step(
        self,
        state: CarState,
        steer: float,
        throttle: float,
        brake: float,
        on_track: bool,
        in_drs_zone: bool,
    ) -> CarState:
        """Advance one physics tick. Returns a new CarState (in-place mutation OK,
        but we return for clarity)."""
        p = self.p

        steer = max(-1.0, min(1.0, steer))
        throttle = max(0.0, min(1.0, throttle))
        brake = max(0.0, min(1.0, brake))

        # ---- lateral grip envelope: lose traction off-track or when overdriving
        grip = p.lateral_grip if on_track else p.lateral_grip * 0.35

        # bicycle kinematics with a grip-limited yaw rate
        steer_angle = steer * p.max_steer
        yaw_rate_kinematic = state.v * math.tan(steer_angle) / p.wheelbase
        max_yaw_rate = grip / max(state.v, 1.0)  # |a_lat| = v * |yaw_rate|
        yaw_rate = max(-max_yaw_rate, min(max_yaw_rate, yaw_rate_kinematic))

        # ---- longitudinal forces
        ers_force = 0.0
        ers_drain = 0.0  # MJ this tick
        ers_mode_force = {0: 0.0, 1: 0.4, 2: 1.0, 3: 1.2}[state.ers_mode]
        if state.ers_energy > 0 and throttle > 0.5 and ers_mode_force > 0:
            ers_force = p.ers_boost_force * ers_mode_force
            # power = F*v; energy = power*dt; convert to MJ
            ers_drain = (ers_force * max(state.v, 1.0) * p.dt) / 1_000_000.0
            if ers_drain > state.ers_energy:
                ers_drain = state.ers_energy
                ers_force *= state.ers_energy / max(ers_drain, 1e-9)

        fuel_factor = {0: 0.85, 1: 1.0, 2: 1.10}[state.fuel_mix]
        drive = throttle * p.drive_force_max * fuel_factor + ers_force
        # brake_bias near 0.55 is optimal; deviations reduce max braking
        bias_efficiency = 1.0 - 0.4 * abs(state.brake_bias - 0.55)
        brake_f = brake * p.brake_force_max * max(0.6, bias_efficiency)
        drag_factor = p.drs_drag_factor if (state.drs_active and in_drs_zone) else 1.0
        drag = drag_factor * p.drag_coeff * state.v**2

        net = drive - brake_f - drag - p.rolling_res
        a = net / max(p.mass, 1.0)

        new_v = state.v + a * p.dt
        if new_v < 0:
            new_v = 0.0

        # ---- pose update (semi-implicit Euler)
        new_yaw = state.yaw + yaw_rate * p.dt
        new_x = state.x + new_v * math.cos(new_yaw) * p.dt
        new_y = state.y + new_v * math.sin(new_yaw) * p.dt

        # ---- ERS recharge under braking / part throttle
        recharge = 0.0
        if brake > 0.1 or throttle < 0.3:
            recharge = p.ers_recharge_per_step
        new_ers = min(p.ers_capacity_mj, state.ers_energy - ers_drain + recharge)

        # ---- fuel burn
        burned = throttle * p.fuel_burn_rate * fuel_factor * p.dt
        new_fuel = max(0.0, state.fuel_kg - burned)

        new_state = CarState(
            x=new_x, y=new_y, yaw=new_yaw, v=new_v,
            ers_energy=new_ers, fuel_kg=new_fuel,
            drs_active=state.drs_active,
            ers_mode=state.ers_mode,
            brake_bias=state.brake_bias,
            fuel_mix=state.fuel_mix,
            on_track=on_track,
            lap_time=state.lap_time + p.dt,
            history=state.history + [(new_x, new_y)],
        )
        return new_state
