"""
profiles.py

Road profiles for the quarter-car and half-car models.

STUDENTS:
    - You may use these functions in the labs.
    - You do NOT need to edit this file.
"""


from typing import Callable, Tuple
import numpy as np

# For quarter/half car: road(t) -> (z_r, z_r_dot)
RoadProfile1D = Callable[[float, float, float], Tuple[float, float]]

# For full car: functions used inside FullParams are height-only, but the
# helper `_call_road` below allows both f(t) and f(t, x, y).
# road(t) -> (z_r, z_r_dot)
RoadHeightFunc= Callable[[float, float, float], float]

def _profile_from_height(z_fun: Callable[[float, float, float], float], dt: float = 1e-4) -> RoadProfile1D:
    def road(t, x = 0.0, y = 0.0):
        if isinstance(t, (tuple, list)) and len(t) >= 1:
            t0 = t[0]
            if len(t) >=3:
                x = t[1]
                y = t[2]
            t = t0
        dt = 1e-4
        z0 = float(z_fun(t, x, y))
        z1 = float(z_fun(t + dt, x, y))
        dzdt = (z1 - z0) / dt
        return z0, dzdt
    return road


def flat_road(z0: float = 0.0) -> RoadHeightFunc:
    """Flat road at constant height z0."""
    return _profile_from_height(lambda t, x, y: float(z0))


def bump_road(
    bump_height: float = 0.05,
    bump_start: float = 1.0,
    bump_length: float = 0.5,
) -> RoadProfile1D:
    """
    Smooth bump using a half cosine between bump_start and bump_start + bump_length.
    """
    def z(t: float, x: float, y: float) -> float:
        if t < bump_start or t > bump_start + bump_length:
            return 0.0
        tau = (t - bump_start) / bump_length
        return float(bump_height * 0.5 * (1 - np.cos(np.pi * tau)))
    return _profile_from_height(z)


def two_bumps_road(
    bump_height: float = 0.05,
    first_start: float = 1.0,
    spacing: float = 1.0,
    bump_length: float = 0.5,
) -> RoadProfile1D:
    """
    Two identical bumps separated by `spacing` in time.
    """
    b1 = bump_road(bump_height, first_start, bump_length)
    b2 = bump_road(bump_height, first_start + spacing, bump_length)

    def road(t: float, x: float = 0.0, y: float = 0.0):
        z1, dz1 = b1(t, x, y)
        z2, dz2 = b2(t, x, y)
        return z1 + z2, dz1 + dz2
    return road


def sine_road(amplitude: float = 0.02, wavelength_time: float = 0.5) -> RoadProfile1D:
    """Sinusoidal road as a function of time."""
    omega = 2 * np.pi / wavelength_time
    return _profile_from_height(lambda t, x, y: float(amplitude * np.sin(omega * t)))
