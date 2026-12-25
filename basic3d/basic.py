"""The scalar BASIC model, exactly as Sim_basic / the firmware's calcWingTpaArgument()."""
import math

import numpy as np

from ._jit import njit
from .params import G


@njit
def basic_step(s, throttle, roll, pitch, dt, twr, drag_mass_ratio, pitch_offset, g):
    """One firmware update. Angles in rad with Betaflight signs (pitch > 0 is nose down)."""
    corrected = pitch + math.cos(pitch) * math.cos(roll) * pitch_offset
    a = throttle * throttle * twr * g - s * s * drag_mass_ratio + g * math.sin(corrected)
    return max(0.0, s + a * dt)


@njit
def _run(throttle, roll, pitch, dt, reset, twr, drag_mass_ratio, pitch_offset, g):
    out = np.empty(len(dt))
    s = 0.0
    for i in range(len(dt)):
        if reset[i]:
            s = 0.0
        s = basic_step(s, throttle[i], roll[i], pitch[i], dt[i], twr, drag_mass_ratio, pitch_offset, g)
        out[i] = s
    return out


def replay_basic(imu, p, g=G):
    twr = 1.0 / p.gravity ** 2
    drag = 1.0 / ((2.0 / math.log(3.0)) ** 2 * twr * g * p.delay ** 2)
    return _run(imu.throttle, imu.roll, imu.pitch, imu.dt, imu.reset, twr, drag, math.radians(p.pitch_offset), g)
