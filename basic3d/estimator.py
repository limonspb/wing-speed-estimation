"""The causal 3D airspeed estimator and the alternatives it was compared with.

`step` holds every studied variant behind two switches. The recommended one, D1M1, is written out alone and in
Betaflight's own axes and units in firmware_reference.py; that file is the one to port.

State: u, v, w (air-relative velocity, body forward/right/down, m/s), s (speed model, m/s), a (blended speed).
Clamps, all of them:
  s >= 0                      existing BASIC behaviour
  Vc = max(speed, V_MIN)      keeps the flow-angle references finite at low speed
  |v|, |w| <= REF_LIMIT * speed   at most 30 deg of flow angle is believed, and a parked aircraft (speed 0) gets
                              a zero reference although it feels 1 g
"""
import math

import numpy as np

from ._jit import njit
from .basic import basic_step
from .params import G, VARIANTS

V_MIN = 5.0         # m/s
REF_LIMIT = 0.5
V_VALID = 3.0       # m/s, below this alpha and beta are meaningless


@njit
def references(fy, fz, u, speed, k_side, k_lift, alpha0):
    """Lateral and normal velocity that explain the side force and the lift felt by the accelerometer."""
    vc = max(speed, V_MIN)
    limit = REF_LIMIT * speed
    v = min(limit, max(-limit, -fy / (k_side * vc)))
    w = min(limit, max(-limit, alpha0 * u - fz / (k_lift * vc)))
    return v, w


@njit
def forward(speed, v, w):
    return math.sqrt(max(speed * speed - v * v - w * w, 0.0))


@njit
def step(u, v, w, s, a, direction, magnitude, fx, fy, fz, p, q, r, gx, gy, gz, throttle, roll, pitch, dt,
         twr, drag_mass_ratio, pitch_offset, g, tau_x, tau_y, tau_z, k_lift, k_side, alpha0):
    """One update. s is the speed model, a the inertially blended speed (magnitude 2 only)."""
    # 1. speed model: BASIC, with gravity along the pitch-offset axis (M0) or along the estimated motion (M1, M2)
    if magnitude == 0:
        s = basic_step(s, throttle, roll, pitch, dt, twr, drag_mass_ratio, pitch_offset, g)
    else:
        n = math.sqrt(u * u + v * v + w * w)
        if n > 0.0:
            g_path = (gx * u + gy * v + gz * w) / n
            f_path = (fx * u + fy * v + fz * w) / n
        else:
            g_path, f_path = gx, fx
        s = max(0.0, s + (throttle * throttle * twr * g - s * s * drag_mass_ratio + g_path) * dt)
        a = s if magnitude == 1 else max(0.0, a + (f_path + g_path) * dt)
        a += (1.0 - math.exp(-dt / tau_x)) * (s - a)
    speed = s if magnitude == 0 else a

    # 2. direction
    if direction == 0:
        return s, 0.0, 0.0, s, a
    if direction == 1:
        v_ref, w_ref = references(fy, fz, u, speed, k_side, k_lift, alpha0)
        v += (1.0 - math.exp(-dt / tau_y)) * (v_ref - v)
        w += (1.0 - math.exp(-dt / tau_z)) * (w_ref - w)
        limit = REF_LIMIT * speed
        v = min(limit, max(-limit, v))
        w = min(limit, max(-limit, w))
        return speed if magnitude == 0 else forward(speed, v, w), v, w, s, a

    # dv/dt = f + g - omega x v
    du = fx + gx - (q * w - r * v)
    dv = fy + gy - (r * u - p * w)
    dw = fz + gz - (p * v - q * u)
    u += du * dt
    v += dv * dt
    w += dw * dt
    if direction == 4:
        return u, v, w, s, a
    v_ref = 0.0
    w_ref = 0.0
    if direction == 2:
        v_ref, w_ref = references(fy, fz, u, math.sqrt(u * u + v * v + w * w), k_side, k_lift, alpha0)
    v += (1.0 - math.exp(-dt / tau_y)) * (v_ref - v)
    w += (1.0 - math.exp(-dt / tau_z)) * (w_ref - w)
    u += (1.0 - math.exp(-dt / tau_x)) * ((speed if magnitude == 0 else forward(speed, v, w)) - u)
    return u, v, w, s, a


@njit
def _run(state, direction, magnitude, f, omega, g_b, throttle, roll, pitch, dt, reset, c):
    out = np.empty((len(dt), 5), state.dtype)
    for i in range(len(dt)):
        if reset[i] and i > 0:
            state[:] = 0.0
        state[0], state[1], state[2], state[3], state[4] = step(
            state[0], state[1], state[2], state[3], state[4], direction, magnitude,
            f[i, 0], f[i, 1], f[i, 2], omega[i, 0], omega[i, 1], omega[i, 2], g_b[i, 0], g_b[i, 1], g_b[i, 2],
            throttle[i], roll[i], pitch[i], dt[i],
            c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9])
        out[i] = state
    return out


def constants(p):
    return np.array([p.twr, p.drag_mass_ratio, math.radians(p.pitch_offset), G, p.tau_x, p.tau_y, p.tau_z,
                     p.k_lift, p.side, math.radians(p.alpha0)])


def replay(imu, p, vel0=None, dtype=np.float64):
    """Run over an Imu record. Returns (n, 3) velocity and (n,) scalar BASIC.

    vel0 warm-starts the vector state (diagnostics only). dtype=float32 stores the state as the firmware would.
    """
    state = np.zeros(5, dtype)
    if vel0 is not None:
        state[:3] = vel0
    out = _run(state, *VARIANTS[p.variant], imu.f, imu.omega, imu.g_b, imu.throttle, imu.roll, imu.pitch,
               imu.dt, imu.reset, constants(p))
    return out[:, :3], out[:, 3]


def flow(vel):
    """speed, alpha, beta (rad, body relative), valid flag."""
    u, v, w = vel[..., 0], vel[..., 1], vel[..., 2]
    speed = np.sqrt(u * u + v * v + w * w)
    return speed, np.arctan2(w, u), np.arctan2(v, np.hypot(u, w)), speed >= V_VALID


class Estimator:
    """Streaming form, one call per loop. Same arithmetic as `replay`."""

    def __init__(self, p):
        self.variant, self.c = VARIANTS[p.variant], constants(p)
        self.reset()

    def reset(self):
        self.state = (0.0,) * 5

    @property
    def vel(self):
        return np.array(self.state[:3])

    def update(self, f, omega, g_b, throttle, roll, pitch, dt):
        self.state = step(*self.state, *self.variant, *f, *omega, *g_b, throttle, roll, pitch, dt, *self.c)
        return self.vel
