"""The causal BASIC 3D estimator. `step` is the whole online update and ports to C one to one.

State: u, v, w (air-relative velocity, body forward/right/down, m/s) and s (scalar BASIC, m/s).
Clamps, all of them:
  s >= 0                      existing BASIC behaviour
  Vc = max(|vel|, V_MIN)      keeps the V3 flow-angle references finite at low speed
  |v_ref|, |w_ref| <= REF_LIMIT * |vel|   (V3) at most 30 deg of flow angle is believed, and a parked
                              aircraft (|vel| = 0) gets a zero reference although it feels 1 g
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
def step(u, v, w, s, variant, fx, fy, fz, p, q, r, gx, gy, gz, throttle, roll, pitch, dt,
         twr, drag_mass_ratio, pitch_offset, g, tau_x, tau_y, tau_z, k_lift, k_side, tan_alpha0):
    s = basic_step(s, throttle, roll, pitch, dt, twr, drag_mass_ratio, pitch_offset, g)
    if variant == 0:
        return s, 0.0, 0.0, s

    # 1. dv/dt = f + g - omega x v
    du = fx + gx - (q * w - r * v)
    dv = fy + gy - (r * u - p * w)
    dw = fz + gz - (p * v - q * u)
    u += du * dt
    v += dv * dt
    w += dw * dt
    if variant == 1:
        return u, v, w, s

    # 2. references for the drift correction
    v_ref = 0.0
    w_ref = 0.0
    if variant == 3:
        speed = math.sqrt(u * u + v * v + w * w)
        vc = max(speed, V_MIN)
        limit = REF_LIMIT * speed
        v_ref = min(limit, max(-limit, -fy / (k_side * vc)))
        w_ref = min(limit, max(-limit, -fz / (k_lift * vc) + u * tan_alpha0))

    # 3. first order pulls
    u += (1.0 - math.exp(-dt / tau_x)) * (s - u)
    v += (1.0 - math.exp(-dt / tau_y)) * (v_ref - v)
    w += (1.0 - math.exp(-dt / tau_z)) * (w_ref - w)
    return u, v, w, s


@njit
def _run(state, variant, f, omega, g_b, throttle, roll, pitch, dt, reset, c):
    out = np.empty((len(dt), 4), state.dtype)
    for i in range(len(dt)):
        if reset[i] and i > 0:
            state[:] = 0.0
        state[0], state[1], state[2], state[3] = step(
            state[0], state[1], state[2], state[3], variant,
            f[i, 0], f[i, 1], f[i, 2], omega[i, 0], omega[i, 1], omega[i, 2], g_b[i, 0], g_b[i, 1], g_b[i, 2],
            throttle[i], roll[i], pitch[i], dt[i],
            c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9])
        out[i] = state
    return out


def constants(p):
    return np.array([p.twr, p.drag_mass_ratio, math.radians(p.pitch_offset), G, p.tau_x, p.tau_y, p.tau_z,
                     p.k_lift, p.k_side, math.tan(math.radians(p.alpha0))])


def replay(imu, p, vel0=None, dtype=np.float64):
    """Run over an Imu record. Returns (n, 3) velocity and (n,) scalar BASIC.

    vel0 warm-starts the vector state (diagnostics only). dtype=float32 stores the state as the firmware would.
    """
    state = np.zeros(4, dtype)
    if vel0 is not None:
        state[:3] = vel0
    out = _run(state, VARIANTS[p.variant], imu.f, imu.omega, imu.g_b, imu.throttle, imu.roll, imu.pitch,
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
        self.vel, self.basic = np.zeros(3), 0.0

    def update(self, f, omega, g_b, throttle, roll, pitch, dt):
        *vel, self.basic = step(*self.vel, self.basic, self.variant, *f, *omega, *g_b, throttle, roll, pitch, dt,
                                *self.c)
        self.vel = np.array(vel)
        return self.vel
