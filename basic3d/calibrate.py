"""Flow-angle constants (k_lift, alpha0, k_side) from the GPS velocity vector of a calm-day flight. No compass.

GPS gives the velocity in north/east/down, the constants need it in body axes, so an attitude is needed that is
better than the flight controller's and that includes heading. It is solved from the flight itself: over a
window of some seconds the gyro gives the rotation relative to the window start, so the integral of the specific
force is known up to ONE rotation, and the same integral is known in NED from GPS as v(t) - g t. The rotation
that aligns the two curves is the attitude, in closed form (Kabsch / Wahba). Heading comes out whenever the
aircraft accelerates sideways or lengthwise in the window; its uncertainty is computed and poor windows dropped.
"""
from dataclasses import asdict, dataclass, replace

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ._jit import njit
from .io import G
from .score import gps_mask

WINDOW = 10.0           # s
HOP = 1.0               # s, only the middle HOP seconds of each window are used
MAX_HEADING_SD = 3.0    # deg
MIN_SPEED = 10.0        # m/s
LINEAR_ALPHA = 15.0     # deg from alpha0, lift is linear well inside this
SMOOTH = 0.2            # s
WIND_PRIOR = 0.3        # weak pull of the fitted wind to zero, m/s of residual per m/s
MIN_HEADING_SPREAD = 0.2 # 0 = always the same heading, 1 = all headings equally
BIAS_PRIOR = 0.02       # weak pull of the biases to zero, m/s of residual per m/s^2 or deg/s
# What a calibration flight has to contain, chosen on the simulator flights (k_lift within 15 % of truth or not)
MIN_TURN = 240.0        # deg of turning, to the right and to the left
MIN_PULL = 2.0          # g, reached in 5 % of the flight; either this or the turns
MIN_SPEED_RANGE = 10.0  # m/s between the 5th and 95th airspeed percentile


@njit
def _rotations(step):
    """Cumulative product of small rotation quaternions (x, y, z, w): body now -> body at the start."""
    out = np.empty_like(step)
    x, y, z, w = 0.0, 0.0, 0.0, 1.0
    for i in range(len(step)):
        a, b, c, d = step[i, 0], step[i, 1], step[i, 2], step[i, 3]
        x, y, z, w = (w * a + x * d + y * c - z * b, w * b - x * c + y * d + z * a,
                      w * c + x * b - y * a + z * d, w * d - x * a - y * b - z * c)
        out[i, 0], out[i, 1], out[i, 2], out[i, 3] = x, y, z, w
    return out


@dataclass
class Nuisance:
    """Imperfections of one recording, estimated with the attitude and never exported."""
    lag: float = 0.0                # s, GPS latency
    acc_bias: tuple = (0., 0., 0.)  # m/s^2, body FRD
    gyro_bias: tuple = (0., 0., 0.) # deg/s


def _windows(log, nuisance, hop):
    """Align every window; yields its middle GPS rows, velocity, heading uncertainty and alignment residuals."""
    m, g, mask = log.imu, log.gps, gps_mask(log)
    f = m.f - np.array(nuisance.acc_bias)
    omega = m.omega - np.radians(nuisance.gyro_bias)
    q = _rotations(Rotation.from_rotvec(omega * m.dt[:, None]).as_quat())
    path = np.cumsum(Rotation.from_quat(q).apply(f) * m.dt[:, None], axis=0)
    t, vned = g.t[mask] - nuisance.lag, g.velned[mask]
    ned = vned - np.outer(t, [0.0, 0.0, G])
    body = np.stack([np.interp(t, m.t, path[:, i]) for i in range(3)], 1)
    q_at = Rotation.from_quat(q[np.clip(np.searchsorted(m.t, t), 0, len(m) - 1)])
    broken = np.array([a for a, _ in log.gaps] + list(m.t[m.reset][1:]))
    # the centres do not move with the lag, so that residuals stay comparable while it is fitted
    start, stop = g.t[mask][0] + 0.5, g.t[mask][-1] - 0.5
    for c in np.arange(start + WINDOW / 2, stop - WINDOW / 2, hop):
        if np.any(np.abs(broken - c) < WINDOW / 2 + 0.5):
            continue
        k = np.abs(g.t[mask] - c) <= WINDOW / 2
        if k.sum() < 20:
            continue
        a, b = body[k] - body[k].mean(0), ned[k] - ned[k].mean(0)
        u, s, vt = np.linalg.svd(b.T @ a)
        sign = np.sign(np.linalg.det(u @ vt))
        rot = u @ np.diag([1.0, 1.0, sign]) @ vt
        error = b - a @ rot.T
        mid = np.flatnonzero(np.abs(g.t[mask] - c) < hop / 2)
        heading_sd = np.degrees(np.sqrt(np.mean(np.sum(error ** 2, 1)) / max(s[1] + sign * s[2], 1e-9)))
        ned_to_body = np.swapaxes(rot @ q_at[mid].as_matrix(), 1, 2)
        yield t[mid], ned_to_body, vned[mid], heading_sd, error


@dataclass
class Track:
    """Velocity in body axes at the GPS updates."""
    t: np.ndarray
    uvw: np.ndarray             # m/s, FRD, relative to the ground
    ned_to_body: np.ndarray     # (n, 3, 3)
    heading_sd: np.ndarray      # deg
    residual: np.ndarray        # m/s, how well the window aligned


def body_velocity(log, nuisance):
    rows = list(_windows(log, nuisance, HOP))
    if not rows:
        return Track(np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3, 3)), np.zeros(0), np.zeros(0))
    t, to_body, ned = (np.concatenate([r[i] for r in rows]) for i in range(3))
    n = [len(r[0]) for r in rows]
    return Track(t, np.einsum("nij,nj->ni", to_body, ned), to_body, np.repeat([r[3] for r in rows], n),
                 np.repeat([np.sqrt(np.mean(np.sum(r[4] ** 2, 1))) for r in rows], n))


def find_nuisance(log):
    """Latency and sensor biases that make the inertial and the GPS velocity curves agree best."""
    def errors(x):
        n = Nuisance(x[0] * 0.1, tuple(x[1:4]), tuple(x[4:7]))
        e = [w[-1].ravel() / np.sqrt(len(w[-1])) for w in _windows(log, n, WINDOW / 2)]
        return np.concatenate(e) if e else np.zeros(1)
    lags = np.arange(-0.04, 0.45, 0.04)
    first = lags[np.argmin([np.median(np.abs(errors(np.r_[x * 10, np.zeros(6)]))) for x in lags])]
    prior = np.array([1e-3] + [BIAS_PRIOR] * 6)
    r = least_squares(lambda x: np.concatenate([errors(x), prior * x]), np.r_[first * 10, np.zeros(6)],
                      loss="soft_l1", f_scale=0.05, diff_step=1e-2, x_scale=0.1, max_nfev=12)
    return Nuisance(float(r.x[0] * 0.1), tuple(map(float, r.x[1:4])), tuple(map(float, r.x[4:7])))


def smoothed(imu, t, width=SMOOTH):
    n = max(1, int(round(width / np.median(np.diff(imu.t)))))
    return np.stack([np.interp(t, imu.t, np.convolve(imu.f[:, i], np.ones(n) / n, "same")) for i in range(3)], 1)


def _trimmed(a, y, use):
    """Least squares of y on a over `use`, dropping 3 sigma outliers. Solution, relative sd, rows, rms."""
    for _ in range(4):
        x = np.linalg.lstsq(a[use], y[use], rcond=None)[0]
        r = y - a @ x
        sd = np.sqrt(np.mean(r[use] ** 2))
        use = use & (np.abs(r) < 3 * sd + 1e-9)
    # GPS rows inside one window share the attitude error, so count every tenth as independent
    cov = np.linalg.pinv(a[use].T @ a[use]) * sd ** 2 * 10
    return x, np.sqrt(np.diag(cov)) / np.maximum(np.abs(x), 1e-12), use, sd


def _heading_spread(track):
    forward = track.ned_to_body[:, 0, :2]
    forward = forward / np.maximum(np.linalg.norm(forward, axis=1), 1e-3)[:, None]
    return 1.0 - np.linalg.norm(forward.mean(0))


def coverage(velned, airspeed, load):
    """What the flights excite. velned: GPS velocity rows (n, 3) per flight; airspeed in m/s and load factor in g
    of the samples of all flights together."""
    right = left = 0.0
    for v in velned:
        moving = np.hypot(v[:, 0], v[:, 1]) > MIN_SPEED
        step = np.diff(np.degrees(np.arctan2(v[:, 1], v[:, 0])))
        step = ((step + 180) % 360 - 180)[moving[1:] & moving[:-1]]
        right += step[step > 0].sum()
        left -= step[step < 0].sum()
    low, high = np.percentile(airspeed, [5, 95])
    return dict(turn_right=float(right), turn_left=float(left), speed_low=float(low), speed_high=float(high),
                load_high=float(np.percentile(load, 95)))


def coverage_warnings(c):
    """Pilot-facing warnings for a `coverage` result."""
    out = []
    # one heading alone is not fatal: pull-ups also determine the attitude and the lift
    if min(c["turn_right"], c["turn_left"]) < MIN_TURN and c["load_high"] < MIN_PULL:
        out.append(f"the flight covers only {c['turn_right']:.0f} degrees of right and {c['turn_left']:.0f} degrees "
                   f"of left turns and has no real pull-ups ({c['load_high']:.1f} g), the lift value can be badly "
                   "wrong: fly full circles both ways, level runs at several speeds and a few pull-ups")
    if c["speed_high"] - c["speed_low"] < MIN_SPEED_RANGE:
        out.append(f"the flight covers only {c['speed_low']:.0f} to {c['speed_high']:.0f} m/s: "
                   "fly level runs from slow to fast")
    return out


def calibrate(logs, nuisances=None, wind=True):
    """k_lift, alpha0 and k_side from one or more flights together.

        w = alpha0 u - f_z / (k_lift V)        v = -f_y / (k_side V) + offset

    with (u, v, w) = GPS velocity in body axes minus a constant wind per flight. Linear least squares in
    1/k_lift, alpha0, 1/k_side, the offset and the winds; repeated once because V and u depend on the wind.
    Solved this way round because the accelerometer is the clean side of the relation and the GPS-derived v and w
    are the noisy one. The *_rel_sd values say how well the flights constrain each constant.
    """
    nuisances = [find_nuisance(log) for log in logs] if nuisances is None else nuisances
    tracks = [body_velocity(log, n) for log, n in zip(logs, nuisances)]
    f = np.concatenate([smoothed(log.imu, k.t) - np.array(n.acc_bias)
                        for log, n, k in zip(logs, nuisances, tracks)])
    if len(f) < 100:
        raise ValueError("less than 10 s of usable flight for the 3D calibration")
    ground = np.concatenate([k.uvw for k in tracks])
    heading_ok = np.concatenate([k.heading_sd for k in tracks]) < MAX_HEADING_SD
    # (n, 3, 2 * flights): body components of each flight's north and east wind
    axes = np.zeros((len(f), 3, 2 * len(logs)))
    row = 0
    for i, k in enumerate(tracks):
        axes[row:row + len(k.t), :, 2 * i:2 * i + 2] = k.ned_to_body[:, :, :2]
        row += len(k.t)
    winds, n, zero, one = np.zeros(2 * len(logs)), len(f), np.zeros(len(f)), np.ones(len(f))
    # a flight on one heading cannot tell its wind apart from its speed: assume none there
    known = [wind and len(k.t) and _heading_spread(k) > MIN_HEADING_SPREAD for k in tracks]
    prior = np.eye(2 * len(logs), 4 + 2 * len(logs), 4) * np.repeat(np.where(known, WIND_PRIOR, 1e6), 2)[:, None]
    for _ in range(2):
        uvw = ground - axes @ winds
        v = np.linalg.norm(uvw, axis=1)
        fast, v = v > MIN_SPEED, np.maximum(v, MIN_SPEED)
        flow = np.degrees(np.arctan2(uvw[:, 2], uvw[:, 0]))
        linear = fast & (np.abs(flow - np.median(flow[fast])) < LINEAR_ALPHA)
        lift = np.column_stack([-f[:, 2] / v, uvw[:, 0], zero, zero, axes[:, 2]])
        side = np.column_stack([zero, zero, -f[:, 1] / v, one, axes[:, 1]])
        a = np.concatenate([lift, side, prior])
        y = np.concatenate([ground[:, 2], ground[:, 1], np.zeros(len(prior))])
        use = np.concatenate([linear, fast & heading_ok, np.ones(len(prior), bool)])
        x, rel, use, _ = _trimmed(a, y, use)
        winds = x[4:]
    r = y - a @ x
    rms = lambda rows: float(np.sqrt(np.mean(r[rows] ** 2)))
    i, j = np.flatnonzero(use[:n]), n + np.flatnonzero(use[n:2 * n])
    return dict(k_lift=float(1 / x[0]), k_lift_rel_sd=float(rel[0]),
                alpha0=float(np.degrees(x[1])), alpha0_sd=float(np.degrees(rel[1] * abs(x[1]))),
                k_side=float(1 / x[2]), k_side_rel_sd=float(rel[2]), w_rms=rms(i), v_rms=rms(j),
                samples=[len(i), len(j)],
                coverage=coverage([log.gps.velned[gps_mask(log)] for log in logs], v, -f[:, 2] / G), wind_ne=winds.reshape(-1, 2).tolist(),
                nuisances=[asdict(k) for k in nuisances])


def with_airspeed(log, result, index):
    """Copy of the log whose GPS speed is the airspeed: |GPS velocity - fitted wind|."""
    n, e = result["wind_ne"][index]
    return replace(log, gps=replace(log.gps, speed=np.linalg.norm(log.gps.velned - [n, e, 0.0], axis=1)))
