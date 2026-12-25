"""Offline calibration against scalar GPS speed only, the pilot-equivalent path."""
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.signal import lfilter

from .basic import replay_basic
from .estimator import replay
from .io import Imu
from .score import at_gps, gps_mask

SEED = 1
HUBER = 2.0                 # m/s
FIT_DT = 0.01               # s, decimated clock of the global search
LAG_BOUNDS = (0.0, 1.0)     # s, GPS latency of one recording, never exported
BOUNDS = {
    "gravity": (0.1, 3.0), "delay": (0.1, 10.0), "pitch_offset": (-10.0, 10.0),
    "k_lift": (0.05, 3.0), "k_side": (0.005, 1.0), "alpha0": (-10.0, 10.0),
    "tau_x": (0.2, 10.0), "tau_y": (0.2, 10.0), "tau_z": (0.2, 10.0), "tau": (0.2, 10.0),
}
BASIC_FIELDS = ("gravity", "delay", "pitch_offset")


@dataclass
class FitResult:
    params: object
    lags: list
    loss: float
    evaluations: int
    at_bound: list


def decimate(imu, target_dt=FIT_DT):
    """Block averages on a coarser clock. Throttle as RMS, because the model uses its square."""
    k = max(1, int(round(target_dt / np.median(np.diff(imu.t)))))
    n = len(imu) // k * k
    if k == 1 or n == 0:
        return imu
    mean = lambda x: x[:n].reshape(-1, k, *x.shape[1:]).mean(1)
    last = lambda x: x[k - 1:n:k]
    return Imu(t=last(imu.t), dt=imu.dt[:n].reshape(-1, k).sum(1), reset=imu.reset[:n].reshape(-1, k).any(1),
               f=mean(imu.f), omega=mean(imu.omega), g_b=mean(imu.g_b), roll=last(imu.roll), pitch=last(imu.pitch),
               throttle=np.sqrt(mean(imu.throttle ** 2)))


def huber(err, delta=HUBER):
    a = np.abs(err)
    return float(np.mean(np.where(a <= delta, 0.5 * err ** 2, delta * (a - 0.5 * delta))))


def _set(p, names, x):
    kw = {}
    for name, value in zip(names, x):
        if name == "tau":
            kw.update(tau_x=value, tau_y=value, tau_z=value)
        else:
            kw[name] = value
    return replace(p, **kw)


def fit(logs, start, names, lags=None, scalar=False, search=True, seed=SEED):
    """Fit `names` of `start` on all logs together.

    lags: fixed GPS lag per log, or None to fit one per log. scalar: fit the BASIC scalar, not |vel|.
    search: global differential evolution first; otherwise only refine from `start`.
    """
    masks = [gps_mask(log) for log in logs]
    names = list(names)
    n = len(names)
    bounds = [BOUNDS[k] for k in names] + ([LAG_BOUNDS] * len(logs) if lags is None else [])
    lo, hi = np.array(bounds).T

    def objective(x, imus):
        if np.any(x < lo) or np.any(x > hi):
            return 1e6
        p = _set(start, names, x[:n])
        err = []
        for k, (log, imu, mask) in enumerate(zip(logs, imus, masks)):
            speed = replay_basic(imu, p) if scalar else np.sqrt((replay(imu, p)[0] ** 2).sum(1))
            lag = x[n + k] if lags is None else lags[k]
            err.append((at_gps(imu.t, speed, log.gps, lag) - log.gps.speed)[mask])
        value = huber(np.concatenate(err))
        return value if np.isfinite(value) else 1e6

    evaluations = 0
    if search:
        # the vector model needs the fine clock while rolling fast; the scalar does not
        coarse = [decimate(log.imu, FIT_DT if scalar else FIT_DT / 2) for log in logs]
        de = differential_evolution(objective, bounds, args=(coarse,), seed=seed, popsize=12, tol=1e-4,
                                    maxiter=150, polish=False)
        x, evaluations = de.x, de.nfev
    else:
        first = [getattr(start, "tau_z" if k == "tau" else k) for k in names]
        x = np.clip(np.array(first + ([0.2] * len(logs) if lags is None else [])), lo, hi)
    full = [log.imu for log in logs]
    side = 0.03 * (hi - lo)
    simplex = np.vstack([x, x + np.diag(np.where(x + side < hi, side, -side))])
    nm = minimize(objective, x, args=(full,), method="Nelder-Mead",
                  options=dict(initial_simplex=simplex, xatol=1e-4, fatol=1e-6, maxfev=1000))
    x = nm.x
    edge = [k for k, v, a, b in zip(names + ["lag"] * len(logs), x, lo, hi) if min(v - a, b - v) < 0.005 * (b - a)]
    return FitResult(params=_set(start, names, x[:n]), lags=list(map(float, x[n:])) if lags is None else list(lags),
                     loss=float(nm.fun), evaluations=evaluations + nm.nfev, at_bound=edge)


def calibrate_flow(log, lag=0.0, tau=0.5, dt=0.02):
    """k_lift and k_side without any direction label, from IMU self-consistency.

    Short-term velocity changes normal to the path can be had twice: integrated from the IMU
    (f + g - omega x v, with GPS speed for v), and from the V3 flow-angle relation -f / (k V). After the same
    high-pass (time constant tau) the ratio of the two is k. Both sides are noisy, so the two regression
    directions bracket k; the geometric mean is returned with the bracket and the correlation.
    """
    d, mask = decimate(log.imu, dt), gps_mask(log)
    if mask.sum() < 20:
        return {}
    gps_t, gps_v = log.gps.t[mask], log.gps.speed[mask]
    speed = np.maximum(np.interp(d.t + lag, gps_t, gps_v), 3.0)
    use = (d.t > gps_t[0] + 6 * tau) & (d.t < gps_t[-1] - 1.0) & (speed > 8.0)
    for t, length in log.gaps:
        use &= ~((d.t > t - dt) & (d.t < t + abs(length) + 6 * tau))
    h = float(np.median(d.dt))
    a = np.exp(-h / tau)
    out = {}
    for name, axis, turn in (("k_lift", 2, d.omega[:, 1] * speed), ("k_side", 1, -d.omega[:, 2] * speed)):
        inertial = lfilter([h], [1, -a], d.f[:, axis] + d.g_b[:, axis] + turn)[use]
        shape = -d.f[:, axis] / speed
        shape = (shape - lfilter([1 - a], [1, -a], shape))[use]
        xy, xx, yy = shape @ inertial, shape @ shape, inertial @ inertial
        corr = float(xy / np.sqrt(xx * yy)) if xx * yy > 0 else 0.0
        out[name] = dict(k=float(np.sqrt(xx / yy)) if corr > 0 else float("nan"), corr=corr,
                         low=float(xy / yy), high=float(xx / xy) if xy > 0 else float("inf"))
    return out
