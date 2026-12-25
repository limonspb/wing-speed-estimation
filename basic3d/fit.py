"""Offline fit of the speed model against scalar airspeed (GPS speed of a calm day)."""
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import differential_evolution, minimize

from .basic import replay_basic
from .calibrate import calibrate, coverage_warnings, with_airspeed
from .estimator import replay
from .io import Imu
from .params import Params
from .score import at_gps, gps_mask

SEED = 1
MAX_CALM_WIND = 2.0         # m/s
HUBER = 2.0                 # m/s
FIT_DT = 0.01               # s, decimated clock of the global search
LAG_BOUNDS = (-0.05, 1.0)     # s, GPS latency of one recording, never exported
BOUNDS = {
    "gravity": (0.1, 3.0), "delay": (0.1, 10.0), "pitch_offset": (-10.0, 10.0),
    "k_lift": (0.05, 3.0), "alpha0": (-20.0, 20.0),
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
    return replace(p, **{k: float(v) for k, v in zip(names, x)})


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
        first = [getattr(start, k) for k in names]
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


def fit_basic(logs, lags=None, seed=SEED):
    """The existing 1D settings, against GPS speed."""
    return fit(logs, Params(variant="D0M0"), BASIC_FIELDS, lags=lags, scalar=True, seed=seed)


def fit_3d(logs, seed=SEED):
    """(Params, BASIC Params fitted to the same data, calibration details, warnings). Needs GPS_velned."""
    for log in logs:
        if not np.isfinite(log.gps.velned).any():
            raise ValueError(f"{log.path}: no GPS_velned columns. The 3D calibration needs the GPS velocity vector, "
                             "record the flight with current firmware and the GPS blackbox field enabled")
    flow = calibrate(logs)
    lags = [n["lag"] for n in flow["nuisances"]]
    air = [with_airspeed(log, flow, i) for i, log in enumerate(logs)]
    basic = fit_basic(air, lags, seed)
    speed = fit(air, replace(basic.params, variant="D1M1", k_lift=flow["k_lift"], alpha0=flow["alpha0"]),
                ("gravity", "delay"), lags=lags, seed=seed)
    warnings = [f"{k} ended on its fit bound" for k in speed.at_bound]
    warnings += coverage_warnings(flow["coverage"])
    if flow["k_lift_rel_sd"] > 0.15 or not 0.03 < flow["k_lift"] < 5:
        warnings.append("lift is weakly constrained: fly level at several speeds, tight turns and pull-ups")
    if flow["alpha0_sd"] > 0.5:
        warnings.append("zero-lift angle is weakly constrained: fly level at several speeds")
    for log, (north, east) in zip(logs, flow["wind_ne"]):
        if np.hypot(north, east) > MAX_CALM_WIND:
            warnings.append(f"{log.path}: about {np.hypot(north, east):.1f} m/s of wind, repeat on a calmer day")
    return speed.params, basic.params, dict(flow, loss=speed.loss, lags=lags), warnings
