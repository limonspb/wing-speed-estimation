"""Metrics. The only online-independent consumer of GPS and simulator truth besides fit.py."""
import numpy as np

from .estimator import flow

FLYING_SPEED = 5.0      # m/s of GPS speed, first and last crossing bound the scored part of a log
MIN_SATS = 6
LAUNCH = 3.0            # s after a simulated throw that are not scored
V_ANGLES = 8.0          # m/s, flow angles are scored above this
GAP_SETTLE = 1.0        # s after a logging gap that are not scored


def stats(err):
    err = np.asarray(err)[np.isfinite(err)]
    if not len(err):
        return dict(n=0, bias=np.nan, mae=np.nan, rmse=np.nan, p95=np.nan)
    a = np.abs(err)
    return dict(n=len(err), bias=float(err.mean()), mae=float(a.mean()),
                rmse=float(np.sqrt(np.mean(err ** 2))), p95=float(np.percentile(a, 95)))


def gps_mask(log):
    """Scored GPS updates: airborne by GPS speed, enough satellites, not right after a logging gap."""
    g = log.gps
    ok = np.isfinite(g.speed) & ~(g.num_sat < MIN_SATS)
    fast = np.flatnonzero(ok & (g.speed > FLYING_SPEED))
    if not len(fast):
        return np.zeros(len(g.t), bool)
    ok[:fast[0]] = False
    ok[fast[-1] + 1:] = False
    for t, length in log.gaps:
        ok &= ~((g.t >= t) & (g.t <= t + abs(length) + GAP_SETTLE))
    return ok


def at_gps(t, speed, gps, lag):
    return np.interp(gps.t - lag, t, speed)


def score_gps(log, speed, lag=0.0, mask=None):
    mask = gps_mask(log) if mask is None else mask
    return stats((at_gps(log.imu.t, speed, log.gps, lag) - log.gps.speed)[mask])


def in_window(t, window):
    """Airborne part, without the first seconds: the model starts at 0 m/s, a hand launch does not."""
    return np.ones(len(t), bool) if window is None else (t > window[0] + LAUNCH) & (t < window[1])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def score_vector(t, vel, truth, valid=None):
    """vel against labels (io.Labels). Every sample where truth exists; angles only above V_ANGLES."""
    true = truth.at(t)
    ok = np.isfinite(true).all(1)
    if valid is not None:
        ok &= valid
    vel, true = vel[ok], true[ok]
    err = vel - true
    out = {name: stats(err[:, i]) for i, name in enumerate(("u", "v", "w"))}
    out["vector"] = stats(np.linalg.norm(err, axis=1))
    s, a, b, _ = flow(vel)
    ts, ta, tb, _ = flow(true)
    out["speed"] = stats(s - ts)
    good = ts > V_ANGLES
    out["alpha_deg"] = stats(np.rad2deg(wrap(a - ta))[good])
    out["beta_deg"] = stats(np.rad2deg(b - tb)[good])
    return out


def table(rows):
    """rows: list of (label, stats dict)."""
    lines = [f"{'':<28}{'n':>8}{'bias':>9}{'MAE':>9}{'RMSE':>9}{'p95':>9}"]
    for label, s in rows:
        lines.append(f"{label:<28}{s['n']:>8}{s['bias']:>9.2f}{s['mae']:>9.2f}{s['rmse']:>9.2f}{s['p95']:>9.2f}")
    return "\n".join(lines)
