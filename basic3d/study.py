"""Reproduces the tables and plots of docs/basic3d-results.md.

  python -m basic3d.study --sim DIR --logs logs --out runs/study
"""
import argparse
import json
import os
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from . import calibrate as cal
from . import fit, io, score
from .basic import replay_basic
from .estimator import replay
from .params import G

CALIBRATION = ("levels", "turns", "climbdive", "knife")
DEVELOPMENT = ("aero", "stall", "hang", "slowflight", "glide", "acropull")
TEST = ("slip_clean", "slip_degraded", "mix_clean", "mix_degraded", "mix_degraded2_battery", "fast_clean",
        "fast_degraded", "tpa_clean", "tpa_degraded", "stress_clean", "aero_degraded2_battery")
VARIANTS = ("D0M0", "D0C", "D1M0", "D1M1", "D1M2", "D2M0", "D2M1")
METRICS = ("vector", "speed", "u", "v", "w", "alpha_deg", "beta_deg")
REAL = {"little": "little/little.bbl.csv", "black_wing": "black_wing/black_tpa_speed.bbl.csv",
        "yak_normal": "yak/normal_flight.csv", "yak_horizon": "yak/horizon_flights.csv",
        "yak_log_horizon": "yak/log_horizon_flights.BFL.csv"}


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(out + ["| " + " | ".join(x if isinstance(x, str) else f"{x:.2f}" for x in r) + " |"
                            for r in rows]) + "\n"


class Case:
    def __init__(self, root, name, cache):
        d = os.path.join(root, name)
        self.name, self.dir = name, d
        self.log = io.load_log(os.path.join(d, "blackbox.csv"), cache_dir=cache)
        self.labels, window = io.load_labels(os.path.join(d, "labels.npz"), None, os.path.join(d, "manifest.json"),
                                             self.log.t0_us)
        self.scored = score.in_window(self.log.imu.t, window)
        self.truth = self.labels.at(self.log.imu.t)

    def condition(self):
        return "degraded" if "degraded" in self.name else "clean"

    def true_attitude_imu(self):
        q = np.load(os.path.join(self.dir, "labels.npz"))["q_xyzw"]
        i = np.clip(np.searchsorted(self.labels.t, self.log.imu.t), 0, len(q) - 1)
        g_b = Rotation.from_quat(q[i]).inv().apply([0.0, 0.0, G])
        return replace(self.log.imu, g_b=g_b, pitch=np.arcsin(np.clip(g_b[:, 0] / G, -1, 1)),
                       roll=np.arctan2(g_b[:, 1], g_b[:, 2]))


def variants(p, basic, cruise_alpha):
    """Variant name -> function(imu) -> velocity."""
    full = replace(basic, k_lift=p.k_lift, alpha0=p.alpha0)
    slow = dict(tau_y=1.0, tau_z=1.0)

    def constant_alpha(imu):
        s = replay_basic(imu, basic)
        return np.column_stack([s * np.cos(cruise_alpha), 0 * s, s * np.sin(cruise_alpha)])

    run = lambda q: lambda imu: replay(imu, q)[0]
    return {"D0M0": run(basic), "D0C": constant_alpha, "D1M0": run(replace(full, variant="D1M0")), "D1M1": run(p),
            "D1M2": run(replace(p, variant="D1M2")), "D2M0": run(replace(full, variant="D2M0", **slow)),
            "D2M1": run(replace(p, variant="D2M1", **slow))}


def metrics(case, vel):
    return score.score_vector(case.log.imu.t, vel, case.labels, case.scored)


def truth_constants(cases):
    """Upper bound: the flow constants regressed on the true velocity vector."""
    a, y, b, z = [], [], [], []
    for c in cases:
        f = cal.smoothed(c.log.imu, c.log.imu.t[::20])
        uvw, ok = c.truth[::20], c.scored[::20]
        v = np.maximum(np.linalg.norm(uvw, axis=1), 1e-3)
        ok = ok & (v > cal.MIN_SPEED)
        a.append(np.column_stack([-f[:, 2] / v, uvw[:, 0]])[ok])
        y.append(uvw[ok, 2])
        b.append((-f[:, 1] / v)[ok, None])
        z.append(uvw[ok, 1])
    x = np.linalg.lstsq(np.concatenate(a), np.concatenate(y), rcond=None)[0]
    s = np.linalg.lstsq(np.concatenate(b), np.concatenate(z), rcond=None)[0]
    return dict(k_lift=1 / x[0], alpha0=np.degrees(x[1]), k_side=1 / s[0])


def steady_constants(logs, lags):
    """Rejected method: firmware pitch minus GPS flight-path angle in steady, wings-level flight."""
    rows = []
    for log, lag in zip(logs, lags):
        m, g, mask = log.imu, log.gps, score.gps_mask(log)
        t, vel = g.t[mask] - lag, g.velned[mask]
        v = np.maximum(np.linalg.norm(vel, axis=1), 1e-3)
        at = lambda x: np.interp(t, m.t, x)
        ok = (np.abs(at(m.roll)) < 0.35) & (np.abs(np.gradient(v, t)) < 1.0) & (v > cal.MIN_SPEED)
        ok &= np.abs(at(m.omega[:, 1])) < 0.35
        alpha = -at(m.pitch) + np.arcsin(vel[:, 2] / v)
        rows.append(np.column_stack([-v * v * alpha, v * v, cal.smoothed(m, t)[:, 2]])[ok])
    r = np.concatenate(rows)
    x = np.linalg.lstsq(r[:, :2], r[:, 2], rcond=None)[0]
    return dict(k_lift=x[0], alpha0=np.degrees(x[1] / x[0]))


def sim(args, out):
    text, fits = [], {}
    cruise = {}
    for cond in ("clean", "degraded"):
        cases = [Case(args.sim, f"{n}_{cond}", args.cache) for n in CALIBRATION]
        logs = [c.log for c in cases]
        p, basic, details, warnings = fit.fit_3d(logs)
        p, basic = p.rounded(), basic.rounded()
        true = truth_constants(cases)
        air = [replace(c.log, gps=replace(c.log.gps, speed=np.linalg.norm(c.labels.at(c.log.gps.t - lag), axis=1)))
               for c, lag in zip(cases, details["lags"])]
        for a in air:
            a.gps.speed[~np.isfinite(a.gps.speed)] = 0.0
        best = replace(p, k_lift=true["k_lift"], alpha0=true["alpha0"], k_side=true["k_side"])
        best = fit.fit(air, best, ("gravity", "delay"), lags=details["lags"]).params
        # flow angle of ordinary cruise, the best a constant can do
        al = np.concatenate([np.arctan2(c.truth[c.scored, 2], c.truth[c.scored, 0]) for c in cases])
        cruise[cond] = float(np.median(al))
        fits[cond] = p, basic, best
        steady = steady_constants(logs, details["lags"])
        text += [f"### Calibration, {cond} IMU", table(
            ("", "k_lift 1/m", "alpha0 deg", "k_side 1/m", "gravity", "delay s"),
            [["calibrated from the blackbox", f"{details['k_lift']:.3f}", f"{details['alpha0']:.2f}",
              f"{details['k_side']:.4f} (used: {p.side:.4f})", f"{p.gravity:.2f}", f"{p.delay:.3f}"],
             ["regressed on truth", f"{true['k_lift']:.3f}", f"{true['alpha0']:.2f}", f"{true['k_side']:.4f}",
              f"{best.gravity:.2f}", f"{best.delay:.3f}"],
             ["steady pitch minus path angle (rejected)", f"{steady['k_lift']:.3f}", f"{steady['alpha0']:.2f}",
              "-", "-", "-"]]),
            f"BASIC on the same flights: gravity {basic.gravity:.2f}, delay {basic.delay:.3f} s, pitch offset "
            f"{basic.pitch_offset:.1f} deg. Winds found (truth 0): "
            f"{np.round(details['wind_ne'], 2).tolist()} m/s. Biases found in the first flight: "
            f"acc {np.round(details['nuisances'][0]['acc_bias'], 2).tolist()} m/s2, "
            f"gyro {np.round(details['nuisances'][0]['gyro_bias'], 2).tolist()} deg/s. Warnings: {warnings or 'none'}\n"]
    names = [f"{n}_{c}" for n in CALIBRATION + DEVELOPMENT for c in ("clean", "degraded")] + ["slow_clean"]
    results = {}
    for role, cases in (("calibration and development", names), ("TEST", TEST)):
        for name in cases:
            c = Case(args.sim, name, args.cache)
            p, basic, best = fits[c.condition()]
            runs = variants(p, basic, cruise[c.condition()])
            results[name] = {k: metrics(c, f(c.log.imu)) for k, f in runs.items()}
            results[name]["bound"] = metrics(c, replay(c.log.imu, best)[0])
            results[name]["true attitude"] = metrics(c, replay(c.true_attitude_imu(), p)[0])
            speed = [np.linalg.norm(runs[k](c.log.imu), axis=1) for k in ("D1M1", "D0M0")]
            results[name]["vs_basic"] = score.stats((speed[0] - speed[1])[c.scored])
        text += [f"### Vector RMSE m/s, {role}", table(
            ("case",) + VARIANTS, [[n] + [results[n][v]["vector"]["rmse"] for v in VARIANTS] for n in cases])]
        for cond in ("clean", "degraded"):
            sel = [n for n in cases if ("degraded" in n) == (cond == "degraded")]
            text += [f"Mean over the {len(sel)} {cond} cases, RMSE (m/s, deg):\n", table(
                ("variant",) + METRICS, [[v] + [np.mean([results[n][v][m]["rmse"] for n in sel]) for m in METRICS]
                                         for v in VARIANTS + ("bound", "true attitude")])]
        text += [f"### D1M1 per case, {role}: bias / RMSE", table(
            ("case",) + METRICS[1:] + ("BASIC speed", "3D - BASIC speed"),
            [[n] + [f"{results[n]['D1M1'][m]['bias']:+.2f} / {results[n]['D1M1'][m]['rmse']:.2f}" for m in METRICS[1:]]
             + ["{bias:+.2f} / {rmse:.2f}".format(**results[n]["D0M0"]["speed"]),
                "{bias:+.2f} / {rmse:.2f}".format(**results[n]["vs_basic"])] for n in cases])]
    with open(os.path.join(out, "sim.json"), "w") as f:
        json.dump(results, f)
    with open(os.path.join(out, "sim_params.json"), "w") as f:
        json.dump({k: [x.to_json() for x in v] for k, v in fits.items()}, f, indent=1, default=float)
    return text, fits, cruise


def track_velocity(log):
    """GPS velocity vector for old logs without GPS_velned: slope of position and altitude (0.1 m) over 0.4 s."""
    g, c = log.gps, log.raw
    lat, lon = c["GPS_coord[0]"][g.index] * 1e-7, c["GPS_coord[1]"][g.index] * 1e-7
    pos = np.column_stack([(lat - lat[0]) * 111320.0, (lon - lon[0]) * 111320.0 * np.cos(np.radians(lat.mean())),
                           -g.altitude * 0.1])
    out = np.full((len(g.t), 3), np.nan)
    for i in range(2, len(g.t) - 2):
        t = g.t[i - 2:i + 3] - g.t[i]
        if t[-1] - t[0] < 0.6:
            out[i] = np.polyfit(t, pos[i - 2:i + 3], 2)[1]
    keep = np.isfinite(out).all(1)
    gps = io.Gps(**{k: getattr(g, k)[keep] for k in ("index", "t", "speed", "num_sat", "altitude")}, velned=out[keep])
    return replace(log, gps=gps)


def real(args, out):
    rows, detail, vectors, store = [], [], [], {}
    for name, path in REAL.items():
        plain = io.load_log(os.path.join(args.logs, path), cache_dir=args.cache)
        log = track_velocity(plain)
        mask = score.gps_mask(log)
        v3, vh = np.linalg.norm(log.gps.velned, axis=1), np.linalg.norm(log.gps.velned[:, :2], axis=1)
        rms = lambda x: float(np.sqrt(np.mean(x[mask] ** 2)))
        p, _, d, _ = fit.fit_3d([log])
        old = fit.fit_basic([plain])
        store[name] = p.rounded(), old.params.rounded(), d, old.lags[0], log, plain
        detail.append([name, rms(v3 - log.gps.speed), rms(vh - log.gps.speed), f"{np.hypot(*d['wind_ne'][0]):.1f}",
                       f"{d['k_lift']:.3f} +-{d['k_lift_rel_sd']:.0%}", f"{d['alpha0']:.1f}",
                       f"{d['k_side']:.4f} +-{d['k_side_rel_sd']:.0%}", f"{d['k_lift'] / d['k_side']:.1f}"])
    for name, (own, _, d, _, log, plain) in store.items():
        source = "yak_normal" if name.startswith("yak") else name
        p, basic, _, lag, *_ = store[source]
        s3, s1 = np.linalg.norm(replay(plain.imu, p)[0], axis=1), replay_basic(plain.imu, basic)
        i = plain.gps.index[score.gps_mask(plain)]
        a, b = score.score_gps(plain, s1, lag), score.score_gps(plain, s3, lag)
        role = "frozen from yak_normal" if source != name else "fitted on itself"
        rows.append([name, role, a["bias"], a["rmse"], b["bias"], b["rmse"], score.stats(s3[i] - s1[i])["rmse"]])
        # velocity vector rebuilt offline from GPS track, gyro and accelerometer, minus the fitted wind
        track = cal.body_velocity(log, cal.Nuisance(**d["nuisances"][0]))
        ref = track.uvw - track.ned_to_body[:, :, :2] @ np.array(d["wind_ne"][0])
        ok = (track.heading_sd < cal.MAX_HEADING_SD) & (np.linalg.norm(ref, axis=1) > score.V_ANGLES)
        vel = replay(plain.imu, p)[0]
        est = np.column_stack([np.interp(track.t, plain.imu.t, vel[:, k]) for k in range(3)])
        s = np.interp(track.t, plain.imu.t, s1)
        flat = np.column_stack([s, 0 * s, 0 * s])
        r = lambda x: float(np.sqrt(np.mean(x[ok] ** 2)))
        corr = lambda k: float(np.corrcoef(est[ok, k], ref[ok, k])[0, 1])
        vectors.append([name, r(np.linalg.norm(flat - ref, axis=1)), r(np.linalg.norm(est - ref, axis=1)),
                        r(ref[:, 1]), r(est[:, 1] - ref[:, 1]), corr(1), r(ref[:, 2]), r(est[:, 2] - ref[:, 2]), corr(2)])
    text = ["### Real logs: speed against 3D GPS speed, m/s", table(
        ("log", "settings", "BASIC bias", "BASIC RMSE", "3D bias", "3D RMSE", "3D - BASIC RMS"), rows),
        "### Real logs: constants from the reconstructed GPS velocity vector", table(
        ("log", "track 3D speed - GPS_speed RMS", "track horizontal speed - GPS_speed RMS", "wind found m/s",
         "k_lift 1/m", "alpha0 deg", "k_side 1/m", "k_lift / k_side"), detail),
        "### Real logs: online 3D velocity against the offline GPS reconstruction, RMS m/s", table(
        ("log", "[BASIC,0,0] vector", "3D vector", "size of v", "3D v error", "v corr", "size of w", "3D w error",
         "w corr"), vectors)]
    return text, store


def plots(args, out, fits, store):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style = {"truth": dict(color="0.6", lw=3.5), "BASIC": dict(color="tab:orange", lw=1.3),
             "3D": dict(color="tab:blue", lw=1.3), "3D degraded IMU": dict(color="tab:red", lw=1.1, ls="--")}

    def draw(file, title, t, panels, xlim):
        fig, ax = plt.subplots(len(panels), 1, figsize=(12, 2.7 * len(panels) + 0.6), sharex=True, squeeze=False)
        for a, (label, lines) in zip(ax[:, 0], panels):
            for key, y in lines.items():
                a.plot(*(y if isinstance(y, tuple) else (t, y)), label=key, **style[key.split(" (")[0]])
            a.set_ylabel(label)
            a.grid(alpha=0.3)
            sel = [np.asarray(y[1] if isinstance(y, tuple) else y)[
                (np.asarray(y[0] if isinstance(y, tuple) else t) >= xlim[0])
                & (np.asarray(y[0] if isinstance(y, tuple) else t) <= xlim[1])] for y in lines.values()]
            lo, hi = np.nanmin(np.concatenate(sel)), np.nanmax(np.concatenate(sel))
            a.set_ylim(lo - 0.08 * (hi - lo) - 0.2, hi + 0.08 * (hi - lo) + 0.2)
        ax[0, 0].legend(loc="upper right", ncols=4, fontsize=9)
        ax[0, 0].set_title(title)
        ax[-1, 0].set_xlabel("time from arming, s")
        ax[-1, 0].set_xlim(*xlim)
        fig.tight_layout()
        fig.savefig(os.path.join(out, file), dpi=100)
        plt.close(fig)

    def case(name):
        c = Case(args.sim, name, args.cache)
        p, basic, _ = fits[c.condition()]
        return c, c.log.imu.t, replay(c.log.imu, p)[0], replay_basic(c.log.imu, basic)

    norm = lambda x: np.linalg.norm(x, axis=1)
    c, t, v, b = case("stall_clean")
    draw("a_stall_u_w.png", "Stalls (not used for calibration): nose rises faster than the path", t,
         [("u forward, m/s", {"truth": c.truth[:, 0], "BASIC": b, "3D": v[:, 0]}),
          ("w down, m/s", {"truth": c.truth[:, 2], "BASIC (0)": 0 * b, "3D": v[:, 2]})], (12, 97))
    c, t, v, b = case("slip_clean")
    d, td, vd, _ = case("slip_degraded")
    draw("b_slip_v.png", "Held-out sideslips: lateral velocity without compass or GPS", t,
         [("v right, m/s", {"truth": c.truth[:, 1], "BASIC (0)": 0 * b, "3D": v[:, 1]}),
          ("beta, deg", {"truth": np.degrees(np.arctan2(c.truth[:, 1], np.hypot(c.truth[:, 0], c.truth[:, 2]))),
                         "3D": np.degrees(np.arctan2(v[:, 1], np.hypot(v[:, 0], v[:, 2])))})], (4, 122))
    c, t, v, b = case("mix_clean")
    draw("c_mix_speed.png", "Held-out mixed flight: speed", t,
         [("speed, m/s", {"truth": norm(c.truth), "BASIC": b, "3D": norm(v)})], (1, 118))
    d, td, vd, _ = case("mix_degraded")
    err = lambda k, w: w[:, k] - (c if w is v else d).truth[:, k]
    draw("e_mix_clean_degraded.png", "Held-out mixed flight: error of the 3D estimate, clean and degraded IMU "
         "(two flights, each against its own truth)", t,
         [("speed error, m/s", {"3D": norm(v) - norm(c.truth), "3D degraded IMU": (td, norm(vd) - norm(d.truth))}),
          ("v error, m/s", {"3D": err(1, v), "3D degraded IMU": (td, err(1, vd))}),
          ("w error, m/s", {"3D": err(2, v), "3D degraded IMU": (td, err(2, vd))})], (4, 117))
    p, basic, _, lag, *_ = store["yak_normal"]
    log = store["yak_log_horizon"][5]
    m = log.imu
    style["GPS 3D speed"] = style["GPS + IMU, offline"] = style["truth"]
    draw("d_real_yak_speed.png", "Real Yak flight, settings frozen from another flight", m.t,
         [("speed, m/s", {"GPS 3D speed": (log.gps.t - lag, log.gps.speed), "BASIC": replay_basic(m, basic),
                          "3D": norm(replay(m, p)[0])})], (0, m.t[-1]))
    log, d = store["yak_normal"][4], store["yak_normal"][2]
    k = cal.body_velocity(log, cal.Nuisance(**d["nuisances"][0]))
    ref = k.uvw - k.ned_to_body[:, :, :2] @ np.array(d["wind_ne"][0])
    ref[np.diff(k.t, append=k.t[-1]) > 0.5] = np.nan      # no line across logging gaps
    v = replay(log.imu, p)[0]
    draw("f_real_yak_v_w.png", "Real Yak flight: crossflow, online (no GPS) and rebuilt offline from the GPS track",
         log.imu.t, [("v right, m/s", {"GPS + IMU, offline": (k.t, ref[:, 1]), "3D": v[:, 1]}),
                     ("w down, m/s", {"GPS + IMU, offline": (k.t, ref[:, 2]), "3D": v[:, 2]})], (5, 215))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sim", required=True)
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=os.path.join("runs", ".cache"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sim_text, fits, _ = sim(args, args.out)
    real_text, store = real(args, args.out)
    plots(args, args.out, fits, store)
    text = "\n".join(sim_text + real_text)
    with open(os.path.join(args.out, "tables.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
