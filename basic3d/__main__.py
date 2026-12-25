"""python -m basic3d inspect|fit|replay|score, all noninteractive."""
import argparse
import csv
import json
import os
import time
from dataclasses import replace

import numpy as np

from . import fit as fitting
from . import io, score
from .basic import replay_basic
from .estimator import flow, replay
from .params import VARIANTS, Params, load_params

CACHE = os.path.join("runs", ".cache")
COLUMNS = ["time_s", "u", "v", "w", "speed", "alpha_deg", "beta_deg", "valid", "basic"]


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def write_prediction(path, log, vel, basic):
    speed, alpha, beta, valid = flow(vel)
    data = np.column_stack([log.t0_us * 1e-6 + log.imu.t, vel, speed, np.rad2deg(alpha), np.rad2deg(beta), valid, basic])
    np.savetxt(path, data, delimiter=",", header=",".join(COLUMNS), comments="",
               fmt=["%.6f"] + ["%.4f"] * 6 + ["%d", "%.4f"])


def plot(path, log, vel, basic, lag=0.0, title="", truth=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = max(1, len(log.imu) // 6000)
    t, (speed, alpha, beta, valid) = log.imu.t, flow(vel)
    fig, ax = plt.subplots(4, 1, figsize=(15, 11), sharex=True, height_ratios=[4, 2, 2, 1.5])
    if len(log.gps.t):
        ax[0].plot(log.gps.t - lag, log.gps.speed, color="0.55", lw=3, label="GPS 3D speed (latency removed)")
    ax[0].plot(t[::k], basic[::k], color="tab:orange", lw=1.2, label="BASIC (1D)")
    ax[0].plot(t[::k], speed[::k], color="tab:blue", lw=1.2, label="|velocity| (3D)")
    for i, (name, color) in enumerate(zip(("u forward", "v right", "w down"), ("tab:blue", "tab:red", "tab:green"))):
        if i:
            ax[1].plot(t[::k], vel[::k, i], color=color, lw=1, label=name)
        if truth is not None:
            ax[0 if i == 0 else 1].plot(t[::k], truth[::k, i], color=color, lw=1, ls=":", label=name + " truth")
    show = lambda x: np.where(valid, np.rad2deg(x), np.nan)[::k]
    ax[2].plot(t[::k], show(alpha), color="tab:green", lw=1, label="alpha (body)")
    ax[2].plot(t[::k], show(beta), color="tab:red", lw=1, label="beta")
    ax[3].plot(t[::k], np.rad2deg(log.imu.roll[::k]), color="0.3", lw=0.8, label="roll")
    ax[3].plot(t[::k], -np.rad2deg(log.imu.pitch[::k]), color="tab:purple", lw=0.8, label="pitch, nose up +")
    for a, unit in zip(ax, ("m/s", "m/s", "deg", "deg")):
        a.set_ylabel(unit)
        a.grid(alpha=0.3)
        a.legend(loc="upper right", fontsize=8, ncols=3)
    ax[0].set_title(title)
    ax[-1].set_xlabel("s")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def name_of(path):
    return os.path.basename(path).split(".")[0]


def inspect(args):
    for path in args.input:
        log = io.load_log(path, cache_dir=args.cache)
        m, g, mask = log.imu, log.gps, score.gps_mask(log)
        h = log.headers
        print(f"\n{path}\n  {h.get('Firmware revision', '?')}, debug_mode {h.get('debug_mode', '?')}, "
              f"acc_1G {h.get('acc_1G', '?')}, gps_use_3d_speed {h.get('gps_use_3d_speed', 'not in header, confirm')}")
        print(f"  {len(m)} samples, {m.t[-1]:.1f} s, median dt {np.median(np.diff(m.t)) * 1e3:.3f} ms, "
              f"flights {int(m.reset.sum())}, gaps {[(round(a, 1), round(b, 2)) for a, b in log.gaps]}")
        if len(g.t) > 1:
            print(f"  GPS: {len(g.t)} updates, {1 / np.median(np.diff(g.t)):.1f} Hz, {mask.sum()} scored, "
                  f"max {g.speed.max():.1f} m/s, sats {np.nanmin(g.num_sat):.0f}..{np.nanmax(g.num_sat):.0f}")
        k = max(2, int(0.05 / np.median(np.diff(m.t))))
        smooth = np.stack([np.convolve(m.f[:, i], np.ones(k) / k, "same") for i in range(3)], 1)
        print(f"  acc [g]: vibration above ~20 Hz rms {np.std(m.f - smooth, axis=0).round(4) / io.G}, "
              f"peak {np.abs(m.f).max(0).round(1) / io.G}")
        # gyro and attitude must agree: d(g_b)/dt = -omega x g_b
        gb, om = (np.stack([np.convolve(x[:, i], np.ones(k) / k, "same") for i in range(3)], 1)[::k]
                  for x in (m.g_b, m.omega))
        rate, want = np.gradient(gb, m.t[::k], axis=0), -np.cross(om, gb)
        print(f"  axis check, correlation of attitude rate with -omega x g: "
              f"{[round(float(np.corrcoef(rate[:, i], want[:, i])[0, 1]), 3) for i in range(3)]} (all must be near +1)")


def evaluate(log, p, lag, out, title, args, labels=None):
    """Replay, write prediction and plot, return score rows."""
    vel, basic = replay(log.imu, p)
    write_prediction(os.path.join(out, "prediction.csv"), log, vel, basic)
    rows = []
    if score.gps_mask(log).any():
        rows += [("BASIC vs GPS", score.score_gps(log, basic, lag)),
                 (f"{p.variant} |vel| vs GPS", score.score_gps(log, flow(vel)[0], lag))]
        i = log.gps.index[score.gps_mask(log)]
        rows.append((f"{p.variant} |vel| vs BASIC", score.stats(flow(vel)[0][i] - basic[i])))
    truth = None
    if labels:
        truth = labels.at(log.imu.t)
        v0 = np.column_stack([basic, 0 * basic, 0 * basic])
        for tag, x in (("BASIC", v0), (p.variant, vel)):
            rows += [(f"{tag} {k} vs truth", s) for k, s in score.score_vector(log.imu.t, x, labels).items()]
    if not args.no_plot:
        plot(os.path.join(out, "replay.png"), log, vel, basic, lag, title, truth)
    return rows


def finish(out, rows, heading):
    text = heading + "\n" + score.table(rows) + "\n"
    with open(os.path.join(out, "scores.txt"), "w") as f:
        f.write(text)
    write_json(os.path.join(out, "scores.json"), dict(rows))
    print(text)


def fit(args):
    os.makedirs(args.out, exist_ok=True)
    logs = [io.load_log(p, cache_dir=args.cache) for p in args.train]
    if not all(score.gps_mask(log).any() for log in logs):
        raise SystemExit("no usable GPS speed in a training log")
    t0 = time.time()
    basic = fitting.fit(logs, Params(variant="V0"), fitting.BASIC_FIELDS, scalar=True, seed=args.seed)
    p = replace(basic.params.rounded(), variant=args.variant).with_tau(args.tau)
    warnings = [f"{k} ended on its fit bound, weakly constrained by this flight" for k in basic.at_bound]
    info = {"basic": dict(loss=basic.loss, evaluations=basic.evaluations)}
    if args.variant == "V3":
        flows = [fitting.calibrate_flow(log, lag) for log, lag in zip(logs, basic.lags)]
        info["flow"] = flows
        for k in ("k_lift", "k_side"):
            good = [f[k]["k"] for f in flows if f and f[k]["corr"] >= 0.3]
            if good:
                p = replace(p, **{k: float(np.exp(np.mean(np.log(good))))})
            else:
                warnings.append(f"{k}: too little manoeuvring to calibrate, default kept")
        if args.flow_from == "gps":
            r = fitting.fit(logs, p, ("k_lift", "k_side"), lags=basic.lags, seed=args.seed)
            p, warnings = r.params, warnings + [f"{k} on its fit bound" for k in r.at_bound]
    if args.joint:
        r = fitting.fit(logs, p, fitting.BASIC_FIELDS, lags=basic.lags, search=False)
        info["joint"] = dict(loss=r.loss, evaluations=r.evaluations, before=p.to_json())
        p = r.params
    p = p.rounded()
    info["seconds"] = time.time() - t0
    write_json(os.path.join(args.out, "params.json"),
               dict(params=p.to_json(), cli=p.to_cli(), warnings=warnings, fit=info, seed=args.seed,
                    train=args.train, gps_lag_s=dict(zip(args.train, basic.lags)),
                    assumptions="calm day; GPS_speed is 3D speed (gps_use_3d_speed = ON)"))
    with open(os.path.join(args.out, "cli.txt"), "w") as f:
        f.write(p.cli_text())
    print(p.cli_text())
    for w in warnings:
        print("WARNING:", w)
    print(f"fit took {info['seconds']:.1f} s, GPS lag per log {np.round(basic.lags, 2).tolist()} s (not exported)")
    for log, lag in zip(logs, basic.lags):
        out = os.path.join(args.out, name_of(log.path)) if len(logs) > 1 else args.out
        os.makedirs(out, exist_ok=True)
        finish(out, evaluate(log, p, lag, out, f"{log.path}, training", args), f"{log.path} (training)")


def load_optional_labels(args):
    return io.load_labels(args.labels, args.label_offset, args.manifest) if args.labels else None


def replay_cmd(args):
    os.makedirs(args.out, exist_ok=True)
    p = load_params(args.params)
    if args.variant:
        p = replace(p, variant=args.variant)
    if args.tau:
        p = p.with_tau(args.tau)
    log = io.load_log(args.input, cache_dir=args.cache)
    labels = load_optional_labels(args)
    if labels:
        labels.t -= log.t0_us * 1e-6
    rows = evaluate(log, p, args.gps_lag, args.out, f"{args.input}, frozen {args.params}", args, labels)
    finish(args.out, rows, f"{args.input} ({p.variant}, params {args.params}, frozen)")


def score_cmd(args):
    os.makedirs(args.out, exist_ok=True)
    with open(args.prediction) as f:
        columns = next(csv.reader(f))
        data = np.loadtxt(f, delimiter=",", ndmin=2)
    c = {k: data[:, i] for i, k in enumerate(columns)}
    vel = np.column_stack([c["u"], c["v"], c["w"]])
    rows = []
    if args.input:
        log = io.load_log(args.input, cache_dir=args.cache)
        for tag, x in (("BASIC", c["basic"]), ("|vel|", c["speed"])):
            x = np.interp(log.imu.t + log.t0_us * 1e-6, c["time_s"], x)
            rows.append((f"{tag} vs GPS", score.score_gps(log, x, args.gps_lag)))
    labels = load_optional_labels(args)
    if labels:
        rows += [(f"{k} vs truth", s) for k, s in score.score_vector(c["time_s"], vel, labels).items()]
    if not rows:
        raise SystemExit("nothing to score against: give --labels and/or --input")
    finish(args.out, rows, args.prediction)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m basic3d", description=__doc__)
    ap.add_argument("--cache", default=CACHE, help="parsed CSV cache directory, '' to disable")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("inspect", help="check units, axes, gaps and GPS of decoded logs")
    a.add_argument("input", nargs="+")
    a.set_defaults(run=inspect)

    a = sub.add_parser("fit", help="calm-day flight log(s) to settings")
    a.add_argument("--train", nargs="+", required=True)
    a.add_argument("--reference", choices=["gps3d-speed"], default="gps3d-speed")
    a.add_argument("--calm-day", action="store_true", required=True,
                   help="confirms no wind and gps_use_3d_speed = ON, the log cannot prove either")
    a.add_argument("--variant", choices=list(VARIANTS), default="V2")
    a.add_argument("--tau", type=float, default=1.0, help="shared correction time, s")
    a.add_argument("--flow-from", choices=["imu", "gps"], default="imu",
                   help="V3: calibrate k_lift, k_side by IMU self-consistency or by the speed objective")
    a.add_argument("--joint", action="store_true", help="refine BASIC's settings on |vel| at the end")
    a.add_argument("--seed", type=int, default=fitting.SEED)
    a.add_argument("--out", required=True)
    a.add_argument("--no-plot", action="store_true")
    a.set_defaults(run=fit)

    def label_options(a):
        a.add_argument("--labels", help="labels.npz with t, uvw")
        a.add_argument("--manifest", help="JSON holding blackbox_to_sim_offset_s")
        a.add_argument("--label-offset", type=float, help="sim time minus blackbox time, s")
        a.add_argument("--gps-lag", type=float, default=0.0, help="GPS latency used for scoring only, s")

    a = sub.add_parser("replay", help="run frozen parameters over a log")
    a.add_argument("--params", required=True)
    a.add_argument("--input", required=True)
    a.add_argument("--variant", choices=list(VARIANTS))
    a.add_argument("--tau", type=float)
    a.add_argument("--out", required=True)
    a.add_argument("--no-plot", action="store_true")
    label_options(a)
    a.set_defaults(run=replay_cmd)

    a = sub.add_parser("score", help="score an existing prediction.csv")
    a.add_argument("--prediction", required=True)
    a.add_argument("--input", help="the log, for its GPS speed")
    a.add_argument("--out", required=True)
    label_options(a)
    a.set_defaults(run=score_cmd)

    args = ap.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
