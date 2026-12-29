"""1D wing speed estimation (BASIC and ADVANCED, as in main_from_bbx.py) with wind compensation.

The 1D models estimate AIRSPEED, but GPS measures GROUND speed. With wind, the plane's ground speed
swings up and down each circle while its airspeed does not, and a fit to the raw GPS speed is pulled off.
Here a constant wind (north, east) is fitted together with the model: for every candidate set of model
parameters the best wind is solved directly, and the error is taken against |GPS velocity - wind|.

Usage:
    python wind1d.py LOG [--flight N] [--start S] [--stop S] [--no-wind] [--show]
                         [--mass KG] [--kv KV] [--cells N]

LOG is a .bbl/.bfl (decoded with blackbox_decode, see --decoder) or a .csv (from blackbox_decode or from
Blackbox Explorer's CSV export). Needs debug_mode = TPA on the board: debug[1] roll, debug[2] pitch,
debug[3] wing throttle (battery-compensated by the firmware), debug[4] the firmware's own estimate.

For a good wind fit, fly some full circles or turns at steady throttle: a flight on only a few headings
cannot tell wind apart from speed, and the wind is then left at zero.
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np
from scipy.optimize import differential_evolution

try:
    from numba import njit
except ImportError:  # same results, much slower
    def njit(f):
        return f

G = 9.81
DT_TARGET = 0.01            # s, the simulation step (rows are thinned to about this)
MAX_DT = 0.2                # s, a longer gap between rows is held, not integrated
MIN_GPS_SATS = 6
MIN_FIT_SPEED = 3.0         # m/s, GPS samples slower than this (on the ground, hand launch) are not scored
MIN_HEADING_SECTORS = 6     # of 8 sectors of 45 degrees, flown at speed, needed to fit the wind
WIND_PRIOR = 1.0            # weak pull of the wind to zero (two extra residual rows of this weight per m/s)
MAX_WIND = 15.0             # m/s, the wind is clipped to this

RANGE_PITCH_OFFSET = (-15.0, 15.0)  # degrees
RANGE_DELAY = (0.1, 10.0)           # s
RANGE_GRAVITY = (0.1, 10.0)         # percent / 100
RANGE_THRUST = (0.5, 10.0)          # kg
RANGE_PROP_PITCH = (1.1, 7.0)       # inch
RANGE_DRAG_K = (0.0001, 0.05)

DEFAULT_DECODER = "~/blackbox-tools/obj/blackbox_decode"   # inside WSL


# ----------------------------------------------------------------------------------------------- input

def to_wsl_path(path):
    path = os.path.abspath(path)
    drive, rest = os.path.splitdrive(path)
    return f"/mnt/{drive[0].lower()}{rest.replace(os.sep, '/')}"


def decode_log(path, out_dir, decoder):
    """Decodes a .bbl/.bfl into out_dir with --merge-gps; returns the per-flight CSV files."""
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, os.path.basename(path))
    if not os.path.exists(base) or os.path.getsize(base) != os.path.getsize(path):
        shutil.copyfile(path, base)
    stem = os.path.splitext(base)[0]
    csvs = sorted(glob.glob(stem + ".[0-9][0-9].csv"))
    if not csvs:
        if os.name == "nt":
            cmd = ["wsl.exe", "bash", "-lc", f"{decoder} --merge-gps '{to_wsl_path(base)}'"]
        else:
            cmd = [os.path.expanduser(decoder), "--merge-gps", base]
        run = subprocess.run(cmd, capture_output=True, text=True)
        csvs = sorted(glob.glob(stem + ".[0-9][0-9].csv"))
        if not csvs:
            sys.exit(f"blackbox_decode made no CSV:\n{run.stdout}\n{run.stderr}")
    return csvs


def _name_and_unit(header):
    header = header.strip().strip('"').strip("'").strip()
    m = re.match(r"^(.*?)\s*\(([^)]*)\)$", header)
    return (m.group(1).strip(), m.group(2).strip()) if m else (header, "")


def read_log(path):
    """Columns needed, in SI units. Works for blackbox_decode CSVs (units in the header) and Explorer CSVs (raw)."""
    with open(path, newline="") as f:
        lines = f.readlines()
    head = next(i for i, line in enumerate(lines) if "loopIteration" in line[:40])
    names = [_name_and_unit(h) for h in next(csv.reader([lines[head]]))]
    index = {n: i for i, (n, _) in enumerate(names)}
    unit = {n: u for n, u in names}
    wanted = ["time", "debug[1]", "debug[2]", "debug[3]", "debug[4]", "vbatLatest", "GPS_numSat", "GPS_speed",
              "GPS_ground_course", "GPS_velned[0]", "GPS_velned[1]", "GPS_velned[2]", "GPS_coord[0]", "GPS_coord[1]"]
    have = [w for w in wanted if w in index]
    for need in ("time", "debug[1]", "debug[2]", "debug[3]", "GPS_speed"):
        if need not in index:
            sys.exit(f"{path}: no column {need} (is debug_mode = TPA and GPS logged?)")
    cols = [index[w] for w in have]
    data = np.full((len(lines) - head - 1, len(have)), np.nan)
    for r, row in enumerate(csv.reader(lines[head + 1:])):
        for c, ci in enumerate(cols):
            if ci < len(row):
                v = row[ci].strip()
                if v:
                    try:
                        data[r, c] = float(v)
                    except ValueError:
                        pass
    col = {w: data[:, i] for i, w in enumerate(have)}

    def scaled(name, raw_to_si, si_units):
        x = col.get(name)
        if x is None:
            return None
        return x if unit.get(name, "") in si_units else x * raw_to_si

    log = {"path": path}
    t = col["time"]
    log["t"] = (t - t[0]) * (1.0 if unit["time"] == "s" else 1e-6)
    log["roll"] = np.radians(col["debug[1]"] / 10)
    log["pitch"] = np.radians(col["debug[2]"] / 10)
    log["throttle"] = col["debug[3]"] / 1000
    log["fw_speed"] = col["debug[4]"] / 10 if "debug[4]" in col else None
    log["vbat"] = scaled("vbatLatest", 0.01, ("V",))
    log["gps_speed"] = scaled("GPS_speed", 0.01, ("m/s",))
    course = col.get("GPS_ground_course")
    # blackbox_decode writes degrees, Explorer's CSV tenths of a degree: tell them apart by the values
    if course is not None:
        course = course / 10 if np.nanmax(np.abs(course), initial=0) > 360.5 else course
    log["gps_course"] = course
    if "GPS_velned[0]" in col:
        vel = np.column_stack([col[f"GPS_velned[{k}]"] for k in range(3)])
        # cm/s or m/s: take the scale whose horizontal speed matches GPS_speed
        ok = np.all(np.isfinite(vel), axis=1) & np.isfinite(log["gps_speed"]) & (log["gps_speed"] > 1)
        if ok.any():
            ratio = np.median(np.linalg.norm(vel[ok, :2], axis=1) / log["gps_speed"][ok])
            vel = vel * 0.01 if ratio > 10 else vel
        log["velned"] = vel
    elif course is not None:   # older firmware: horizontal velocity from speed and course
        c = np.radians(log["gps_course"])
        log["velned"] = np.column_stack([log["gps_speed"] * np.cos(c), log["gps_speed"] * np.sin(c),
                                         np.zeros_like(c)])
    else:
        log["velned"] = None
    log["sats"] = col.get("GPS_numSat")
    # fresh GPS samples: rows where any GPS value changed
    keys = [x for x in (col.get("GPS_speed"), col.get("GPS_ground_course"), col.get("GPS_coord[0]"),
                        col.get("GPS_coord[1]"), col.get("GPS_velned[0]")) if x is not None]
    stack = np.nan_to_num(np.column_stack(keys), nan=-1e9)
    fresh = np.zeros(len(t), bool)
    fresh[1:] = np.any(stack[1:] != stack[:-1], axis=1)
    log["fresh"] = fresh
    return log


def thin(log, start, stop):
    """Rows about DT_TARGET apart inside [start, stop], with their dt (0 across gaps)."""
    t = log["t"]
    step = max(1, int(round(DT_TARGET / max(np.median(np.diff(t)), 1e-6))))
    rows = np.arange(0, len(t), step)
    rows = rows[(t[rows] >= start) & (t[rows] <= stop)]
    ok = np.isfinite(log["roll"][rows]) & np.isfinite(log["pitch"][rows]) & np.isfinite(log["throttle"][rows])
    rows = rows[ok]
    dt = np.diff(t[rows], prepend=t[rows[0]])
    dt[(dt > MAX_DT) | (dt < 0)] = 0.0
    return rows, dt


def scoring_samples(log, rows):
    """Fresh GPS samples inside the simulated rows: (position in rows, ground velocity n e d, gps speed)."""
    t = log["t"]
    fresh = np.flatnonzero(log["fresh"])
    fresh = fresh[(fresh >= rows[0]) & (fresh <= rows[-1])]
    if log["sats"] is not None:
        fresh = fresh[np.nan_to_num(log["sats"][fresh]) >= MIN_GPS_SATS]
    pos = np.clip(np.searchsorted(rows, fresh), 0, len(rows) - 1)   # the simulated row at or after the fix
    speed = log["gps_speed"][fresh]
    vel = log["velned"][fresh] if log["velned"] is not None else None
    keep = np.isfinite(speed) & (speed >= MIN_FIT_SPEED)
    if vel is not None:
        keep &= np.all(np.isfinite(vel), axis=1)
    return pos[keep], (vel[keep] if vel is not None else None), speed[keep], t[fresh[keep]]


def heading_sectors(vel):
    if vel is None or not len(vel):
        return 0
    heading = np.degrees(np.arctan2(vel[:, 1], vel[:, 0])) % 360
    counts = np.bincount((heading // 45).astype(int) % 8, minlength=8)
    return int(np.sum(counts >= max(3, len(vel) // 200)))


# ----------------------------------------------------------------------------------------------- models

@njit
def run_basic(roll, pitch, thr, dt, pitch_offset_deg, gravity, delay):
    twr = 1.0 / (gravity * gravity)
    mass_drag = (2.0 / math.log(3.0)) ** 2 * twr * G * delay * delay
    po = pitch_offset_deg / 180.0 * math.pi
    out = np.empty(len(dt))
    v = 0.0
    for i in range(len(dt)):
        cp = pitch[i] + math.cos(pitch[i]) * math.cos(roll[i]) * po
        a = thr[i] * thr[i] * twr * G - v * v / mass_drag + G * math.sin(cp)
        v = max(v + a * dt[i], 0.0)
        out[i] = v
    return out


@njit
def run_advanced(roll, pitch, thr, dt, pitch_offset_deg, thrust, prop_pitch, drag_k, mass, kv, max_voltage):
    twr = thrust / mass
    inv_prop_speed = 1.0 / (0.0004233 * prop_pitch * kv * max_voltage)
    po = pitch_offset_deg / 180.0 * math.pi
    out = np.empty(len(dt))
    v = 0.0
    for i in range(len(dt)):
        cp = pitch[i] + math.cos(pitch[i]) * math.cos(roll[i]) * po
        a = (thr[i] * thr[i] - thr[i] * v * inv_prop_speed) * twr * G - drag_k * v * v / mass + G * math.sin(cp)
        v = max(v + a * dt[i], 0.0)
        out[i] = v
    return out


def fit_wind(v_model, vel, wind0):
    """Constant horizontal wind making |vel - wind| closest to the model airspeed (a few Gauss-Newton steps)."""
    w = np.array(wind0, float)
    for _ in range(6):
        air = vel - np.array([w[0], w[1], 0.0])
        norm = np.maximum(np.linalg.norm(air, axis=1), 0.1)
        r = norm - v_model
        jac = -air[:, :2] / norm[:, None]
        jtj = jac.T @ jac + WIND_PRIOR ** 2 * np.eye(2)
        step = np.linalg.solve(jtj, -(jac.T @ r + WIND_PRIOR ** 2 * w))
        w = np.clip(w + step, -MAX_WIND, MAX_WIND)
        if np.hypot(*step) < 1e-3:
            break
    return w


class Problem:
    def __init__(self, log, rows, dt, use_wind, mass, kv, max_voltage):
        self.roll = np.ascontiguousarray(log["roll"][rows])
        self.pitch = np.ascontiguousarray(log["pitch"][rows])
        self.thr = np.ascontiguousarray(log["throttle"][rows])
        self.dt = np.ascontiguousarray(dt)
        self.pos, self.vel, self.gps_speed, self.gps_t = scoring_samples(log, rows)
        self.use_wind = use_wind and self.vel is not None
        self.mass, self.kv, self.max_voltage = mass, kv, max_voltage
        self.wind = np.zeros(2)

    def simulate(self, model, p):
        if model == "BASIC":
            return run_basic(self.roll, self.pitch, self.thr, self.dt, *p)
        return run_advanced(self.roll, self.pitch, self.thr, self.dt, *p, self.mass, self.kv, self.max_voltage)

    def target(self, wind):
        if self.vel is None:
            return self.gps_speed
        if not self.use_wind:
            return np.linalg.norm(self.vel, axis=1)
        return np.linalg.norm(self.vel - np.array([wind[0], wind[1], 0.0]), axis=1)

    def error(self, p, model):
        v = self.simulate(model, p)[self.pos]
        if self.use_wind:
            self.wind = fit_wind(v, self.vel, self.wind)
        return float(np.mean((v - self.target(self.wind)) ** 2))

    def solve(self, model):
        bounds = ([RANGE_PITCH_OFFSET, RANGE_GRAVITY, RANGE_DELAY] if model == "BASIC" else
                  [RANGE_PITCH_OFFSET, RANGE_THRUST, RANGE_PROP_PITCH, RANGE_DRAG_K])
        self.wind = np.zeros(2)
        t0 = time.time()
        res = differential_evolution(self.error, bounds, args=(model,), seed=1, tol=1e-7, polish=True)
        err = self.error(res.x, model)       # leaves self.wind at the best parameters' wind
        return dict(params=res.x.tolist(), rms=math.sqrt(err), wind=self.wind.tolist(), seconds=time.time() - t0)


# ----------------------------------------------------------------------------------------------- output

def wind_text(w):
    speed = math.hypot(*w)
    blowing_from = math.degrees(math.atan2(-w[1], -w[0])) % 360
    return f"{speed:.1f} m/s ({speed * 3.6:.0f} km/h) from {blowing_from:.0f} deg"


def cli_text(basic, adv, mass, kv):
    po_b, grav, delay = basic["params"]
    po_a, thrust, prop_pitch, drag_k = adv["params"]
    return "\n".join([
        "#========================================",
        "set tpa_speed_type = BASIC",
        f"set tpa_speed_basic_delay = {round(delay * 1000)}",
        f"set tpa_speed_basic_gravity = {round(grav * 100)}",
        f"set tpa_speed_pitch_offset = {round(po_b * 10)}",
        "#========================================",
        "set tpa_speed_type = ADVANCED",
        f"set tpa_speed_adv_mass = {round(mass * 1000)}",
        f"set tpa_speed_adv_drag_k = {round(drag_k * 10000)}",
        f"set tpa_speed_adv_thrust = {round(thrust * 1000)}",
        f"set tpa_speed_adv_prop_pitch = {round(prop_pitch * 100)}",
        f"set motor_kv = {round(kv)}",
        f"set tpa_speed_pitch_offset = {round(po_a * 10)}",
        "#========================================",
    ])


def plot(log, rows, problem, results, out_png, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = log["t"][rows]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True, gridspec_kw={"height_ratios": [7, 3]})
    plt.subplots_adjust(hspace=0)
    ax.plot(problem.gps_t, np.linalg.norm(problem.vel, axis=1) if problem.vel is not None else problem.gps_speed,
            color="r", lw=0.8, alpha=0.6, label="GPS ground speed")
    colors = {"BASIC": "g", "ADVANCED": "b"}
    for key, r in results.items():
        model, wind = key.split("/")
        if wind == "wind":
            air = problem.target(r["wind"])
            if key.startswith("BASIC"):
                ax.plot(problem.gps_t, air, color="k", lw=1.0, label=f"GPS airspeed (wind {wind_text(r['wind'])})")
        v = problem.simulate(model, r["params"])
        ax.plot(t, v, color=colors[model], lw=1.2 if wind == "wind" else 0.8, ls="-" if wind == "wind" else ":",
                label=f"{model} {'with' if wind == 'wind' else 'without'} wind (rms {r['rms']:.2f} m/s)")
    if log["fw_speed"] is not None:
        ax.plot(t, log["fw_speed"][rows], color="grey", ls="--", lw=0.8, label="firmware estimate (debug[4])")
    ax.set_ylabel("speed, m/s")
    ax.set_ylim(bottom=0)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title(os.path.basename(log["path"]))
    ax2.plot(t, log["throttle"][rows], "r", lw=0.8)
    ax2.set_ylabel("throttle", color="r")
    ax2.set_ylim(0, 1.1)
    ax2.grid(True)
    ax3 = ax2.twinx()
    ax3.plot(t, np.degrees(log["pitch"][rows]), "b", lw=0.8)
    ax3.set_ylabel("pitch, deg (+ = nose down)", color="b")
    ax3.set_ylim(-100, 100)
    ax2.set_xlabel("time, s")
    fig.savefig(out_png, dpi=110, bbox_inches="tight")
    if show:
        plt.show()


# ----------------------------------------------------------------------------------------------- main

def main():
    import settings
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--flight", type=int, help="flight number in the log (default: the longest)")
    ap.add_argument("--start", type=float, default=0.0, help="seconds from the flight's start")
    ap.add_argument("--stop", type=float, default=1e9)
    ap.add_argument("--no-wind", action="store_true", help="fit only without wind")
    ap.add_argument("--mass", type=float, default=settings.mass, help="kg, for ADVANCED")
    ap.add_argument("--kv", type=float, default=settings.motor_kv, help="for ADVANCED")
    ap.add_argument("--cells", type=int, help="battery cells (max voltage = 4.2 V each), for ADVANCED")
    ap.add_argument("--decoder", default=DEFAULT_DECODER)
    ap.add_argument("--out", default="out")
    ap.add_argument("--show", action="store_true", help="open the plot window too")
    args = ap.parse_args()
    max_voltage = args.cells * 4.2 if args.cells else settings.max_voltage

    name = os.path.splitext(os.path.basename(args.log))[0]
    out_dir = os.path.join(args.out, name)
    if args.log.lower().endswith(".csv"):
        csvs = [args.log]
    else:
        csvs = decode_log(args.log, out_dir, args.decoder)
    logs = [read_log(c) for c in csvs]
    if args.flight:
        log = logs[args.flight - 1]
    else:
        log = max(logs, key=lambda l: l["t"][-1] if len(l["t"]) else 0)
    print(f"{log['path']}: {log['t'][-1]:.0f} s, {len(logs)} flight(s) in the file")

    rows, dt = thin(log, args.start, args.stop)
    problem = Problem(log, rows, dt, not args.no_wind, args.mass, args.kv, max_voltage)
    print(f"{len(rows)} simulated rows, {len(problem.pos)} GPS samples scored")
    if len(problem.pos) < 50:
        sys.exit("too few GPS samples at speed to fit (need GPS in the log and some flying)")
    sectors = heading_sectors(problem.vel)
    if problem.vel is None:
        print("no GPS velocity or course in the log: the wind cannot be fitted")
    elif problem.use_wind and sectors < MIN_HEADING_SECTORS:
        print(f"only {sectors} of 8 heading sectors flown at speed: wind is left at zero "
              f"(fly a few full circles to fit it)")
        problem.use_wind = False

    results = {}
    variants = [("nowind", False)] + ([("wind", True)] if problem.use_wind else [])
    for model in ("BASIC", "ADVANCED"):
        for tag, wind in variants:
            problem.use_wind = wind
            r = problem.solve(model)
            results[f"{model}/{tag}"] = r
            print(f"{model:8s} {'with wind   ' if wind else 'without wind'}: rms {r['rms']:.2f} m/s"
                  + (f", wind {wind_text(r['wind'])}" if wind else "") + f"  ({r['seconds']:.0f} s)")
    best = "wind" if "BASIC/wind" in results else "nowind"
    if log["fw_speed"] is not None and np.any(np.isfinite(log["fw_speed"])):
        problem.use_wind = best == "wind"
        fw = log["fw_speed"][rows][problem.pos]
        target = problem.target(results[f"BASIC/{best}"]["wind"])
        ok = np.isfinite(fw)
        if ok.any():
            print(f"firmware's own estimate in this log (debug[4]): rms {math.sqrt(np.mean((fw[ok] - target[ok]) ** 2)):.2f} m/s")

    text = cli_text(results[f"BASIC/{best}"], results[f"ADVANCED/{best}"], args.mass, args.kv)
    print(("\nSettings fitted " + ("with wind compensation:" if best == "wind" else "without wind:")))
    print(text)
    print(f"(ADVANCED assumes mass {args.mass} kg, motor_kv {args.kv:.0f}, max voltage {max_voltage:.1f} V; "
          f"pass --mass/--kv/--cells for this plane)")

    os.makedirs(out_dir, exist_ok=True)
    png = os.path.join(out_dir, f"{name}_wind1d.png")
    problem.use_wind = best == "wind"
    plot(log, rows, problem, results, png, args.show)
    with open(os.path.join(out_dir, f"{name}_wind1d.json"), "w") as f:
        json.dump(dict(log=log["path"], sectors=sectors, results=results, cli=text), f, indent=1)
    with open(os.path.join(out_dir, f"{name}_wind1d_cli.txt"), "w") as f:
        f.write(text + "\n")
    print(f"plot: {png}")


if __name__ == "__main__":
    main()
