"""1D wing speed estimation (BASIC and ADVANCED, as in main_from_bbx.py) with wind compensation.

The 1D models estimate AIRSPEED, but GPS measures GROUND speed. With wind, the plane's ground speed
swings up and down each circle while its airspeed does not, and a fit to the raw GPS speed is pulled off.
Here a constant wind (north, east) is fitted together with the model: for every candidate set of model
parameters the best wind is solved directly, and the error is taken against |GPS velocity - wind|.

Usage:
    python wind1d.py LOG [--flight N] [--start S] [--stop S] [--no-wind] [--show]
                         [--mass KG] [--kv KV] [--cells N] [--decoder PATH] [--out DIR]

LOG is a .bbl/.bfl (decoded with blackbox_decode, see --decoder) or a .csv (from blackbox_decode or from
Blackbox Explorer's CSV export). Needs debug_mode = TPA on the board: debug[1] roll, debug[2] pitch,
debug[3] wing throttle (battery-compensated by the firmware), debug[4] the firmware's own estimate.

The speed scored is the GPS 3D speed (GPS_velned, minus the wind) when the log has it, whatever
gps_use_3d_speed is set to. Older logs without GPS_velned fall back to GPS_speed and GPS_ground_course;
GPS_speed is then 3D speed only if the board had gps_use_3d_speed = ON, and 2D ground speed otherwise.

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
import shlex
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
MIN_ROWS = 100              # a decoded flight with fewer rows is skipped (an arming blip)
MIN_GPS_SATS = 6
MIN_FIT_SPEED = 3.0         # m/s, GPS samples slower than this (on the ground, hand launch) are not scored
MIN_HEADING_SECTORS = 6     # of 8 sectors of 45 degrees, flown at speed, needed to fit the wind
WIND_PRIOR = 1.0            # keeps the wind solve well-posed; negligible against a flight's samples
WIND_ITERATIONS = 20        # Gauss-Newton steps of the wind solve
MAX_WIND = 15.0             # m/s, the wind speed is clipped to this

RANGE_PITCH_OFFSET = (-30.0, 30.0)  # degrees (main_from_bbx.py uses settings.py's narrower range)
RANGE_DELAY = (0.1, 10.0)           # s
RANGE_GRAVITY = (0.1, 10.0)         # percent / 100
RANGE_THRUST = (0.5, 10.0)          # kg
RANGE_PROP_PITCH = (1.1, 7.0)       # inch
RANGE_DRAG_K = (0.0001, 0.05)

PARAM_NAMES = {"BASIC": ["pitch offset", "gravity", "delay"],
               "ADVANCED": ["pitch offset", "thrust", "prop pitch", "drag_k"]}

DEFAULT_DECODER = "~/blackbox-tools/obj/blackbox_decode"

SPEED_UNITS = {"m/s": 1.0, "mps": 1.0, "cm/s": 0.01, "kph": 1 / 3.6, "km/h": 1 / 3.6, "mph": 0.44704, "": 0.01}
TIME_UNITS = {"us": 1e-6, "": 1e-6, "ms": 1e-3, "s": 1.0}


# ----------------------------------------------------------------------------------------------- input

def to_wsl_path(path):
    path = os.path.abspath(path)
    drive, rest = os.path.splitdrive(path)
    if len(drive) != 2 or drive[1] != ":":
        sys.exit(f"{path}: WSL can only reach files on a drive letter, not {drive}")
    return f"/mnt/{drive[0].lower()}{rest.replace(os.sep, '/')}"


def flight_csvs(stem):
    """The decoder's per-flight CSVs for stem, as {flight number: path}."""
    found = {}
    for p in glob.glob(glob.escape(stem) + ".[0-9][0-9].csv"):
        found[int(p[-6:-4])] = p
    return dict(sorted(found.items()))


def decode_log(path, out_dir, decoder):
    """Decodes a .bbl/.bfl into out_dir with --merge-gps; returns {flight number: CSV path}."""
    work = os.path.join(out_dir, "decoded")   # never next to the user's own files
    os.makedirs(work, exist_ok=True)
    base = os.path.join(work, os.path.basename(path))
    stale = (not os.path.exists(base) or os.path.getsize(base) != os.path.getsize(path)
             or os.path.getmtime(base) < os.path.getmtime(path))
    stem = os.path.splitext(base)[0]
    if stale:
        shutil.copyfile(path, base)
        for old in flight_csvs(stem).values():
            os.remove(old)
    csvs = flight_csvs(stem)
    if not csvs:
        expanded = os.path.expanduser(decoder)
        native = (shutil.which(expanded) or (os.path.isfile(expanded) and expanded)
                  or (decoder == DEFAULT_DECODER and shutil.which("blackbox_decode")))
        if native:
            cmd = [native, "--merge-gps", base]
        elif os.name == "nt":   # a Linux build of blackbox-tools inside WSL
            cmd = ["wsl.exe", "bash", "-lc", f"{decoder} --merge-gps {shlex.quote(to_wsl_path(base))}"]
        else:
            sys.exit(f"blackbox_decode not found at {decoder} (pass --decoder)")
        try:
            run = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        except FileNotFoundError:
            sys.exit(f"blackbox_decode not found at {decoder} and no WSL to run it in (pass --decoder)")
        csvs = flight_csvs(stem)
        if run.returncode != 0 or not csvs:
            for partial in csvs.values():   # a crash can leave a cut-off CSV: don't cache it
                os.remove(partial)
            sys.exit(f"blackbox_decode failed (exit {run.returncode}):\n{run.stdout}\n{run.stderr}")
    return csvs


def read_header(path, flight=1):
    """Settings from a log's header: the 'H name:value' lines of flight N in a .bbl/.bfl, or the
    '"name",value' lines at the top of an Explorer CSV. A blackbox_decode CSV has none: {}."""
    header = {}
    with open(path, "rb") as f:
        data = f.read()
    marker = b"H Product:Blackbox flight data recorder"
    if marker in data:
        chunks = data.split(marker)[1:]   # one per flight, as blackbox_decode numbers them
        if flight > len(chunks):
            return header
        data = marker + chunks[flight - 1][:200_000]
    else:
        data = data[:200_000]
    for line in data.decode("latin-1").splitlines():
        m = re.match(r'^H ([^:]+):(.*)$', line) or re.match(r'^"([^"]+)",(.*)$', line)
        if m:
            header.setdefault(m.group(1).strip(), m.group(2).strip().strip('"'))
        elif "loopIteration" in line[:40]:
            break
    return header


def _name_and_unit(header):
    header = header.strip().strip('"').strip("'").strip()
    m = re.match(r"^(.*?)\s*\(([^)]*)\)$", header)
    return (m.group(1).strip(), m.group(2).strip()) if m else (header, "")


def read_log(path):
    """Columns needed, in SI units, or None for a flight too short to use.
    Works for blackbox_decode CSVs (units in the header) and Explorer CSVs (raw units)."""
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    head = next((i for i, line in enumerate(lines) if "loopIteration" in line[:40]), None)
    if head is None:
        sys.exit(f"{path}: no 'loopIteration' header row: not a blackbox CSV")
    if len(lines) - head - 1 < MIN_ROWS:
        return None
    names = [_name_and_unit(h) for h in next(csv.reader([lines[head]]))]
    index = {n: i for i, (n, _) in enumerate(names)}
    unit = {n: u for n, u in names}
    wanted = ["time", "debug[1]", "debug[2]", "debug[3]", "debug[4]", "GPS_numSat", "GPS_speed",
              "GPS_ground_course", "GPS_velned[0]", "GPS_velned[1]", "GPS_velned[2]", "GPS_coord[0]", "GPS_coord[1]"]
    have = [w for w in wanted if w in index]
    for need in ("time", "debug[1]", "debug[2]", "debug[3]", "GPS_speed"):
        if need not in index:
            sys.exit(f"{path}: no column {need} (is debug_mode = TPA and GPS logged?)")
    for name in ("GPS_speed", "GPS_velned[0]"):
        if name in unit and unit[name] not in SPEED_UNITS:
            sys.exit(f"{path}: unknown speed unit '{unit[name]}' in {name}")
    if unit["time"] not in TIME_UNITS:
        sys.exit(f"{path}: unknown time unit '{unit['time']}'")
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
    data = data[np.isfinite(data[:, have.index("time")])]
    if len(data) < MIN_ROWS:
        return None
    col = {w: data[:, i] for i, w in enumerate(have)}

    log = {"path": path}
    t = col["time"]
    log["t"] = (t - t[0]) * TIME_UNITS[unit["time"]]
    log["roll"] = np.radians(col["debug[1]"] / 10)
    log["pitch"] = np.radians(col["debug[2]"] / 10)
    log["throttle"] = col["debug[3]"] / 1000
    log["fw_speed"] = col["debug[4]"] / 10 if "debug[4]" in col else None
    log["gps_speed"] = col["GPS_speed"] * SPEED_UNITS[unit["GPS_speed"]]
    course = col.get("GPS_ground_course")
    # blackbox_decode writes degrees, Explorer's CSV tenths of a degree: tell them apart by the values
    if course is not None:
        course = course / 10 if np.nanmax(np.abs(course), initial=0) > 360.5 else course
    log["gps_course"] = course
    log["velocity_3d"] = "GPS_velned[0]" in col
    if log["velocity_3d"]:
        vel = np.column_stack([col[f"GPS_velned[{k}]"] for k in range(3)]) * SPEED_UNITS[unit["GPS_velned[0]"]]
        if unit["GPS_velned[0]"] == "":
            # raw: cm/s in current firmware; check against GPS_speed in case a build logs m/s
            ok = np.all(np.isfinite(vel), axis=1) & np.isfinite(log["gps_speed"]) & (log["gps_speed"] > 1)
            if ok.any():
                ratio = np.median(np.linalg.norm(vel[ok, :2], axis=1) / log["gps_speed"][ok])
                vel = vel * 100 if ratio < 0.1 else vel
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
    step = max(1, int(round(DT_TARGET / max(np.nanmedian(np.diff(t)), 1e-6))))
    rows = np.arange(0, len(t), step)
    rows = rows[(t[rows] >= start) & (t[rows] <= stop)]
    ok = np.isfinite(log["roll"][rows]) & np.isfinite(log["pitch"][rows]) & np.isfinite(log["throttle"][rows])
    rows = rows[ok]
    if not len(rows):
        sys.exit(f"no usable rows between --start {start} and --stop {stop} (the flight is {t[-1]:.0f} s)")
    dt = np.diff(t[rows], prepend=t[rows[0]])
    dt[(dt > MAX_DT) | (dt < 0)] = 0.0
    return rows, dt


def scoring_samples(log, rows):
    """Fresh GPS samples inside the simulated rows: (position in rows, ground velocity n e d, gps speed,
    time of each sample)."""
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


def clip_wind(w):
    speed = math.hypot(w[0], w[1])
    return w * (MAX_WIND / speed) if speed > MAX_WIND else w


def fit_wind(v_model, vel):
    """Constant horizontal wind making |vel - wind| closest to the model airspeed (Gauss-Newton from zero,
    so the result depends only on v_model)."""
    w = np.zeros(2)
    for _ in range(WIND_ITERATIONS):
        air = vel - np.array([w[0], w[1], 0.0])
        norm = np.maximum(np.linalg.norm(air, axis=1), 0.1)
        r = norm - v_model
        jac = -air[:, :2] / norm[:, None]
        jtj = jac.T @ jac + WIND_PRIOR ** 2 * np.eye(2)
        step = np.linalg.solve(jtj, -(jac.T @ r + WIND_PRIOR ** 2 * w))
        new = clip_wind(w + step)
        moved = math.hypot(*(new - w))
        w = new
        if moved < 1e-4:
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

    def simulate(self, model, p):
        if model == "BASIC":
            return run_basic(self.roll, self.pitch, self.thr, self.dt, *p)
        return run_advanced(self.roll, self.pitch, self.thr, self.dt, *p, self.mass, self.kv, self.max_voltage)

    def target(self, wind):
        """The speed the model is scored against: GPS speed, minus the wind when it is fitted."""
        if self.vel is None:
            return self.gps_speed
        w = wind if self.use_wind else (0.0, 0.0)
        return np.linalg.norm(self.vel - np.array([w[0], w[1], 0.0]), axis=1)

    def fit(self, p, model):
        """(mean squared error, wind) for parameters p."""
        v = self.simulate(model, p)[self.pos]
        wind = fit_wind(v, self.vel) if self.use_wind else np.zeros(2)
        return float(np.mean((v - self.target(wind)) ** 2)), wind

    def error(self, p, model):
        return self.fit(p, model)[0]

    def solve(self, model):
        bounds = ([RANGE_PITCH_OFFSET, RANGE_GRAVITY, RANGE_DELAY] if model == "BASIC" else
                  [RANGE_PITCH_OFFSET, RANGE_THRUST, RANGE_PROP_PITCH, RANGE_DRAG_K])
        t0 = time.time()
        res = differential_evolution(self.error, bounds, args=(model,), seed=1, tol=1e-7, polish=True)
        err, wind = self.fit(res.x, model)
        names = PARAM_NAMES[model]
        at_limit = [names[i] for i, ((lo, hi), x) in enumerate(zip(bounds, res.x))
                    if min(x - lo, hi - x) < 0.005 * (hi - lo)]
        return dict(params=res.x.tolist(), rms=math.sqrt(err), wind=wind.tolist(), at_limit=at_limit,
                    seconds=time.time() - t0)


# ----------------------------------------------------------------------------------------------- output

def wind_text(w):
    """Wind w is where the air moves (north, east); reported the usual way, as where it blows from."""
    speed = math.hypot(*w)
    blowing_from = math.degrees(math.atan2(-w[1], -w[0])) % 360
    return f"{speed:.1f} m/s ({speed * 3.6:.0f} km/h) from {blowing_from:.0f} deg"


def cli_text(basic, adv, mass, kv, max_voltage):
    po_b, grav, delay = basic["params"]
    po_a, thrust, prop_pitch, drag_k = adv["params"]
    return "\n".join([
        "# paste ONE of the two blocks into the CLI (the second would replace the first), then save",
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
        f"set tpa_speed_max_voltage = {round(max_voltage * 100)}",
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
    ground = np.linalg.norm(problem.vel, axis=1) if problem.vel is not None else problem.gps_speed
    ax.plot(problem.gps_t, ground, color="r", lw=0.8, alpha=0.6, label="GPS speed")
    colors = {"BASIC": "g", "ADVANCED": "b"}
    for key, r in results.items():
        model, wind = key.split("/")
        if key == "BASIC/wind":
            ax.plot(problem.gps_t, problem.target(r["wind"]), color="k", lw=1.0,
                    label=f"GPS minus BASIC's wind ({wind_text(r['wind'])})")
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

def plane_values(args, header, settings):
    """mass (kg), motor kv and max voltage for ADVANCED: the command line, else the log's header,
    else settings.py; with where each came from."""
    def from_header(name, scale):
        try:
            return float(header[name]) * scale
        except (KeyError, ValueError):
            return None

    hdr_mass = from_header("tpa_speed_adv_mass", 0.001)
    hdr_kv = from_header("motor_kv", 1.0)
    hdr_volt = from_header("tpa_speed_max_voltage", 0.01)
    def pick(cli, hdr, default):
        if cli is not None:
            return cli, "command line"
        return (hdr, "log") if hdr else (default, "settings.py")

    mass = pick(args.mass, hdr_mass, settings.mass)
    kv = pick(args.kv, hdr_kv, settings.motor_kv)
    volt = pick(args.cells * 4.2 if args.cells is not None else None, hdr_volt, settings.max_voltage)
    if hdr_volt == 0 and args.cells is None:
        print(f"warning: the log has tpa_speed_max_voltage = 0 (no battery compensation of debug[3]); the "
              f"model uses {volt[0]:.1f} V from settings.py, and the printed max voltage line should not be pasted")
    if args.cells and hdr_volt and abs(volt[0] - hdr_volt) > 0.05:
        print(f"warning: --cells {args.cells} gives {volt[0]:.1f} V, but the log was recorded with "
              f"tpa_speed_max_voltage {hdr_volt:.2f} V, which already scaled debug[3]. The fit will be off "
              f"unless the board is set to {volt[0]:.1f} V too.")
    return mass, kv, volt


def main():
    import settings
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--flight", type=int, help="flight number in a .bbl/.bfl (default: the longest)")
    ap.add_argument("--start", type=float, default=0.0, help="seconds from the flight's start")
    ap.add_argument("--stop", type=float, default=1e9)
    ap.add_argument("--no-wind", action="store_true", help="fit only without wind")
    ap.add_argument("--mass", type=float, help="kg, for ADVANCED (default: the log's tpa_speed_adv_mass)")
    ap.add_argument("--kv", type=float, help="for ADVANCED (default: the log's motor_kv)")
    ap.add_argument("--cells", type=int, help="battery cells, max voltage 4.2 V each, for ADVANCED "
                                              "(default: the log's tpa_speed_max_voltage)")
    ap.add_argument("--decoder", default=DEFAULT_DECODER,
                    help="blackbox_decode; on Windows, if it isn't found it is run inside WSL")
    ap.add_argument("--out", default="out")
    ap.add_argument("--show", action="store_true", help="open the plot window too")
    args = ap.parse_args()
    for name in ("mass", "kv", "cells"):
        if getattr(args, name) is not None and getattr(args, name) <= 0:
            ap.error(f"--{name} must be above zero")
    if args.flight is not None and args.flight < 1:
        ap.error("--flight starts at 1")

    name = os.path.splitext(os.path.basename(args.log))[0]
    out_dir = os.path.join(args.out, name)
    if args.log.lower().endswith(".csv"):
        if args.flight is not None:
            sys.exit("--flight is for a .bbl/.bfl; a CSV holds one flight")
        csvs = {1: args.log}
    else:
        csvs = decode_log(args.log, out_dir, args.decoder)
    if args.flight is not None:
        if args.flight not in csvs:
            sys.exit(f"no flight {args.flight}; the log has flight(s) {', '.join(map(str, csvs))}")
        log = read_log(csvs[args.flight])
        if log is None:
            sys.exit(f"flight {args.flight} is too short to use")
        logs = {args.flight: log}
    else:
        logs = {n: lg for n, lg in ((n, read_log(p)) for n, p in csvs.items()) if lg is not None}
        if not logs:
            sys.exit("no flight in the log is long enough to use")
    flight = args.flight if args.flight is not None else max(logs, key=lambda n: logs[n]["t"][-1])
    log = logs[flight]
    print(f"{log['path']}: flight {flight}, {log['t'][-1]:.0f} s; {len(csvs)} flight(s) in the file")

    header = read_header(args.log, flight)
    if not header:
        print("no settings header (a blackbox_decode CSV has none): pass the .bbl/.bfl to use the board's values")
    if header.get("debug_mode_name", "TPA") != "TPA":
        sys.exit(f"the log was recorded with debug_mode = {header['debug_mode_name']}; it needs debug_mode = TPA")
    if not np.any(np.nan_to_num(log["throttle"])):
        sys.exit("debug[3] (wing throttle) is all zero: needs debug_mode = TPA and tpa_speed_type BASIC or ADVANCED")
    (mass, mass_src), (kv, kv_src), (max_voltage, volt_src) = plane_values(args, header, settings)

    rows, dt = thin(log, args.start, args.stop)
    problem = Problem(log, rows, dt, not args.no_wind, mass, kv, max_voltage)
    print(f"{len(rows)} simulated rows, {len(problem.pos)} GPS samples scored")
    if len(problem.pos) < 50:
        sys.exit("too few GPS samples at speed to fit (need GPS in the log and some flying)")
    if problem.vel is not None and not log["velocity_3d"]:
        if header.get("gps_use_3d_speed") == "1":
            print("no GPS_velned in the log: scoring GPS_speed, which is 3D speed here (gps_use_3d_speed = ON); "
                  "the wind is taken out along the GPS course")
        elif header.get("gps_use_3d_speed") == "0":
            print("no GPS_velned in the log: scoring 2D ground speed from GPS_speed (gps_use_3d_speed = OFF), "
                  "so climbs and dives are scored a little low")
        else:
            print("no GPS_velned in the log: scoring GPS_speed, 2D ground speed unless the board had "
                  "gps_use_3d_speed = ON (not in this log's header)")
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
            if r["at_limit"]:
                print(f"  warning: {', '.join(r['at_limit'])} at the edge of the search range: the log may not "
                      f"suit this model (cut crashes and launches with --start/--stop)")
            if wind and math.hypot(*r["wind"]) > MAX_WIND - 0.01:
                print(f"  warning: the wind hit the {MAX_WIND:.0f} m/s limit: this fit is not trustworthy")
    best = "wind" if "BASIC/wind" in results else "nowind"
    problem.use_wind = best == "wind"
    if log["fw_speed"] is not None and np.any(np.isfinite(log["fw_speed"])):
        fw = log["fw_speed"][rows][problem.pos]
        target = problem.target(results[f"BASIC/{best}"]["wind"])
        ok = np.isfinite(fw)
        if ok.any():
            print(f"firmware's own estimate in this log (debug[4]): rms {math.sqrt(np.mean((fw[ok] - target[ok]) ** 2)):.2f} m/s")

    text = cli_text(results[f"BASIC/{best}"], results[f"ADVANCED/{best}"], mass, kv, max_voltage)
    print("\nSettings fitted " + ("with wind compensation:" if best == "wind" else "without wind:"))
    print(text)
    print(f"(ADVANCED assumes mass {mass:g} kg from {mass_src}, motor_kv {kv:.0f} from {kv_src}, "
          f"max voltage {max_voltage:.2f} V from {volt_src}; pass --mass/--kv/--cells to change them)")

    os.makedirs(out_dir, exist_ok=True)
    png = os.path.join(out_dir, f"{name}_wind1d.png")
    plot(log, rows, problem, results, png, args.show)
    with open(os.path.join(out_dir, f"{name}_wind1d.json"), "w") as f:
        json.dump(dict(log=log["path"], flight=flight, start=args.start, stop=args.stop, sectors=sectors,
                       mass=mass, motor_kv=kv, max_voltage=max_voltage, results=results, cli=text), f, indent=1)
    with open(os.path.join(out_dir, f"{name}_wind1d_cli.txt"), "w") as f:
        f.write(text + "\n")
    print(f"plot: {png}")


if __name__ == "__main__":
    main()
