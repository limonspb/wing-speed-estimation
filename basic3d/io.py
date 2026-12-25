"""Blackbox CSV input: fast loading, unit conversion, axis mapping, GPS update detection.

Nothing in here is used by the online update. GPS columns end up in `Gps`, separate from `Imu`,
so the estimator cannot see them.
"""
import hashlib
import json
import os
import re
from dataclasses import dataclass, field

import numpy as np

G = 9.80665
MAX_DT = 0.1            # s, a longer sample interval is a gap: state is held, not integrated
IMU_COLUMNS = ["time", "gyroADC[0]", "gyroADC[1]", "gyroADC[2]",
               "accSmooth[0]", "accSmooth[1]", "accSmooth[2]", "debug[1]", "debug[2]", "debug[3]"]
OPTIONAL_COLUMNS = ["loopIteration", "debug[4]", "vbatLatest", "imuQuaternion[0]", "imuQuaternion[1]",
                    "imuQuaternion[2]", "GPS_numSat", "GPS_coord[0]", "GPS_coord[1]", "GPS_altitude",
                    "GPS_speed", "GPS_ground_course", "GPS_velned[0]", "GPS_velned[1]", "GPS_velned[2]"]


@dataclass(frozen=True)
class AxisMap:
    """Signs taking Betaflight log axes (X forward, Y left, Z up) to body FRD (forward, right, down).

    Betaflight logs roll > 0 = right wing down and pitch > 0 = nose DOWN.
    """
    acc: tuple = (1.0, -1.0, -1.0)
    gyro: tuple = (1.0, -1.0, -1.0)
    roll: float = 1.0       # aerospace phi = roll * log roll
    pitch: float = -1.0     # aerospace theta = pitch * log pitch


@dataclass
class Imu:
    """Everything the online estimator may use. SI units, body FRD."""
    t: np.ndarray           # s, from the first sample of the file
    dt: np.ndarray          # s, 0 where the sample must not be integrated (first sample, gap, reset)
    reset: np.ndarray       # bool, estimator state is zeroed before this sample (new flight)
    f: np.ndarray           # (n, 3) specific force, m/s^2
    omega: np.ndarray       # (n, 3) body rate, rad/s
    g_b: np.ndarray         # (n, 3) gravity in body axes, m/s^2
    roll: np.ndarray        # rad, Betaflight sign
    pitch: np.ndarray       # rad, Betaflight sign (nose down positive), as BASIC uses it
    throttle: np.ndarray    # effective wing throttle 0..1, battery compensated by the firmware

    def __len__(self):
        return len(self.t)


@dataclass
class Gps:
    """Fresh GPS samples only. Offline calibration target, never an estimator input."""
    index: np.ndarray       # row of the Imu arrays where the update first appears
    t: np.ndarray
    speed: np.ndarray       # m/s
    num_sat: np.ndarray
    altitude: np.ndarray
    velned: np.ndarray      # (n, 3) m/s north east down, NaN when the firmware did not log it


@dataclass
class Log:
    path: str
    headers: dict
    imu: Imu
    gps: Gps
    raw: dict = field(repr=False)
    gaps: list = field(default_factory=list)
    t0_us: float = 0.0      # blackbox time of Imu.t == 0


def _parse(path, wanted):
    """Return (headers, {column: values}, start row of each concatenated flight)."""
    headers, chunks, starts, total = {}, [], [], 0
    names = usecols = None
    with open(path, "rb") as f:
        blob = f.read()
    marks = [(m.start(), blob.find(b"\n", m.end()) + 1) for m in re.finditer(rb'^"?loopIteration', blob, re.M)]
    if not marks:
        raise ValueError(f"{path}: no 'loopIteration' column row, not a decoded blackbox CSV")
    for line in blob[:marks[0][0]].decode("utf-8", "replace").splitlines():
        key, sep, value = line.partition(",")
        if sep:
            headers[key.strip().strip('"')] = value.strip().strip('"')
    for k, (row, body) in enumerate(marks):
        columns = [c.strip().strip('"') for c in blob[row:body].decode().strip().split(",")]
        if names is None:
            names = [c for c in wanted if c in columns]
        usecols = [columns.index(c) for c in names]
        end = marks[k + 1][0] if k + 1 < len(marks) else len(blob)
        lines = blob[body:end].decode().split("\n")
        n_commas = len(columns) - 1
        # drops truncated rows and any header block of a following concatenated flight
        lines = [x for x in lines if x.count(",") == n_commas and x[:1] != '"']
        if not lines:
            continue
        chunks.append(np.loadtxt(lines, delimiter=",", usecols=usecols, ndmin=2))
        starts.append(total)
        total += len(chunks[-1])
    if not chunks:
        raise ValueError(f"{path}: no data rows")
    data = np.vstack(chunks)
    return headers, {c: data[:, i] for i, c in enumerate(names)}, starts


def _load_columns(path, cache_dir):
    wanted = IMU_COLUMNS + OPTIONAL_COLUMNS
    cache = None
    if cache_dir:
        st = os.stat(path)
        key = f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}|{wanted}|2"
        cache = os.path.join(cache_dir, hashlib.sha1(key.encode()).hexdigest()[:16] + ".npz")
        if os.path.exists(cache):
            z = np.load(cache)
            meta = json.loads(str(z["_meta"]))
            return meta["headers"], {c: z[c] for c in meta["columns"]}, meta["starts"]
    headers, cols, starts = _parse(path, wanted)
    if cache:
        os.makedirs(cache_dir, exist_ok=True)
        meta = json.dumps({"headers": headers, "columns": list(cols), "starts": starts})
        np.savez(cache, _meta=np.array(meta), **cols)
    return headers, cols, starts


def gravity_body(roll, pitch, axes=AxisMap()):
    """Gravity vector in body FRD from Betaflight roll/pitch in rad."""
    phi, theta = axes.roll * roll, axes.pitch * pitch
    return G * np.stack([-np.sin(theta), np.sin(phi) * np.cos(theta), np.cos(phi) * np.cos(theta)], axis=-1)


def make_imu(t, acc, gyro, roll, pitch, throttle, reset=None, axes=AxisMap(), max_dt=MAX_DT):
    """Build Imu from SI arrays in Betaflight log axes (acc m/s^2, gyro rad/s, angles rad)."""
    n = len(t)
    reset = np.zeros(n, bool) if reset is None else reset.copy()
    dt = np.diff(t, prepend=t[0])
    reset |= dt < 0                 # time going backwards is a new flight
    reset[0] = True
    dt = np.where(reset | (dt > max_dt), 0.0, dt)
    # an unusable sensor row holds the state instead of poisoning it
    ok = np.isfinite(acc).all(1) & np.isfinite(gyro).all(1) & np.isfinite(roll + pitch + throttle)
    dt = np.where(ok, dt, 0.0)
    c = lambda x: np.nan_to_num(np.asarray(x, float), nan=0.0, posinf=0.0, neginf=0.0)
    roll, pitch = c(roll), c(pitch)
    return Imu(t=np.asarray(t, float), dt=dt, reset=reset, f=c(acc) * axes.acc, omega=c(gyro) * axes.gyro,
               g_b=gravity_body(roll, pitch, axes), roll=roll, pitch=pitch, throttle=c(throttle))


def detect_gps_updates(cols):
    """Rows where a new GPS solution appears (any GPS field changed since the previous row)."""
    names = [c for c in OPTIONAL_COLUMNS if c.startswith("GPS_") and c != "GPS_numSat" and c in cols]
    if "GPS_speed" not in cols:
        return np.zeros(0, int)
    changed = np.zeros(len(cols["GPS_speed"]), bool)
    for c in names:
        x = np.nan_to_num(cols[c], nan=-1e9)
        changed[1:] |= x[1:] != x[:-1]
    return np.flatnonzero(changed & np.isfinite(cols["GPS_speed"]))


def load_log(path, axes=AxisMap(), cache_dir=None, max_dt=MAX_DT):
    headers, c, starts = _load_columns(path, cache_dir)
    missing = [k for k in IMU_COLUMNS if k not in c]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    if "acc_1G" not in headers:
        raise ValueError(f"{path}: no acc_1G header, the accelerometer scale is unknown")
    acc_1g = float(headers["acc_1G"])
    reset = np.zeros(len(c["time"]), bool)
    reset[starts] = True
    t = (c["time"] - c["time"][0]) * 1e-6
    imu = make_imu(t, np.stack([c[f"accSmooth[{i}]"] for i in range(3)], 1) * G / acc_1g,
                   np.deg2rad(np.stack([c[f"gyroADC[{i}]"] for i in range(3)], 1)),
                   np.deg2rad(c["debug[1]"] / 10), np.deg2rad(c["debug[2]"] / 10),
                   c["debug[3]"] / 1000, reset=reset, axes=axes, max_dt=max_dt)
    step = np.diff(t)
    gaps = [(float(t[i]), float(step[i])) for i in np.flatnonzero((step > max_dt) | (step < 0))]
    i = detect_gps_updates(c)
    nan = np.full(len(i), np.nan)
    gps = Gps(index=i, t=t[i], speed=c["GPS_speed"][i] / 100 if len(i) else nan,
              num_sat=c["GPS_numSat"][i] if "GPS_numSat" in c else nan,
              altitude=c["GPS_altitude"][i] if "GPS_altitude" in c else nan,
              velned=np.stack([c[f"GPS_velned[{k}]"][i] / 100 if "GPS_velned[0]" in c else nan for k in range(3)], 1))
    return Log(path=path, headers=headers, imu=imu, gps=gps, raw=c, gaps=gaps, t0_us=float(c["time"][0]))


@dataclass
class Labels:
    """Simulator truth on the log clock. uvw is signed air-relative velocity, body FRD, m/s."""
    t: np.ndarray
    uvw: np.ndarray

    def at(self, t):
        out = np.stack([np.interp(t, self.t, self.uvw[:, i], left=np.nan, right=np.nan) for i in range(3)], 1)
        return out


def load_labels(path, offset=None, manifest=None, t0_us=0.0):
    """(Labels, scoring window or None) with time as Imu.t of the log that starts at t0_us.

    labels.npz holds t [s, sim clock] and uvw [m/s, FRD]; sim time = blackbox time + offset. A manifest gives the
    offset (time_map.offset_s) and the airborne window.
    """
    window = None
    if manifest:
        with open(manifest) as f:
            m = json.load(f)
        offset = m["time_map"]["offset_s"] if offset is None else offset
        window = m["airborne_window"]["t_sim_start"], m["airborne_window"]["t_sim_end"]
    shift = float(offset or 0.0) + t0_us * 1e-6
    z = np.load(path)
    labels = Labels(t=np.asarray(z["t"], float) - shift, uvw=np.asarray(z["uvw"], float))
    return labels, None if window is None else (window[0] - shift, window[1] - shift)
