import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from basic3d import fit, io, score  # noqa: E402
from basic3d.__main__ import main  # noqa: E402
from basic3d.basic import replay_basic  # noqa: E402
from basic3d.estimator import Estimator, flow, replay  # noqa: E402
from basic3d.params import G, Params  # noqa: E402

DT = 0.002
INERTIAL = Params(variant="V1")


def imu(n, f, omega=(0, 0, 0), phi=0.0, theta=0.0, throttle=0.0, dt=DT):
    """Synthetic record from FRD specific force/rates and aerospace angles, through the log axes."""
    full = lambda x: np.broadcast_to(np.asarray(x, float), (n, 3)).copy()
    one = lambda x: np.broadcast_to(np.asarray(x, float), (n,)).copy()
    ax = io.AxisMap()
    return io.make_imu(np.arange(n) * dt, full(f) * ax.acc, full(omega) * ax.gyro, one(phi), -one(theta), one(throttle))


def basic_equilibrium(p, theta=0.0):
    return math.sqrt((math.sin(-theta) * G + p.twr * G) / p.drag_mass_ratio)


@pytest.mark.parametrize("variant", ["V0", "V1", "V2", "V3"])
def test_rest_stays_at_rest(variant):
    for phi, theta in ((0, 0), (0.2, 0.1)):
        g = io.gravity_body(np.float64(phi), np.float64(-theta))
        # nose up, so gravity does not start the BASIC scalar
        vel, basic = replay(imu(10000, -g, phi=phi, theta=theta), Params(variant=variant))
        assert np.abs(vel).max() < 1e-6 and basic.max() == 0


def test_axis_signs():
    # log axes: X forward, Y left, Z up, roll right positive, pitch nose down positive
    m = io.make_imu(np.arange(2) * DT, np.array([[1., 2., 3.]] * 2), np.array([[.1, .2, .3]] * 2),
                    np.full(2, 0.3), np.full(2, 0.2), np.zeros(2))
    assert np.allclose(m.f[0], [1, -2, -3]) and np.allclose(m.omega[0], [.1, -.2, -.3])
    assert m.g_b[0, 0] > 0      # nose down: gravity pulls forward
    assert m.g_b[0, 1] > 0      # right wing down: gravity pulls right
    assert m.g_b[0, 2] > 0
    for axis in range(3):
        f = -io.gravity_body(np.float64(0), np.float64(0))
        f[axis] += 2.0
        vel = replay(imu(501, f), INERTIAL)[0][-1]
        assert np.allclose(vel, 2.0 * np.eye(3)[axis], atol=1e-6)
    _, alpha, beta, _ = flow(np.array([10., 1., 2.]))
    assert alpha > 0 and beta > 0


def test_gravity_cancels_in_banked_turn():
    # coordinated level turn: 20 m/s, 45 deg bank to the right
    phi, speed = math.radians(45), 20.0
    turn = G * math.tan(phi) / speed
    omega = (0, turn * math.sin(phi), turn * math.cos(phi))
    m = imu(5000, (0, 0, -G / math.cos(phi)), omega, phi=phi)
    vel = replay(m, INERTIAL, vel0=(speed, 0, 0))[0]
    assert np.abs(vel - [speed, 0, 0]).max() < 1e-6


def rotation_90(axis, seconds=0.5):
    """Free fall free 90 deg rotation at constant world velocity: f + g = 0 throughout."""
    n = int(seconds / DT) + 1
    rate = math.pi / 2 / seconds
    a = np.arange(n) * DT * rate
    omega = np.zeros(3)
    omega[axis] = rate
    if axis == 1:           # pitch up about the right wing
        phi, theta = 0 * a, a
    else:                   # flat yaw
        phi, theta = 0 * a, 0 * a
    g = io.gravity_body(phi, -theta)
    return imu(n, -g, omega, phi=phi, theta=theta)


def test_momentum_is_kept_through_rotation():
    speed = 20.0
    # nose up 90 deg while still moving horizontally forward: the air now comes from below, w = +speed
    m = rotation_90(1)
    end = replay(m, INERTIAL, vel0=(speed, 0, 0))[0][-1]
    assert np.allclose(end, [0, 0, speed], atol=0.3)
    # nose right 90 deg: the motion is now towards the left wing
    m = rotation_90(2)
    end = replay(m, INERTIAL, vel0=(speed, 0, 0))[0][-1]
    assert np.allclose(end, [0, -speed, 0], atol=0.3)
    # the corrected filter keeps most of it, the scalar cannot have it at all
    v2 = replay(m, Params(variant="V2").with_tau(2.0), vel0=(speed, 0, 0))[0][-1]
    v0 = replay(m, Params(variant="V0"))[0][-1]
    assert v2[1] < -0.7 * speed and v0[1] == 0


def test_v3_finds_steady_angle_of_attack():
    p = Params(variant="V3", k_lift=0.3)
    speed = basic_equilibrium(p)
    m = imu(20000, (0, 0, -G), throttle=1.0)
    vel = replay(m, p, vel0=(speed, 0, 0))[0][-1]
    assert vel[2] == pytest.approx(G / (0.3 * np.linalg.norm(vel)), rel=0.02)


@pytest.mark.parametrize("variant", ["V2", "V3"])
def test_low_speed_and_reverse_flow_stay_bounded(variant):
    p = Params(variant=variant)
    rng = np.random.default_rng(0)
    m = imu(30000, -io.gravity_body(np.float64(0), np.float64(0)), theta=0.05)
    m.f += rng.normal(0, 5, m.f.shape)
    m.omega += rng.normal(0, 3, m.omega.shape)
    vel = replay(m, p, vel0=(-15, 3, -4))[0]
    assert np.isfinite(vel).all() and np.abs(vel).max() < 40 and np.linalg.norm(vel[-1]) < 8
    assert flow(np.zeros(3))[3] == False  # noqa: E712


def test_stream_equals_replay():
    m = imu(300, (1, 0.5, -G), (0.3, 0.2, 0.1), throttle=0.5)
    p = Params(variant="V3")
    e = Estimator(p)
    for i in range(300):
        e.update(m.f[i], m.omega[i], m.g_b[i], m.throttle[i], m.roll[i], m.pitch[i], m.dt[i])
    assert np.array_equal(e.vel, replay(m, p)[0][-1])


def test_basic_equals_legacy_model():
    from sim_basic import Sim_basic
    rng = np.random.default_rng(1)
    n = 2000
    m = imu(n, (0, 0, -G), phi=np.cumsum(rng.normal(0, .02, n)), theta=np.sin(np.arange(n) / 300),
            throttle=(np.arange(n) // 400 % 2) * 0.8, dt=0.01)
    legacy, v, want = Sim_basic(3.0, 0.6, 1.2), 0.0, []
    for i in range(n):
        v = max(v + legacy.get_acceleration(v, m.roll[i], m.pitch[i], m.throttle[i], 0) * m.dt[i], 0)
        want.append(v)
    got = replay_basic(m, Params(gravity=0.6, delay=1.2, pitch_offset=3.0), g=9.81)
    assert max(want) > 10 and np.allclose(got, want, atol=1e-9)


def test_parameter_round_trip():
    p = Params(gravity=0.673, delay=1.3894, pitch_offset=-6.24, k_lift=0.3127, k_side=0.0404, alpha0=-1.5,
               tau_x=1.0, tau_y=0.5, tau_z=2.0, variant="V3")
    r = p.rounded()
    assert r.rounded() == r and r.to_cli() == p.to_cli() and Params.from_json(r.to_json()) == r
    assert p.to_cli()["tpa_speed_basic_gravity"] == 67 and p.to_cli()["tpa_speed_pitch_offset"] == -62
    assert "# set tpa_speed_3d_lift = 313" in p.cli_text() and "\nset tpa_speed_basic_delay = 1389" in p.cli_text()


COLUMNS = (["loopIteration", "time"] + [f"gyroADC[{i}]" for i in range(3)] + [f"accSmooth[{i}]" for i in range(3)]
           + [f"debug[{i}]" for i in range(5)] + ["GPS_numSat", "GPS_speed"])


def write_csv(path, seconds=40, gps=True, gap=0.0, speed=None):
    """Level flight with throttle steps; GPS speed is BASIC with known settings."""
    n = int(seconds / 0.005)
    t = np.arange(n) * 0.005
    t[n // 2:] += gap
    throttle = np.where(t % 14 < 7, 0.8, 0.3)
    pitch = 80 * np.sin(t / 3)
    log = np.zeros((n, len(COLUMNS)))
    log[:, 0], log[:, 1] = np.arange(n), 5e6 + t * 1e6
    log[:, 5] = -2048 * np.sin(np.deg2rad(pitch / 10))
    log[:, 7] = 2048 * np.cos(np.deg2rad(pitch / 10))
    log[:, 10], log[:, 11] = np.rint(pitch), np.rint(throttle * 1000)
    m = io.make_imu(t, log[:, 5:8] * 0, log[:, 2:5] * 0, 0 * t, np.deg2rad(log[:, 10] / 10), log[:, 11] / 1000)
    truth = replay_basic(m, Params(gravity=0.7, delay=1.1, pitch_offset=4.0))
    log[:, 13], log[:, 14] = 15, np.rint(np.repeat(truth[::20], 20)[:n] * 100)
    keep = COLUMNS if gps else COLUMNS[:-2]
    with open(path, "w") as f:
        f.write('"acc_1G",2048\n"debug_mode",90\n' + ",".join(f'"{c}"' for c in keep) + "\n")
        np.savetxt(f, log[:, :len(keep)], fmt="%d", delimiter=",")
    return str(path)


def test_labels_cannot_reach_the_estimator(tmp_path):
    a = io.load_log(write_csv(tmp_path / "a.csv"))
    b = io.load_log(write_csv(tmp_path / "b.csv", gps=False))
    assert len(a.gps.t) > 300 and len(b.gps.t) == 0 and not score.gps_mask(b).any()
    for variant in ("V2", "V3"):
        assert np.array_equal(replay(a.imu, Params(variant=variant))[0], replay(b.imu, Params(variant=variant))[0])


def test_gap_and_second_flight(tmp_path):
    one = write_csv(tmp_path / "a.csv", seconds=10, gap=1.5)
    log = io.load_log(one, cache_dir=str(tmp_path / "cache"))
    assert len(log.gaps) == 1 and log.gaps[0][1] == pytest.approx(1.505, abs=1e-6)
    vel, basic = replay(log.imu, Params())
    i = len(basic) // 2
    assert log.imu.dt[i] == 0 and abs(basic[i] - basic[i - 1]) < 1e-9 and np.isfinite(vel).all()
    text = open(one).read()
    (tmp_path / "two.csv").write_text(text + text)
    two = io.load_log(str(tmp_path / "two.csv"))
    assert two.imu.reset.sum() == 2 and np.array_equal(replay(two.imu, Params())[0][len(basic):], vel)
    again = io.load_log(one, cache_dir=str(tmp_path / "cache"))
    assert np.array_equal(again.imu.f, log.imu.f)


def test_fit_recovers_basic_and_cli_runs(tmp_path):
    path = write_csv(tmp_path / "a.csv")
    log = io.load_log(path)
    runs = [fit.fit([log], Params(), fit.BASIC_FIELDS, scalar=True) for _ in range(2)]
    p = runs[0].params
    assert p == runs[1].params
    assert (p.gravity, p.delay) == pytest.approx((0.7, 1.1), rel=0.03) and p.pitch_offset == pytest.approx(4, abs=0.5)
    run = lambda *a: main(["--cache", str(tmp_path / "c"), *map(str, a)])
    run("inspect", path)
    run("fit", "--train", path, "--calm-day", "--out", tmp_path / "f", "--no-plot")
    t = np.arange(0, 40, 0.01)
    np.savez(tmp_path / "labels.npz", t=t + 100.0, uvw=np.column_stack([t * 0 + 20, t * 0, t * 0 + 1]))
    run("replay", "--params", tmp_path / "f/params.json", "--input", path, "--out", tmp_path / "r", "--labels",
        tmp_path / "labels.npz", "--label-offset", 95.0)
    run("score", "--prediction", tmp_path / "r/prediction.csv", "--labels", tmp_path / "labels.npz",
        "--label-offset", 95.0, "--input", path, "--out", tmp_path / "s")
    import json
    a, b = (json.load(open(tmp_path / d / "scores.json")) for d in "rs")
    assert a["V2 vector vs truth"]["n"] > 7000
    assert a["V2 vector vs truth"]["rmse"] == pytest.approx(b["vector vs truth"]["rmse"], abs=1e-3)


def test_vector_score_signs():
    t = np.arange(10.0)
    truth = io.Labels(t, np.tile([10.0, 0, 1.0], (10, 1)))
    s = score.score_vector(t, np.tile([11.0, -2.0, 1.0], (10, 1)), truth)
    assert s["u"]["bias"] == 1 and s["v"]["bias"] == -2 and s["w"]["rmse"] == 0
    assert s["vector"]["rmse"] == pytest.approx(math.sqrt(5)) and s["beta_deg"]["bias"] < 0
