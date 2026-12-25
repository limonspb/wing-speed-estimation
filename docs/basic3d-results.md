# 3D airspeed for Betaflight wings: results

## Scope
A small causal estimator of the velocity through the air in body axes (forward, side, vertical), next to the
existing 1D BASIC airspeed model. In flight it uses the accelerometer, the firmware's roll/pitch and the effective
throttle. No GPS, pitot, baro or compass in flight. GPS is used offline, to calibrate from a calm-day flight log.

## Recommendation: variant D1M1
- **Direction** comes from the accelerometer: the lift felt on Z gives the vertical crossflow, the side force on Y
  gives the sideways crossflow. No integration, so no drift.
- **Speed** is the BASIC model with one change: gravity acts along the estimated direction of motion, not along the
  nose plus a pitch offset.
- **Settings per aircraft: four values, one new firmware setting** (`tpa_speed_type = BASIC_3D`).
  `tpa_speed_basic_gravity` and `tpa_speed_basic_delay` (refitted), the new `tpa_speed_basic_lift` = k_lift x 1000
  [1/m], and `tpa_speed_pitch_offset`, reused as the zero-lift angle of attack = alpha0 x 10 [deg] (positive = air from
  below the nose). Its BASIC value is a different fit: do not carry it over.
- **Shared constants:** side ratio k_lift / k_side = 10, flow filter 0.1 s, V_MIN 5 m/s, crossflow limit 0.5 x speed.

Why this one:
- Smallest vector error on development flights, clean and degraded. On the TEST set it is best with degraded IMU
  (2.75 m/s) and 0.07 m/s behind D1M0 with clean IMU (2.63 against 2.56).
- Speed RMSE against real GPS is lower than BASIC on 4 of 5 real logs, including both held-out ones.
- Gyro propagation (D2) and inertial speed blending (M2) make the average worse, so neither is needed. D2 is
  clearly better only in the aerobatic flight.

## Equations, in order, per loop
Betaflight body axes: X forward, Y left, Z up. `acc` in g (level at rest 0, 0, +1), roll/pitch from decidegrees to rad
(pitch > 0 is nose down), `t` = `calcWingThrottle()`, `g` = 9.80665. State: `speed`, `velLeft`, `velUp` [m/s].

    twr = 1 / (gravity/100)^2 ;  drag = 1 / ((2/ln 3)^2 * twr * g * (delay/1000)^2)      (as BASIC today)
    velForward = sqrt(max(speed^2 - velLeft^2 - velUp^2, 0))
    gx = sin(pitch) ; gy = -sin(roll) cos(pitch) ; gz = -cos(roll) cos(pitch)
    gPath = (gx velForward + gy velLeft + gz velUp) / speed        (gx when speed = 0)
    speed = max(0, speed + (t^2 twr g + g gPath - drag speed^2) dt)
    k = g / (lift * max(speed, V_MIN)) ;  limit = 0.5 speed
    leftRef = clamp(-accY * k * 10,                       +-limit)
    upRef   = clamp(-accZ * k - zeroLiftAoa * velForward, +-limit)
    velLeft = clamp(velLeft + (1 - exp(-dt/0.1)) (leftRef - velLeft), +-limit)      (velUp the same)
    output: sqrt(max(speed^2 - velLeft^2 - velUp^2, 0)), velLeft, velUp

In FRD (forward, right, down): v = -velLeft, w = -velUp, f = g (accX, -accY, -accZ), so v = -f_y / (k_side V) and
w = alpha0 u - f_z / (k_lift V).

- **Speed magnitude** is exactly `speed`; it can replace the BASIC speed in the TPA code.
- **Low speed:** the references are divided by V_MIN and limited to half the speed, so the crossflow is 0 while the
  speed is 0.
- **On the ground:** the estimate does not stay at 0. The accelerometer's 1 g reads as lift, the model takes that for
  a glide and the speed settles near glide speed (11.6 m/s with this aircraft's settings, motor idling) until the
  arming or launch reset. BASIC does the same with a positive pitch offset.
  Treat flow angles as invalid below about 5-8 m/s.
- **Reset:** all three states to 0, where `pidResetTpaSpeed()` is called today.
- `basic3d/firmware_reference.py` is this in float32 and Betaflight units; a test holds it to the study code within
  0.002 m/s.

## Calibration
`python -m basic3d fit` needs `GPS_velned` in the log and refuses logs without it.

1. **Attitude and heading without a compass.** Over 10 s windows the gyro and accelerometer give a velocity curve known
   up to one rotation; GPS gives the same curve in north/east/down. The rotation that aligns them is the attitude,
   heading included, in closed form. GPS latency and constant sensor biases are fitted at the same time.
2. **Flow constants.** GPS velocity turned into body axes gives v and w; a linear fit against the accelerometer gives
   k_lift, alpha0 and k_side. A constant wind is fitted too when the flight covers different headings, and more than
   2 m/s gives a warning.
3. **Speed settings.** Gravity and delay are fitted to the GPS speed (minus that wind).

k_side is reported, but the firmware uses k_lift / 10.

Rejected: firmware pitch minus GPS path angle in steady flight gives nonsense (tables below), because the firmware's
pitch error is as large as the angle to be measured.

**What to fly:** calm day, about 2 minutes. Level legs at 3-4 throttle settings, turns both ways at several banks, a few
pull-ups or loops, a climb and a dive. Different headings matter: calibrating on knife_clean alone
(one heading) gave k_lift 0.20 instead of 0.35, on mix_clean alone 0.33 (separate `fit` runs, not part of the study).
`fit` now warns about such a flight: turns of less than 240 degrees to either side and no pull-ups to 2 g (or an
airspeed range under 10 m/s). This is a cautious proxy: levels_clean alone also triggers it, although its k_lift is good.

## Data and method
- **Simulator:** bfsim twin wing with Betaflight SITL, 1 kHz lockstep, no wind, 32 scored cases. `degraded` adds
  accelerometer bias (0.25, -0.20, 0.30 m/s2), gyro bias, +1 % scale and 1 deg misalignment in roll and pitch.
  `degraded2` uses other errors plus a sagging battery, scored with the `degraded` settings.
- **Fitted on** levels, turns, climbdive, knife; once clean, once degraded. Development flights were used to choose
  variant and shared constants. TEST flights were used for nothing.
- **Scored** in the airborne window, without the first 3 s after the throw. Flow angles only above 8 m/s.
- **Real logs:** five flights on Betaflight 4.6. They lack `GPS_velned`, so for this study only the velocity vector was
  rebuilt from logged GPS position and altitude.
- **Variants.** Direction: D0 none, D0C constant cruise angle, D1 accelerometer flow angles, D2 gyro/accelerometer
  propagation pulled to D1's angles in 1 s. Speed: M0 BASIC, M1 gravity along the path, M2 = M1 blended with integrated
  acceleration (1 s). `bound` = D1M1 with constants from the truth vectors; `true attitude` = D1M1 with perfect
  roll/pitch. `D0M0` is `[BASIC, 0, 0]`.

## What the numbers say
- **Against `[BASIC,0,0]`:** TEST vector RMSE falls from 6.70 to 2.63 m/s (clean) and from 6.58 to 2.75 (degraded).
- **Most of that is the wing's 7 deg mounting angle.** A constant angle (D0C) already gives 3.01 and 3.37. The rest is
  real flow sensing: v error 1.11 to 0.32 m/s and w error 1.12 to 0.63 m/s, clean.
- **Speed is not better than BASIC in the simulator TEST set on average:** 2.53 against 2.41 m/s clean, 2.51 against
  2.72 degraded. It is better in slow flight and stalls, worse in fast powered flight.
- **What limits it:** the speed model and the firmware's attitude error. Perfect attitude would give 2.01 m/s; perfect
  constants only 2.50.
- **Real logs prove the crossflow too.** On yak_normal the in-flight estimate follows the offline GPS reconstruction with
  correlation 0.88 (v) and 0.90 (w), error 0.72 and 0.41 m/s. The two share the accelerometer and this log was also the
  calibration flight, so it is a consistency check, not an independent truth.
- **GPS_speed in the old logs is 3D speed:** it matches the 3D track speed to 0.5-1.1 m/s, and the horizontal speed only
  to 2.8-5.8 m/s on the four logs with climbs.

## Tables
### Calibration, clean IMU
|  | k_lift 1/m | alpha0 deg | k_side 1/m | gravity | delay s |
|---|---|---|---|---|---|
| calibrated from the blackbox | 0.314 | -9.44 | 0.0334 (used: 0.0314) | 0.58 | 1.232 |
| regressed on truth | 0.345 | -9.50 | 0.0350 | 0.58 | 1.224 |
| steady pitch minus path angle (rejected) | -0.018 | 8.23 | - | - | - |

BASIC on the same flights: gravity 0.57, delay 1.125 s, pitch offset -2.3 deg. Winds found (truth 0): [[0.0, -0.0], [-0.07, 0.08], [-0.0, 0.0], [0.0, -0.0]] m/s. Biases found in the first flight: acc [0.0, 0.04, 0.02] m/s2, gyro [0.0, 0.0, -0.01] deg/s. Warnings: none

### Calibration, degraded IMU
|  | k_lift 1/m | alpha0 deg | k_side 1/m | gravity | delay s |
|---|---|---|---|---|---|
| calibrated from the blackbox | 0.318 | -8.37 | 0.0343 (used: 0.0318) | 0.58 | 1.225 |
| regressed on truth | 0.346 | -9.48 | 0.0370 | 0.58 | 1.220 |
| steady pitch minus path angle (rejected) | -0.015 | 12.50 | - | - | - |

BASIC on the same flights: gravity 0.56, delay 1.120 s, pitch offset -0.5 deg. Winds found (truth 0): [[-0.0, -0.0], [0.1, 0.02], [0.0, 0.0], [-0.0, -0.0]] m/s. Biases found in the first flight: acc [0.23, -0.14, 0.22] m/s2, gyro [0.14, -0.09, 0.06] deg/s. Warnings: none

### Vector RMSE m/s, calibration and development
| case | D0M0 | D0C | D1M0 | D1M1 | D1M2 | D2M0 | D2M1 |
|---|---|---|---|---|---|---|---|
| levels_clean | 6.32 | 1.64 | 1.46 | 1.55 | 1.81 | 1.84 | 1.81 |
| levels_degraded | 6.42 | 1.65 | 1.94 | 1.84 | 2.08 | 2.29 | 2.16 |
| turns_clean | 6.69 | 1.34 | 0.98 | 1.04 | 0.97 | 1.09 | 1.02 |
| turns_degraded | 6.71 | 0.85 | 1.36 | 1.57 | 1.57 | 1.65 | 1.70 |
| climbdive_clean | 6.50 | 2.41 | 2.31 | 2.42 | 2.91 | 2.62 | 2.66 |
| climbdive_degraded | 6.78 | 2.79 | 2.99 | 2.43 | 2.90 | 3.31 | 2.73 |
| knife_clean | 6.98 | 2.91 | 1.20 | 1.61 | 1.66 | 1.14 | 1.61 |
| knife_degraded | 7.08 | 2.95 | 1.82 | 1.76 | 1.82 | 1.88 | 1.88 |
| aero_clean | 6.60 | 3.65 | 3.01 | 3.38 | 3.66 | 2.56 | 2.74 |
| aero_degraded | 6.82 | 3.92 | 3.54 | 3.39 | 3.69 | 3.11 | 2.95 |
| stall_clean | 5.55 | 3.80 | 3.57 | 3.15 | 4.02 | 4.41 | 3.90 |
| stall_degraded | 5.54 | 3.72 | 3.63 | 3.45 | 4.33 | 4.50 | 4.23 |
| hang_clean | 5.18 | 2.45 | 2.31 | 2.68 | 2.66 | 2.32 | 3.07 |
| hang_degraded | 5.25 | 2.43 | 2.48 | 3.14 | 3.07 | 2.59 | 3.47 |
| slowflight_clean | 5.49 | 4.08 | 4.00 | 2.52 | 2.86 | 3.91 | 2.96 |
| slowflight_degraded | 5.52 | 4.05 | 4.01 | 2.76 | 3.04 | 3.99 | 3.24 |
| glide_clean | 4.61 | 1.72 | 1.57 | 1.26 | 1.77 | 2.16 | 1.65 |
| glide_degraded | 4.96 | 1.89 | 2.00 | 1.37 | 1.82 | 2.68 | 1.87 |
| acropull_clean | 6.43 | 4.64 | 4.26 | 3.49 | 4.69 | 4.56 | 3.92 |
| acropull_degraded | 6.10 | 4.00 | 3.71 | 3.42 | 4.43 | 4.20 | 3.91 |
| slow_clean | 4.98 | 4.79 | 4.45 | 3.23 | 3.54 | 4.77 | 3.59 |

Mean over the 11 clean cases, RMSE (m/s, deg):

| variant | vector | speed | u | v | w | alpha_deg | beta_deg |
|---|---|---|---|---|---|---|---|
| D0M0 | 5.94 | 2.66 | 2.50 | 0.55 | 5.09 | 8.31 | 1.21 |
| D0C | 3.04 | 2.66 | 2.57 | 0.55 | 1.21 | 3.61 | 1.21 |
| D1M0 | 2.65 | 2.52 | 2.50 | 0.22 | 0.74 | 3.06 | 0.75 |
| D1M1 | 2.39 | 2.30 | 2.28 | 0.19 | 0.64 | 1.87 | 0.46 |
| D1M2 | 2.78 | 2.67 | 2.66 | 0.18 | 0.69 | 2.19 | 0.45 |
| D2M0 | 2.85 | 2.67 | 2.65 | 0.20 | 0.98 | 3.83 | 0.73 |
| D2M1 | 2.63 | 2.46 | 2.45 | 0.19 | 0.88 | 2.28 | 0.45 |
| bound | 2.35 | 2.26 | 2.23 | 0.18 | 0.64 | 1.87 | 0.44 |
| true attitude | 1.97 | 1.87 | 1.85 | 0.20 | 0.60 | 1.64 | 0.41 |

Mean over the 10 degraded cases, RMSE (m/s, deg):

| variant | vector | speed | u | v | w | alpha_deg | beta_deg |
|---|---|---|---|---|---|---|---|
| D0M0 | 6.12 | 2.44 | 2.50 | 0.68 | 5.39 | 8.31 | 1.51 |
| D0C | 2.83 | 2.44 | 2.34 | 0.68 | 1.11 | 2.61 | 1.51 |
| D1M0 | 2.75 | 2.51 | 2.50 | 0.55 | 0.92 | 2.35 | 1.44 |
| D1M1 | 2.51 | 2.26 | 2.21 | 0.54 | 1.00 | 2.09 | 1.22 |
| D1M2 | 2.87 | 2.63 | 2.60 | 0.53 | 1.02 | 2.36 | 1.30 |
| D2M0 | 3.02 | 2.63 | 2.62 | 0.63 | 1.27 | 2.93 | 1.64 |
| D2M1 | 2.81 | 2.41 | 2.38 | 0.61 | 1.30 | 2.61 | 1.43 |
| bound | 2.36 | 2.25 | 2.21 | 0.49 | 0.61 | 1.50 | 1.12 |
| true attitude | 2.10 | 1.80 | 1.77 | 0.54 | 0.93 | 1.97 | 1.24 |

### D1M1 per case, calibration and development: bias / RMSE
| case | speed | u | v | w | alpha_deg | beta_deg | BASIC speed | 3D - BASIC speed |
|---|---|---|---|---|---|---|---|---|
| levels_clean | +0.18 / 1.54 | +0.20 / 1.51 | -0.00 / 0.01 | +0.09 / 0.36 | +0.15 / 0.34 | -0.00 / 0.02 | -0.41 / 1.56 | +0.59 / 1.00 |
| levels_degraded | -0.36 / 1.60 | -0.25 / 1.55 | +0.31 / 0.33 | +0.84 / 0.92 | +1.14 / 1.17 | +0.54 / 0.64 | +0.72 / 1.58 | -1.08 / 1.18 |
| turns_clean | -0.07 / 1.01 | -0.05 / 0.99 | -0.00 / 0.15 | +0.15 / 0.26 | +0.20 / 0.25 | -0.00 / 0.19 | -1.16 / 1.31 | +1.09 / 1.27 |
| turns_degraded | -0.53 / 1.24 | -0.41 / 1.19 | +0.28 / 0.32 | +0.96 / 0.97 | +1.17 / 1.18 | +0.38 / 0.42 | +0.16 / 0.80 | -0.69 / 0.85 |
| climbdive_clean | +0.80 / 2.33 | +0.81 / 2.31 | -0.00 / 0.02 | -0.01 / 0.70 | +0.10 / 0.93 | -0.00 / 0.02 | +0.15 / 2.12 | +0.66 / 0.85 |
| climbdive_degraded | +0.38 / 2.18 | +0.48 / 2.19 | +0.29 / 0.34 | +0.72 / 1.01 | +1.08 / 1.40 | +0.46 / 0.58 | +1.36 / 2.55 | -0.98 / 1.09 |
| knife_clean | +0.61 / 1.50 | +0.61 / 1.48 | +0.01 / 0.52 | +0.03 / 0.33 | +0.17 / 0.32 | +0.01 / 0.79 | -0.62 / 1.16 | +1.23 / 1.51 |
| knife_degraded | +0.04 / 1.39 | +0.14 / 1.39 | +0.28 / 0.61 | +0.83 / 0.88 | +1.14 / 1.18 | +0.38 / 0.94 | +0.57 / 1.18 | -0.53 / 1.02 |
| aero_clean | +1.12 / 3.33 | +1.13 / 3.31 | +0.02 / 0.23 | -0.06 / 0.65 | +0.05 / 0.71 | +0.03 / 0.34 | -0.19 / 3.04 | +1.31 / 1.67 |
| aero_degraded | +0.64 / 3.23 | +0.74 / 3.22 | +0.39 / 0.52 | +0.71 / 0.93 | +1.03 / 1.24 | +0.54 / 0.72 | +1.03 / 3.34 | -0.39 / 1.17 |
| stall_clean | -0.33 / 3.00 | -0.26 / 2.99 | -0.00 / 0.07 | +0.23 / 0.99 | -0.12 / 3.67 | -0.16 / 0.79 | -1.30 / 3.49 | +0.97 / 1.61 |
| stall_degraded | -0.69 / 3.18 | -0.59 / 3.14 | +0.52 / 0.62 | +0.73 / 1.27 | +0.77 / 4.00 | +1.15 / 2.06 | -0.50 / 3.36 | -0.19 / 1.67 |
| hang_clean | -1.07 / 2.59 | -0.70 / 2.43 | +0.22 / 0.67 | +0.55 / 0.91 | +0.80 / 1.80 | -0.19 / 0.93 | -1.30 / 2.30 | +0.23 / 0.77 |
| hang_degraded | -1.74 / 2.96 | -1.15 / 2.66 | +0.73 / 1.13 | +1.06 / 1.24 | +1.80 / 2.44 | +0.62 / 1.70 | -0.68 / 2.26 | -1.06 / 1.40 |
| slowflight_clean | +0.36 / 2.29 | +0.41 / 2.32 | -0.01 / 0.32 | +0.33 / 0.94 | +2.01 / 4.53 | +0.02 / 1.52 | -1.62 / 3.84 | +1.98 / 3.47 |
| slowflight_degraded | -0.20 / 2.34 | -0.12 / 2.38 | +0.58 / 0.75 | +0.81 / 1.19 | +3.03 / 5.51 | +2.06 / 3.33 | -0.96 / 3.75 | +0.76 / 3.14 |
| glide_clean | +0.65 / 1.24 | +0.65 / 1.21 | -0.00 / 0.01 | -0.09 / 0.34 | -0.15 / 0.47 | -0.00 / 0.02 | +0.54 / 1.54 | +0.11 / 0.47 |
| glide_degraded | +0.13 / 1.16 | +0.19 / 1.12 | +0.37 / 0.38 | +0.52 / 0.69 | +0.86 / 0.96 | +0.77 / 0.85 | +1.28 / 1.75 | -1.15 / 1.16 |
| acropull_clean | -1.44 / 3.41 | -1.44 / 3.44 | -0.00 / 0.02 | +0.27 / 0.57 | -0.20 / 1.84 | -0.00 / 0.05 | -2.17 / 4.51 | +0.73 / 1.26 |
| acropull_degraded | -1.73 / 3.30 | -1.66 / 3.28 | +0.28 / 0.39 | +0.78 / 0.90 | +0.77 / 1.84 | +0.55 / 0.97 | -1.10 / 3.84 | -0.63 / 1.22 |
| slow_clean | +1.88 / 3.04 | +2.10 / 3.07 | +0.01 / 0.09 | -0.34 / 0.98 | -4.00 / 5.69 | +0.02 / 0.34 | -1.75 / 4.36 | +3.63 / 5.16 |

### Vector RMSE m/s, TEST
| case | D0M0 | D0C | D1M0 | D1M1 | D1M2 | D2M0 | D2M1 |
|---|---|---|---|---|---|---|---|
| slip_clean | 6.05 | 3.99 | 2.70 | 2.44 | 2.84 | 2.75 | 2.56 |
| slip_degraded | 6.07 | 3.90 | 2.82 | 2.62 | 3.07 | 2.88 | 2.80 |
| mix_clean | 5.79 | 3.02 | 2.36 | 2.29 | 2.54 | 2.63 | 2.51 |
| mix_degraded | 5.87 | 2.97 | 2.55 | 2.35 | 2.57 | 2.89 | 2.65 |
| mix_degraded2_battery | 5.85 | 3.05 | 2.68 | 2.55 | 2.90 | 2.92 | 2.94 |
| fast_clean | 7.97 | 2.14 | 2.16 | 2.76 | 2.95 | 2.34 | 2.85 |
| fast_degraded | 8.37 | 3.06 | 3.41 | 2.59 | 2.88 | 3.63 | 2.96 |
| tpa_clean | 6.31 | 3.40 | 3.32 | 3.37 | 4.07 | 4.10 | 4.15 |
| tpa_degraded | 6.57 | 3.38 | 3.50 | 3.10 | 3.69 | 4.26 | 3.86 |
| stress_clean | 7.37 | 2.51 | 2.26 | 2.32 | 2.67 | 2.97 | 2.88 |
| aero_degraded2_battery | 6.77 | 3.88 | 3.54 | 3.31 | 3.39 | 3.00 | 2.85 |

Mean over the 5 clean cases, RMSE (m/s, deg):

| variant | vector | speed | u | v | w | alpha_deg | beta_deg |
|---|---|---|---|---|---|---|---|
| D0M0 | 6.70 | 2.41 | 2.45 | 1.11 | 5.98 | 8.03 | 2.25 |
| D0C | 3.01 | 2.41 | 2.41 | 1.11 | 1.12 | 2.86 | 2.25 |
| D1M0 | 2.56 | 2.45 | 2.45 | 0.33 | 0.63 | 1.61 | 0.83 |
| D1M1 | 2.63 | 2.53 | 2.53 | 0.32 | 0.63 | 1.62 | 0.80 |
| D1M2 | 3.01 | 2.91 | 2.90 | 0.33 | 0.71 | 1.75 | 0.84 |
| D2M0 | 2.96 | 2.81 | 2.76 | 0.64 | 0.80 | 1.95 | 1.15 |
| D2M1 | 2.99 | 2.83 | 2.80 | 0.64 | 0.81 | 1.98 | 1.18 |
| bound | 2.50 | 2.41 | 2.40 | 0.28 | 0.63 | 1.65 | 0.78 |
| true attitude | 2.01 | 1.91 | 1.90 | 0.32 | 0.52 | 0.99 | 0.62 |

Mean over the 6 degraded cases, RMSE (m/s, deg):

| variant | vector | speed | u | v | w | alpha_deg | beta_deg |
|---|---|---|---|---|---|---|---|
| D0M0 | 6.58 | 2.72 | 2.92 | 1.25 | 5.68 | 8.08 | 2.39 |
| D0C | 3.37 | 2.72 | 2.71 | 1.25 | 1.31 | 2.69 | 2.39 |
| D1M0 | 3.08 | 2.88 | 2.92 | 0.51 | 0.83 | 1.81 | 1.13 |
| D1M1 | 2.75 | 2.51 | 2.52 | 0.52 | 0.96 | 1.83 | 1.18 |
| D1M2 | 3.08 | 2.86 | 2.86 | 0.53 | 1.00 | 1.91 | 1.22 |
| D2M0 | 3.26 | 2.93 | 2.92 | 0.88 | 1.13 | 2.23 | 1.67 |
| D2M1 | 3.01 | 2.65 | 2.63 | 0.84 | 1.18 | 2.20 | 1.71 |
| bound | 2.69 | 2.57 | 2.56 | 0.45 | 0.65 | 1.48 | 1.11 |
| true attitude | 2.24 | 1.96 | 1.98 | 0.52 | 0.87 | 1.50 | 1.19 |

### D1M1 per case, TEST: bias / RMSE
| case | speed | u | v | w | alpha_deg | beta_deg | BASIC speed | 3D - BASIC speed |
|---|---|---|---|---|---|---|---|---|
| slip_clean | -0.06 / 2.26 | -0.07 / 2.28 | -0.01 / 0.69 | +0.17 / 0.53 | +0.25 / 0.83 | +0.03 / 1.78 | -0.49 / 2.51 | +0.43 / 1.03 |
| slip_degraded | -0.47 / 2.31 | -0.42 / 2.32 | +0.39 / 0.82 | +0.76 / 0.92 | +1.20 / 1.44 | +0.88 / 2.10 | +0.54 / 2.42 | -1.02 / 1.33 |
| mix_clean | -0.01 / 2.18 | +0.02 / 2.17 | -0.05 / 0.37 | +0.13 / 0.61 | -0.09 / 2.09 | -0.05 / 0.69 | -0.62 / 2.37 | +0.62 / 1.14 |
| mix_degraded | -0.32 / 2.12 | -0.22 / 2.08 | +0.30 / 0.50 | +0.76 / 0.97 | +0.91 / 2.12 | +0.62 / 1.24 | +0.58 / 2.27 | -0.90 / 1.26 |
| mix_degraded2_battery | -0.24 / 2.31 | -0.15 / 2.28 | -0.42 / 0.57 | +0.76 / 1.01 | +0.90 / 2.32 | -0.76 / 1.21 | +0.65 / 2.39 | -0.89 / 1.30 |
| fast_clean | +2.19 / 2.68 | +2.18 / 2.67 | -0.01 / 0.20 | -0.23 / 0.67 | +0.13 / 0.77 | -0.01 / 0.25 | +0.58 / 1.74 | +1.61 / 1.75 |
| fast_degraded | +1.68 / 2.29 | +1.79 / 2.38 | +0.25 / 0.37 | +0.70 / 0.94 | +1.11 / 1.35 | +0.34 / 0.56 | +2.13 / 2.78 | -0.45 / 0.74 |
| tpa_clean | +0.87 / 3.27 | +0.88 / 3.26 | +0.01 / 0.17 | -0.07 / 0.83 | -0.39 / 2.90 | +0.18 / 1.04 | +0.36 / 3.17 | +0.51 / 0.84 |
| tpa_degraded | +0.31 / 2.90 | +0.41 / 2.90 | +0.32 / 0.39 | +0.66 / 1.02 | +0.73 / 2.49 | +0.70 / 1.30 | +1.27 / 3.18 | -0.96 / 1.10 |
| stress_clean | +1.35 / 2.26 | +1.36 / 2.26 | +0.00 / 0.19 | -0.15 / 0.49 | -0.36 / 1.50 | +0.01 / 0.23 | +0.08 / 2.27 | +1.27 / 1.54 |
| aero_degraded2_battery | +1.05 / 3.15 | +1.15 / 3.15 | -0.34 / 0.50 | +0.65 / 0.88 | +1.02 / 1.25 | -0.47 / 0.70 | +1.43 / 3.30 | -0.38 / 1.17 |

### Real logs: speed against 3D GPS speed, m/s
| log | settings | BASIC bias | BASIC RMSE | 3D bias | 3D RMSE | 3D - BASIC RMS |
|---|---|---|---|---|---|---|
| little | fitted on itself | -0.63 | 3.25 | 0.18 | 3.06 | 1.39 |
| black_wing | fitted on itself | -0.30 | 2.86 | 0.22 | 2.93 | 1.16 |
| yak_normal | fitted on itself | -0.04 | 2.38 | -0.48 | 2.25 | 0.98 |
| yak_horizon | frozen from yak_normal | 1.53 | 2.20 | 0.95 | 1.88 | 0.76 |
| yak_log_horizon | frozen from yak_normal | 1.24 | 2.81 | 0.81 | 2.32 | 0.88 |

### Real logs: constants from the reconstructed GPS velocity vector
| log | track 3D speed - GPS_speed RMS | track horizontal speed - GPS_speed RMS | wind found m/s | k_lift 1/m | alpha0 deg | k_side 1/m | k_lift / k_side |
|---|---|---|---|---|---|---|---|
| little | 0.51 | 4.81 | 3.3 | 0.407 +-8% | 1.3 | 0.0598 +-9% | 6.8 |
| black_wing | 1.06 | 5.77 | 2.9 | 0.437 +-8% | -1.8 | 0.0356 +-23% | 12.3 |
| yak_normal | 0.71 | 5.42 | 0.7 | 0.459 +-4% | 0.6 | 0.0488 +-3% | 9.4 |
| yak_horizon | 0.64 | 0.66 | 1.4 | 0.589 +-8% | 0.8 | 0.0492 +-5% | 12.0 |
| yak_log_horizon | 0.60 | 2.80 | 2.5 | 0.572 +-7% | 1.0 | 0.0561 +-8% | 10.2 |

### Real logs: online 3D velocity against the offline GPS reconstruction, RMS m/s
| log | [BASIC,0,0] vector | 3D vector | size of v | 3D v error | v corr | size of w | 3D w error | w corr |
|---|---|---|---|---|---|---|---|---|
| little | 4.23 | 2.43 | 2.71 | 1.27 | 0.65 | 2.46 | 1.15 | 0.68 |
| black_wing | 3.66 | 3.42 | 1.53 | 1.51 | 0.16 | 2.00 | 1.69 | 0.53 |
| yak_normal | 3.24 | 2.44 | 1.36 | 0.72 | 0.88 | 1.59 | 0.41 | 0.90 |
| yak_horizon | 2.88 | 2.15 | 1.22 | 0.80 | 0.83 | 1.37 | 0.65 | 0.45 |
| yak_log_horizon | 2.97 | 2.20 | 1.18 | 1.02 | 0.53 | 1.57 | 0.70 | 0.61 |

## Firmware port
The estimator is in Betaflight as `tpa_speed_type = BASIC_3D`: branch `wing-airspeed-3d` of `limonspb/betaflight`, one
commit on upstream master 56eab2f. The numbers below were measured on an earlier build of that commit; later clean-up
was checked with simulator flights that are bit-identical to those. It adds one setting, `tpa_speed_basic_lift`. Debug mode TPA logs the sideways and
vertical flow in debug 6 and 7 (0.1 m/s, body axes, left and up positive); debug 4 is the speed as before.

The wing SITL built from that code flew four simulated flights with the settings fitted from a blackbox log
(gravity 58, delay 1232, pitch offset -94, lift 314).

Firmware output against the Python reference replayed on the same blackbox log, RMS / max, m/s:

| Flight | speed | left | up |
|---|---|---|---|
| mix clean | 0.030 / 0.076 | 0.024 / 0.104 | 0.029 / 0.098 |
| slip clean | 0.030 / 0.076 | 0.025 / 0.102 | 0.029 / 0.078 |
| tpa degraded | 0.030 / 0.075 | 0.029 / 0.058 | 0.029 / 0.086 |
| hang clean | 0.031 / 0.128 | 0.021 / 0.085 | 0.028 / 0.106 |

An RMS of 0.03 m/s is the 0.1 m/s rounding of the debug values.

Firmware output against simulator truth, RMSE, m/s (airborne, without the first 3 s):

| Flight | speed (bias) | left | up |
|---|---|---|---|
| mix clean | 2.18 (+0.01) | 0.37 | 0.61 |
| slip clean | 2.23 (-0.05) | 0.69 | 0.53 |
| tpa degraded | 2.87 (+0.23) | 0.39 | 0.75 |
| hang clean | 2.61 (-1.10) | 0.69 | 0.92 |

- **Existing types unchanged:** the stock settings (ADVANCED) flown on the new binary give a flight that is
  bit-identical to the stock binary's in 54 of 55 step-log columns over 125,534 steps (the other is wall-clock time).
- **Unit tests:** `test_pid_unittest` 25 of 25 pass, 3 of them new.
- **Size on SPEEDYBEEF405WING:** text +768 bytes, bss +36 bytes, no warnings.
- **Not tested:** real hardware, loop time on an MCU, the new MSP_WING field.
- **Stored PID profiles:** in wing builds the stored profile grows by one field, so flashing resets the PID profiles
  to defaults (save a `diff all` first). Builds without wing support are unchanged.
- **Upstream rule:** a pull request needs a blackbox log from a real flight; simulated flights do not count.

## Known failure cases
- **Near hover** (hang, slowflight, slow): the crossflow limit and V_MIN dominate; speed RMSE 2.3-3.0 m/s at speeds that go
  to 0. In hang the 3D speed is worse than BASIC (2.59 against 2.30).
- **Backward flight** (tail slide): forward velocity cannot be negative.
- **Deep stall:** lift is no longer proportional to angle of attack. Alpha RMSE 3.7-4.0 deg in the stall flights.
- **Fast powered dives:** speed reads 2.2 m/s high (fast_clean).
- **Launch:** the model starts at 0 m/s, as BASIC does, and needs seconds to catch up with a hand throw.
- **Sensor biases:** a 0.2 m/s2 side bias costs about 0.3-0.7 m/s of v, more when slow. The 1 deg w offset in the
  degraded cases is the sensor's own 1 deg mounting tilt: alpha is measured against the sensor, truth against the airframe.
- **Side ratio:** real aircraft gave 6.8 to 12.3 where 10 is assumed, so sideslip can be off by about 30 %.
- **black_wing:** sideways estimate barely correlates with the reconstruction (0.16); that flight has little sideslip and
  about 3 m/s of wind.
- **One simulated airframe, three real ones.** A tailless flying wing with very low side force is untested.

## Reproduce
    python -m pytest -q tests
    python -m basic3d.study --sim /home/user/airspeed-data --logs logs --out runs/study

One case by hand (D = the simulated data directory):

    python -m basic3d inspect $D/mix_clean/blackbox.csv
    python -m basic3d fit --train $D/levels_clean/blackbox.csv $D/turns_clean/blackbox.csv \
      $D/climbdive_clean/blackbox.csv $D/knife_clean/blackbox.csv --calm-day --out runs/twin
    python -m basic3d replay --params runs/twin/params.json --input $D/mix_clean/blackbox.csv \
      --labels $D/mix_clean/labels.npz --manifest $D/mix_clean/manifest.json --out runs/twin-mix
    python -m basic3d score --prediction runs/twin-mix/prediction.csv --labels $D/mix_clean/labels.npz \
      --manifest $D/mix_clean/manifest.json --out runs/twin-mix-score
    python -m basic3d fit-basic --train logs/yak/normal_flight.csv --calm-day --out runs/yak-basic

Plots: `a_stall_u_w`, `b_slip_v`, `c_mix_speed`, `d_real_yak_speed`, `e_mix_clean_degraded`, `f_real_yak_v_w` (PNG, written
by the study next to `tables.md`).
