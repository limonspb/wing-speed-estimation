"""The recommended estimator alone, in Betaflight axes and units, float32. Port this to C.

Axes here are Betaflight's body axes: X forward, Y left, Z up. Inputs per loop:
  acc        accelerometer in g, X/Y/Z            (level at rest reads 0, 0, +1)
  roll,pitch attitude in decidegrees              (pitch > 0 is nose down)
  throttle   effective wing throttle 0..1         (calcWingThrottle())
Settings (integers, as in the CLI, tpa_speed_type = BASIC_3D):
  tpa_speed_basic_gravity   x 100
  tpa_speed_basic_delay     ms
  tpa_speed_basic_lift      k_lift x 1000, 1/m
  tpa_speed_pitch_offset    zero-lift angle of attack, 0.1 deg, positive = air from below the nose
No gyro. State: speed, velLeft, velUp. Reset (arming): all zero.
"""
import math

import numpy as np

F = np.float32
G = F(9.80665)
V_MIN = F(5.0)              # m/s
MAX_CROSSFLOW = F(0.5)      # part of the speed that may be sideways or vertical in body axes, sin(30 deg)
FLOW_TAU = F(0.1)           # s
SIDE_RATIO = F(10.0)


class Airspeed3d:
    def __init__(self, cli):
        gravity = F(cli["tpa_speed_basic_gravity"] / 100)
        delay = F(cli["tpa_speed_basic_delay"] / 1000)
        self.twr = F(1) / (gravity * gravity)
        self.drag = F(1) / (F((2 / math.log(3)) ** 2) * self.twr * G * delay * delay)
        self.lift = F(cli["tpa_speed_basic_lift"] / 1000)                           # 1/m
        self.zero_lift_aoa = F(math.radians(cli["tpa_speed_pitch_offset"] / 10))
        self.reset()

    def reset(self):
        self.speed = self.vel_left = self.vel_up = F(0)

    @property
    def vel_forward(self):
        return np.sqrt(max(self.speed ** 2 - self.vel_left ** 2 - self.vel_up ** 2, F(0)))

    def update(self, acc, roll, pitch, throttle, dt):
        """Returns the velocity through the air (forward, left, up) in m/s."""
        acc = [F(x) for x in acc]
        roll, pitch, throttle, dt = F(math.radians(roll / 10)), F(math.radians(pitch / 10)), F(throttle), F(dt)
        forward = self.vel_forward

        # gravity along the direction of motion, at standstill along the nose
        g_forward, g_left, g_up = np.sin(pitch), -np.sin(roll) * np.cos(pitch), -np.cos(roll) * np.cos(pitch)
        if self.speed > 0:
            gravity = (g_forward * forward + g_left * self.vel_left + g_up * self.vel_up) / self.speed
        else:
            gravity = g_forward
        self.speed += ((throttle * throttle * self.twr + gravity) * G - self.speed * self.speed * self.drag) * dt
        self.speed = max(self.speed, F(0))

        # crossflow that explains the side force and the lift felt by the accelerometer
        k = G / (self.lift * max(self.speed, V_MIN))
        limit = MAX_CROSSFLOW * self.speed
        left = np.clip(-acc[1] * k * SIDE_RATIO, -limit, limit)
        up = np.clip(-acc[2] * k - self.zero_lift_aoa * forward, -limit, limit)
        gain = F(1) - np.exp(-dt / FLOW_TAU)
        self.vel_left = np.clip(self.vel_left + gain * (left - self.vel_left), -limit, limit)
        self.vel_up = np.clip(self.vel_up + gain * (up - self.vel_up), -limit, limit)
        return self.vel_forward, self.vel_left, self.vel_up
