"""
Estimation and control for the pan-tilt tracker.

Key idea: track the ball in *rig coordinates*, not image coordinates.
  The rig takes absolute aim points, and we know where we told it to point. So the
  ball's direction is   world = camera pointing + offset of the ball in the image.
  Expressed in pixels:  world_x = meas_x + k_x * pan_at_capture,
  where k_x = pan_sign * (W/2) / pan_map is "pixels the image shifts per command unit".
  In this frame the ball's motion no longer depends on how the camera itself moved,
  so the Kalman filter estimates the ball's true velocity even while the camera pans.

  KalmanEstimator      constant-velocity Kalman filter (real time step) on the world point:
                       smooths noisy detections, bridges missed frames, rejects outliers and
                       predicts ahead by the system latency (lead).
  PanTiltController    aim goal = the pan/tilt that centres the predicted world point.
                       Command rate = velocity feed-forward (from the Kalman velocity)
                                    + PID on (goal - current aim), with deadband, slew-rate
                       limit, range clamp and a defined behaviour when the target is lost.
  ControlParams        every tunable number, saved to / loaded from tracker_config.json.

Geometry: -1..1 spans 170 deg of pan and 110 deg of tilt. An object at the image edge
(normalised error 1) is HFOV/2 deg off centre = HFOV/170 command units, which is pan_map.
"""

import json
import os
from collections import deque
from dataclasses import asdict, dataclass, fields

import cv2
import numpy as np

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tracker_config.json")


@dataclass
class ControlParams:
    # PID on (aim goal - current aim) in command units; output is an aim rate (units/s)
    kp: float = 10.0         # 1/s
    ki: float = 0.5
    kd: float = 0.0
    ff_gain: float = 1.0     # velocity feed-forward from the Kalman estimate (0 = pure PID)
    deadband: float = 0.025  # normalised image error below which a still target isn't chased
    max_rate: float = 3.0    # command units / s slew limit
    # Geometry: command units per unit of normalised image error (see module docstring)
    pan_map: float = 60.0 / 170.0    # webcam HFOV ~60 deg
    tilt_map: float = 40.0 / 110.0   # VFOV ~40 deg
    pan_sign: int = 1        # set by the direction test (rig.py --test)
    tilt_sign: int = 1
    # Estimator
    lead_s: float = 0.05     # predict this far ahead to cancel camera + serial + servo delay
    # Pointing model: where the camera really pointed when a frame was captured
    cam_delay_s: float = 0.07  # transport delay: serial + servo start + camera capture age
    servo_tau: float = 0.06    # servo first-order lag (s)
    servo_speed: float = 3.0   # servo max speed (command units / s)
    kf_accel: float = 1500.0 # process noise: how hard the ball can accelerate (px/s^2)
    kf_meas: float = 4.0     # measurement noise std (px)
    max_coast_s: float = 0.4 # keep predicting through misses this long
    # Lost target behaviour
    lost_action: str = "hold"  # "hold" = keep last aim, "home" = return to 0 0 after lost_home_s
    lost_home_s: float = 3.0
    home_rate: float = 0.4

    @classmethod
    def load(cls, path=CONFIG_PATH):
        p = cls()
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
            names = {f.name for f in fields(cls)}
            for k, v in data.items():
                if k in names:
                    setattr(p, k, type(getattr(p, k))(v))
        return p

    def save(self, path=CONFIG_PATH):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)


class KalmanEstimator:
    """
    State [x, y, vx, vy] (px, px/s). The time step is the real frame interval, so the
    filter behaves the same at 15 or 60 FPS. Process noise follows the discrete white-noise
    acceleration model, sigma_a = kf_accel.
    """

    def __init__(self, params: ControlParams):
        self.p = params
        self.kf = cv2.KalmanFilter(4, 2, 0, cv2.CV_64F)
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float64)
        self.active = False
        self.coast = 0.0   # seconds since the last accepted measurement
        self.r = 0.0       # smoothed radius
        self.rejected = 0

    def reset(self):
        self.active = False
        self.coast = 0.0

    def _set_dt(self, dt):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        self.kf.transitionMatrix = F
        q = self.p.kf_accel ** 2
        g = np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]]) * q
        Q = np.zeros((4, 4))
        Q[np.ix_([0, 2], [0, 2])] = g
        Q[np.ix_([1, 3], [1, 3])] = g
        self.kf.processNoiseCov = Q
        self.kf.measurementNoiseCov = np.eye(2) * self.p.kf_meas ** 2

    def step(self, meas, dt):
        """
        meas: (x, y, r) or None.  Returns status: 'measured', 'predicted' or 'lost'.
        """
        dt = float(np.clip(dt, 1e-3, 0.2))
        if not self.active:
            if meas is None:
                return "lost"
            x, y, r = meas
            self.kf.statePost = np.array([[x], [y], [0.0], [0.0]])
            self.kf.errorCovPost = np.diag([25.0, 25.0, 1e5, 1e5])
            self.active, self.coast, self.r = True, 0.0, r
            return "measured"

        self._set_dt(dt)
        pred = self.kf.predict()
        if meas is not None:
            x, y, r = meas
            # Outlier gate: a jump far beyond what the filter expects is probably a false
            # detection. Allow 3 consecutive rejections, then accept it (the ball really moved).
            S = self.kf.measurementMatrix @ self.kf.errorCovPre @ self.kf.measurementMatrix.T \
                + self.kf.measurementNoiseCov
            innov = np.array([[x], [y]]) - pred[:2]
            d2 = (innov.T @ np.linalg.inv(S) @ innov).item()
            if d2 > 25.0 and self.rejected < 3 and np.hypot(*innov.ravel()) > 2 * self.r:
                self.rejected += 1
                meas = None
            else:
                self.rejected = 0
        if meas is not None:
            self.kf.correct(np.array([[meas[0]], [meas[1]]], np.float64))
            self.r = 0.7 * self.r + 0.3 * meas[2]
            self.coast = 0.0
            return "measured"

        # No (accepted) measurement: coast on the prediction for a while
        self.kf.statePost = self.kf.statePre.copy()
        self.kf.errorCovPost = self.kf.errorCovPre.copy()
        self.coast += dt
        if self.coast > self.p.max_coast_s:
            self.reset()
            return "lost"
        return "predicted"

    @property
    def state(self):
        s = self.kf.statePost.ravel()
        return float(s[0]), float(s[1]), float(s[2]), float(s[3])

    def lead_point(self, lead_s=None):
        """Where the ball will be after the system latency."""
        lead = self.p.lead_s if lead_s is None else lead_s
        x, y, vx, vy = self.state
        return x + vx * lead, y + vy * lead


class PointingModel:
    """
    Estimates where the camera actually points, from the commands we sent: each command
    arrives after `cam_delay_s`, and the servo follows it with a first-order lag
    (`servo_tau`) and a top speed (`servo_speed`). Using this instead of the raw command
    to convert detections to world coordinates stops the filter from mistaking the
    camera's own motion for ball motion (which otherwise causes a self-excited wobble).
    """

    def __init__(self, params: ControlParams):
        self.p = params
        self.hist = deque([(0.0, 0.0, 0.0)], maxlen=300)  # (time, pan, tilt) commands
        self.pos = np.zeros(2)
        self.t = 0.0

    def record(self, t, pan, tilt):
        self.hist.append((t, pan, tilt))

    def _cmd_at(self, t):
        for ht, pan, tilt in reversed(self.hist):
            if ht <= t:
                return np.array([pan, tilt])
        return np.array(self.hist[0][1:])

    def step(self, t, dt):
        """Advance to time t; returns estimated (pan, tilt) the current frame was taken at."""
        goal = self._cmd_at(t - self.p.cam_delay_s)
        step = (goal - self.pos) * min(1.0, dt / max(self.p.servo_tau, 1e-3))
        lim = self.p.servo_speed * dt
        self.pos = self.pos + np.clip(step, -lim, lim)
        return float(self.pos[0]), float(self.pos[1])

    def reset(self, pan=0.0, tilt=0.0):
        self.pos = np.array([pan, tilt], float)


class AxisPID:
    def __init__(self):
        self.i = 0.0
        self.prev_e = None
        self.d = 0.0

    def reset(self):
        self.i, self.prev_e, self.d = 0.0, None, 0.0

    def update(self, e, dt, kp, ki, kd, i_limit=0.3):
        self.i = float(np.clip(self.i + e * dt, -i_limit, i_limit))  # anti-windup clamp
        if self.prev_e is not None:
            raw_d = (e - self.prev_e) / dt
            self.d = 0.7 * self.d + 0.3 * raw_d       # low-pass the derivative (noise)
        self.prev_e = e
        return kp * e + ki * self.i + kd * self.d


class PanTiltController:
    def __init__(self, params: ControlParams):
        self.p = params
        self.pan, self.tilt = 0.0, 0.0
        self.pid_pan, self.pid_tilt = AxisPID(), AxisPID()
        self.lost_t = 0.0
        self.enabled = True
        self.goal = None

    def centre(self):
        self.pan = self.tilt = 0.0
        self.pid_pan.reset()
        self.pid_tilt.reset()

    def px_per_cmd(self, w, h):
        """(k_x, k_y): pixels the image shifts per command unit of pan / tilt."""
        return (self.p.pan_sign * (w / 2) / self.p.pan_map,
                self.p.tilt_sign * (h / 2) / self.p.tilt_map)

    def _axis(self, pid, pos, goal, ff_rate, db, dt):
        e = goal - pos
        if abs(e) < db and abs(ff_rate) < db:   # on target and target still: hold, no hunting
            pid.i *= 0.95
            pid.prev_e = None
            return pos
        u = self.p.ff_gain * ff_rate + pid.update(e, dt, self.p.kp, self.p.ki, self.p.kd)
        step = float(np.clip(u * dt, -self.p.max_rate * dt, self.p.max_rate * dt))
        return float(np.clip(pos + step, -1.0, 1.0))

    def update(self, world, vel, size, dt):
        """
        world: (x, y) predicted ball position in world pixels (see module docstring) or None
        vel:   (vx, vy) world velocity in px/s, or None (no feed-forward)
        size:  (w, h) of the image
        Returns the new absolute (pan, tilt).
        """
        dt = float(np.clip(dt, 1e-3, 0.2))
        if world is None or not self.enabled:
            self.pid_pan.reset()
            self.pid_tilt.reset()
            self.goal = None
            if world is None:
                self.lost_t += dt
                if self.p.lost_action == "home" and self.lost_t > self.p.lost_home_s:
                    step = self.p.home_rate * dt
                    self.pan -= float(np.clip(self.pan, -step, step))
                    self.tilt -= float(np.clip(self.tilt, -step, step))
            return self.pan, self.tilt   # "hold": keep re-sending the last aim point

        self.lost_t = 0.0
        w, h = size
        kx, ky = self.px_per_cmd(w, h)
        goal_pan = float(np.clip((world[0] - w / 2) / kx, -1, 1))   # aim that centres the ball
        goal_tilt = float(np.clip((world[1] - h / 2) / ky, -1, 1))
        self.goal = (goal_pan, goal_tilt)
        ffp, fft = (vel[0] / kx, vel[1] / ky) if vel is not None else (0.0, 0.0)
        self.pan = self._axis(self.pid_pan, self.pan, goal_pan, ffp,
                              self.p.deadband * self.p.pan_map, dt)
        self.tilt = self._axis(self.pid_tilt, self.tilt, goal_tilt, fft,
                               self.p.deadband * self.p.tilt_map, dt)
        return self.pan, self.tilt
