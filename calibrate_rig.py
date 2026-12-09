"""
Automatic pan-tilt calibration: measures everything the tracker needs to know about the rig
by moving it and watching how the camera image shifts. Takes about 15 seconds.

  python calibrate_rig.py --source 1             # real rig (port auto-detected), camera 1
  python calibrate_rig.py --rig virtual --source scene.png   # self-test on the virtual rig

Point the camera at a static, textured scene (not a blank wall) and keep still.

For each axis it steps the aim point by +step and -step from centre and tracks the global
image shift with phase correlation (cv2.phaseCorrelate, sub-pixel, scene-independent):

  sign      which way + moves the camera        -> pan_sign / tilt_sign
  gain      pixels of image shift per command     -> pan_map / tilt_map (and the FOV)
  delay     time until the image starts to move   -> cam_delay_s
  lag       time constant of the movement         -> servo_tau
  speed     fastest observed movement             -> servo_speed

Results are written into tracker_config.json (other tuning in that file is kept).
"""

import argparse
import time

import cv2
import numpy as np

from ball_detector import open_source
from control import ControlParams
from rig import SerialRig, VirtualRig

PAN_RANGE_DEG, TILT_RANGE_DEG = 170.0, 110.0   # from the firmware's config.h


class FrameSource:
    """Camera/video frames with timestamps; a still image loops with a simulated 30 FPS clock."""

    def __init__(self, src):
        self.still = None
        if src.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
            self.still = cv2.imread(src)
            if self.still is None:
                raise SystemExit(f"Could not read {src}")
            self.t = 0.0
        else:
            self.cap = open_source(src)
            if not self.cap.isOpened():
                raise SystemExit(f"Could not open camera/video {src}")
        self.dt = 1 / 30

    def read(self):
        if self.still is not None:
            self.t += self.dt
            return self.t, self.still.copy()
        ok, frame = self.cap.read()
        if not ok:
            raise SystemExit("Camera stopped delivering frames")
        return time.perf_counter(), frame

    def release(self):
        if self.still is None:
            self.cap.release()


class Calibrator:
    def __init__(self, rig, source, show=False, scale=0.5):
        self.rig = rig
        self.src = source
        self.show = show
        self.scale = scale          # phase correlation on a half-size image (speed)
        self.prev_t = None
        self.view_size = None

    def grab(self):
        """One frame as seen through the rig (virtual rig crops), plus its timestamp."""
        t, frame = self.src.read()
        if isinstance(self.rig, VirtualRig):
            dt = self.src.dt if self.prev_t is None else t - self.prev_t
            frame = self.rig.apply(frame, dt)
        self.prev_t = t
        self.view_size = frame.shape[1], frame.shape[0]
        if self.show:
            cv2.imshow("calibration", frame)
            cv2.waitKey(1)
        return t, frame

    def _prep(self, frame):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        return np.float32(g)

    def hold(self, pan, tilt, seconds):
        """Command a point and keep streaming frames for `seconds` (lets it settle)."""
        self.rig.command(pan, tilt)
        t0, frame = self.grab()
        t = t0
        while t - t0 < seconds:
            self.rig.command(pan, tilt)  # keep sending: servos only hold ~1 s per command
            t, frame = self.grab()
        return frame

    def step_response(self, axis, step, settle):
        """Step one axis from 0 to `step`; return times (s after the command) and shifts (px)."""
        ref = self._prep(self.hold(0.0, 0.0, settle))
        win = cv2.createHanningWindow(ref.shape[::-1], cv2.CV_32F)
        target = (step, 0.0) if axis == "pan" else (0.0, step)
        t_cmd = None
        ts, shifts, resp = [], [], []
        t = 0.0
        while t_cmd is None or t - t_cmd < settle:
            self.rig.command(*target)
            t, frame = self.grab()
            if t_cmd is None:
                t_cmd = t - (self.src.dt if self.src.still is not None else 0.0)
            (dx, dy), r = cv2.phaseCorrelate(ref, self._prep(frame), win)
            ts.append(t - t_cmd)
            shifts.append((dx / self.scale, dy / self.scale))
            resp.append(r)
        return np.array(ts), np.array(shifts), float(np.median(resp[-5:]))


def analyse(ts, shifts, axis, step):
    """Turn one step response into gain, cross-talk and timing figures."""
    main = shifts[:, 0] if axis == "pan" else shifts[:, 1]
    cross = shifts[:, 1] if axis == "pan" else shifts[:, 0]
    final = float(np.median(main[-5:]))
    k = -final / step                 # px the image shifts per +1 command (tracker convention)
    frac = main / final if abs(final) > 1e-6 else np.zeros_like(main)
    t10 = float(ts[np.argmax(frac >= 0.1)]) if (frac >= 0.1).any() else float("nan")
    t63 = float(ts[np.argmax(frac >= 0.63)]) if (frac >= 0.63).any() else float("nan")
    vel = np.abs(np.diff(main) / np.maximum(np.diff(ts), 1e-3))
    return {"k": k, "final_px": final, "cross_px": float(np.median(cross[-5:])),
            "delay": t10, "tau": max((t63 - t10) / 0.9, 0.0) if np.isfinite(t63) else float("nan"),
            "speed": float(vel.max() / abs(k)) if abs(k) > 1e-6 and len(vel) else float("nan")}


def main():
    ap = argparse.ArgumentParser(description="Automatic pan-tilt rig calibration")
    ap.add_argument("--rig", default="serial", choices=["serial", "virtual"])
    ap.add_argument("--port", default="auto")
    ap.add_argument("--source", default="0", help="camera index (the rig camera) or test image")
    ap.add_argument("--step", type=float, default=0.08, help="step size in command units")
    ap.add_argument("--settle", type=float, default=1.2, help="seconds to record per step")
    ap.add_argument("--show", action="store_true", help="show the camera while calibrating")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    rig = SerialRig(args.port) if args.rig == "serial" else VirtualRig()
    src = FrameSource(args.source)
    cal = Calibrator(rig, src, show=args.show)
    results = {}
    try:
        for _ in range(10):        # let camera auto-exposure settle
            cal.grab()
        for axis in ("pan", "tilt"):
            runs = []
            for sgn in (1, -1):
                ts, sh, resp = cal.step_response(axis, sgn * args.step, args.settle)
                a = analyse(ts, sh, axis, sgn * args.step)
                a["response"] = resp
                runs.append(a)
                print(f"  {axis} {sgn * args.step:+.2f}: shift {a['final_px']:+7.1f}px "
                      f"(cross {a['cross_px']:+5.1f}px)  delay {a['delay'] * 1000:4.0f}ms  "
                      f"tau {a['tau'] * 1000:4.0f}ms  match {resp:.2f}")
            results[axis] = runs
        cal.hold(0.0, 0.0, 0.5)
    finally:
        rig.close()
        src.release()
        cv2.destroyAllWindows()

    w, h = cal.view_size
    p = ControlParams.load()
    problems = []
    out = {}
    for axis, half, rng in (("pan", w / 2, PAN_RANGE_DEG), ("tilt", h / 2, TILT_RANGE_DEG)):
        runs = results[axis]
        ks = [r["k"] for r in runs]
        if min(r["response"] for r in runs) < 0.1:
            problems.append(f"{axis}: weak image match - point the camera at a textured, still scene")
        if np.sign(ks[0]) != np.sign(ks[1]) or min(abs(k) for k in ks) < 2:
            problems.append(f"{axis}: no consistent image shift - is the servo moving?")
            continue
        if abs(ks[0] - ks[1]) / max(abs(ks[0]), abs(ks[1])) > 0.35:
            problems.append(f"{axis}: + and - steps disagree by >35% (backlash or slipping?)")
        for r in runs:
            if abs(r["cross_px"]) > 0.25 * abs(r["final_px"]):
                problems.append(f"{axis}: the image also moved sideways - camera mounted crooked?")
                break
        k = float(np.mean(ks))
        out[f"{axis}_sign"] = int(np.sign(k))
        out[f"{axis}_map"] = round(half / abs(k), 4)
        fov = rng * out[f"{axis}_map"]
        direction = ("RIGHT" if k > 0 else "LEFT") if axis == "pan" else ("DOWN" if k > 0 else "UP")
        print(f"\n{axis.upper()}: +{axis} turns the camera {direction}; {abs(k):.0f} px per unit; "
              f"implied {'H' if axis == 'pan' else 'V'}FOV {fov:.1f} deg")

    timing = [r for runs in results.values() for r in runs]
    delays = [r["delay"] for r in timing if np.isfinite(r["delay"])]
    taus = [r["tau"] for r in timing if np.isfinite(r["tau"])]
    speeds = [r["speed"] for r in timing if np.isfinite(r["speed"])]
    if delays:
        out["cam_delay_s"] = round(float(np.median(delays)), 3)
    if taus:
        out["servo_tau"] = round(max(float(np.median(taus)), 0.02), 3)
    if speeds:
        out["servo_speed"] = round(float(np.median(speeds)), 2)
    print(f"Timing: delay {out.get('cam_delay_s', 0) * 1000:.0f} ms, servo lag "
          f"{out.get('servo_tau', 0) * 1000:.0f} ms, speed {out.get('servo_speed', 0):.1f} units/s"
          "  (speed is a lower bound for small steps)")

    for msg in problems:
        print("WARNING:", msg)
    if args.no_save or args.rig == "virtual":
        print("\nNot saved (virtual rig or --no-save). Values:", out)
        return out
    for k, v in out.items():
        setattr(p, k, v)
    p.save()
    print("\nSaved to tracker_config.json:", out)
    return out


if __name__ == "__main__":
    main()
