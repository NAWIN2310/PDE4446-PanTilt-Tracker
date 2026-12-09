"""
Pan-tilt rig interfaces. All three share the same API, so the tracker does not care which
one it is talking to:

  SerialRig   the real Arduino running the (unmodified) PanTiltSerial firmware
  MockRig     no hardware: records every command so it can be logged and plotted
  VirtualRig  no hardware: a "digital pan-tilt" that crops a moving window out of the
              camera / video frame, so the full closed control loop can be tested
              with only a webcam or a recorded video

Shared API:  command(pan, tilt)   set the aim point (clamped to -1..1)
             stats()              dict of link statistics for the overlay / logs
             close()

Protocol (PanTiltSerial usage.md): "<pan> <tilt>\\n" at 115200 baud, both values -1..1
(absolute aim point), reply is exactly b"OK" with no newline. The board restarts when the
port opens (wait 2 s, flush), and only holds torque ~1 s after a command, so commands are
re-sent continuously at a fixed rate.

Direction check (run once per rig, then set pan_sign / tilt_sign in the tracker):
  python rig.py --test                  (auto-detects the Arduino's port)
  python calibrate_rig.py               (measures directions, gain and delay automatically)
"""

import argparse
import threading
import time

import cv2
import numpy as np


def clamp(v, lo=-1.0, hi=1.0):
    return max(lo, min(hi, float(v)))


# USB vendor IDs of common Arduino / USB-serial chips
ARDUINO_VIDS = {0x2341: "Arduino", 0x2A03: "Arduino", 0x1A86: "CH340", 0x0403: "FTDI",
                0x10C4: "CP210x", 0x239A: "Adafruit"}


def find_arduino_port():
    """
    Return the COM port of the rig's Arduino. Bluetooth serial ports are skipped: opening
    one can block for many seconds, and the rig is always on USB.
    """
    from serial.tools import list_ports
    usb = [p for p in list_ports.comports()
           if p.vid is not None and "BTHENUM" not in (p.hwid or "").upper()]
    known = [p for p in usb if p.vid in ARDUINO_VIDS]
    pick = known or usb
    if not pick:
        found = ", ".join(f"{p.device} ({p.description})" for p in list_ports.comports()) or "none"
        raise SystemExit(f"No USB serial device found - is the rig plugged in? Ports: {found}")
    if len(pick) > 1:
        print("Several USB serial ports:", ", ".join(p.device for p in pick),
              f"- using {pick[0].device}; pass --port to choose")
    print(f"Rig port: {pick[0].device} ({pick[0].description})")
    return pick[0].device


class SerialRig:
    """
    Talks to the Arduino on a background thread so a slow or missing "OK" never stalls
    the vision loop. The vision loop only writes the latest aim point into a mailbox;
    the thread sends it at `rate_hz`, waits for "OK" (100 ms timeout) before the next
    command, and re-sends the same point to keep the servos holding.
    """

    def __init__(self, port, baud=115200, rate_hz=30.0, ack_timeout=0.1, min_change=0.002):
        import serial  # pyserial; imported here so mock/virtual modes don't need it
        self._serial_mod = serial
        if port in (None, "", "auto"):
            port = find_arduino_port()
        self.port, self.baud = port, baud
        self.period = 1.0 / rate_hz
        self.ack_timeout = ack_timeout
        self.min_change = min_change      # ignore sub-resolution jitter in the aim point
        self._lock = threading.Lock()
        self._target = (0.0, 0.0)
        self._last_sent = None
        self._stats = {"sent": 0, "ok": 0, "timeouts": 0, "errors": 0,
                       "rtt_ms": 0.0, "connected": False, "last_error": ""}
        self._running = True
        self.ser = None
        self._open()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _open(self):
        self.ser = self._serial_mod.Serial(self.port, self.baud, timeout=self.ack_timeout,
                                           write_timeout=0.2)
        time.sleep(2.0)                 # board resets on open
        self.ser.reset_input_buffer()   # drop the startup banner
        self._stats["connected"] = True

    def command(self, pan, tilt):
        pan, tilt = clamp(pan), clamp(tilt)
        with self._lock:
            # Deadband on tiny changes: avoids hunting by a fraction of a servo step
            if (self._last_sent is None or abs(pan - self._target[0]) >= self.min_change
                    or abs(tilt - self._target[1]) >= self.min_change):
                self._target = (pan, tilt)

    def _loop(self):
        while self._running:
            t0 = time.perf_counter()
            with self._lock:
                pan, tilt = self._target
            try:
                if self.ser is None or not self.ser.is_open:
                    self._open()
                self.ser.write(f"{pan:.3f} {tilt:.3f}\n".encode("ascii"))
                self._stats["sent"] += 1
                reply = self.ser.read(2)  # exactly 2 bytes, never readline()
                if reply == b"OK":
                    self._stats["ok"] += 1
                    self._stats["rtt_ms"] = 0.8 * self._stats["rtt_ms"] + \
                        0.2 * (time.perf_counter() - t0) * 1000
                else:
                    self._stats["timeouts"] += 1
                    self.ser.reset_input_buffer()  # resync if a partial/garbled reply arrived
                self._last_sent = (pan, tilt)
            except (self._serial_mod.SerialException, OSError) as e:
                # Cable pulled / port busy: report it, keep the app alive, retry in 1 s
                self._stats["errors"] += 1
                self._stats["connected"] = False
                self._stats["last_error"] = str(e)[:60]
                try:
                    if self.ser:
                        self.ser.close()
                except Exception:
                    pass
                self.ser = None
                time.sleep(1.0)
                continue
            time.sleep(max(0.0, self.period - (time.perf_counter() - t0)))

    def stats(self):
        s = dict(self._stats)
        s["target"] = self._target
        s["mode"] = f"serial {self.port}"
        return s

    def close(self, home=True):
        self._running = False
        self._thread.join(timeout=1.0)
        if self.ser and self.ser.is_open:
            try:
                if home:
                    self.ser.write(b"0 0\n")
                    self.ser.read(2)
            finally:
                self.ser.close()


class MockRig:
    """No hardware. Accepts commands instantly and keeps a history for plotting/logging."""

    def __init__(self, rate_hz=30.0):
        self.period = 1.0 / rate_hz
        self._target = (0.0, 0.0)
        self._last_send_t = 0.0
        self.history = []   # (t, pan, tilt) at the simulated send rate
        self._stats = {"sent": 0, "ok": 0, "timeouts": 0, "errors": 0, "rtt_ms": 0.0,
                       "connected": True, "last_error": ""}

    def command(self, pan, tilt):
        self._target = (clamp(pan), clamp(tilt))
        now = time.perf_counter()
        if now - self._last_send_t >= self.period:   # same rate limit as the real link
            self._last_send_t = now
            self.history.append((now, *self._target))
            self._stats["sent"] += 1
            self._stats["ok"] += 1

    def stats(self):
        s = dict(self._stats)
        s["target"] = self._target
        s["mode"] = "mock"
        return s

    def close(self, home=True):
        pass


class VirtualRig(MockRig):
    """
    Digital pan-tilt for closed-loop testing without hardware. The output view is a crop
    (crop_frac of the source frame) whose centre follows the commanded aim point through a
    simple servo model (rate limit + first-order lag + transport delay), so overshoot and
    latency show up like on the real rig.

    Sign convention: +pan moves the view right, +tilt moves the view down.
    """

    def __init__(self, crop_frac=0.45, max_speed=3.0, tau=0.06, delay_s=0.05, rate_hz=30.0):
        super().__init__(rate_hz)
        self.crop_frac = crop_frac
        self.max_speed = max_speed      # command units / s (~250 deg/s on a 170 deg axis)
        self.tau = tau
        self.delay_s = delay_s
        self.actual = np.zeros(2)       # where the simulated servos point now
        self._goal = np.zeros(2)        # latest command that has cleared the delay
        self._queue = []                # (release_time, target) for transport delay
        self._sim_t = 0.0

    def command(self, pan, tilt):
        super().command(pan, tilt)
        self._queue.append((self._sim_t + self.delay_s, np.array(self._target)))

    def cmd_per_norm_error(self):
        """Command change that moves the image by half a view width (see controller)."""
        f = self.crop_frac
        return f / (1.0 - f)

    def apply(self, frame, dt):
        self._sim_t += dt
        while self._queue and self._queue[0][0] <= self._sim_t:  # commands whose delay has passed
            self._goal = self._queue.pop(0)[1]
        step = (self._goal - self.actual) * min(1.0, dt / self.tau)
        step = np.clip(step, -self.max_speed * dt, self.max_speed * dt)
        self.actual = self.actual + step

        h, w = frame.shape[:2]
        cw, ch = int(w * self.crop_frac), int(h * self.crop_frac)
        cx = w / 2 + self.actual[0] * (w - cw) / 2
        cy = h / 2 + self.actual[1] * (h - ch) / 2
        x0 = int(np.clip(cx - cw / 2, 0, w - cw))
        y0 = int(np.clip(cy - ch / 2, 0, h - ch))
        self.view_rect = (x0, y0, cw, ch)
        return frame[y0:y0 + ch, x0:x0 + cw].copy()

    def stats(self):
        s = super().stats()
        s["mode"] = "virtual"
        return s


def direction_test(port):
    """Sweep each axis so you can note which way + moves (usage.md section 7)."""
    rig = SerialRig(port)
    seq = [(0, 0, "centre"), (0.5, 0, "pan +0.5"), (-0.5, 0, "pan -0.5"), (0, 0, "centre"),
           (0, 0.5, "tilt +0.5"), (0, -0.5, "tilt -0.5"), (0, 0, "centre")]
    try:
        for pan, tilt, name in seq:
            rig.command(pan, tilt)
            print(f"{name:10s} -> watch the camera ...")
            time.sleep(2.0)
        print("Link stats:", rig.stats())
        print("If +pan turned the camera LEFT, run the tracker with --invert-pan.")
        print("If +tilt turned the camera UP, run the tracker with --invert-tilt "
              "(default assumes +pan = right, +tilt = down).")
    finally:
        rig.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Pan-tilt rig link test")
    ap.add_argument("--port", default="auto", help="e.g. COM5 (default: auto-detect)")
    ap.add_argument("--test", action="store_true", help="run the direction sweep")
    a = ap.parse_args()
    if a.test:
        direction_test(a.port)
    else:
        r = SerialRig(a.port)
        time.sleep(2)
        print(r.stats())
        r.close()
